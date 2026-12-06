"""
Neural ODE and FNO 1D Validation with Standard Matplotlib (v3 - Independent of house library)
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. Neural ODE (Damped Harmonic Oscillator)
# ==========================================
class ODEFunc(nn.Module):
    def __init__(self, state_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim)
        )

    def forward(self, t, h):
        t_vec = torch.full((h.size(0), 1), fill_value=float(t), device=h.device)
        return self.net(torch.cat([h, t_vec], dim=-1))

class NeuralODEBlock(nn.Module):
    def __init__(self, func, t_start=0.0, t_end=1.0, steps=20):
        super().__init__()
        self.func = func
        self.t_start = t_start
        self.t_end = t_end
        self.steps = steps

    def forward(self, h0):
        dt = (self.t_end - self.t_start) / self.steps
        h = h0
        trajectory = [h]
        for step in range(self.steps):
            t_curr = self.t_start + step * dt
            h = h + self.func(t_curr, h) * dt
            trajectory.append(h)
        return h, torch.stack(trajectory, dim=1) # (B, steps+1, dim)

# 仮データ作成 (Damped Oscillator ODE Simulation)
def damped_oscillator(t, y, gamma=0.2, omega=2.0):
    x, v = y
    return [v, -gamma * v - (omega**2) * x]

# ==========================================
# 2. FNO 1D (Wave Operator Mapping)
# ==========================================
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))

    def compl_mul1d(self, input, weights):
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        batchsize = x.shape
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(batchsize[0], self.out_channels, x.size(-1) // 2 + 1, device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)
        return torch.fft.irfft(out_ft, n=x.size(-1))

class FNO1d(nn.Module):
    def __init__(self, modes=16, width=64, in_dim=2, out_dim=1):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, width)
        self.conv0 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.act = nn.GELU()
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_dim)

    def forward(self, x):
        x = self.fc0(x).permute(0, 2, 1)
        x = self.act(self.conv0(x) + self.w0(x))
        x = x.permute(0, 2, 1)
        return self.fc2(self.act(self.fc1(x)))


# ==========================================
# 3. Training & Validation Pipeline Runner
# ==========================================
def main():
    criterion = nn.MSELoss()

    # --- (A) Neural ODE Pipeline ---
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0, 1.0, 21)
    X_0_list, X_T_list = [], []

    print("Generating synthetic dataset for Neural ODE...")
    for _ in range(200):
        x0, v0 = np.random.uniform(-2.0, 2.0), np.random.uniform(-2.0, 2.0)
        sol = solve_ivp(damped_oscillator, t_span, [x0, v0], t_eval=t_eval)
        X_0_list.append([x0, v0])
        X_T_list.append([sol.y[0, -1], sol.y[1, -1]])

    X_0_tensor = torch.tensor(np.array(X_0_list), dtype=torch.float32)
    X_T_tensor = torch.tensor(np.array(X_T_list), dtype=torch.float32)

    node_func = ODEFunc(state_dim=2, hidden_dim=64)
    node_model = NeuralODEBlock(node_func, t_start=0.0, t_end=1.0, steps=20)
    optimizer_node = optim.AdamW(node_model.parameters(), lr=0.01)

    print("Training Neural ODE model...")
    for epoch in range(1, 201):
        optimizer_node.zero_grad()
        pred_final, _ = node_model(X_0_tensor)
        loss = criterion(pred_final, X_T_tensor)
        loss.backward()
        optimizer_node.step()
        if epoch % 50 == 0 or epoch == 1:
            print(f"  [Neural ODE] Epoch [{epoch}/200] - Loss: {loss.item():.6f}")

    # Test evaluation
    test_x0, test_v0 = 1.5, -1.0
    sol_test = solve_ivp(damped_oscillator, t_span, [test_x0, test_v0], t_eval=t_eval)
    test_x0_tensor = torch.tensor([[test_x0, test_v0]], dtype=torch.float32)
    _, node_pred_traj = node_model(test_x0_tensor)
    node_pred_traj_np = node_pred_traj.squeeze(0).detach().numpy()

    # --- (B) FNO 1D Pipeline ---
    grid_points = 64
    x_grid = np.linspace(0, 1, grid_points, endpoint=False)
    X_fno, Y_fno = [], []

    print("Generating synthetic dataset for FNO 1D...")
    for _ in range(200):
        freq = np.random.choice([1, 2, 3])
        phase = np.random.uniform(0, 2 * np.pi)
        u0 = np.sin(2 * np.pi * freq * x_grid + phase)
        uT = np.sin(2 * np.pi * freq * x_grid + phase + 0.5 * np.pi)
        X_fno.append(np.stack([u0, x_grid], axis=-1))
        Y_fno.append(uT[:, None])

    X_fno_tensor = torch.tensor(np.array(X_fno), dtype=torch.float32)
    Y_fno_tensor = torch.tensor(np.array(Y_fno), dtype=torch.float32)

    fno_model = FNO1d(modes=16, width=64)
    optimizer_fno = optim.AdamW(fno_model.parameters(), lr=0.005)

    print("Training FNO 1D model...")
    for epoch in range(1, 151):
        optimizer_fno.zero_grad()
        pred_fno = fno_model(X_fno_tensor)
        loss = criterion(pred_fno, Y_fno_tensor)
        loss.backward()
        optimizer_fno.step()
        if epoch % 50 == 0 or epoch == 1:
            print(f"  [FNO 1D] Epoch [{epoch}/150] - Loss: {loss.item():.6f}")

    test_u0 = np.sin(2 * np.pi * 2 * x_grid + 0.2)
    test_uT_gt = np.sin(2 * np.pi * 2 * x_grid + 0.2 + 0.5 * np.pi)
    test_fno_input = torch.tensor(np.stack([test_u0, x_grid], axis=-1)[None, ...], dtype=torch.float32)
    test_fno_pred = fno_model(test_fno_input).squeeze(0).squeeze(-1).detach().numpy()

    # --- (C) Generate and Save Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Neural ODE Plot
    ax1.plot(t_eval, sol_test.y[0], label="GT Position x(t)", color="#0072B2", linewidth=2.2)
    ax1.plot(t_eval, node_pred_traj_np[:, 0], '--', label="Neural ODE x(t)", color="#0072B2", linewidth=2.2)
    ax1.plot(t_eval, sol_test.y[1], label="GT Velocity v(t)", color="#E69F00", linewidth=2.2)
    ax1.plot(t_eval, node_pred_traj_np[:, 1], '--', label="Neural ODE v(t)", color="#E69F00", linewidth=2.2)
    ax1.set_xlabel("Time (t)", fontsize=11)
    ax1.set_ylabel("State Values", fontsize=11)
    ax1.set_title("Neural ODE: Continuous System Trajectory", fontsize=12, fontweight='bold')
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # FNO 1D Plot
    ax2.plot(x_grid, test_u0, ':', label="Input Wave u0(x)", color="#777777", linewidth=2.0)
    ax2.plot(x_grid, test_uT_gt, label="Ground Truth uT(x)", color="#009E73", linewidth=2.2)
    ax2.plot(x_grid, test_fno_pred, '--', label="FNO 1D Prediction", color="#D55E00", linewidth=2.2)
    ax2.set_xlabel("Spatial Coordinate (x)", fontsize=11)
    ax2.set_ylabel("Wave Amplitude", fontsize=11)
    ax2.set_title("FNO 1D: Function Space Operator Mapping", fontsize=12, fontweight='bold')
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.5)

    fig.suptitle("Neural ODE & FNO 1D Validation Plots (v3)", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(output_dir, exist_ok=True)
    output_plot_path = os.path.join(output_dir, "node_fno_visualizations_v3.png")
    plt.savefig(output_plot_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved visualization plot to {output_plot_path}!")


if __name__ == "__main__":
    main()
