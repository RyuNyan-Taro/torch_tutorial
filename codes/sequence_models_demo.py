import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Set seed for reproducibility
torch.manual_seed(42)

# ==========================================
# 1. Dataset Definitions (Synthetic Data)
# ==========================================

class SyntheticAudioDataset(Dataset):
    """
    Synthetic Audio Feature Dataset (e.g. Log-Mel Spectrograms)
    Input shape: (Time_steps=100, Mel_features=80)
    Target shape: Class label (e.g. 10 speech command classes)
    """
    def __init__(self, num_samples=128, seq_len=100, feature_dim=80, num_classes=10):
        self.x = torch.randn(num_samples, seq_len, feature_dim)
        self.y = torch.randint(0, num_classes, (num_samples,))
        
    def __len__(self):
        return len(self.x)
        
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class SyntheticTimeSeriesDataset(Dataset):
    """
    Synthetic Multivariate Time Series Forecasting Dataset
    Input shape: (Seq_len=96, Num_variates=7)
    Target shape: (Pred_len=24, Num_variates=7)
    """
    def __init__(self, num_samples=128, seq_len=96, num_variates=7, pred_len=24):
        # Create dummy multivariate signals (e.g. sine waves + noise)
        t = torch.linspace(0, 10, seq_len + pred_len).unsqueeze(-1)
        freqs = torch.arange(1, num_variates + 1).float()
        signals = torch.sin(t * freqs) + 0.1 * torch.randn(num_samples, seq_len + pred_len, num_variates)
        
        self.x = signals[:, :seq_len, :]
        self.y = signals[:, seq_len:, :]
        
    def __len__(self):
        return len(self.x)
        
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ==========================================
# 2. Model Architecture Definitions
# ==========================================

# ------------------------------------------
# (A) Conformer (Speech & Audio Classification)
# ------------------------------------------
class ConformerBlock(nn.Module):
    def __init__(self, d_model=80, num_heads=4, kernel_size=15):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model, out_channels=d_model, 
            kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pointwise_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()

    def forward(self, x): # x: (B, T, D)
        # Self-Attention Branch
        attn_out, _ = self.attn(x, x, x)
        x = x + attn_out
        
        # 1D Conv Branch: (B, T, D) -> (B, D, T) -> Conv -> (B, T, D)
        res = x
        x_conv = x.transpose(1, 2)
        x_conv = self.pointwise_conv(self.act(self.depthwise_conv(x_conv)))
        x_conv = x_conv.transpose(1, 2)
        
        return self.norm(res + x_conv)

class ConformerClassifier(nn.Module):
    def __init__(self, in_features=80, d_model=80, num_classes=10):
        super().__init__()
        self.encoder = ConformerBlock(d_model=d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, num_classes)
        
    def forward(self, x): # x: (B, T, D)
        feat = self.encoder(x)                         # (B, T, D)
        pooled = self.pool(feat.transpose(1, 2)).squeeze(-1) # (B, D)
        out = self.fc(pooled)                          # (B, num_classes)
        return out


# ------------------------------------------
# (B) PatchTST (Time Series Forecasting)
# ------------------------------------------
class PatchTSTForecaster(nn.Module):
    def __init__(self, seq_len=96, patch_len=16, stride=8, num_variates=7, d_model=64, pred_len=24):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_variates = num_variates
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        self.patch_emb = nn.Linear(patch_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x): # x: (B, L, M)
        B, L, M = x.shape
        # Channel Independence: (B, L, M) -> (B * M, L)
        x_ci = x.permute(0, 2, 1).reshape(B * M, L)
        
        # Unfold to patches: (B * M, N_patches, Patch_len)
        x_patches = x_ci.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        
        # Embed patches: (B * M, N_patches, d_model)
        x_emb = self.patch_emb(x_patches)
        
        # Transformer across patches
        out_emb = self.transformer(x_emb) # (B * M, N_patches, d_model)
        
        # Flatten patches & project to pred_len
        out_flat = out_emb.reshape(B * M, -1)
        pred_ci = self.head(out_flat) # (B * M, pred_len)
        
        # Reshape back to (B, pred_len, M)
        pred = pred_ci.reshape(B, M, -1).permute(0, 2, 1)
        return pred


# ------------------------------------------
# (C) iTransformer (Inverted Transformer)
# ------------------------------------------
class iTransformerForecaster(nn.Module):
    def __init__(self, seq_len=96, num_variates=7, d_model=64, pred_len=24):
        super().__init__()
        # Inverted: Map time dimension L -> d_model (Tokens are Variates)
        self.time_proj = nn.Linear(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x): # x: (B, L, M)
        # Invert axes: (B, L, M) -> (B, M, L)
        x_inv = x.permute(0, 2, 1) # (B, M, L)
        
        # Embed time dimension: (B, M, d_model)
        x_emb = self.time_proj(x_inv)
        
        # Self-Attention across Variate tokens (M tokens)
        out_emb = self.transformer(x_emb) # (B, M, d_model)
        
        # Predict future time steps for each variate: (B, M, pred_len) -> (B, pred_len, M)
        pred = self.head(out_emb).permute(0, 2, 1)
        return pred


# ------------------------------------------
# (D) TimesNet (2D Conv for 1D Time Series)
# ------------------------------------------
class TimesNetForecaster(nn.Module):
    def __init__(self, seq_len=96, period=24, num_variates=7, d_model=32, pred_len=24):
        super().__init__()
        self.period = period
        self.phase_len = seq_len // period
        self.conv2d = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=(3, 3), padding=(1, 1)),
            nn.GELU(),
            nn.Conv2d(d_model, 1, kernel_size=(3, 3), padding=(1, 1))
        )
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x): # x: (B, L, M)
        B, L, M = x.shape
        P, F = self.period, self.phase_len
        
        # Reshape 1D -> 2D: (B, L, M) -> (B * M, 1, P, F)
        x_2d = x.permute(0, 2, 1).reshape(B * M, 1, P, F)
        
        # 2D Conv processing
        out_2d = self.conv2d(x_2d) # (B * M, 1, P, F)
        
        # Reshape 2D -> 1D: (B * M, 1, P, F) -> (B, M, L) -> (B, L, M)
        out_1d = out_2d.reshape(B, M, L).permute(0, 2, 1)
        
        # Project sequence length L -> pred_len
        pred = self.head((x + out_1d).permute(0, 2, 1)).permute(0, 2, 1)
        return pred


# ------------------------------------------
# (E) Mamba / Selective State Space Model (SSM)
# ------------------------------------------
class SelectiveSSMBlock(nn.Module):
    def __init__(self, d_model=64, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1) # Selective parameters B, C, delta
        self.out_proj = nn.Linear(d_model, d_model)
        self.act = nn.SiLU()

    def forward(self, x): # x: (B, L, D)
        B, L, D = x.shape
        x_in, z = self.in_proj(x).chunk(2, dim=-1)
        
        # 1D Convolution over sequence
        x_conv = self.act(self.conv1d(x_in.transpose(1, 2)).transpose(1, 2))
        
        # Simple Linear State-Space propagation
        ssm_out = x_conv * torch.sigmoid(self.x_proj(x_conv)[..., :1]) # Gated recurrence approximation
        out = self.out_proj(ssm_out * self.act(z))
        return out

class MambaForecaster(nn.Module):
    def __init__(self, seq_len=96, num_variates=7, d_model=64, pred_len=24):
        super().__init__()
        self.in_proj = nn.Linear(num_variates, d_model)
        self.mamba = SelectiveSSMBlock(d_model=d_model)
        self.head = nn.Linear(d_model * seq_len, pred_len * num_variates)
        self.pred_len = pred_len
        self.num_variates = num_variates

    def forward(self, x): # x: (B, L, M)
        B, L, M = x.shape
        x_emb = self.in_proj(x)                  # (B, L, d_model)
        h = self.mamba(x_emb)                     # (B, L, d_model)
        out_flat = self.head(h.reshape(B, -1))    # (B, pred_len * M)
        pred = out_flat.reshape(B, self.pred_len, self.num_variates)
        return pred


# ==========================================
# 3. Training & Inference Pipeline Runner
# ==========================================

def run_pipeline(model_name, model, dataloader, test_x, criterion, is_classification=False):
    print(f"\n==========================================")
    print(f" 🚀 Running Pipeline for: {model_name}")
    print(f"==========================================")
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # --- Training Loop ---
    model.train()
    epochs = 3
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        print(f"  Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

    # --- Inference / Prediction ---
    model.eval()
    with torch.no_grad():
        test_pred = model(test_x)
        print(f"\n  [Inference Check]")
        print(f"  Input Shape  : {tuple(test_x.shape)}")
        print(f"  Output Shape : {tuple(test_pred.shape)}")
        
        if is_classification:
            probs = torch.softmax(test_pred, dim=-1)
            pred_classes = torch.argmax(probs, dim=-1)
            print(f"  Predicted Class Labels (first 4 samples): {pred_classes[:4].tolist()}")
        else:
            print(f"  Prediction Values (Sample 0, Timestep 0, Variates): {test_pred[0, 0, :].round(decimals=3).tolist()}")


def main():
    # --- 1. Audio / Speech Pipeline (Conformer) ---
    audio_dataset = SyntheticAudioDataset(num_samples=128, seq_len=100, feature_dim=80, num_classes=10)
    audio_loader = DataLoader(audio_dataset, batch_size=32, shuffle=True)
    test_audio_x = torch.randn(4, 100, 80) # 4 test samples
    
    conformer = ConformerClassifier(in_features=80, d_model=80, num_classes=10)
    run_pipeline("Conformer (Audio)", conformer, audio_loader, test_audio_x, nn.CrossEntropyLoss(), is_classification=True)

    # --- 2. Time Series Pipeline (PatchTST, iTransformer, TimesNet, Mamba) ---
    ts_dataset = SyntheticTimeSeriesDataset(num_samples=128, seq_len=96, num_variates=7, pred_len=24)
    ts_loader = DataLoader(ts_dataset, batch_size=32, shuffle=True)
    test_ts_x = torch.randn(4, 96, 7) # 4 test samples
    mse_loss = nn.MSELoss()

    # PatchTST
    patchtst = PatchTSTForecaster(seq_len=96, patch_len=16, stride=8, num_variates=7, d_model=64, pred_len=24)
    run_pipeline("PatchTST (Time-Series)", patchtst, ts_loader, test_ts_x, mse_loss)

    # iTransformer
    itransformer = iTransformerForecaster(seq_len=96, num_variates=7, d_model=64, pred_len=24)
    run_pipeline("iTransformer (Time-Series)", itransformer, ts_loader, test_ts_x, mse_loss)

    # TimesNet
    timesnet = TimesNetForecaster(seq_len=96, period=24, num_variates=7, d_model=32, pred_len=24)
    run_pipeline("TimesNet (Time-Series)", timesnet, ts_loader, test_ts_x, mse_loss)

    # Mamba
    mamba = MambaForecaster(seq_len=96, num_variates=7, d_model=64, pred_len=24)
    run_pipeline("Mamba (Time-Series)", mamba, ts_loader, test_ts_x, mse_loss)

if __name__ == "__main__":
    main()
