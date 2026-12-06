import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import sys
    from pathlib import Path
    import matplotlib.pyplot as plt

    try:
        project_root = Path(__file__).resolve().parent.parent
    except NameError:
        project_root = Path(".").resolve().parent

    codes_dir = project_root / "codes"
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(codes_dir) not in sys.path:
        sys.path.insert(0, str(codes_dir))

    import torch
    import codes
    from codes import (
        ConformerBlock,
        ConformerClassifier,
        PatchTSTForecaster,
        iTransformerForecaster,
        TimesNetForecaster,
        SelectiveSSMBlock,
        MambaForecaster,
        ODEFunc,
        NeuralODEBlock,
        SpectralConv1d,
        FNO1d,
    )
    import sequence_models_demo
    import node_fno_demo

    return (
        ConformerClassifier,
        FNO1d,
        NeuralODEBlock,
        ODEFunc,
        PatchTSTForecaster,
        plt,
        sequence_models_demo,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # conformer classifier
    """)


@app.cell
def _(sequence_models_demo):
    # Conformer (Speech / Audio Classification) の動作確認
    audio_dataset = sequence_models_demo.SyntheticAudioDataset(
    )
    return (audio_dataset,)


@app.cell
def _(audio_dataset):
    sample_x, sample_y = audio_dataset[0]

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    audio dataset is randomized 2d data
    """)


@app.cell
def _(audio_dataset, mo, plt):
    figs = []
    for _i, _samples in enumerate(audio_dataset):
        if _i > 10:
            break
        _sample_x = _samples[0]    
        mel_np = _sample_x.detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 4))
        img = ax.imshow(
            mel_np,
            aspect="auto",
            origin="lower",
            cmap="magma", 
        )
        ax.set_title("Mel Spectrogram")
        ax.set_xlabel("Time Frames")
        ax.set_ylabel("Mel Bins")
        fig.colorbar(img, ax=ax, format="%+.2f")
    
        plt.tight_layout()
        figs.append(fig)
    mo.vstack(figs)


@app.cell
def _(ConformerClassifier):
    confromer = ConformerClassifier()
    return (confromer,)


@app.cell
def _(confromer):
    print(confromer)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PatchTSTForcaster
    """)


@app.cell
def _(PatchTSTForecaster, torch):
    # PatchTST (Time Series Forecasting) の動作確認
    sample_ts_x = torch.randn(2, 96, 7)
    patchtst_model = PatchTSTForecaster(seq_len=96, patch_len=16, stride=8, num_variates=7, d_model=64, pred_len=24)
    patchtst_out = patchtst_model(sample_ts_x)
    print("PatchTST output shape:", patchtst_out.shape)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FNO 1D
    """)


@app.cell
def _(FNO1d, torch):
    # FNO 1D (Fourier Neural Operator) の動作確認
    sample_fno_x = torch.randn(2, 64, 2)
    fno = FNO1d(modes=16, width=64)
    fno_out = fno(sample_fno_x)
    print("FNO 1D output shape:", fno_out.shape)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Neural OEBlock
    """)


@app.cell
def _(NeuralODEBlock, ODEFunc, torch):
    # Neural ODE の動作確認
    func = ODEFunc(state_dim=2, hidden_dim=64)
    ode_block = NeuralODEBlock(func, t_start=0.0, t_end=1.0, steps=20)
    sample_ode_x = torch.randn(2, 2)
    ode_final, ode_traj = ode_block(sample_ode_x)
    print("Neural ODE trajectory shape:", ode_traj.shape)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
