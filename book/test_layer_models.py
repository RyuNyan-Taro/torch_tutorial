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
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # conformer classifier
    """)


@app.cell
def _(ConformerClassifier, torch):
    # Conformer (Speech / Audio Classification) の動作確認
    sample_audio_x = torch.randn(2, 100, 80)
    conformer_model = ConformerClassifier(in_features=80, d_model=80, num_classes=10)
    conformer_out = conformer_model(sample_audio_x)
    print("Conformer output shape:", conformer_out.shape)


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
