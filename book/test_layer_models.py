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

    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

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
    import demo_dataset

    return (
        ConformerClassifier,
        DataLoader,
        FNO1d,
        NeuralODEBlock,
        ODEFunc,
        PatchTSTForecaster,
        demo_dataset,
        nn,
        plt,
        sequence_models_demo,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # conformer classifier
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## use randn dataset
    """)


@app.cell
def _(DataLoader, sequence_models_demo, torch):
    # Conformer (Speech / Audio Classification) の動作確認
    audio_dataset = sequence_models_demo.SyntheticAudioDataset(
    )
    audio_loader = DataLoader(audio_dataset, batch_size=32, shuffle=True)
    test_audio_x = torch.randn(4, 100, 80)
    return audio_dataset, audio_loader, test_audio_x


@app.cell
def _(audio_dataset):
    sample_x, sample_y = audio_dataset[0]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    audio dataset is randomized 2d data
    """)


@app.cell
def _(ConformerClassifier):
    conformer = ConformerClassifier()
    return (conformer,)


@app.cell
def _(conformer):
    print(conformer)


@app.cell
def _(audio_loader, conformer, nn, sequence_models_demo, test_audio_x):
    sequence_models_demo.run_pipeline(
      "Conformer (Audio)", conformer, audio_loader, test_audio_x, nn.CrossEntropyLoss(), is_classification=True
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## use demo dataset
    """)


@app.cell
def _(DataLoader, demo_dataset):
    train_dataset = demo_dataset.HFSpeechCommandsDataset(max_samples=256)
    dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    return dataloader, train_dataset


@app.cell
def _(mo, plt, train_dataset):
    figs = []
    for _i, _samples in enumerate(train_dataset):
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
def _(ConformerClassifier, dataloader, torch, train_dataset):
    conf_model = ConformerClassifier(in_features=80, d_model=80, num_classes=10)
    optimizer = torch.optim.AdamW(conf_model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = torch.nn.CrossEntropyLoss()

    conf_model.train()
    for epoch in range(1, 6):
        total_loss, correct = 0.0, 0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            out = conf_model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(dim=-1) == batch_y).sum().item()
        acc = correct / len(train_dataset)
        print(f"[Conformer] Epoch {epoch:02d} - Loss: {total_loss / len(dataloader):.4f} - Acc: {acc:.2%}")
    return (conf_model,)


@app.cell
def _(DataLoader, demo_dataset):
    test_dataset = demo_dataset.HFSpeechCommandsDataset(max_samples=256, split='test')
    print(len(test_dataset))
    test_loader = DataLoader(test_dataset, batch_size=32)
    return test_dataset, test_loader


@app.cell
def _(conf_model, test_dataset, test_loader):
    conf_model.eval()
    test_correct = 0
    for _test_x, _test_y in test_loader:
        _pred = conf_model(_test_x).argmax(dim=-1)
        test_correct += (_pred == _test_y).sum().item()
    test_acc = test_correct / len(test_dataset)
    print(f"Acc: {test_acc:.2%}")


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # torch training
    """)


@app.cell
def _(nn, torch):
    m1 = nn.Conv1d(16, 34, 3, stride=2)
    m2 = nn.Conv2d(1, 34, 3, stride=1, padding=10)
    input_m1 = torch.randn(20, 16, 50)
    input_m2 = input_m1.unsqueeze(1)

    output_m1 = m1(input_m1)
    output_m2 = m2(input_m2)
    print(
    input_m1.shape, '->', output_m1.shape, 
    input_m2.shape, '->', output_m2.shape
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
