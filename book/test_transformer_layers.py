import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torch.nn as nn
    import math
    import matplotlib.pyplot as plt

    return plt, torch


@app.cell
def _():
    import sys
    from pathlib import Path

    try:
        project_root = Path(__file__).resolve().parent.parent
    except NameError:
        project_root = Path("../codes").resolve().parent

    codes_dir = project_root / "codes"
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(codes_dir) not in sys.path:
        sys.path.insert(0, str(codes_dir))

    import codes

    return (codes,)


@app.cell
def _(codes, torch):
    batch_size = 2
    seq_len = 4
    vocab_size = 10000
    d_model = 512

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    encoder_input_layer = codes.TransformerInput(vocab_size=vocab_size, d_model=d_model)
    output = encoder_input_layer(input_ids)

    print('input', input_ids.shape)
    print('output', output.shape)


@app.cell
def _(codes):
    positional_encoder = codes.PositionalEncoding()
    return (positional_encoder,)


@app.cell
def _(positional_encoder):
    positional_encoder.pe.shape


@app.cell
def _(plt, positional_encoder):
    plt.plot(positional_encoder.pe[0][1])
    plt.plot(positional_encoder.pe[0][4])
    plt.plot(positional_encoder.pe[0][10])


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
