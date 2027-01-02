import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import time

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    return (torch,)


@app.cell
def _(torch):
    device = torch.device('mps')
    torch.manual_seed(42)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
