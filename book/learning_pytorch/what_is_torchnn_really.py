import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path
    import requests

    return Path, requests


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MNIST data setup
    """)


@app.cell
def _(Path):
    DATA_PATH = Path("data")
    PATH = DATA_PATH / "mnist"
    PATH.mkdir(parents=True, exist_ok=True)
    return (PATH,)


@app.cell
def _():
    return


@app.cell
def _(PATH, requests):
    URL = "https://github.com/pytorch/tutorials/raw/main/_static/"
    FILENAME = "mnist.pkl.gz"

    if not (PATH / FILENAME).exists():
            content = requests.get(URL + FILENAME).content
            (PATH / FILENAME).open("wb").write(content)
    return (FILENAME,)


@app.cell
def _():
    import pickle
    import gzip
    from matplotlib import pyplot
    import numpy as np
    import torch

    return gzip, pickle, pyplot, torch


@app.cell
def _(FILENAME, PATH, gzip, pickle, pyplot, torch):
    with gzip.open((PATH / FILENAME).as_posix(), 'rb') as f:
        ((x_train, y_train), (x_valid, y_valid), _) = pickle.load(f, encoding='latin-1')

    pyplot.imshow(x_train[0].reshape((28, 28)), cmap="gray")
    pyplot.show()

    print(x_train.shape)
    print(x_train.shape[1] == 28 * 28)

    x_train, y_train, x_valid, y_valid = map(
        torch.tensor, (x_train, y_train, x_valid, y_valid)
    )

    n, c = x_train.shape
    print(x_train, y_train)
    print(x_train.shape)
    print(y_train.min(), y_train.max())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Neural net from scratch
    """)


@app.cell
def _():
    import math

    return (math,)


@app.cell
def _(math, torch):
    weights = torch.randn(784, 10) / math.sqrt(784)
    weights.requires_grad_()
    bias = torch.zeros(10, requires_grad=True)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
