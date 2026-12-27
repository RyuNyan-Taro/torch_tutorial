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
    return n, x_train, y_train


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
def _(math, n, torch, x_train, y_train):
    weights = torch.randn(784, 10) / math.sqrt(784)
    weights.requires_grad_()
    bias = torch.zeros(10, requires_grad=True)
    def log_softmax(x: torch.Tensor):
        return x - x.exp().sum(-1).log().unsqueeze(-1)

    def model(xb: torch.Tensor):
        return log_softmax(xb @ weights + bias)
    
    def nll(input, target):
        return -input[range(target.shape[0]), target].mean()

    def accuracy(out, yb):
        preds = torch.argmax(out, dim=1)
        return (preds == yb).float().mean()
    loss_func = nll
    bs = 64

    xb = x_train[0:bs]

    print(xb.shape)

    preds = model(xb)
    print(preds[0], preds.shape)

    yb = y_train[0:bs]
    print(loss_func(preds, yb))

    print(accuracy(preds, yb))

    _lr = 0.5
    _epochs = 2

    for _epoch in range(_epochs):
        for _i in range((n-1) // bs + 1):
            _start_i = _i * bs
            _end_i = _start_i + bs
            _xb = x_train[_start_i:_end_i]
            _yb = y_train[_start_i:_end_i]
            _pred = model(_xb)
            _loss = loss_func(_pred, _yb)

            _loss.backward()

            with torch.no_grad():
                weights -= weights.grad * _lr
                bias -= bias.grad * _lr
                weights.grad.zero_()
                bias.grad.zero_()
    return accuracy, loss_func, model, xb, yb


@app.cell
def _(accuracy, loss_func, model, xb, yb):
    print(loss_func(model(xb), yb), accuracy(model(xb), yb))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
