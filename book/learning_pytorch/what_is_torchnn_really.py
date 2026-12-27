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

    return gzip, np, pickle, pyplot, torch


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
    return x_train, x_valid, y_train, y_valid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Neural net from scratch
    """)


@app.cell
def _():
    import math
    import torch.nn.functional as F
    from torch import nn
    from torch import optim
    from torch.utils.data import TensorDataset
    from torch.utils.data import DataLoader

    return DataLoader, F, TensorDataset, nn, optim


@app.cell
def _(F, TensorDataset, x_train, x_valid, y_train, y_valid):
    bs = 64

    train_ds = TensorDataset(x_train, y_train)

    valid_ds = TensorDataset(x_valid, y_valid)
    loss_func = F.cross_entropy
    return bs, loss_func, train_ds, valid_ds


@app.cell
def _(DataLoader, nn, np, torch):
    def log_softmax(x: torch.Tensor):
        return x - x.exp().sum(-1).log().unsqueeze(-1)

    class Mnist_Logistic(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(784, 10)

        def forward(self, xb):
            return self.lin(xb)

    def accuracy(out, yb):
        preds = torch.argmax(out, dim=1)
        return (preds == yb).float().mean()

    def loss_batch(model:nn.Module, loss_func, xb, yb, opt=None):

        loss = loss_func(model(xb), yb)

        if opt:
            loss.backward()
            opt.step()
            opt.zero_grad()

        return loss.item(), len(xb)

    def fit(epochs: int, model: nn.Module, loss_func, opt, train_dl: DataLoader, valid_dl: DataLoader):
    
        for epoch in range(epochs):

            model.train()
            for xb, yb in train_dl:
                loss_batch(model, loss_func, xb, yb, opt)

            model.eval()
            with torch.no_grad():
                losses, nums = zip(
                    *[loss_batch(model, loss_func, xb, yb) for xb, yb in valid_dl]
                )
                val_loss = np.sum(np.multiply(losses, nums)) / np.sum(nums)

                print(epoch, val_loss)

    return Mnist_Logistic, fit


@app.cell
def _(DataLoader, Mnist_Logistic, optim, valid_ds):
    lr = 0.01
    epochs=5
    def get_model():
        model = Mnist_Logistic()
        return model, optim.SGD(model.parameters(), lr=lr)

    def get_data(train_ds, valid_df, bs):
        return (
            DataLoader(train_ds, batch_size=bs, shuffle=True), 
            DataLoader(valid_ds, batch_size=bs * 2)
        )

    return epochs, get_data, get_model


@app.cell
def _(bs, epochs, fit, get_data, get_model, loss_func, train_ds, valid_ds):
    train_dl, valid_dl = get_data(train_ds, valid_ds, bs)
    model, opt = get_model()
    fit(epochs, model, loss_func, opt, train_dl, valid_dl)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
