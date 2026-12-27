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
def _(torch):
    device = torch.accelerator.current_accelerator().type
    print(device)
    return (device,)


@app.cell
def _(F, TensorDataset, x_train, x_valid, y_train, y_valid):
    bs = 64

    train_ds = TensorDataset(x_train, y_train)

    valid_ds = TensorDataset(x_valid, y_valid)
    loss_func = F.cross_entropy
    return bs, loss_func, train_ds, valid_ds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    models
    """)


@app.cell
def _(F, device, nn):
    class Mnist_Logistic(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(784, 10)

        def forward(self, xb):
            return self.lin(xb)


    class Mnist_CNN(nn.Module):

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1)
            self.conv3 = nn.Conv2d(16, 10, kernel_size=3, stride=2, padding=1)

        def forward(self, xb):
            xb = xb.view(-1, 1, 28, 28)
            xb = F.relu(self.conv1(xb))
            xb = F.relu(self.conv2(xb))
            xb = F.relu(self.conv3(xb))
            xb = F.avg_pool2d(xb, 4)

            return xb.view(-1, xb.size(1))


    class Lambda(nn.Module):
        def __init__(self, func):
            super().__init__()
            self.func = func

        def forward(self, x):
            return self.func(x)


    def preprocess(x, y):
        return x.view(-1, 1, 28, 28).to(device), y.to(device)


    class WrappedDataLoader:
        def __init__(self, dl, func):
            self.dl = dl
            self.func = func

        def __len__(self):
            return len(self.dl)

        def __iter__(self):
            for b in self.dl:
                yield(self.func(*b))


    class SequentialModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.sequential = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), 
                nn.ReLU(), 
                nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1), 
                nn.ReLU(), 
                nn.Conv2d(16, 10, kernel_size=3, stride=2, padding=1), 
                nn.ReLU(), 
                nn.AdaptiveAvgPool2d(1), 
                Lambda(lambda x: x.view(x.size(0), -1)),
            )

        def forward(self, x):
            return self.sequential(x)

    return SequentialModel, WrappedDataLoader, preprocess


@app.cell
def _(DataLoader, nn, np, torch):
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

    return (fit,)


@app.cell
def _():
    return


@app.cell
def _(DataLoader, SequentialModel, optim, valid_ds):
    lr = 0.01
    epochs=3
    def get_model(device):
        model = SequentialModel()
        model.to(device)
        return model, optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    def get_data(train_ds, valid_df, bs):
        return (
            DataLoader(train_ds, batch_size=bs, shuffle=True), 
            DataLoader(valid_ds, batch_size=bs * 2)
        )

    return epochs, get_data, get_model


@app.cell
def _(
    WrappedDataLoader,
    bs,
    device,
    epochs,
    fit,
    get_data,
    get_model,
    loss_func,
    preprocess,
    train_ds,
    valid_ds,
):
    train_dl, valid_dl = get_data(train_ds, valid_ds, bs)
    train_dl = WrappedDataLoader(train_dl, preprocess)
    valid_dl = WrappedDataLoader(valid_dl, preprocess)
    model, opt = get_model(device)
    fit(epochs, model, loss_func, opt, train_dl, valid_dl)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
