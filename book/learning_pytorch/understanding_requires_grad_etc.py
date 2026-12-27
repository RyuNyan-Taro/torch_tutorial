import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torch.nn.functional as F

    return F, torch


@app.cell
def _(F, torch):
    x = torch.ones(1, 3)
    W = torch.ones(3, 2, requires_grad=True)
    b = torch.ones(1, 2, requires_grad=True)
    y = torch.ones(1, 2)

    z = (x @ W) + b
    y_pred = F.relu(z)
    loss = F.mse_loss(y_pred, y)

    z.retain_grad()
    loss.retain_grad()

    W.grad = None
    b.grad = None

    loss.backward()

    print(f"{W.grad=}")
    print(f"{b.grad=}")
    print(f"{z.grad=}")
    print(f"{y_pred.grad=}")
    print(f"{loss.grad=}")
    return W, b, loss, x, y, z


@app.cell
def _(x):
    x.retain_grad()


@app.cell
def _(x, z):
    # prints True because new tensors are leafs by convention
    print(f"{x.is_leaf=}")

    # prints False because tensor is the result of an operation with at
    # least one input having requires_grad=True
    print(f"{z.is_leaf=}")


@app.cell
def _(W, x, z):
    print(f"{x.requires_grad=}") # prints False because requires_grad=False by default
    print(f"{W.requires_grad=}") # prints True because we set requires_grad=True in constructor
    print(f"{z.requires_grad=}") # prints True because tensor is a non-leaf node


@app.cell
def _(loss):
    loss.backward()


@app.cell
def _(W, b):
    print(f"{W.grad=}")
    print(f"{b.grad=}")


@app.cell
def _(x, y):
    # prints all None because requires_grad=False
    print(f"{x.grad=}")
    print(f"{y.grad=}")


@app.cell
def _(y):
    y.is_leaf


@app.cell
def _(z):
    print(f"{z.grad=}")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
