import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch
    from torchvision.models import resnet18, ResNet18_Weights

    return ResNet18_Weights, resnet18, torch


@app.cell
def _(ResNet18_Weights, resnet18, torch):
    _model = resnet18(weights=ResNet18_Weights.DEFAULT)
    data = torch.rand(1, 3, 64, 64)
    labels = torch.rand(1, 1000)
    prediction = _model(data)
    return labels, prediction


@app.cell
def _(labels, prediction):
    loss = (prediction - labels).sum()
    loss.backward()


@app.cell
def _(model, torch):
    _optim = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    _optim.step()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Differentiation
    """)


@app.cell
def _(torch):
    a = torch.tensor([2., 3.], requires_grad=True)
    b = torch.tensor([6., 4.], requires_grad=True)
    return a, b


@app.cell
def _(a, b):
    q = 3*a**3 - b**2
    return (q,)


@app.cell
def _(q, torch):
    external_grad = torch.tensor([1., 1.])
    q.backward(gradient=external_grad)


@app.cell
def _(a):
    print(a.grad)


@app.cell
def _(b):
    print(b.grad)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Computational Graph
    """)


@app.cell
def _(torch):
    x = torch.rand(5, 5)
    y = torch.rand(5, 5)
    z = torch.rand((5, 5), requires_grad=True)


    return x, y, z


@app.cell
def _(x, y, z):
    _a = x + y
    _b = x + z
    for _val in [_a, _b]:
        print(_val.requires_grad)
        print(_val.grad)


@app.cell
def _(ResNet18_Weights, resnet18):
    from torch import nn, optim

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    return model, nn, optim


@app.cell
def _(model):
    for param in model.parameters():
        print(param.shape)
        param.requires_grad = False


@app.cell
def _(model, nn):
    model.fc = nn.Linear(512, 10)


@app.cell
def _(model, optim):
    optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
