import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch

    return (torch,)


@app.cell
def _(torch):
    class TinyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()

            self.linear1 = torch.nn.Linear(100, 200)
            self.activation = torch.nn.ReLU()
            self.linear2 = torch.nn.Linear(200, 10)
            self.softmax = torch.nn.Softmax(dim=1)

        def forward(self, x):
            x = self.linear1(x)
            x = self.activation(x)
            x = self.linear2(x)
            x = self.softmax(x)

            return x

    return (TinyModel,)


@app.cell
def _(TinyModel):
    tinymodel = TinyModel()
    return (tinymodel,)


@app.cell
def _(tinymodel):
    print(tinymodel)
    print(tinymodel.linear2)
    for param in tinymodel.parameters():
        print(param.shape)

    for param in tinymodel.linear2.parameters():
        print(param.shape)


@app.cell
def _(torch):
    _lin = torch.nn.Linear(3, 3)
    _x = torch.rand(1, 3)
    print(_x)

    for _param in _lin.parameters():
        print(_param)

    _y = _lin(_x)
    print(_y)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
