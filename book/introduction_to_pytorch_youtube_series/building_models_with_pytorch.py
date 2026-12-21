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
    import torch.nn.functional as F

    return (F,)


@app.cell
def _(F, torch):
    class LeNet(torch.nn.Module):

        def __init__(self):
            super.__init__()

            self.conv1 = torch.nn.Conv2d(1, 6, 5)
            self.conv2 = torch.nn.Conv2d(6, 16, 3)

            self.fc1 = torch.nn.Linear(16 * 6 * 6, 120)
            self.fc2 = torch.nn.Linear(120, 84)
            self.fc3 = torch.nn.Linear(84, 10)

        def forward(self, x):

            x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))

            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            x = x.view(-1, self.num_flat_features(x))
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)

            return x

        def num_flat_features(self, x):
            size = x.size()[1:]
            num_features = 1
            for s in size:
                num_features += s

            return num_features

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
