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
    z = torch.zeros(5, 3)
    print(z)
    print(z[0])
    print(z[1])
    print(z.shape)
    print(z.dtype)


@app.cell
def _(torch):
    i = torch.ones((5, 3), dtype=torch.int16)
    print(i)


@app.cell
def _(torch):
    torch.manual_seed(1729)
    _r1 = torch.rand(2, 2)
    print(_r1)

    _r2 = torch.rand(2, 2)
    print(_r2)

    torch.manual_seed(1729)
    _r3 = torch.rand(2, 2)
    print(_r3)


@app.cell
def _(torch):
    ones = torch.ones(2, 3)
    print(ones)

    twos = torch.ones(2, 3) * 2
    print(twos)

    threes = ones + twos
    print(threes)
    print(threes.shape)

    return


app._unparsable_cell(
    r"""
    _r1 = torch.rand(2, 3)
    _r2 = torch.rand(3, 2)
    # print(_r1 + _r2)
    print(_r1)
    print(_r1 _r2)
    """,
    name="_",
)


@app.cell
def _():
    import torch.nn as nn
    import torch.nn.functional as F


    return F, nn


@app.cell
def _(F, nn):
    class LeNet(nn.Module):

        def __init__(self):
            super(LeNet, self).__init__()

            self.conv1 = nn.Conv2d(1, 6, 5)
            self.conv2 = nn.Conv2d(6, 16, 5)

            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))

            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            x = x.view(-1, self.num_flat_features(x))
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)

            return x

        @staticmethod
        def num_flat_features(x):
            size = x.size()[1:]
            num_features = 1
            for s in size:
                num_features *= s
            return num_features

    return (LeNet,)


@app.cell
def _(LeNet, torch):
    _net = LeNet()
    print(_net)

    _input = torch.rand(1, 1, 32, 32)
    print(_input.shape)

    _output = _net(_input)
    print(_output)
    print(_output.shape)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
