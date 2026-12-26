import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Define the network
    """)


@app.cell
def _():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return F, nn, torch


@app.cell
def _(F, nn, torch):
    class Net(nn.Module):

        def __init__(self):
            super().__init__()

            self.conv1 = nn.Conv2d(1, 6, 5)
            self.conv2 = nn.Conv2d(6, 16, 5)

            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, input):
            c1 = F.relu(self.conv1(input))
            s2 = F.max_pool2d(c1, (2, 2))
            c3 = F.relu(self.conv2(s2))
            s4 = F.max_pool2d(c3, 2)
            s4 = torch.flatten(s4, 1)
            f5 = F.relu(self.fc1(s4))
            f6 = F.relu(self.fc2(f5))

            output = self.fc3(f6)

            return output

    return (Net,)


@app.cell
def _(Net):
    net = Net()
    print(net)
    return (net,)


@app.cell
def _(net):
    params = list(net.parameters())
    print(len(params))
    print(params)
    print(params[0].shape)


@app.cell
def _(net, torch):
    input = torch.randn(1, 1, 32, 32)
    out = net(input)
    print(out)
    return input, out


@app.cell
def _(net, out, torch):
    net.zero_grad()
    out.backward(torch.randn(1, 10))


@app.cell
def _(input, net, nn, torch):
    output = net(input)
    target = torch.randn(10)
    target = target.view(1, -1)
    criterion = nn.MSELoss()

    loss = criterion(output, target)
    print(loss)
    return criterion, loss, target


@app.cell
def _(loss):
    print(loss.grad_fn)


@app.cell
def _(loss):
    print(loss.grad_fn.next_functions[0][0])


@app.cell
def _(loss):
    print(loss.grad_fn.next_functions[0][0].next_functions[0][0])


@app.cell
def _(net):
    net.zero_grad()


@app.cell
def _(net):
    print(f'{net.conv1.bias.grad=}')


@app.cell
def _(loss):
    loss.backward()


@app.cell
def _(net):
    print(f'{net.conv1.bias.grad=}')


@app.cell
def _(net, torch):
    learning_rate = 0.01
    for f in net.parameters():
       with torch.no_grad():
            f -= f.grad * learning_rate
       print(f.shape)


@app.cell
def _(criterion, input, net, target):
    import torch.optim as optim

    optimizer = optim.SGD(net.parameters(), lr=0.01)

    optimizer.zero_grad()
    _output = net(input)
    _loss = criterion(_output, target)
    _loss.backward()
    optimizer.step()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
