import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import math

    return math, plt, torch


@app.cell
def _(math, torch):
    a = torch.linspace(0.0, 2.0 * math.pi, steps=25, requires_grad=True)
    print(a)
    return (a,)


@app.cell
def _(a, plt, torch):
    b = torch.sin(a)
    plt.plot(a.detach(), b.detach())
    return (b,)


@app.cell
def _(b):
    print(b)


@app.cell
def _(b):
    c = 2 * b
    print(c)

    d = c + 1
    print(d)
    return c, d


@app.cell
def _(d):
    out = d.sum()
    print(out)


@app.cell
def _(a, b, c, d):
    print("d:")

    print(f"{d.grad_fn=}")

    print(f"{d.grad_fn
        .next_functions=}")

    print(f"{d.grad_fn
        .next_functions[0][0]
        .next_functions=}")

    print(f"{d.grad_fn
        .next_functions[0][0]
        .next_functions[0][0]
        .next_functions=}")

    print(f"{d.grad_fn
        .next_functions[0][0]
        .next_functions[0][0]
        .next_functions[0][0]
        .next_functions=}")

    print("\nc:")
    print(c.grad_fn)
    print("\nb:")
    print(b.grad_fn)
    print("\na:")
    print(a.grad_fn)


@app.cell
def _(a, plt):
    print(a.grad)
    print(a.grad)
    plt.plot(a.detach(), a.grad.detach())


@app.cell
def _():
    return


@app.cell
def _(b, plt):
    plt.plot(b.detach(), b.grad.detach())


@app.cell
def _(torch):
    BATCH_SIZE = 16
    DIM_IN = 1000
    HIDDEN_SIZE = 100
    DIM_OUT = 10

    class TinyModel(torch.nn.Module):

        def __init__(self):
            super(TinyModel, self).__init__()

            self.layer1 = torch.nn.Linear(DIM_IN, HIDDEN_SIZE)
            self.relu = torch.nn.ReLU()
            self.layer2 = torch.nn.Linear(HIDDEN_SIZE, DIM_OUT)

        def forward(self, x):
            x = self.layer1(x)
            x = self.relu(x)
            x = self.layer2(x)

            return x

    return BATCH_SIZE, DIM_IN, DIM_OUT, TinyModel


@app.cell
def _(BATCH_SIZE, DIM_IN, DIM_OUT, torch):
    some_input = torch.randn(BATCH_SIZE, DIM_IN, requires_grad=False)
    ideal_output = torch.randn(BATCH_SIZE, DIM_OUT, requires_grad=False)
    return ideal_output, some_input


@app.cell
def _(TinyModel):
    model = TinyModel()
    return (model,)


@app.cell
def _(model):
    print(model.layer2.weight[0][0:10])
    print(model.layer2.weight.grad)


@app.cell
def _(ideal_output, model, some_input, torch):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    prediction = model(some_input)
    loss= (ideal_output - prediction).pow(2).sum()
    print(loss)
    return loss, optimizer


@app.cell
def _(loss, model):
    loss.backward()
    print(model.layer2.weight[0][0:10])
    print(model.layer2.weight.grad)


@app.cell
def _(model, optimizer):
    optimizer.step()
    print(model.layer2.weight[0][0:10])
    print(model.layer2.weight.grad)


@app.cell
def _(ideal_output, model, optimizer, some_input):
    print(model.layer2.weight.grad[0][0:10])

    for i in range(0, 5):
        _prediction = model(some_input)
        _loss = (ideal_output - _prediction).pow(2).sum()
        _loss.backward()

    print(model.layer2.weight.grad[0][0:10])

    optimizer.zero_grad(set_to_none=False)

    print(model.layer2.weight.grad[0][0:10])


@app.cell
def _(torch):
    a = torch.ones(2, 3, requires_grad=True)
    print(a)

    b1 = 2 * a
    print(b1)

    a.requires_grad = False
    b2 = 2 * a
    print(b2)
    return (a,)


@app.cell
def _(a, math, torch):
    _a = torch.linspace(0., 2. * math.pi, steps=25, requires_grad=True)
    a.sin()


@app.cell
def _(torch):
    device = torch.device("cpu")
    run_on_gpu = False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        run_on_gpu = True

    x = torch.randn(2, 3, requires_grad=True)
    y = torch.rand(2, 3, requires_grad=True)
    z = torch.ones(2, 3, requires_grad=True)

    with torch.autograd.profiler.profile(use_device="cuda" if run_on_gpu else None) as prf:
        for _ in range(1000):
            z = (z / x) * y

    print(prf.key_averages().table(sort_by="self_cpu_time_total"))


@app.cell
def _(torch):
    _x = torch.randn(2, 3, requires_grad=True)
    _y = torch.rand(2, 3, requires_grad=True)
    _z = torch.ones(2, 3, requires_grad=False)

    with torch.autograd.profiler.profile() as _prf:
        for _ in range(1000):
            _z = (_z / _x) * _y

    print(_prf.key_averages().table(sort_by="self_cpu_time_total"))


@app.cell
def _(torch):
    def exp_adder(x, y):
        return 2 * x.exp() + 3 * y

    inputs = (torch.rand(1), torch.rand(1))
    print(inputs)
    torch.autograd.functional.jacobian(exp_adder, inputs)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
