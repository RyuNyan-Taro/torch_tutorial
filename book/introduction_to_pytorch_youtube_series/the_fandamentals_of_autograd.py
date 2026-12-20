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
def _():
    return


if __name__ == "__main__":
    app.run()
