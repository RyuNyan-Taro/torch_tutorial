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
    x = torch.ones(5)
    y = torch.zeros(3)
    w = torch.randn(5, 3, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    z = torch.matmul(x, w)+b
    print(w.grad)
    print(b.grad)
    return b, w, x, y, z


@app.cell
def _(torch, y, z):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
    print(f"Gradient function for z = {z.grad_fn}")
    print(f"Gradient function for loss = {loss.grad_fn}")
    return (loss,)


@app.cell
def _(loss):
    loss.backward()


@app.cell
def _(w):
    print(w.grad)


@app.cell
def _(b):
    print(b.grad)


@app.cell
def _(b, torch, w, x):
    _z = torch.matmul(x, w)+b
    print(_z.requires_grad)


@app.cell
def _(b, torch, w, x):
    with torch.no_grad():
        _z = torch.matmul(x, w)+b
    print(_z.requires_grad)


@app.cell
def _(torch):
    inp = torch.eye(4, 5, requires_grad=True)
    out = (inp+1).pow(2).t()
    out.backward(torch.ones_like(out), retain_graph=True)
    print(inp.grad)

    out.backward(torch.ones_like(out), retain_graph=True)
    print(inp.grad)

    inp.grad.zero_()
    out.backward(torch.ones_like(out), retain_graph=True)
    print(inp.grad)


@app.cell
def _(torch):
    _x = torch.randn(5, requires_grad=True)
    _y = _x.pow(2)
    print(_x.equal(_y.grad_fn._saved_self))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
