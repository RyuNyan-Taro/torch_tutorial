import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import math

    return (torch,)


@app.cell
def _(torch):
    _x = torch.empty(3, 4)
    print(type(_x))
    print(_x)


@app.cell
def _(torch):
    torch.zeros(3, 4)


@app.cell
def _(torch):
    print(torch.zeros(2, 3))
    print(torch.ones(2, 3))
    print(torch.rand(2, 3))


@app.cell
def _(torch):
    torch.manual_seed(1729)
    random1 = torch.rand(2, 3)
    print(random1)

    random2 = torch.rand(2, 3)
    print(random2)

    torch.manual_seed(1729)
    random3 = torch.rand(2, 3)
    print(random3)

    random4 = torch.rand(2, 3)
    print(random4)


@app.cell
def _(torch):
    x = torch.empty(2, 2, 3)
    print(x.shape)
    print(x)

    for _a_like in [torch.empty_like, torch.zeros_like, torch.ones_like, torch.rand_like]:
    
        _a_like_x = _a_like(x)
        print(_a_like_x.shape)
        print(_a_like_x)


    return


@app.cell
def _(torch):
    _a = torch.ones((2, 3), dtype=torch.int16)
    print(_a)

    _b = torch.rand((2, 3), dtype=torch.float64) * 20.0
    print(_b)

    _c = _b.to(torch.int32)
    print(_c)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
