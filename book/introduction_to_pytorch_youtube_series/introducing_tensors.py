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
def _(torch):
    _ones = torch.zeros(2, 2) + 1
    _twos = torch.ones(2, 2) * 2
    _threes = (torch.ones(2, 2) * 7 - 1) / 2
    _fours = _twos**2
    _sqrt2s = _twos**0.5

    _values = [
        _ones, _twos, _threes, _fours, _sqrt2s
    ]

    for _value in _values:
        print(_value)

    _powers2 = _twos ** torch.tensor([
        [1, 2], [3, 4]
    ])

    _fives = _ones + _fours

    _dozens = _threes * _fours

    for _value in [_powers2, _fives, _dozens]:
        print(_value)


@app.cell
def _(torch):
    _a = torch.rand(2, 3)
    _b = torch.rand(2, 3)

    print(_a * _b)


@app.cell
def _(torch):
    _a = torch.rand(2, 3)
    _b = torch.rand(3, 2)

    print(_a @ _b)


@app.cell
def _(torch):
    _rand = torch.rand(2, 4)
    _doubled = _rand * (torch.ones(1, 4) * 2)

    print(_rand)
    print(_doubled)


@app.cell
def _(torch):
    _a = torch.ones(4, 3, 2)

    _b = _a * torch.rand(3, 2)
    _c = _a * torch.rand(3, 1)
    _d = _a * torch.rand(1, 2)

    print(_b, _c, _d)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
