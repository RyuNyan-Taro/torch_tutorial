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

    return math, torch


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
def _(torch):
    _a = torch.rand(2, 4) * 2 - 1
    print(_a)

    print("Common")
    print(f"{torch.abs(_a)=}")
    print(f"{torch.ceil(_a)=}")
    print(f"{torch.floor(_a)=}")
    print(f"{torch.clamp(_a, -0.5, 0.5)=}")


@app.cell
def _(math, torch):
    _angles = torch.tensor([0, math.pi / 4, math.pi / 2, 3 * math.pi / 4])
    _sines = torch.sin(_angles)
    _inverses = torch.asin(_sines)

    print("Sine and arcsine")
    print(f"{_angles=}")
    print(f"{_sines=}")
    print(f"{_inverses=}")


@app.cell
def _(torch):
    _b = torch.tensor([1, 5, 11])
    _c = torch.tensor([2, 7, 10])
    print(torch.bitwise_xor(_b, _c))


@app.cell
def _(torch):
    _d = torch.tensor([
        [1.0, 2.0], 
        [3.0, 4.0]
    ])
    _e = torch.ones(1, 2)
    print(f"{_d=}")

    print(f"{torch.eq(_d, _e)=}")

    print("Reduction ops:")
    print(f"{torch.max(_d)=}")
    print(f"{torch.max(_d).item()=}")
    print(f"{torch.mean(_d)=}")
    print(f"{torch.std(_d)=}")
    print(f"{torch.prod(_d)=}")
    print(f"{torch.unique(torch.tensor([1, 2, 1, 2, 1, 2]))=}")

    _v1 = torch.tensor([1.0, 0.0, 0.0])
    _v2 = torch.tensor([0.0, 1.0, 0.0])
    _m1 = torch.rand(2, 2)
    _m2 = torch.tensor([
        [3.0, 0.0], 
        [0.0, 3.0]
    ])

    print("Vectors & Matrices:")
    print(f"{torch.linalg.cross(_v2, _v1)=}")
    _m3 = torch.matmul(_m1, _m2)
    print(_m3)
    print(torch.linalg.svd(_m3))


@app.cell
def _(math, torch):
    _a = torch.tensor([
        0, math.pi / 4, math.pi / 2, 3 * math.pi / 4
    ])
    print(f"{_a=}")
    print(f"{torch.sin(_a)=}")
    print(f"{_a=}")

    _b = torch.tensor([
        0, math.pi / 4, math.pi / 2, 3 * math.pi / 4
    ])
    print(f"{_b=}")
    print(f"{_b.sin_()}")
    print(f"{_b=}")


@app.cell
def _(torch):
    _a = torch.ones(2, 2)
    _b = torch.rand(2, 2)

    print('before')
    print(_a, _b)

    print('after adding')
    print(_a.add_(_b))
    print(_a)
    print(_b)
    print("after multiplying")
    print(_b.mul_(_b))
    print(_b)


@app.cell
def _(torch):
    _a = torch.rand(2, 2)
    _b = torch.rand(2, 2)
    _c = torch.zeros(2, 2)
    _old_id = id(_c)

    print(_c)
    print(_old_id)

    _d = torch.matmul(_a, _b, out=_c)
    print(_c)

    assert _c is _d, 'error'
    assert id(_c) == _old_id, 'error'

    torch.rand(2, 2, out=_c)
    print(_c)
    assert id(_c) == _old_id


@app.cell
def _(torch):
    _a = torch.ones(2, 2)
    _b = _a

    _a[0][1] = 561
    print(_b)


@app.cell
def _(torch):
    _a = torch.ones(2, 2)
    _b = _a.clone()

    _a[0][1] = 561
    print(_a, _b)


@app.cell
def _(torch):
    if torch.accelerator.is_available():
        print('has an accelerator')


@app.cell
def _(torch):
    if torch.accelerator.is_available():
        _accelerator = torch.accelerator.current_accelerator()
        _gpu_rand = torch.rand(2, 2, device=_accelerator)
        print(_accelerator, _gpu_rand)


@app.cell
def _(torch):
    torch.accelerator.device_count()


@app.cell
def _(torch):
    my_device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device('cpu')
    )
    print(f'Device: {my_device}')
    _x = torch.rand(2, 2, device=my_device)
    print(_x)
    return (my_device,)


@app.cell
def _(my_device, torch):
    _y = torch.rand(2, 2)
    _y = _y.to(my_device)
    _y


@app.cell
def _(my_device, torch):
    _x = torch.rand(2, 2)
    _y = torch.rand(2, 2, device=my_device)
    _z = _x + _y


@app.cell
def _(torch):
    _a = torch.rand(3, 226, 226)
    print(_a.shape)
    for _i in range(-10, 7):
        try:
            _b = _a.unsqueeze(_i)
        except IndexError:
            print(f'number {_i} unsqueeze was errored.')
            continue
        print('number:', _i)
        print(_b.shape)


@app.cell
def _(torch):
    _c = torch.rand(1, 1, 1, 1, 1)
    print(_c)


@app.cell
def _(torch):
    _a = torch.ones(4, 3, 2)
    _c = _a * torch.rand(3, 1)
    print(_a)
    print(_c)
    print(_c.shape)


@app.cell
def _(torch):
    _batch_me = torch.rand(3, 226, 226)
    print(_batch_me.shape)
    _batch_me.unsqueeze_(0)
    print(_batch_me.shape)


@app.cell
def _(torch):
    _output_3d = torch.rand(6, 20, 20)
    print(_output_3d.shape)

    _input_1d = _output_3d.reshape(6 * 20 * 20)
    print(_input_1d.shape)

    # RuntimeError
    # shape '[2280]' is invalid for input of size 2400
    # _input_1d = _output_3d.reshape(6 * 20 * 19)

    print(torch.reshape(_output_3d, (6 * 20 * 20,)).shape)


@app.cell
def _():
    import numpy as np

    return (np,)


@app.cell
def _(np, torch):
    _numpy_array = np.ones((2, 3))
    print(_numpy_array)

    _pytorch_tensor = torch.from_numpy(_numpy_array)
    print(_pytorch_tensor)

    _numpy_array[1, 1] = 23
    print(_numpy_array, _pytorch_tensor)

    _converted_tensor = _pytorch_tensor.to(torch.float32).to('mps')
    _numpy_array[1, 1] = 10
    print(_numpy_array, _pytorch_tensor, _converted_tensor)


@app.cell
def _(torch):
    _pytorch_rand = torch.rand(2, 3)
    print(_pytorch_rand)

    _numpy_rand = _pytorch_rand.numpy()
    print(_numpy_rand)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
