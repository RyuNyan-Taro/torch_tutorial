import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch
    import numpy as np

    return np, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tensor initialization
    """)


@app.cell
def _(torch):
    data = [[1, 2], [3, 4]]
    x_data = torch.tensor(data)
    return data, x_data


@app.cell
def _(data, np, torch):
    np_array = np.array(data)
    x_np = torch.from_numpy(np_array)
    return (x_np,)


@app.cell
def _(x_data):
    x_data


@app.cell
def _(x_np):
    x_np


@app.cell
def _(x_data, x_np):
    (x_data == x_np).sum()


@app.cell
def _(torch, x_data):
    x_ones = torch.ones_like(x_data)
    print(f"ones tensor: \n{x_ones}")

    x_rand = torch.rand_like(x_data, dtype=torch.float)
    print(f"random tensor: \n {x_rand}")
    print(x_data.shape, '->', x_ones.shape, x_rand.shape)


@app.cell
def _(torch):
    shape = (2, 3,)
    rand_tensor = torch.rand(shape)
    ones_tensor = torch.ones(shape)
    zeros_tensor = torch.zeros(shape)

    print(f'random: \n{rand_tensor}')
    print(f'ones\n{ones_tensor}')
    print(f'zeros:\n{zeros_tensor}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tensor Attributes
    """)


@app.cell
def _(torch):
    _tensor = torch.rand(3, 4)

    for _attr in ['shape', 'dtype', 'device']:
        print(f'{_attr}:\n{_tensor}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tensor Operations
    """)


@app.cell
def _(torch):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    return (device,)


@app.cell
def _(device, torch):
    tensor = torch.rand(3, 4)
    tensor = tensor.to(device)
    return (tensor,)


@app.cell
def _(tensor):
    tensor.device


@app.cell
def _(torch):
    _tensor = torch.ones(4, 4)
    _tensor[:,1] = 0
    print(_tensor)


@app.cell
def _(torch):
    _tensor = torch.ones(4, 4)
    _tensor[:,1] = 0
    print(_tensor)
    t1 = torch.cat([_tensor, _tensor, _tensor], dim=1)
    print(t1)

    print(f'{_tensor.mul(_tensor)=}')

    print(f'{(_tensor * _tensor)=}')

    print(f'{_tensor.matmul(_tensor.T)=}')

    print(f'{(_tensor @ _tensor.T)=}')

    _tensor.add_(5)
    print(_tensor)


@app.cell
def _(torch):
    t = torch.ones(5)
    print(f'{t=}')

    n = t.numpy()
    print(f'{n=}')

    t.add_(1)

    print(f'{t=}')
    print(f'{n=}')


@app.cell
def _(np, torch):
    _n = np.ones(5)
    _t = torch.from_numpy(_n)

    np.add(_n, 1, out=_n)
    print(f'{_t=}')
    print(f'{_n=}')


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
