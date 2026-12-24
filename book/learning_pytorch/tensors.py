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
    tensor = torch.rand(3, 4)

    for _attr in ['shape', 'dtype', 'device']:
        print(f'{_attr}:\n{getattr(tensor, _attr)}')


if __name__ == "__main__":
    app.run()
