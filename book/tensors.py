import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import torch
    import numpy as np

    return np, torch


@app.cell
def _(torch):
    data = [[1, 2], [3, 4]]
    x_data = torch.tensor(data)
    return data, x_data


@app.cell
def _(x_data):
    x_data


@app.cell
def _(data, np, torch):
    np_array = np.array(data)
    x_np = torch.from_numpy(np_array)


@app.cell
def _(torch, x_data):
    x_ones = torch.ones_like(x_data)
    print(f"Ones Tensor: \n {x_ones} \n")

    x_rand = torch.rand_like(x_data, dtype=torch.float)
    print(f"Random Tensor: \n {x_rand} \n")


@app.cell
def _(torch):
    shape = (2, 3,)
    rand_tensor = torch.rand(shape)
    ones_tensor = torch.ones(shape)
    zeros_tensor = torch.zeros(shape)
    print(f"Random Tensor: \n {rand_tensor} \n")
    print(f"Ones Tensor: \n {ones_tensor} \n")
    print(f"Zeros Tensor: \n {zeros_tensor} \n")


@app.cell
def _(torch):
    tensor = torch.rand(3, 4)

    print(f"Shape of tensor: {tensor.shape}")
    print(f"Datatype of tensor: {tensor.dtype}")
    print(f"Device tensor is stored on: {tensor.device}")

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    tensor = tensor.to(device)
    print(f"Device tensor is stored on {tensor.device}")


@app.cell
def _(torch):
    torch.accelerator.current_accelerator()


@app.cell
def _(torch):
    ones = torch.ones(4, 4)
    ones[:, 1] = 0
    print(ones)
    return (ones,)


@app.cell
def _(ones, torch):
    t1 = torch.cat([ones, ones, ones], dim=1)
    print(t1)


@app.cell
def _(ones):
    # This computes the element-wise product
    print(f"tensor.mul(tensor) \n {ones.mul(ones)} \n")
    # Alternative syntax:
    print(f"tensor * tensor \n {ones * ones}")


@app.cell
def _(ones):
    # This computes the element-wise product
    print(f"tensor.mul(tensor) \n {ones.matmul(ones.T)} \n")
    # Alternative syntax:
    print(f"tensor * tensor \n {ones @ ones.T}")


@app.cell
def _(ones):
    print(ones, "\n")
    ones.add_(5)
    print(ones)


@app.cell
def _(torch):
    t = torch.ones(5)
    print(f"t: {t}")
    n = t.numpy()
    print(f"n: {n}")
    return n, t


@app.cell
def _(n, t):
    t.add_(1)
    print(f"t: {t}")
    print(f"n: {n}")


@app.cell
def _(np, torch):
    n_ones = np.ones(5)
    t_ones = torch.from_numpy(n_ones)
    return n_ones, t_ones


@app.cell
def _(n_ones, np, t_ones):
    np.add(n_ones, 1, out=n_ones)
    print(f"t: {t_ones}")
    print(f"n: {n_ones}")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
