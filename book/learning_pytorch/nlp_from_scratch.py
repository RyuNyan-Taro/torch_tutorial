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
    device = torch.accelerator.current_accelerator()
    device
    return (device,)


@app.cell
def _(device, torch):
    torch.set_default_device(device)
    print(f'{torch.get_default_device()=}')


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
