import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torchvision.models as models

    return models, torch


@app.cell
def _(models, torch):
    model = models.vgg16(weights='IMAGENET1K_V1')
    torch.save(model.state_dict(), 'model_weights.pth')


@app.cell
def _(models, torch):
    _model = models.vgg16()
    _model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
    _model.eval()
    traced = torch.fx.symbolic_trace(_model)
    print(traced.graph)


@app.cell
def _(models, torch):
    _model = models.vgg16()
    torch.save(_model, 'model.pth')
    _model = torch.load('model.pth', weights_only=False)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
