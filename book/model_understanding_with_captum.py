import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torch.nn.functional as F


    return


@app.cell
def _():
    import torchvision.transforms as transforms
    import torchvision.models as models

    import captum
    from captum.attr import IntegratedGradients, Occlusion, LayerGradCam, LayerAttribution
    from captum.attr import visualization as viz

    import os, sys
    import json

    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    return Image, models, np, plt


@app.cell
def _(models):
    model = models.resnet18(weights="IMAGENET1K_V1")
    model = model.eval()


@app.cell
def _(Image, np, plt):
    test_img = Image.open('book/assets/cat.jpg')
    test_img_data = np.asarray(test_img)
    plt.imshow(test_img_data)
    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
