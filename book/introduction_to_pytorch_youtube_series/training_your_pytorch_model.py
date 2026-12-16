import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim

    import torchvision
    import torchvision.transforms as transforms

    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt, torch, torchvision, transforms


@app.cell
def _(torch, torchvision, transforms):
    transform = transforms.Compose(
        [
            transforms.ToTensor(), 
            transforms.Normalize(
                (0.5, 0.5, 0.5), 
                (0.5, 0.5, 0.5)
            )
        ]
    )
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, 
        download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=4, 
        shuffle=True, num_workers=2
    )

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, 
        download=True, transform=transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=4, 
        shuffle=False, num_workers=2
    )

    classes = (
        'plane', 'car', 'bird', 'cat', 'deer', 
        'dog', 'frog', 'horse', 'ship', 'truck'
    )
    return (trainloader,)


@app.cell
def _(np, plt, torchvision, trainloader):
    def imshow(img):
        img = img / 2 + 0.5
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))

    dataiter = iter(trainloader)
    images, labels = next(dataiter)

    imshow(torchvision.utils.make_grid(images))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
