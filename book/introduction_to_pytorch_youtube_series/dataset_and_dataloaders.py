import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    import torchvision
    import torchvision.transforms as transforms

    return torch, torchvision, transforms


@app.cell
def _(transforms):
    _transform = transforms.Compose(
        [transforms.ToTensor(), 
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]
    )


@app.cell
def _():
    from torch.utils.data import ConcatDataset

    return (ConcatDataset,)


@app.cell
def _(ConcatDataset, torch, torchvision, transforms):
    _transform = transforms.Compose([transforms.ToTensor])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=_transform)
    x = torch.stack([sample[0] for sample in ConcatDataset([trainset])])
    mean= torch.mean(x, dim=(0,2,3))
    std = torch.std(x, dim=(0,2,3))
    return (trainset,)


@app.cell
def _(torch, trainset):
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=4, shuffle=True, num_workers=2)
    return (trainloader,)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt


@app.cell
def _():
    classes = (
        'plane', 'car', 'bird', 'cat', 
        'deer', 'dog', 'frog', 'horse', 'ship', 'truck'
    )
    return (classes,)


@app.cell
def _(np, plt):
    def imshow(img):
        img = img / 2 + 0.5
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))

    return (imshow,)


@app.cell
def _(classes, imshow, torchvision, trainloader):
    dataiter = iter(trainloader)
    images, labels = next(dataiter)
    imshow(torchvision.utils.make_grid(images))
    print(' '.join('%5s' % classes[labels[j]] for j in range(4)))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
