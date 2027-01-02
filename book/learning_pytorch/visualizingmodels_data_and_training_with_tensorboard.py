import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np

    import torch
    import torchvision
    import torchvision.transforms as transforms

    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim

    return F, nn, np, optim, plt, torch, torchvision, transforms


@app.cell
def _(np, plt, torch, torchvision, transforms):
    transform = transforms.Compose(
        [
            transforms.ToTensor(), 
            transforms.Normalize((0.5,), (0.5,))
        ]
    )

    trainset = torchvision.datasets.FashionMNIST(
        './data', 
        download=True, 
        train=True, 
        transform=transform
    )
    testset = torchvision.datasets.FashionMNIST(
        './data', 
        download=True, 
        train=False, 
        transform=transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=4, shuffle=True
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=4, shuffle=False
    )

    classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot')

    def matplotlib_imshow(img, one_channel=False):
        if one_channel:
            img = img.mean(dim=0)
        img = img / 2 + 0.5
        npimg = img.numpy()
        if one_channel:
            plt.imshow(npimg, cmap="Greys")
        else:
            plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    return classes, matplotlib_imshow, trainloader, trainset


@app.cell
def _(F, nn):
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(1, 6, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 4 * 4, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(-1, 16 * 4 * 4)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)

            return x

    return (Net,)


@app.cell
def _(Net):
    net = Net()
    return (net,)


@app.cell
def _(net, nn, optim):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)


@app.cell
def _():
    from torch.utils.tensorboard import SummaryWriter

    return (SummaryWriter,)


@app.cell
def _(SummaryWriter):
    writer = SummaryWriter('runs/fashion_minst_experiment_4')
    return (writer,)


@app.cell
def _(matplotlib_imshow, torchvision, trainloader, writer):
    # get some random training images
    dataiter = iter(trainloader)
    images, labels = next(dataiter)

    # create grid of images
    img_grid = torchvision.utils.make_grid(images)

    # show images
    matplotlib_imshow(img_grid, one_channel=True)

    # write to tensorboard
    writer.add_image('four_fashion_mnist_images', img_grid)
    return (images,)


@app.cell
def _(images, net, writer):
    writer.add_graph(net, images)
    writer.close()


@app.cell
def _(classes, torch, trainset, writer):
    def select_n_random(data, labels, n=100):
        assert len(data) == len(labels)

        perm = torch.randperm(len(data))

        return data[perm][:n], labels[perm][:n]

    _images, _labels = select_n_random(trainset.data, trainset.targets)

    class_labels = [classes[labl] for labl in _labels]
    features = _images.view(-1, 28 * 28)
    writer.add_embedding(
        features, 
        metadata=class_labels, 
        label_img=_images.unsqueeze(1)
    )
    writer.close()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
