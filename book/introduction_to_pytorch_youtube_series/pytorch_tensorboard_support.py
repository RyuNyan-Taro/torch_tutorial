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

    return F, nn, optim, torch


@app.cell
def _():
    import torchvision
    from torchvision.transforms import v2

    return torchvision, v2


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt


@app.cell
def _():
    from torch.utils.tensorboard import SummaryWriter

    return (SummaryWriter,)


@app.cell
def _(torch, v2):
    transform = v2.Compose([
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize((0.5,), (0.5,))
    ])
    return (transform,)


@app.cell
def _(torch, torchvision, transform):
    training_set = torchvision.datasets.FashionMNIST(
        './data', 
        download=True, 
        train=True, 
        transform=transform
    )

    validataion_set = torchvision.datasets.FashionMNIST(
        './data', 
        download=True, 
        train=False, 
        transform=transform
    )

    training_loader = torch.utils.data.DataLoader(
        training_set, 
        batch_size=4, 
        shuffle=True, 
        num_workers=2
    )

    validation_loader = torch.utils.data.DataLoader(
        validataion_set, 
        batch_size=4, 
        shuffle=False, 
        num_workers=2
    )
    return training_loader, training_set, validation_loader


@app.cell
def _():
    classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot')
    return (classes,)


@app.cell
def _(np, plt):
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

    return (matplotlib_imshow,)


@app.cell
def _(matplotlib_imshow, torchvision, training_loader):
    _dataiter = iter(training_loader)
    _images, _labels = next(_dataiter)

    img_grid = torchvision.utils.make_grid(_images)
    matplotlib_imshow(img_grid, one_channel=True)
    return (img_grid,)


@app.cell
def _(SummaryWriter, img_grid):
    writer = SummaryWriter('runs/fashion_mnist_experiment_1')
    writer.add_image('Four Fashion-MNIST Images', img_grid)
    writer.flush()
    return (writer,)


@app.cell
def _(F, nn):
    class Net(nn.Module):

        def __init__(self):
            super().__init__()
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
def _(Net, nn, optim):
    net = Net()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    return criterion, net, optimizer


@app.cell
def _(
    criterion,
    net,
    optimizer,
    torch,
    training_loader,
    validation_loader,
    writer,
):
    print(len(validation_loader))

    for epoch in range(1):
        running_loss = 0.0

        for i, data in enumerate(training_loader, 0):

            inputs, labels = data
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 1000 == 999:
                print(f'Batch {i + 1}')
                running_vloss = 0.0

                net.eval()
                with torch.no_grad():
                    for j, vdata in enumerate(validation_loader, 0):
                        vinputs, vlabels = vdata
                        voutputs = net(vinputs)
                        vloss = criterion(voutputs, vlabels)
                        running_vloss += vloss.item()
                net.train()

                avg_loss = running_loss / 1000
                avg_vloss = running_vloss / len(validation_loader)

                writer.add_scalars(
                    'Training vs. Validation Loss', 
                    {'Training': avg_loss, 'Validation': avg_vloss}, 
                    epoch * len(training_loader) + i
                )
                running_loss = 0.0
    print('Finished Training')

    writer.flush()


@app.cell
def _(net, training_loader, writer):
    _dataiter = iter(training_loader)
    _images, _labels = next(_dataiter)

    writer.add_graph(net, _images)
    writer.flush()


@app.cell
def _(torch):
    def select_n_random(data, labels, n=100):
        assert len(data) == len(labels)

        perm = torch.randperm(len(data))
        return data[perm][:n], labels[perm][:n]

    return (select_n_random,)


@app.cell
def _(SummaryWriter, classes, select_n_random, training_set):
    _writer = SummaryWriter('runs/fashion_mnist_experiment_3')
    _images, _labels = select_n_random(training_set.data, training_set.targets)
    _class_labels = [classes[label] for label in _labels]

    _features = _images.view(-1, 28 * 28)
    _writer.add_embedding(
        _features, 
        metadata=_class_labels, 
        label_img=_images.unsqueeze(1)
    )
    _writer.flush()


@app.cell
def _():
    _writer.close()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
