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
    from tqdm import tqdm

    return F, nn, np, optim, plt, torch, torchvision, tqdm, transforms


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
    return testloader, trainloader


@app.cell
def _(np, plt, torchvision, trainloader):
    def imshow(img):
        img = img / 2 + 0.5
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    dataiter = iter(trainloader)
    images, labels = next(dataiter)

    imshow(torchvision.utils.make_grid(images))
    return (labels,)


@app.cell
def _(F, nn):
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(3, 6, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(-1, 16 * 5 * 5)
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
    return criterion, optimizer


@app.cell
def _(criterion, net, optimizer, trainloader):
    for epoch in range(3):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            _inputs, _labels = data

            optimizer.zero_grad()

            _outputs = net(_inputs)
            loss = criterion(_outputs, _labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 2000 == 1999:
                print('[%d, %5d] loss: %.3f' %
                      (epoch + 1, i + 1, running_loss / 2000))
                running_loss = 0.0
    print('Fin')


@app.cell
def _(labels, net, testloader, torch, tqdm):
    correct = 0
    total = 0
    with torch.no_grad():
        for _data in tqdm(testloader):
            _images, _labels = _data
            _outputs = net(_images)
            _, _predicted = torch.max(_outputs.data, 1)
            total += labels.size(0)
            correct += (_predicted == labels).sum().item()

    print('Accuracy:', 100 * correct / total)


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
