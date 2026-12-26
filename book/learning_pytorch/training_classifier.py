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
    from torchvision.transforms import v2

    return torch, torchvision, v2


@app.cell
def _(torch, torchvision, v2):
    transform = v2.Compose([
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    batch_size = 4
    trainset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    testset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    return classes, testloader, trainloader


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt


@app.cell
def _(np, plt):
    def imshow(img):
        img = img / 2 + 0.5
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    return (imshow,)


@app.cell
def _(imshow, torchvision, trainloader):
    _dataiter = iter(trainloader)
    _images, _labels = next(_dataiter)
    imshow(torchvision.utils.make_grid(_images))


@app.cell
def _():
    import torch.nn as nn
    import torch.nn.functional as F

    return F, nn


@app.cell
def _(F, nn, torch):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 6, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = torch.flatten(x, 1)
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
def _():
    import torch.optim as optim

    return (optim,)


@app.cell
def _(net, nn, optim):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    return criterion, optimizer


@app.cell
def _(criterion, net, optimizer, trainloader):
    for _epoch in range(2):

        _running_loss = 0.0
        for _i, _data in enumerate(trainloader, 0):
            _inputs, _labels = _data

            optimizer.zero_grad()

            _outputs = net(_inputs)
            _loss = criterion(_outputs, _labels)
            _loss.backward()
            optimizer.step()

            _running_loss += _loss.item()

            if _i % 2000 == 1999:
                print(f'[{_epoch + 1}, {_i + 1:5d}] loss: {_running_loss / 2000:.3f}')
                _running_loss = 0.0

    print('Finish')


@app.cell
def _(net, torch):
    PATH = './cifar_net.pt'
    torch.save(net.state_dict(), PATH)
    return (PATH,)


@app.cell
def _(imshow, testloader, torchvision):
    _dataiter = iter(testloader)
    _images, _labels = next(_dataiter)

    imshow(torchvision.utils.make_grid(_images))


@app.cell
def _(Net, PATH, torch):
    net_ler = Net()
    net_ler.load_state_dict(torch.load(PATH, weights_only=True))
    return (net_ler,)


@app.cell
def _(net_ler, testloader):
    _dataiter = iter(testloader)
    _images, _labels = next(_dataiter)
    outputs = net_ler(_images)
    return (outputs,)


@app.cell
def _(classes, outputs, torch):
    _, predicted = torch.max(outputs, 1)

    print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                                  for j in range(4)))


@app.cell
def _(net_ler, testloader, torch):
    _correct = 0
    _total = 0

    with torch.no_grad():
        for _data in testloader:
            _images, _labels = _data

            _outputs = net_ler(_images)
            _, _predicted = torch.max(_outputs, 1)

            _total += _labels.size(0)
            _correct += (_predicted == _labels).sum().item()

    print(f'Accuracy: {100 * _correct // _total} %')


@app.cell
def _(classes, net_ler, testloader, torch):
    _correct_pred = {classname: 0 for classname in classes}
    _total_pred = _correct_pred.copy()

    with torch.no_grad():
        for _data in testloader:
            _images, _labels = _data

            _outputs = net_ler(_images)
            _, _predicted = torch.max(_outputs, 1)

            for _label, _prediction in zip(_labels, _predicted):
                if _label == _prediction:
                    _correct_pred[classes[_label]] += 1

                _total_pred[classes[_label]] += 1

    for _classname, _correct_count in _correct_pred.items():
        _accuracy = 100 * float(_correct_count) / _total_pred[_classname]
        print(f'Accuracy: {_classname:5s} is {_accuracy:.1f} %')


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
