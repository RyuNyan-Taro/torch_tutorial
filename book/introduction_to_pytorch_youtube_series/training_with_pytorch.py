import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch
    import torchvision
    from torchvision.transforms import v2

    from torch.utils.tensorboard import SummaryWriter
    from datetime import datetime

    return SummaryWriter, datetime, torch, torchvision, v2


@app.cell
def _(torch, torchvision, v2):
    transform = v2.Compose([
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize((0.5,), (0.5,))
    ])

    training_set = torchvision.datasets.FashionMNIST(
        './data', 
        train=True,
        transform=transform, 
        download=True
    )

    validation_set = torchvision.datasets.FashionMNIST(
        './data', 
        train=False,
        transform=transform, 
        download=True
    )

    training_loader = torch.utils.data.DataLoader(
        training_set, batch_size=4, shuffle=True
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_set, batch_size=4, shuffle=False
    )

    classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot')

    print('training', len(training_set))
    print('validation', len(validation_set))
    return training_loader, validation_loader


@app.cell
def _(torchvision, training_loader):
    import matplotlib.pyplot as plt
    import numpy as np

    def matplotlib_imshow(img, one_channel=False):
        if one_channel:
            img = img.mean(dim=0)
        img = img / 2 + 0.5
        npimg = img.numpy()
        if one_channel:
            plt.imshow(npimg, cmap="Grays")
        else:
            plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    _data_iter = iter(training_loader)
    _images, _labels = next(_data_iter)

    _img_grid = torchvision.utils.make_grid(_images)
    matplotlib_imshow(_img_grid, one_channel=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The model
    """)


@app.cell
def _():
    import torch.nn as nn
    import torch.nn.functional as F

    class GarmentClassifier(nn.Module):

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

    model = GarmentClassifier()
    return GarmentClassifier, model


@app.cell
def _(torch):
    loss_fn = torch.nn.CrossEntropyLoss()

    _dummy_outputs = torch.rand(4, 10)
    _dummy_labels = torch.tensor([1, 3, 5, 7])

    print(loss_fn(_dummy_outputs, _dummy_labels))
    return (loss_fn,)


@app.cell
def _(model, torch):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    return (optimizer,)


@app.cell
def _(i, loss_fn, model, optimizer, training_loader):
    def train_one_epoch(epoch_index, tb_writer):
        running_loss = 0.
        last_loss = 0.

        for _i, _data in enumerate(training_loader):
            inputs, labels = _data

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = loss_fn(outputs, labels)
            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            if i % 1000 == 999:
                last_loss = running_loss / 1000
                print(f"batch {i + 1} loss: {last_loss}")
                tb_x = epoch_index * len(training_loader) + i + 1
                tb_writer.add_scalar('loss/train', last_loss, tb_x)
                running_loss = 0.

        return last_loss

    return (train_one_epoch,)


@app.cell
def _(
    SummaryWriter,
    datetime,
    loss_fn,
    model,
    torch,
    train_one_epoch,
    validation_loader,
):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(f'runs/fashion_trainer_{timestamp}')
    epoch_number = 0

    EPOCHS = 5
    best_vloss = 1_000_000.

    for epoch in range(EPOCHS):
        print(f"EPOCH: {epoch + 1}")

        model.train(True)
        avg_loss = train_one_epoch(epoch_number, writer)

        running_vloss= 0.0
        model.eval()

        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                vinputs, vlabels = vdata
                voutputs = model(vinputs)
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss
        avg_vloss = running_vloss / (i + 1)
        print(f'Loss train {avg_loss} valid {avg_vloss}')

        writer.add_scalars(
            'Training vs. Validation Loss', 
            {
                'Training': avg_loss, 'Validation': avg_vloss
            }, epoch_number + 1
        )
        writer.flush()

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = f'model_{timestamp}_{epoch_number}'
            torch.save(model.state_dict(), model_path)
        epoch_number += 1
    return i, model_path


@app.cell
def _(GarmentClassifier, model_path, torch):
    saved_model = GarmentClassifier()
    saved_model.load_state_dict(torch.load(model_path))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
