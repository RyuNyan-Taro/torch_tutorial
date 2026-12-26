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
    import torch.nn as nn
    import torch.nn.functional as F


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
            x = torch.flatten(x, 1) # flatten all dimensions except batch
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    return (nn,)


@app.cell
def _():
    from torch.utils.data import Dataset, DataLoader

    return DataLoader, Dataset


@app.cell
def _():
    input_size = 5
    output_size = 2

    batch_size = 30
    data_size = 100
    return batch_size, data_size, input_size, output_size


@app.cell
def _(torch):
    device = torch.device('mps')
    return (device,)


@app.cell
def _(Dataset, torch):
    class RandomDataset(Dataset):

        def __init__(self, size, length):
            self.len = length
            self.data = torch.randn(length, size)

        def __getitem__(self, index):
            return self.data[index]

        def __len__(self):
            return self.len

    return (RandomDataset,)


@app.cell
def _(DataLoader, RandomDataset, batch_size, data_size, input_size):
    rand_loader = DataLoader(
        dataset=RandomDataset(
            input_size, data_size
        ), 
        batch_size=batch_size, 
        shuffle=True
    )
    return (rand_loader,)


@app.cell
def _(nn):
    class Model(nn.Module):

        def __init__(self, input_size, output_size):
            super(Model, self).__init__()
            self.fc = nn.Linear(input_size, output_size)

        def forward(self, input):
            output = self.fc(input)
            print("\tIn Model: input size", input.size(),
                  "output size", output.size())

            return output

    return (Model,)


@app.cell
def _(Model, device, input_size, nn, output_size, torch):
    model = Model(input_size, output_size)
    if torch.mps.device_count() > 1:
        print("Let's use", torch.mps.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    model.to(device)
    return (model,)


@app.cell
def _(torch):
    torch.mps.device_count()


@app.cell
def _(device, model, rand_loader):
    for data in rand_loader:
        input = data.to(device)
        output = model(input)
        print("Outside: input size", input.size(),
              "output_size", output.size())


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
