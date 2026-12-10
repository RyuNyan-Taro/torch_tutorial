import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from torchvision.transforms import v2

    training_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    )

    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    )

    train_dataloader = DataLoader(training_data, batch_size=64)
    test_dataloader = DataLoader(test_data, batch_size=64)

    class NeuralNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.flatten = nn.Flatten()
            self.linear_relu_stack = nn.Sequential(
                nn.Linear(28*28, 512),
                nn.ReLU(),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, 10),
            )

        def forward(self, x):
            x = self.flatten(x)
            logits = self.linear_relu_stack(x)
            return logits

    model = NeuralNetwork()
    return model, nn, test_dataloader, torch, train_dataloader


@app.cell
def _():
    learning_rate = 1e-3
    batch_size = 64
    epochs = 5
    return batch_size, learning_rate


@app.cell
def _(nn):
    loss_fn = nn.CrossEntropyLoss()


@app.cell
def _(learning_rate, model, torch):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)


@app.cell
def _(batch_size, torch):
    def train_loop(dataloader, model, loss_fn, optimizer):
        size = len(dataloader.dataset)

        model.train()
        for batch, (X, y) in enumerate(dataloader):
            pred = model(X)
            loss = loss_fn(pred, y)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if batch % 100 == 0:
                loss, current = loss.item(), batch * batch_size + len(X)
                print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")

    def test_loop(dataloader, model, loss_fn):
        model.eval()
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0

        with torch.no_grad():
            for X, y in dataloader:
                pred = model(X)
                test_loss += loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        test_loss /= num_batches
        correct /= size

        print(f"Test Error: \n Accuracy : {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    return test_loop, train_loop


@app.cell
def _(
    learning_rate,
    model,
    nn,
    test_dataloader,
    test_loop,
    torch,
    train_dataloader,
    train_loop,
):
    _loss_fn = nn.CrossEntropyLoss()
    _optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    _epochs = 10
    for t in range(_epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, _loss_fn, _optimizer)
        test_loop(test_dataloader, model, _loss_fn)
    print("Done!")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
