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
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from torchvision.transforms import v2

    return DataLoader, datasets, nn, torch, v2


@app.cell
def _(datasets, torch, v2):
    training_data = datasets.FashionMNIST(
        root="data", 
        train=True, 
        download=True,
        transform=v2.Compose([
            v2.ToImage(), 
            v2.ToDtype(torch.float32, scale=True)
            ])
    )
    return (training_data,)


@app.cell
def _(datasets, torch, v2):
    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=v2.Compose([
            v2.ToImage(), 
            v2.ToDtype(torch.float32, scale=True)
            ])
    )
    return (test_data,)


@app.cell
def _(training_data):
    training_data


@app.cell
def _(DataLoader, test_data, training_data):
    batch_size = 64
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_data, batch_size=batch_size)
    for X, y in test_dataloader:
        print(f"Shape of X [N, C, H, W]: {X.shape}")
        print("Shape of y: {y.shape} {y.dtype}")
        print(X)
        break
    return test_dataloader, train_dataloader


@app.cell
def _(torch):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")
    return (device,)


@app.cell
def _(nn):
    class NeuralNetwork(nn.Module):
        def __init__(self):
            super().__init__()

            self.flatten = nn.Flatten()
            self.linear_relu_stack = nn.Sequential(
                nn.Linear(28*28, 512), 
                nn.ReLU(),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, 10)
            )

        def forward(self, x):
            x = self.flatten(x)
            logits = self.linear_relu_stack(x)

            return logits

    return (NeuralNetwork,)


@app.cell
def _(NeuralNetwork, device):
    model = NeuralNetwork().to(device)
    print(model)
    return (model,)


@app.cell
def _(model, nn, torch):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    return loss_fn, optimizer


@app.cell
def _(device):
    def train(dataloader, model, loss_fn, optimizer):
        size = len(dataloader.dataset)
        model.train()
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if batch % 100 == 0:
                loss, current = loss.item(), (batch + 1) * len(X)
                print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")

    return (train,)


@app.cell
def _(device, torch):
    def test(dataloader, model, loss_fn):
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        model.eval()
        test_loss, correct = 0, 0
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                test_loss += loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        test_loss /= num_batches
        correct/= size
        print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    return (test,)


@app.cell
def _(
    loss_fn,
    model,
    optimizer,
    test,
    test_dataloader,
    train,
    train_dataloader,
):
    epochs = 5
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train(train_dataloader, model, loss_fn, optimizer)
        test(test_dataloader, model, loss_fn)
    print("Done!")


@app.cell
def _(model, torch):
    torch.save(model.state_dict(), "model.pth")
    print(*"Saved PyTorch Model State to model.pth")


@app.cell
def _(NeuralNetwork, device, torch):
    pred_model = NeuralNetwork().to(device)
    pred_model.load_state_dict(torch.load("model.pth", weights_only=True))
    return (pred_model,)


@app.cell
def _():
    classes = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]
    return (classes,)


@app.cell
def _(classes, device, mo, model, pred_model, test_data, torch, v2):
    pred_model.eval()
    with torch.no_grad():
        for _i, _data in enumerate(test_data):
            if _i > 10:
                break
            test_x, test_y = _data[0], _data[1]
            test_x_in_model = test_x.to(device)
            pred = model(test_x_in_model)
            predicted, actual = classes[pred[0].argmax(0)], classes[test_y]
            print(f'Predicted: "{predicted}", Actual: "{actual}"')
            _pil_img = v2.ToPILImage()(test_x)
            mo.image(_pil_img, width=150, height=150)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
