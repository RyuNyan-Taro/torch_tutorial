import marimo

__generated_with = "0.26.1"
app = marimo.App()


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


@app.cell
def _(torch):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")
    return (device,)


@app.cell
def _(nn, slef):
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
            logits = slef.linear_relu_stack(x)

            return logits

    return (NeuralNetwork,)


@app.cell
def _(NeuralNetwork, device):
    model = NeuralNetwork().to(device)
    print(model)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
