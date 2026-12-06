import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch
    from torch.utils.data import Dataset
    from torchvision import datasets
    from torchvision.transforms import v2
    import matplotlib.pyplot as plt

    return datasets, plt, torch, v2


@app.cell
def _(datasets, torch, v2):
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
        transform=v2.Compose([
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True)
        ])
    )
    return (training_data,)


@app.cell
def _():
    return


@app.cell
def _():
    labels_map = {
        0: "T-Shirt",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle Boot",
    }
    return (labels_map,)


@app.cell
def _(labels_map, plt, torch, training_data):
    figure = plt.figure(figsize=(8, 8))
    cols, rows = 3, 5
    for i in range(1, cols * rows + 1):
        sample_idx = torch.randint(len(training_data), size=(1,)).item()
        img, label = training_data[sample_idx]
        figure.add_subplot(rows, cols, i)
        plt.title(labels_map[label])
        plt.axis("off")
        plt.imshow(img.squeeze(), cmap="Reds")
    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
