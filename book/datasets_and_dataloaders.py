import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""

    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Loading a Dataset
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch
    from torch.utils.data import Dataset
    from torchvision import datasets
    from torchvision.transforms import v2
    import matplotlib.pyplot as plt

    return Dataset, datasets, plt, torch, v2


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
    return test_data, training_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Interacting and Visualizing the Dataset
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Creating a Custom Dataset for your files
    """)


@app.cell
def _(Dataset):
    import os
    import pandas as pd
    from torchvision.io import decode_image

    class CustomImageDataset(Dataset):
        def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
            self.img_labels = pd.read_csv(annotations_file)
            self.img_dir = img_dir
            self.transform = transform
            self.target_transform = target_transform

        def __len__(self):
            return len(self.img_labels)

        def __getitem__(self, idx):
            img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
            image = decode_image(img_path)
            label = self.img_labels.iloc[idx, 1]
            if self.transform:
                image = self.transform(image)
            if self.target_transform:
                label = self.target_transform(label)

            return image, label


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Preparing your data for training with DataLoaders
    """)


@app.cell
def _(test_data, training_data):
    from torch.utils.data import DataLoader

    train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)
    return (train_dataloader,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Iterate through the DataLoader
    """)


@app.cell
def _(plt, train_dataloader):
    train_features, train_labels = next(iter(train_dataloader))
    print(f"Feature batch shape: {train_features.size()}")
    print(f"Labels batch shape: {train_labels.size()}")
    _img = train_features[0].squeeze()
    _label = train_labels[0]
    plt.imshow(_img, cmap="gray")
    plt.title(_label)
    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
