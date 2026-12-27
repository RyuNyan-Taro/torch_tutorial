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

    return (torch,)


@app.cell
def _(torch):
    device = torch.accelerator.current_accelerator()
    device
    return (device,)


@app.cell
def _(device, torch):
    torch.set_default_device(device)
    print(f'{torch.get_default_device()=}')


@app.cell
def _():
    import string
    import unicodedata

    return string, unicodedata


@app.cell
def _(string, unicodedata):
    allowed_characters = string.ascii_letters + " .,;'" + "_"
    n_letters = len(allowed_characters)

    def unicodeToAscii(s):
        return ''.join(
            c for c in unicodedata.normalize('NFD', s)
            if unicodedata.category(c) != 'Mn'
            and c in allowed_characters
        )

    return allowed_characters, n_letters, unicodeToAscii


@app.cell
def _(unicodeToAscii):
    print (f"converting 'Ślusàrski' to {unicodeToAscii('Ślusàrski')}")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tuning Names into Tensors
    """)


@app.cell
def _(allowed_characters, n_letters, torch):
    def letterToIndex(letter):
        if letter not in allowed_characters:
            return allowed_characters.find("_")
        else:
            return allowed_characters.find(letter)

    def lineToTensor(line):
        tensor = torch.zeros(len(line), 1, n_letters)
        for li, letter in enumerate(line):
            tensor[li][0][letterToIndex(letter)] = 1
        return tensor

    return (lineToTensor,)


@app.cell
def _(lineToTensor):
    print (f"The letter 'a' becomes {lineToTensor('a')}") #notice that the first position in the tensor = 1
    print (f"The name 'Ahn' becomes {lineToTensor('Ahn')}") #notice 'A' sets the 27th index to 1


@app.cell
def _():
    from io import open
    import glob
    import os
    import time

    from torch.utils.data import Dataset

    return Dataset, glob, open, os, time


@app.cell
def _(Dataset, glob, lineToTensor, open, os, time, torch):
    class NamesDataset(Dataset):

        def __init__(self, data_dir):
            self.data_dir = data_dir
            self.load_time = time.localtime
            labels_set = set()

            self.data = []
            self.data_tensors = []
            self.labels = []
            self.labels_tensors = []

            text_files = glob.glob(os.path.join(data_dir, '*.txt'))
            for filename in text_files:
                label = os.path.splitext(os.path.basename(filename))[0]
                labels_set.add(label)
                lines = open(filename, encoding='utf-8').read().strip().split('\n')
                for name in lines:
                    self.data.append(name)
                    self.data_tensors.append(lineToTensor(name))
                    self.labels.append(label)

            self.labels_uniq = list(labels_set)
            for idx in range(len(self.labels)):
                temp_tensor = torch.tensor(
                    [self.labels_uniq.index(self.labels[idx])], dtype=torch.long
                )
                self.labels_tensors.append(temp_tensor)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            data_item = self.data[idx]
            data_label = self.labels[idx]
            data_tensor = self.data_tensors[idx]
            label_tensor = self.labels_tensors[idx]

            return label_tensor, data_tensor, data_label, data_item

    return (NamesDataset,)


@app.cell
def _(NamesDataset):
    alldata = NamesDataset('book/learning_pytorch/data/names')
    return (alldata,)


@app.cell
def _(alldata):
    print(f"loaded {len(alldata)} items of data")
    print(f"example = {alldata[0]}")


@app.cell
def _(alldata, device, torch):
    train_set, test_set = torch.utils.data.random_split(
        alldata, [.85, .15], 
        generator=torch.Generator(device=device).manual_seed(2024)
    )
    return test_set, train_set


@app.cell
def _(test_set, train_set):
    print(f'train: {len(train_set)}, valid: {len(test_set)}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Creating the Network
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
