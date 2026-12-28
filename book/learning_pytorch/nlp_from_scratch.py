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
    import torch.nn as nn
    import torch.nn.functional as F

    return (nn,)


@app.cell
def _(nn):
    class CharRNN(nn.Module):

        def __init__(self, input_size, hidden_size, output_size):
            super(CharRNN, self).__init__()

            self.rnn = nn.RNN(input_size, hidden_size)
            self.h2o = nn.Linear(hidden_size, output_size)
            self.softmax = nn.LogSoftmax(dim=1)

        def forward(self, line_tensor):
            rnn_out, hidden = self.rnn(line_tensor)
            output = self.h2o(hidden[0])
            output = self.softmax(output)

            return output

    return (CharRNN,)


@app.cell
def _(CharRNN, alldata, n_letters):
    n_hidden = 128
    rnn = CharRNN(n_letters, n_hidden, len(alldata.labels_uniq))
    print(rnn)
    return (rnn,)


@app.function
def label_from_output(output, output_labels):
    top_n, top_i = output.topk(1)
    label_i = top_i[0].item()
    return output_labels[label_i], label_i


@app.cell
def _(alldata, lineToTensor, rnn):
    input = lineToTensor('Albert')
    output = rnn(input)
    print(output)
    print(label_from_output(output, alldata.labels_uniq))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # training the network
    """)


@app.cell
def _():
    import random
    import numpy as np

    return np, random


@app.cell
def _(nn, np, random, time, torch):
    def train(
        rnn, training_data, 
        n_epoch=10, n_batch_size=64, report_every=50, learning_rate=0.2, criterion=nn.NLLLoss()
    ):
        current_loss = 0
        all_losses = []
        rnn.train()
        optimizer = torch.optim.SGD(rnn.parameters(), lr=learning_rate)

        start = time.time()
        print(f'training n data: {len(training_data)}')

        for iter in range(1, n_epoch + 1):
            rnn.zero_grad()

            batches = list(range(len(training_data)))
            random.shuffle(batches)
            batches = np.array_split(batches, len(batches) // n_batch_size)

            for idx, batch in enumerate(batches):
                batch_loss = 0
                for i in batch:
                    (label_tensor, text_tensor, labl, text) = training_data[i]
                    output = rnn.forward(text_tensor)
                    loss = criterion(output, label_tensor)
                    batch_loss += loss

                batch_loss.backward()
                nn.utils.clip_grad_norm_(rnn.parameters(), 3)
                optimizer.step()
                optimizer.zero_grad()

                current_loss += batch_loss.item() / len(batch)

            all_losses.append(current_loss / len(batches))
            if iter % report_every == 0:
                print(f'{iter} ({iter / n_epoch:.0%}): \t average batch loss = {all_losses[-1]}')
            current_loss = 0

        return all_losses

    return (train,)


@app.cell
def _(rnn, time, train, train_set):
    start = time.time()
    all_losses = train(rnn, train_set, n_epoch=27, learning_rate=0.15, report_every=5)
    end = time.time()
    print(f'training took {end - start}s')
    return (all_losses,)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    return plt, ticker


@app.cell
def _(all_losses, plt):
    plt.figure()
    plt.plot(all_losses)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Evaluating the Results
    """)


@app.cell
def _(np, plt, ticker, torch):
    def evaluate(rnn, testing_data, classes):
        confusion = torch.zeros(len(classes), len(classes))
        rnn.eval()
        with torch.no_grad():
            for i in range(len(testing_data)):
                (label_tensor, text_tensor, label, text) = testing_data[i]
                output = rnn(text_tensor)
                guess, guess_i = label_from_output(output, classes)
                label_i = classes.index(label)
                confusion[label_i][guess_i] += 1

        for i in range(len(classes)):
            denom = confusion[i].sum()
            if denom > 0:
                confusion[i] = confusion[i] / denom

        fig = plt.figure()
        ax = fig.add_subplot(111)
        cax = ax.matshow(confusion.cpu().numpy())
        fig.colorbar(cax)

        ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=90)
        ax.set_yticks(np.arange(len(classes)), labels=classes)

        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(1))

        plt.show()

    return (evaluate,)


@app.cell
def _(alldata, evaluate, rnn, test_set):
    evaluate(rnn, test_set, classes=alldata.labels_uniq)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
