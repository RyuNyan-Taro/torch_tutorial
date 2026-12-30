import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    from __future__ import unicode_literals, print_function, division

    from io import open
    import unicodedata
    import re
    import random

    import torch
    import torch.nn as nn
    from torch import optim
    import torch.nn.functional as F

    import numpy as np
    from torch.utils.data import TensorDataset, DataLoader, RandomSampler

    return re, torch, unicodedata


@app.cell
def _(torch):
    device = torch.device('mps')


@app.cell
def _():
    SOS_token = 0
    EOS_token = 1

    class Lang:
        def __init__(self, name):
            self.name = name
            self.word2index = {}
            self.word2count = {}
            self.index2word = {0: "SOS", 1: "EOS"}
            self.n_words = 2

        def addSentence(self, sentence):
            for word in sentence.split(' '):
                self.addWord(word)

        def addWord(self, word):
            if word not in self.word2index:
                self.word2index[word] = self.n_words
                self.word2count[word] = 1
                self.index2word[self.n_words] = word
                self.n_words += 1
            else:
                self.word2count[word] += 1


@app.cell
def _(re, unicodedata):
    def unicodeToAscii(s):
        return ''.join(
            c for c in unicodedata.normalize('NFD', s)
            if unicodedata.category(c) != 'Mn'
        )

    def normalizeString(s):
        s = unicodeToAscii(s.lower().strip())
        s = re.sub(r"([.!?])", r" \1", s)
        s = re.sub(r"[^a-zA-Z!?]+", r" ", s)

        return s.strip()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
