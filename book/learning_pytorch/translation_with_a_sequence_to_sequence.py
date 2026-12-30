import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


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

    return open, random, re, torch, unicodedata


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

    return (Lang,)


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

    return (normalizeString,)


@app.cell
def _(Lang, normalizeString, open):
    def readLangs(lang1, lang2, reverse=False):
        print('Reading lines...')

        line = open('book/learning_pytorch/data/%s-%s.txt' % (lang1, lang2), encoding='utf-8').read().strip().split('\n')

        pairs = [
            [normalizeString(s) for s in l.split('\t')] 
            for l in line
        ]

        if reverse:
            pairs = [
                list(reversed(p)) for p in pairs
            ]
            input_lang = Lang(lang2)
            output_lang = Lang(lang1)
        else:
            input_lang = Lang(lang1)
            output_lang = Lang(lang2)

        return input_lang, output_lang, pairs

    return (readLangs,)


@app.cell
def _():
    MAX_LENGTH = 10

    eng_prefixes = (
        "i am ", "i m ",
        "he is", "he s ",
        "she is", "she s ",
        "you are", "you re ",
        "we are", "we re ",
        "they are", "they re "
    )

    def filterPair(p):
        return len(p[0].split(' ')) < MAX_LENGTH and \
            len(p[1].split(' ')) < MAX_LENGTH and \
            p[1].startswith(eng_prefixes)


    def filterPairs(pairs):
        return [pair for pair in pairs if filterPair(pair)]

    return (filterPairs,)


@app.cell
def _(filterPairs, random, readLangs):
    def prepareData(lang1, lang2, reverse=False):
        input_lang, output_lang, pairs = readLangs(lang1, lang2, reverse)
        print('read %s sentence pairs' % len(pairs))
        pairs = filterPairs(pairs)
        print('Trimmed to %s sentence pairs' % len(pairs))
        print('Counting words...')
        for pair in pairs:
            input_lang.addSentence(pair[0])
            output_lang.addSentence(pair[1])
        print('Counted words:')
        print(input_lang.name, input_lang.n_words)
        print(output_lang.name, output_lang.n_words)

        return input_lang, output_lang, pairs

    input_lang, output_lang, pairs = prepareData('eng', 'fra', True)
    print(random.choice(pairs))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The Seq2Seq model
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
