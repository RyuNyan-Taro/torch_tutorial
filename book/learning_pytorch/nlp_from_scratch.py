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
    return


if __name__ == "__main__":
    app.run()
