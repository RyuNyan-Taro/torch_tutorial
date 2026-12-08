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
    import torch.nn.functional as F
    from torchvision import datasets
    from torchvision.transforms import v2

    return F, datasets, torch, v2


@app.cell
def _(F, datasets, torch, v2):
    df = datasets.FashionMNIST(
        root="data", 
        train=True, 
        download=True, 
        transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]), 
        target_transform=v2.Lambda(
            lambda y: F.one_hot(torch.tensor(y), num_classes=10).flat())
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # [Getting started with transforms v2](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html#getting-started-with-transforms-v2)
    """)


@app.cell
def _():
    from pathlib import Path
    import matplotlib.pyplot as plt
    plt.rcParams['savefig.bbox'] = 'tight'
    from torchvision.io import decode_image

    return Path, decode_image, plt


@app.cell
def _(torch):
    torch.manual_seed(1)


@app.cell
def _(plt, torch, v2):
    from torchvision.utils import draw_bounding_boxes, draw_keypoints, draw_segmentation_masks
    from torchvision import tv_tensors



    def plot(imgs, row_title=None, bbox_width=3, **imshow_kwargs):
        if not isinstance(imgs[0], list):
            # Make a 2d grid even if there's just 1 row
            imgs = [imgs]

        num_rows = len(imgs)
        num_cols = len(imgs[0])
        fig, axs = plt.subplots(nrows=num_rows, ncols=num_cols, squeeze=False)
        for row_idx, row in enumerate(imgs):
            for col_idx, img in enumerate(row):
                boxes = None
                masks = None
                points = None
                if isinstance(img, tuple):
                    img, target = img
                    if isinstance(target, dict):
                        boxes = target.get("boxes")
                        masks = target.get("masks")
                    elif isinstance(target, tv_tensors.BoundingBoxes):
                        boxes = target

                        # Conversion necessary because draw_bounding_boxes() only
                        # work with this specific format.
                        if tv_tensors.is_rotated_bounding_format(boxes.format):
                            boxes = v2.ConvertBoundingBoxFormat("xyxyxyxy")(boxes)
                    elif isinstance(target, tv_tensors.KeyPoints):
                        points = target
                    else:
                        raise ValueError(f"Unexpected target type: {type(target)}")
                img = v2.functional.to_image(img)
                if img.dtype.is_floating_point and img.min() < 0:
                    # Poor man's re-normalization for the colors to be OK-ish. This
                    # is useful for images coming out of Normalize()
                    img -= img.min()
                    img /= img.max()

                img = v2.functional.to_dtype(img, torch.uint8, scale=True)
                if boxes is not None:
                    img = draw_bounding_boxes(img, boxes, colors="yellow", width=bbox_width)
                if masks is not None:
                    img = draw_segmentation_masks(img, masks.to(torch.bool), colors=["green"] * masks.shape[0], alpha=.65)
                if points is not None:
                    img = draw_keypoints(img, points, colors="red", radius=10)

                ax = axs[row_idx, col_idx]
                ax.imshow(img.permute(1, 2, 0).numpy(), **imshow_kwargs)
                ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])

        if row_title is not None:
            for row_idx in range(num_rows):
                axs[row_idx, 0].set(ylabel=row_title[row_idx])

        plt.tight_layout()


    return plot, tv_tensors


@app.cell
def _(Path, decode_image):
    img = decode_image(str(Path("./book/assets") / 'astronaut.jpg'))
    print(f"{type(img)=} {img.dtype=}, {img.shape=}")
    return (img,)


@app.cell
def _(img, plot, plt, v2):
    transform = v2.RandomCrop(size=(224, 224))
    _outs = [transform(img) for _ in range(5)]
    plot([img] + _outs)
    plt.show()


@app.cell
def _(img, plot, torch, v2):
    transforms = v2.Compose([
        v2.RandomResizedCrop(size=(224, 224), antialias=True), 
        v2.RandomHorizontalFlip(p=0.5), 
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    _outs = [transforms(img) for _ in range(5)]
    plot([img] + _outs)


@app.cell
def _(img, plot, tv_tensors, v2):
    boxes = tv_tensors.BoundingBoxes(
        [
            [15, 10, 370, 510],
            [275, 340, 510, 510],
            [130, 345, 210, 425]
        ], 
        format="XYXY", canvas_size=img.shape[-2:]
    )

    _transforms = v2.Compose([
        v2.RandomResizedCrop(size=(224, 224), antialias=True), 
        v2.RandomPhotometricDistort(p=1), 
        v2.RandomHorizontalFlip(p=1),
    ])
    out_img, out_boxes = _transforms(img, boxes)
    print(type(boxes), type(out_boxes))

    plot([(img, boxes), (out_img, out_boxes)])


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
