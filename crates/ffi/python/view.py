"""Inspect calibrated camera bursts, including rigs with different native extents."""
import argparse
from pathlib import Path

from bevy_zeroverse_dataloader import ChunkedIteratorDataset, storage_rgb


def visualize(sample):
    import matplotlib.pyplot as plt

    frames = sample.get("native_views")
    if frames is None:
        frames = [[{"color": view} for view in step] for step in sample["color"]]
    fig, axes = plt.subplots(len(frames), len(frames[0]), squeeze=False,
                             figsize=(min(24, 4 * len(frames[0])), min(18, 3 * len(frames))))
    for step, (row, views) in enumerate(zip(axes, frames, strict=True)):
        for camera, (axis, view) in enumerate(zip(row, views, strict=True)):
            rgb = storage_rgb(view["color"], sample.get("color_encoding", 0), jpeg=True)
            axis.imshow(rgb.detach().cpu().numpy())
            axis.set_title(f"Step {step} · Camera {camera}")
            axis.axis("off")

    def close(event):
        plt.close(fig)
        if event.key == "escape":
            raise SystemExit(0)

    fig.tight_layout()
    fig.canvas.mpl_connect("key_press_event", close)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("data/zeroverse/cli"))
    for sample in ChunkedIteratorDataset(parser.parse_args().directory):
        visualize(sample)


if __name__ == "__main__":
    main()
