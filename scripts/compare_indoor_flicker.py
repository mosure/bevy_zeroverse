"""Compare fine brightness changes on matched moving surfaces in two indoor_validate runs.

Use seed directories from the same camera move, with --labels and --flow.
Real changes in illumination or uncovered detail can also produce a response.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def luminance(rgb):
    s = np.arange(256) / 255
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    y = linear[rgb] @ [0.2126, 0.7152, 0.0722]
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)


def frame(roots, index, size):
    def load(root, name):
        with Image.open(root / f"view_{index:02}_{name}.png") as image:
            if image.size != size:
                raise ValueError(f"View {index} has inconsistent {name} dimensions")
            return np.array(image.convert("RGB"))

    def same(name):
        source = load(roots[0], name)
        if not np.array_equal(source, load(roots[1], name)):
            raise ValueError(f"View {index} has different {name} labels")
        return source

    labels = same("semantic")
    normal = same("normal").astype(np.int16)
    depth = same("depth").astype(np.int16)
    valid = np.zeros(normal.shape[:2], dtype=bool)
    valid[1:-1, 1:-1] = True
    gray = np.stack([luminance(load(root, "color")) for root in roots], axis=-1)
    detail = np.zeros_like(gray)
    # Require a flat 3x3 neighborhood. Limit median scratch space for large images.
    for start in range(1, size[1] - 1, 128):
        end = min(size[1] - 1, start + 128)
        center = np.s_[start:end, 1:-1]
        neighbors = []
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                if i or j:
                    n = np.s_[start + j:end + j, 1 + i:size[0] - 1 + i]
                    valid[center] &= (labels[n] == labels[center]).all(axis=2)
                    valid[center] &= (abs(normal[n] - normal[center]) <= 3).all(axis=2)
                    valid[center] &= (abs(depth[n] - depth[center]) <= 4).all(axis=2)
                    neighbors.append(gray[n])
        detail[center] = gray[center] - np.median(neighbors, axis=0)
    return valid, labels, detail


def differences(source, target, flow):
    mask, labels, detail = source
    eligible, following, next_detail = target
    h, w = mask.shape
    # The fourth channel indicates *visible* flow, beyond valid projection.
    y, x = np.nonzero(mask & (flow[..., 3] == 1))
    u, v = np.stack((x, y)) + flow[y, x, :2].T
    valid = (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
    u, v, x, y = (a[valid] for a in (u, v, x, y))
    valid = np.ones(x.size, dtype=bool)
    sampled = np.zeros((x.size, 2))
    left, top = u.astype(int), v.astype(int)
    for j in (0, 1):
        for i in (0, 1):
            a, b = left + i, top + j
            valid &= eligible[b, a] & (following[b, a] == labels[y, x]).all(axis=1)
            sampled += next_detail[b, a] * ((1 - abs(u - a)) * (1 - abs(v - b)))[:, None]
    return abs(sampled - detail[y, x])[valid]


def compare(before, after):
    roots = (before, after)
    old, new = [json.loads((root / "capture.json").read_text()) for root in roots]
    if old["seed"] != new["seed"] or old["image_size"] != new["image_size"]:
        raise ValueError("Different seeds or resolutions")
    size = tuple(old["image_size"])
    # Index by camera and timestep instead of assuming a particular rig size.
    cameras = {}
    for i, (a, b) in enumerate(zip(old["views"], new["views"], strict=True)):
        for key in ("camera_index", "step_index", "time", "time_seconds",
                    "trajectory_progress", "world_from_view", "calibration", "near", "far"):
            if a[key] != b[key]:
                raise ValueError(f"View {i} has different {key}")
        track = cameras.setdefault(a["camera_index"], [])
        if len(track) != a["step_index"]:
            raise ValueError("Nonconsecutive exposures")
        track.append(i)
    if len({len(t) for t in cameras.values()}) > 1:
        raise ValueError("Incomplete camera rig")

    samples, pairs = 0, 0
    counts = np.zeros(2, dtype=int)
    for track in cameras.values():
        previous = frame(roots, track[0], size)
        for i, j in zip(track, track[1:]):
            planes = [np.memmap(root / f"flow_{i:02}.f32", mode="r", dtype="<f4") for root in roots]
            if not np.array_equal(*planes):
                raise ValueError(f"View {i} has different flow")
            flow = planes[0].reshape(size[1], size[0], 4)
            current = frame(roots, j, size)
            delta = differences(previous, current, flow)
            samples += len(delta)
            counts += (delta > 0.10).sum(axis=0)
            pairs += 1
            previous = current
    if not samples:
        raise ValueError("No comparable surface samples")
    return dict(seed=old["seed"], pairs=pairs, samples=samples,
                before=int(counts[0]), after=int(counts[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after)))
