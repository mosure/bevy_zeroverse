"""Packed sparse O-voxel attributes and independent JSON palette ranges."""
import json

import numpy as np
import torch

ATTRIBUTES = {"coords": (3,), "dual_vertices": (3,), "intersected": (), "base_color": (4,), "semantic": ()}
LABELS = "ovoxel_semantic_labels"
LABEL_OFFSETS = "ovoxel_semantic_label_offsets"
OFFSETS = "ovoxel_offsets"


def _values(tensor, bits):
    values = tensor.detach().cpu().numpy()
    if values.dtype.kind not in "ui" or values.min(initial=0) < 0:
        raise ValueError("O-voxel values must be unsigned integers")
    if int(values.max(initial=0)) >= 1 << bits:
        raise ValueError(f"O-voxel field exceeds uint{bits}")
    return values


def _palette(value):
    if value.dtype != torch.uint8 or value.ndim != 1:
        raise ValueError("invalid O-voxel semantic labels")
    if value.numel():
        labels = json.loads(value.detach().cpu().numpy().tobytes())
        if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
            raise ValueError("O-voxel palette must contain strings")


def _order(coords):
    # Avoid a second copy of every attribute for the usual sorted input.
    x, y, z = coords.T
    descending = z[1:] < z[:-1]
    for axis in y, x:
        descending = (axis[1:] < axis[:-1]) | ((axis[1:] == axis[:-1]) & descending)
    return np.lexsort((z, y, x)) if descending.any() else slice(None)


def _pack_rows(rows, shape):
    if not rows:
        return torch.empty((0, *shape), dtype=torch.uint8)
    # PyTorch cannot promote a mix of signed live tensors and compact
    # uint16/uint32 archive tensors. Narrow directly into the final array.
    maximum = max(int(row.max(initial=0)) for row in rows)
    dtype = np.uint8 if maximum < 256 else np.uint16 if maximum < 65536 else np.uint32
    return torch.from_numpy(np.concatenate(rows, dtype=dtype, casting="unsafe"))


def _offsets(lengths):
    counts = torch.tensor(lengths, dtype=torch.int64)
    return torch.stack([counts.cumsum(0) - counts, counts], dim=1)


def pack(samples, *, folder=False):
    """Build offsets from each room's local data. Never reuse offsets into an old chunk."""
    if not any(any(k.startswith("ovoxel_") for k in s) for s in samples):
        return {}
    rows = {name: [] for name in ATTRIBUTES}
    sizes, bounds, labels, counts = [], [], [], []
    for sample in samples:
        coords = sample.get("ovoxel_coords")
        n = 0 if coords is None else len(coords)
        counts.append(n)
        if n and ("ovoxel_resolution" not in sample or "ovoxel_aabb" not in sample):
            raise ValueError("missing O-voxel resolution or bounds")
        order = slice(None)
        for field, shape in ATTRIBUTES.items():
            tensor = sample.get("ovoxel_" + field)
            if tensor is None and not n:
                continue
            if tensor is None or tuple(tensor.shape) != (n, *shape):
                raise ValueError(f"invalid O-voxel {field} count or shape")
            values = _values(tensor, {"coords": 32, "semantic": 16}.get(field, 8))
            if field == "coords":
                order = _order(values)
            rows[field].append(values[order])
        size = sample.get("ovoxel_resolution", torch.tensor(0))
        sizes.append(_values(size, 32).item())
        bounds.append(sample.get("ovoxel_aabb", torch.zeros(2, 3)).reshape(2, 3).cpu())
        palette = sample.get(LABELS, torch.empty(0, dtype=torch.uint8))
        _palette(palette)
        labels.append(palette.cpu())
    result = {
        "ovoxel_resolution": torch.tensor(sizes, dtype=torch.uint32),
        "ovoxel_aabb": torch.stack(bounds).float(),
        LABELS: torch.cat(labels),
    }
    if not folder:
        result[OFFSETS] = _offsets(counts)
        result[LABEL_OFFSETS] = _offsets([len(data) for data in labels])
    for name, shape in ATTRIBUTES.items():
        result["ovoxel_" + name] = _pack_rows(rows[name], shape)
    if not torch.isfinite(result["ovoxel_aabb"]).all():
        raise ValueError("invalid O-voxel bounds")
    return result


def _check_offsets(data, name, count, total):
    ranges = data[name]
    if (ranges.dtype != torch.int64 or tuple(ranges.shape) != (count, 2)
            or (ranges < 0).any() or (ranges > total).any()
            or not torch.equal(ranges, _offsets(ranges[:, 1].tolist()))
            or int(ranges[:, 1].sum()) != total):
        raise ValueError(f"invalid or overlapping {name}")


def validate(data, count, *, folder=False):
    if not any(k.startswith("ovoxel_") for k in data):
        return
    # Earlier Python writers omitted the empty arrays in an all-empty chunk.
    n = len(data.get("ovoxel_coords", ()))
    for field, shape in ATTRIBUTES.items():
        values = data.get("ovoxel_" + field)
        if values is None and not n:
            continue
        if values is None or tuple(values.shape) != (n, *shape):
            raise ValueError(f"invalid O-voxel {field} count or shape")
        _values(values, {"coords": 32, "semantic": 16}.get(field, 8))
    sizes = data["ovoxel_resolution"]
    bounds = data["ovoxel_aabb"]
    if tuple(sizes.shape) != (count,) and not (folder and sizes.ndim == 0):
        raise ValueError("invalid O-voxel resolution")
    _values(sizes, 32)
    if (tuple(bounds.shape) != (count, 2, 3) and not (folder and tuple(bounds.shape) == (2, 3))
            or not torch.isfinite(bounds).all()):
        raise ValueError("invalid O-voxel bounds")
    if folder:
        _palette(data[LABELS])
        return
    _check_offsets(data, OFFSETS, count, n)
    _check_offsets(data, LABEL_OFFSETS, count, len(data[LABELS]))
    for start, length in data[LABEL_OFFSETS].tolist():
        _palette(data[LABELS][start:start+length])


def unpack(chunk, index, sample):
    if OFFSETS not in chunk:
        return
    for name in (OFFSETS, LABEL_OFFSETS, "ovoxel_resolution", "ovoxel_aabb"):
        sample[name] = chunk[name][index]
    start, count = sample[OFFSETS].tolist()
    if count:
        for name in ATTRIBUTES:
            field = "ovoxel_" + name
            sample[field] = chunk[field][start:start+count]
    start, count = sample[LABEL_OFFSETS].tolist()
    sample[LABELS] = chunk[LABELS][start:start+count]
