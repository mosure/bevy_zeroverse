"""Native camera planes are indexed as native_views[timestep][camera][plane]."""
from itertools import chain

import numpy as np
import torch
from PIL import Image
from torchvision.io import decode_jpeg
from . import co_visibility, flow

PLANES = ("color", "depth", "normal", "semantic", "position", *flow.NAMES, "co_visibility")


def mixed_dimensions(sizes):
    return sizes is not None and not torch.all(sizes == sizes.reshape(-1, 2)[0]).item()



MASKS = {"co_visibility_valid", *(name + suffix for name in flow.NAMES
                                  for suffix in ("_valid", "_visible"))}
IMAGE_FIELDS = set(PLANES) | MASKS


def native_batch(samples):
    """Keep equal-size batches dense, including older uncalibrated datasets."""
    if not samples:
        return samples
    sizes = [s["image_size"] for s in samples if "image_size" in s]
    mixed = (any("native_views" in s for s in samples) or
             any(not torch.equal(sizes[0], size) for size in sizes[1:]))
    if not mixed:
        return samples
    if len(sizes) != len(samples):
        raise ValueError("mixed native camera formats require calibrated views")
    result = []
    for sample in samples:
        if "native_views" in sample:
            result.append(sample)
            continue
        steps, cameras = sample["fovy"].shape[:2]
        planes = {k: v for k, v in sample.items() if k in IMAGE_FIELDS}
        frames = [[{k: v[t, i] for k, v in planes.items()} for i in range(cameras)]
                  for t in range(steps)]
        result.append({**{k: v for k, v in sample.items() if k not in planes},
                       "native_views": frames})
    return result


def byte_count(sample):
    fields = (v for k, v in sample.items() if k != "native_views")
    images = (p for frame in sample.get("native_views", ()) for view in frame for p in view.values())
    return sum(t.numel() * t.element_size() for t in chain(fields, images))


def encode_chunk_room(batch, sample, room, count, codec, encode_color):
    frames = sample["native_views"]
    validate(frames, sample["image_size"], sample.get("co_visibility_metadata"), sample.get("flow_metadata"))
    steps, cameras = sample["image_size"].shape[:2]
    enabled = [(i, name) for i, name in enumerate(PLANES) if name in frames[0][0]]
    flags = sum(1 << i for i, _ in enabled)
    if codec == "jpeg" and flags & 1:
        flags |= 256
    header = torch.tensor([count, steps, cameras, flags], dtype=torch.uint32)
    if "native_camera_shape_v1" in batch and not torch.equal(header, batch["native_camera_shape_v1"]):
        raise ValueError("camera count, timesteps and planes must agree across the chunk")
    batch["native_camera_shape_v1"] = header
    for t, frame in enumerate(frames):
        for i, view in enumerate(frame):
            for _, name in enabled:
                plane = view[name].detach().cpu()
                if name == "color":
                    encoded = encode_color(plane)
                elif name in flow.NAMES:
                    encoded = torch.cat([plane, view[name+"_valid"].cpu(), view[name+"_visible"].cpu()], dim=-1)
                elif name == "co_visibility":
                    mask = plane.to(torch.int32)
                    members = sum((mask >> bit) & 1 for bit in range(cameras))
                    encoded = torch.cat([mask, members, view["co_visibility_valid"].cpu(),
                                         torch.zeros_like(mask)], dim=-1).float()
                elif name == "depth":
                    encoded = plane.expand(*plane.shape[:-1], 4)
                else:
                    encoded = torch.cat([plane, torch.ones_like(plane[..., :1])], dim=-1)
                batch[f"native_{room}_{t*cameras+i}_{name}"] = encoded.contiguous()


def validate(frames, sizes, cov_metadata=None, flow_metadata=None):
    steps, cameras, coords = sizes.shape
    if (not steps or not cameras or coords != 2 or len(frames) != steps or
            len(frames[0]) != cameras or not torch.all(sizes == sizes[:1])):
        raise ValueError("native camera count or extent changed within the burst")
    required = frames[0][0].keys()
    if required - IMAGE_FIELDS or ("co_visibility" in required) != ("co_visibility_valid" in required):
        raise ValueError("invalid native camera planes")
    if "co_visibility" in required:
        co_visibility.validate_metadata(cov_metadata, cameras)
    for t, frame in enumerate(frames):
        if len(frame) != cameras:
            raise ValueError("incomplete native camera bank")
        for i, planes in enumerate(frame):
            w, h = sizes[t, i].tolist()
            if planes.keys() != required or any(tuple(p.shape[:2]) != (h, w) for p in planes.values()):
                raise ValueError("native plane set or extent differs from calibration")
            if "co_visibility" in planes:
                mask, validity = planes["co_visibility"], planes["co_visibility_valid"]
                if (mask.dtype != torch.uint16 or validity.dtype != torch.uint8 or
                        mask.shape != (h, w, 1) or validity.shape != mask.shape):
                    raise ValueError("invalid native co-visibility dtype or dimensions")
                masks = mask.detach().cpu().numpy().astype(np.uint32)
                valid = validity.detach().cpu().numpy()
                if ((masks >= (1 << cameras)) | ((masks & (1 << i)) != 0)
                        | (valid > 1) | ((valid == 0) & (masks != 0))).any():
                    raise ValueError("invalid native co-visibility membership")
            if any(name in planes for name in flow.NAMES):
                flow.validate(dict(planes, flow_metadata=flow_metadata))


def read_chunk(tensors, jpeg_device=None, keep_device=False):
    header = tensors["native_camera_shape_v1"]
    if header.dtype != torch.uint32 or tuple(header.shape) != (4,):
        raise ValueError("invalid native camera archive header")
    b, steps, cameras, flags = header.tolist()
    sizes = tensors["image_size"]
    if tuple(sizes.shape) != (b, steps, cameras, 2) or not min(b, steps, cameras) or flags >= 512 or (flags & 256 and not flags & 1):
        raise ValueError("invalid native camera archive dimensions or flags")
    result = []
    for room in range(b):
        frames = []
        for t in range(steps):
            frame = []
            for i in range(cameras):
                planes = {}
                for n, name in enumerate(PLANES):
                    if not flags & (1 << n):
                        continue
                    data = tensors[f"native_{room}_{t*cameras+i}_{name}"]
                    w, h = sizes[room, t, i].tolist()
                    jpeg = name == "color" and flags & 256
                    if jpeg:
                        if data.dtype != torch.uint8 or data.ndim != 1:
                            raise ValueError("invalid native JPEG tensor")
                    elif data.dtype != torch.float32 or tuple(data.shape) != (h, w, 3 if name == "color" else 4):
                        raise ValueError("native plane layout differs from calibration")
                    if jpeg:
                        data = decode_jpeg(data, device=jpeg_device or "cpu", mode="RGB")
                        data = data.float().div_(255.).permute(1, 2, 0)
                        if not keep_device:
                            data = data.cpu()
                    if name in flow.NAMES:
                        planes.update(flow.from_rgba(name, data))
                    elif name == "co_visibility":
                        planes.update({k: torch.from_numpy(v) for k, v in co_visibility.from_rgba(data).items()})
                    else:
                        channels = 1 if name == "depth" else 3
                        planes[name] = data[..., :channels]
                frame.append(planes)
            frames.append(frame)
        validate(frames, sizes[room], tensors.get(f"co_visibility_metadata_{room}"), tensors.get("native_flow_metadata"))
        result.append(frames)
    return result


def read_folder(directory, metadata):
    sizes = metadata["image_size"]
    steps, cameras = sizes.shape[:2]
    frames = [[{} for _ in range(cameras)] for _ in range(steps)]
    for name in PLANES:
        suffix = next((ext for ext in (("npz", "jpg") if name == "color" else ("npz",)) if (directory / f"{name}_000_00.{ext}").exists()), None)
        if suffix is None:
            continue
        for t, frame in enumerate(frames):
            for i, planes in enumerate(frame):
                path = directory / f"{name}_{t:03}_{i:02}.{suffix}"
                if suffix == "jpg":
                    with Image.open(path) as image:
                        planes[name] = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).float().div_(255.)
                else:
                    with np.load(path) as archive:
                        data = torch.from_numpy(archive[name].copy())
                        if name in flow.NAMES:
                            planes.update(flow.from_rgba(name, data))
                        elif name == "co_visibility":
                            planes[name] = data
                            planes["co_visibility_valid"] = torch.from_numpy(archive["co_visibility_valid"].copy())
                        else:
                            planes[name] = data[..., None] if data.ndim == 2 else data
    for name in ("flow_metadata", "co_visibility_metadata"):
        path = directory / (name + ".json")
        if path.exists():
            metadata[name] = torch.tensor(list(path.read_bytes()), dtype=torch.uint8)
    validate(frames, sizes, metadata.get("co_visibility_metadata"), metadata.get("flow_metadata"))
    metadata["native_views"] = frames
