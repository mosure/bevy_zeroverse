"""Lossless per-room exchange with the Rust filesystem dataset."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from torchvision.utils import save_image

from . import calibration, co_visibility, flow, native_views, rasters, voxels

ENCODINGS = ("Legacy", "TonemappedLinear", "Srgb", "LinearHdr")
POLICIES = {
    "annotation_glass": ("surface", "through"),
    "annotation_precision": ("float16_hdr", "float32_geometry"),
}
JSON_FIELDS = ("flow_metadata", "co_visibility_metadata", "indoor_render_metadata", "capture_sampling")


def _paths(directory, steps, cameras):
    """Choose the numeric bank as a whole, even if the first exposure is missing."""
    numeric, previews = {}, {}
    for path in directory.iterdir():
        parts = path.stem.rsplit("_", 2)
        if len(parts) != 3:
            continue
        name, t, i = parts
        if name not in native_views.PLANES or not t.isdecimal() or not i.isdecimal():
            continue
        if path.suffix == ".npz":
            bank = numeric
        elif path.suffix.lower() in (".jpg", ".jpeg"):
            bank = previews
        else:
            continue
        files = bank.setdefault(name, {})
        idx = int(t), int(i)
        if idx in files:
            raise ValueError(f"duplicate {name} file at {idx}")
        files[idx] = path
    for name in numeric.keys() | previews.keys():
        files = numeric.get(name, previews.get(name))
        if name not in numeric and name not in ("color", "semantic"):
            raise ValueError(f"JPEG preview cannot replace numeric {name}")
        if len(files) != steps * cameras or any(t >= steps or i >= cameras for t, i in files):
            raise ValueError(f"incomplete {name} camera grid")
        yield name, files


def _plane(name, path):
    if path.suffix != ".npz":
        with Image.open(path) as image:
            return {name: torch.from_numpy(np.array(image.convert("RGB"))).float().div_(255.)}
    with np.load(path) as archive:
        data = torch.from_numpy(archive[name])
        if name == "depth" and data.ndim == 2:
            data = data[..., None]
        if name in flow.NAMES:
            return flow.from_rgba(name, data)
        out = {name: data}
        if name == "co_visibility" or (name == "position" and "position_valid" in archive):
            valid = name + "_valid"
            if valid not in archive:
                raise ValueError(f"missing {valid} plane")
            out[valid] = torch.from_numpy(archive[valid])
        return out


def read_planes(directory, metadata, *, native):
    steps, cameras = metadata["fovy"].shape[:2]
    if native:
        frames = [[{} for _ in range(cameras)] for _ in range(steps)]
    for name, files in _paths(directory, steps, cameras):
        dense = {}
        for (t, i), path in sorted(files.items()):
            values = _plane(name, path)
            if native:
                frames[t][i].update(values)
            else:
                for key, data in values.items():
                    dense.setdefault(key, []).append(data)
        for key, planes in dense.items():
            if len(planes) != steps * cameras or any(v.shape != planes[0].shape or v.dtype != planes[0].dtype for v in planes):
                raise ValueError(f"inconsistent {key} camera grid")
            metadata[key] = torch.stack(planes).view(steps, cameras, *planes[0].shape)
    for name in JSON_FIELDS:
        path = directory / (name + ".json")
        if path.exists():
            metadata[name] = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
    if "capture_sampling" in metadata:
        rasters.validate_sampling(metadata["capture_sampling"])
    if native:
        native_views.validate(frames, metadata["image_size"], metadata.get("co_visibility_metadata"),
                              metadata.get("flow_metadata"))
        metadata["native_views"] = frames
    else:
        rasters.shape(metadata)
        flow.validate(metadata)
        co_visibility.validate(metadata)
    if ("co_visibility" in (frames[0][0] if native else metadata)) != ("co_visibility_metadata" in metadata):
        raise ValueError("incomplete co-visibility planes or metadata")


def read(directory):
    metadata = load_file(str(directory / "meta.safetensors"))
    read_planes(directory, metadata, native=native_views.mixed_dimensions(metadata.get("image_size")))
    calibration.validate(metadata)
    voxels.validate(metadata, 1, folder=True)
    render = directory / "render_metadata.json"
    if render.exists():
        encoding, manifest = json.loads(render.read_text())
        metadata["color_encoding"] = torch.tensor(ENCODINGS.index(encoding), dtype=torch.uint8)
        if manifest is not None and "indoor_manifest" not in metadata:
            data = json.dumps(manifest).encode()
            metadata["indoor_manifest"] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    for name, choices in POLICIES.items():
        path = directory / (name + ".json")
        if path.exists():
            index = choices.index(json.loads(path.read_text()))
            metadata[name] = torch.tensor(index, dtype=torch.uint8)
    metadata.setdefault("annotation_glass", torch.tensor(0, dtype=torch.uint8))
    return metadata


def _write_view(directory, t, i, view, cameras, preview):
    def cpu(key):
        return view[key].detach().cpu()

    for name in native_views.PLANES:
        if name not in view:
            continue
        plane = cpu(name)
        if not torch.isfinite(plane).all():
            raise ValueError(f"non-finite {name} capture")
        stem = directory / f"{name}_{t:03d}_{i:02d}"
        data = {name: plane.numpy()}
        if name in flow.NAMES:
            data[name] = torch.cat([plane, cpu(name + "_valid"), cpu(name + "_visible")], dim=-1).numpy()
        elif name == "color":
            save_image(preview(plane).permute(2, 0, 1), str(stem.with_suffix(".jpg")))
        elif name == "depth":
            data[name] = data[name][..., 0]
        elif name == "semantic":
            rgb = rasters.linear_to_srgb(plane)
            save_image(rgb.permute(2, 0, 1), str(stem.with_suffix(".png")))
        elif name == "co_visibility":
            data["co_visibility_valid"] = cpu("co_visibility_valid").numpy()
            image = co_visibility.mask_to_rgb(data[name][..., 0], cameras)
            Image.fromarray(image).save(stem.with_suffix(".png"))
        elif name == "position" and "position_valid" in view:
            data["position_valid"] = cpu("position_valid").numpy()
        np.savez_compressed(stem.with_suffix(".npz"), **data)


def publish(path, sample, preview):
    if path.exists():
        raise FileExistsError(path)
    steps, cameras = sample["fovy"].shape[:2]
    calibration.validate(sample)
    native = sample.get("native_views")
    if native is None:
        rasters.shape(sample)
        flow.validate(sample)
        co_visibility.validate(sample)
    else:
        native_views.validate(native, sample["image_size"], sample.get("co_visibility_metadata"),
                              sample.get("flow_metadata"))
    if "capture_sampling" in sample:
        rasters.validate_sampling(sample["capture_sampling"])
    excluded = native_views.IMAGE_FIELDS | {"native_views", *JSON_FIELDS}
    metadata = {k: v.cpu().contiguous() for k, v in sample.items()
                if k not in excluded and not k.startswith("ovoxel_")}
    metadata.update(voxels.pack([sample], folder=True))
    # Only rename the completed child. TemporaryDirectory cleans up every
    # failure, including an error in the last JPEG preview or metadata file.
    with TemporaryDirectory(prefix=".room-", dir=path.parent) as parent:
        directory = Path(parent) / path.name
        directory.mkdir()
        for t in range(steps):
            for i in range(cameras):
                view = native[t][i] if native is not None else {
                    k: sample[k][t, i] for k in native_views.IMAGE_FIELDS.intersection(sample)
                }
                _write_view(directory, t, i, view, cameras, preview)
        for name in JSON_FIELDS:
            if name in sample:
                (directory / (name + ".json")).write_bytes(bytes(sample[name].tolist()))
        for name, choices in POLICIES.items():
            if name in sample:
                value = int(sample[name])
                if not 0 <= value < len(choices):
                    raise ValueError(f"invalid {name} value")
                (directory / (name + ".json")).write_text(json.dumps(choices[value]))
        if "color_encoding" in sample or "indoor_manifest" in sample:
            encoding = int(sample.get("color_encoding", 2))
            if not 0 <= encoding < len(ENCODINGS):
                raise ValueError("invalid color encoding")
            manifest = json.loads(bytes(sample["indoor_manifest"].tolist())) if "indoor_manifest" in sample else None
            (directory / "render_metadata.json").write_text(json.dumps([ENCODINGS[encoding], manifest]))
        save_file(metadata, str(directory / "meta.safetensors"))
        if path.exists():
            raise FileExistsError(path)
        directory.rename(path)
