"""Replace a room in place without changing the archive grid or other rooms."""
import json
import operator
from pathlib import Path

from filelock import FileLock
import torch

from . import calibration, co_visibility, flow, native_views, rasters, storage

SHARED = frozenset({
    "camera_calibration", "flow_metadata", "object_obb_class_names",
    "human_pose_bone_names", "human_pose_bone_parents",
})


def _replace_jpegs(tensors, index, pixels, quality):
    _, times, cameras, h, w, _ = rasters.stored_shape(tensors["color_shape"])
    if tuple(pixels.shape) != (times, cameras, h, w, 3):
        raise ValueError("JPEG camera axes or dimensions changed")
    count = times * cameras
    for i, image in enumerate(pixels.reshape(count, h, w, 3)):
        key = f"color_jpg_{index * count + i}"
        if key not in tensors:
            raise ValueError(f"missing JPEG {key}")
        tensors[key] = rasters.encode_tensor_to_jpg(image, quality)


def _update(tensors, sample, index, quality):
    count = rasters.room_count(tensors)
    if not 0 <= index < count:
        raise IndexError(f"sample {index} outside chunk of length {count}")
    native = tensors.get("native_camera_shape_v1")
    jpeg = bool(native[3].item() & 256) if native is not None else "color_jpg_0" in tensors
    encoding = sample.get("color_encoding")
    if encoding is None:
        encoding = tensors["color_encoding"][index] if "color_encoding" in tensors else 0

    for name, val in sample.items():
        if name in SHARED or name.startswith("ovoxel_") or name in ("_chunk_path", "_sample_idx", "native_views"):
            continue
        val = val.detach().cpu()
        if name in rasters.PER_ROOM:
            key = f"{name}_{index}"
            if not val.numel() and key not in tensors:
                continue
            if val.dtype != torch.uint8 or val.ndim != 1:
                raise ValueError(f"{name} must contain UTF-8 JSON")
            json.loads(bytes(val.tolist()))
            if name == "capture_sampling":
                rasters.validate_sampling(val)
            tensors[key] = val.contiguous()
            continue
        if name == "color":
            val = rasters.storage_rgb(val, encoding, jpeg=jpeg)
            if jpeg and native is None:
                _replace_jpegs(tensors, index, val, quality)
                continue
        if name == "color_encoding" and jpeg and int(encoding) == 3:
            val = torch.full_like(val, 2)
        if (name not in tensors or name.endswith("_shape") or "_jpg_" in name
                or name.startswith(("native_", *(field + "_" for field in rasters.PER_ROOM)))):
            raise KeyError(f"unrecognised room field {name}")
        target = tensors[name]
        if (target.ndim < 1 or target.shape[0] != count or target.shape[1:] != val.shape
                or target.dtype != val.dtype or (val.is_floating_point() and not torch.isfinite(val).all())):
            raise ValueError(f"invalid {name} replacement")
        target[index].copy_(val)

    # Validate against the rest of this room, including unchanged fields
    # when only a subset of tensors was provided.
    room = {name: value[index] for name, value in tensors.items()
            if name not in SHARED and not name.startswith(("native_", "ovoxel_"))
            and not name.startswith(tuple(field + "_" for field in rasters.PER_ROOM))
            and "_jpg_" not in name and not name.endswith("_shape")}
    for key in SHARED.intersection(tensors):
        room[key] = tensors[key]
    for key in rasters.PER_ROOM:
        if f"{key}_{index}" in tensors:
            room[key] = tensors[f"{key}_{index}"]
    calibration.validate(room)
    if native is None:
        if "native_views" in sample:
            raise ValueError("cannot insert a native camera bank into a dense chunk")
        expected = rasters.stored_shape(tensors["color_shape"])[1:-1] if "color_shape" in tensors else None
        rasters.shape(room, expected=expected)
        flow.validate(room)
        co_visibility.validate(room)
    elif "native_views" in sample:
        room["native_views"] = sample["native_views"]
        if "native_flow_metadata" in tensors:
            room["flow_metadata"] = tensors["native_flow_metadata"]

        def encode_color(plane):
            rgb = rasters.storage_rgb(plane, encoding, jpeg=jpeg)
            return rasters.encode_tensor_to_jpg(rgb, quality) if jpeg else rgb

        native_views.encode_chunk_room(tensors, room, index, count, "jpeg" if jpeg else "raw", encode_color)
    else:
        native_views.read_chunk(tensors)


def write_sample(sample: dict, *, jpg_quality: int = 75) -> None:
    """Update one room atomically using its _chunk_path and _sample_idx.

    Room tensors retain their original shapes and types. Shared dictionaries
    and sparse O-voxel arrays are preserved. JPEG edits re-encode only the
    specified room. The input dictionary remains usable after the call.
    """
    path = Path(sample["_chunk_path"])
    index = operator.index(sample["_sample_idx"])
    lock_dir = path.parent / ".zeroverse-edits"
    lock_dir.mkdir(exist_ok=True)
    with FileLock(lock_dir / (path.name + ".lock")):
        tensors, metadata = storage.read(path)
        _update(tensors, sample, index, jpg_quality)
        storage.publish(path, tensors, metadata=metadata, replace=True)
