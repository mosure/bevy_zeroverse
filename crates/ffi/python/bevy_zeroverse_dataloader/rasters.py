"""Check the correspondence between camera indices, metadata and dense images."""
import json
import math
from io import BytesIO

import torch
from torchvision.io import decode_jpeg
from torchvision.transforms.functional import to_pil_image

from . import flow, position

CHANNELS = {"color": 3, "depth": 1, "normal": 3, "semantic": 3, "position": 3,
            "co_visibility": 1, **dict.fromkeys(flow.NAMES, 2)}
PER_ROOM = ("indoor_manifest", "indoor_render_metadata", "co_visibility_metadata", "capture_sampling")


def take_dense_rasters(raw, width, height):
    """Transfer common live planes once. Other devices and older extensions use View."""
    take = getattr(raw, "_take_dense_rasters", None)
    if take is None or torch.empty(0).device.type != "cpu":
        return None
    return take(int(width), int(height))


def dense_tensors(packed, views, cameras):
    """Each writable bytearray owns one compact plane in timestep-major order."""
    height, width = views[0].height, views[0].width
    shape = (len(views) // cameras, cameras, height, width)
    tensors = {}
    for name, data in packed.items():
        if name == "position_valid":
            dtype, channels = torch.uint8, 1
        else:
            dtype, channels = torch.float32, CHANNELS[name]
        tensors[name] = torch.frombuffer(data, dtype=dtype).view(*shape, channels)
    return tensors


def linear_to_srgb(tensor, *, consume=False):
    """Apply the display transfer once. Only fresh sample storage can be reused."""
    if tensor.requires_grad or tensor.device.type != "cpu" or tensor.dtype != torch.float32:
        linear = tensor.clamp(0.0, 1.0)
        return torch.where(linear <= 0.0031308, linear * 12.92,
                           1.055 * linear.pow(1 / 2.4) - 0.055)
    # Keep the original order and float32 rounding of the two branches. The
    # mask and one float plane suffice even for a long, multi-camera clip.
    linear = tensor.clamp_(0.0, 1.0) if consume else tensor.clamp(0.0, 1.0)
    low = linear <= 0.0031308
    upper = linear.pow(1 / 2.4).mul_(1.055).sub_(0.055)
    linear.mul_(12.92)
    return torch.where(low, linear, upper, out=linear)


def validate_sampling(value):
    if value.dtype != torch.uint8 or value.ndim != 1:
        raise ValueError("invalid capture sampling metadata tensor")
    policy = json.loads(bytes(value.tolist()))
    if (not isinstance(policy, dict) or set(policy) != {"schema_version", "ssaa_factor"}
            or type(policy["schema_version"]) is not int or policy["schema_version"] != 1
            or type(policy["ssaa_factor"]) is not int or not 1 <= policy["ssaa_factor"] <= 4):
        raise ValueError("invalid capture sampling metadata")


def read_per_room(tensors, batch, count):
    for name in PER_ROOM:
        prefix = name + "_"
        values = {}
        for key, value in tensors.items():
            if not key.startswith(prefix):
                continue
            index = int(key[len(prefix):])
            if not 0 <= index < count or index in values:
                raise ValueError(f"invalid or duplicate {name} index")
            if name == "capture_sampling":
                validate_sampling(value)
            values[index] = value
        if values:
            batch[name] = [values[i] if i in values else torch.empty(0, dtype=torch.uint8)
                           for i in range(count)]


def shape(tensors, *, batched=False, expected=None):
    """Return the common (..., time, camera, height, width) grid, including for labels alone."""
    position.validate(tensors)
    grid = expected
    for name, channels in CHANNELS.items():
        if name not in tensors:
            continue
        data = tensors[name]
        if data.ndim != 5 + int(batched) or data.shape[-1] != channels or min(data.shape) < 1:
            raise ValueError(f"invalid {name} shape {tuple(data.shape)}")
        if grid is None:
            grid = tuple(data.shape[:-1])
        elif tuple(data.shape[:-1]) != grid:
            raise ValueError(f"{name} raster differs from capture dimensions")
    if grid is not None:
        for name in ("fovy", "near", "far", "world_from_view"):
            if name in tensors and tuple(tensors[name].shape[:len(grid)-2]) != grid[:-2]:
                raise ValueError(f"{name} camera axes differ from the raster")
    return grid


def stored_shape(tensor):
    if tensor.dtype != torch.int64 or tuple(tensor.shape) != (6,):
        raise ValueError("invalid capture shape metadata")
    dims = tuple(tensor.tolist())
    if min(dims) <= 0 or dims[-1] != 3:
        raise ValueError("invalid capture dimensions")
    return dims


def decode_jpegs(tensors, jpeg_device, keep_device):
    """Validate indices before decoding, preserving exact pixel coordinates and camera order."""
    groups = {}
    for key, tensor in tensors.items():
        if "_jpg_" not in key:
            continue
        name, suffix = key.rsplit("_jpg_", 1)
        index = int(suffix)
        group = groups.setdefault(name, {})
        if (name in tensors or name not in ("color", "semantic") or index < 0
                or index in group or tensor.dtype != torch.uint8 or tensor.ndim != 1):
            raise ValueError(f"conflicting or invalid JPEG {key}")
        group[index] = tensor
    result = {}
    for name, group in groups.items():
        dims = stored_shape(tensors[name + "_shape"])
        count = math.prod(dims[:3])
        if len(group) != count or max(group) != count - 1:
            raise ValueError(f"incomplete {name} JPEG camera grid")
        device = jpeg_device or ("cuda" if torch.cuda.is_available() else "cpu")
        images = decode_jpeg([group[i] for i in range(count)], device=device, mode="RGB")
        if any(tuple(img.shape) != (3, *dims[3:5]) for img in images):
            raise ValueError(f"{name} JPEG dimensions differ from capture metadata")
        # Stack bytes first. Keep only one full float32 raster alive.
        target = device if keep_device else "cpu"
        pixels = torch.stack(images).permute(0, 2, 3, 1)
        result[name] = pixels.to(device=target, dtype=torch.float32,
                                 memory_format=torch.contiguous_format).div_(255.).view(dims)
    return result


def room_count(tensors):
    """Require a real tensor or a complete JPEG bank backing the stated room count."""
    if "native_camera_shape_v1" in tensors:
        header = tensors["native_camera_shape_v1"]
        if header.dtype != torch.uint32 or tuple(header.shape) != (4,):
            raise ValueError("invalid native camera shape")
        b, steps, cameras, flags = header.tolist()
        if (min(b, steps, cameras) < 1 or tuple(tensors["image_size"].shape) != (b, steps, cameras, 2)
                or "color_shape" in tensors or flags >= 512 or (flags & 256 and not flags & 1)):
            raise ValueError("invalid native camera dimensions or flags")
        return b
    if "color_shape" in tensors:
        b, t, v = stored_shape(tensors["color_shape"])[:3]
        for name in (*CHANNELS, "near", "fovy", "world_from_view"):
            tensor = tensors.get(name)
            if tensor is not None and tuple(tensor.shape[:3]) == (b, t, v) and tensor.numel():
                return b
        if sum(key.startswith("color_jpg_") for key in tensors) == b * t * v:
            return b
        raise ValueError("capture shape has no matching exposures")
    for name in ("color", "near", "fovy"):
        if name in tensors and tensors[name].numel():
            return int(tensors[name].shape[0])
    raise ValueError("cannot determine room count")


def encode_tensor_to_jpg(tensor: torch.Tensor, quality: int = 75) -> torch.Tensor:
    buffer = BytesIO()
    img = to_pil_image(tensor.permute(2, 0, 1))
    img.save(buffer, format="JPEG", quality=quality)
    return torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)


def normalize_color_float01(tensor: torch.Tensor) -> torch.Tensor:
    """Convert color tensor to float32 in [0, 1] for raw chunk storage."""
    if not torch.isfinite(tensor).all():
        raise ValueError("RGB contains non-finite values")
    if tensor.is_floating_point():
        color = tensor.to(torch.float32)
    elif tensor.dtype == torch.bool:
        color = tensor.to(torch.float32)
    else:
        info = torch.iinfo(tensor.dtype)
        scale = float(max(1, info.max))
        color = tensor.to(torch.float32) / scale
    return color.clamp(0.0, 1.0)


def storage_rgb(tensor, encoding, *, jpeg):
    if int(encoding) != 3:
        return normalize_color_float01(tensor)
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError("Linear HDR RGB must be finite floating-point data")
    if not jpeg:
        return tensor.to(torch.float32)
    return linear_to_srgb(tensor)
