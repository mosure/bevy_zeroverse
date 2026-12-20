"""Lossless schema for capture-time surface flow, shared with the Rust writers."""
import json
import torch
import bevy_zeroverse_ffi

NAMES = ("optical_flow", "motion_vectors")
METADATA = json.loads(bevy_zeroverse_ffi.FLOW_METADATA)


def metadata_tensor():
    return torch.frombuffer(bytearray(bevy_zeroverse_ffi.FLOW_METADATA.encode()), dtype=torch.uint8)


def _check_correspondence(vector, valid, visible):
    # Reducing a broadcast mask keeps memory independent of the number of
    # invalid pixels. A masked_select would first compact both float planes.
    if (visible > valid).any() or ((valid == 0) & (vector != 0)).any():
        raise ValueError("invalid flow correspondence/mask combination")


def from_rgba(name, values):
    tensor = values.detach().clone().to(torch.float32) if torch.is_tensor(values) else torch.tensor(values, dtype=torch.float32)
    if tensor.shape[-1] != 4 or not torch.isfinite(tensor).all():
        raise ValueError("flow must contain finite (dx,dy,valid,visible) values")
    masks = tensor[..., 2:]
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError("flow masks must be binary; RGB visualizations are not numeric flow")
    # The shape and values have already been checked before narrowing.
    # Metadata belongs to the final sample, shared by all views and modes.
    vector = tensor[..., :2].contiguous()
    valid = tensor[..., 2:3].to(torch.uint8)
    visible = tensor[..., 3:4].to(torch.uint8)
    _check_correspondence(vector, valid, visible)
    return {name: vector, name + "_valid": valid, name + "_visible": visible}

def validate(sample):
    for name in NAMES:
        if name not in sample:
            if name + "_valid" in sample or name + "_visible" in sample:
                raise ValueError(f"orphan {name} mask")
            continue
        vector = sample[name]
        if vector.dtype != torch.float32 or vector.shape[-1] != 2 or not torch.isfinite(vector).all():
            raise ValueError(f"{name} must be signed two-channel float32 flow, not RGB")
        for field in ("color", "depth", "normal", "semantic", "position"):
            if field in sample and sample[field].shape[:-1] != vector.shape[:-1]:
                raise ValueError(f"{name} and {field} image dimensions differ")
        metadata = sample.get("flow_metadata")
        if metadata is None or metadata.dtype != torch.uint8 or metadata.ndim != 1:
            raise ValueError("missing/unknown flow convention")
        stored = json.loads(bytes(metadata.tolist()))
        optional = {"surface", "precision", "visibility_tolerance_m"}
        if (not isinstance(stored, dict) or type(stored.get("schema_version")) is not int
                or any(stored.get(key) != value for key, value in METADATA.items()
                       if key in stored or key not in optional)):
            raise ValueError("missing/unknown flow convention")
        valid, visible = (sample.get(name + suffix) for suffix in ("_valid", "_visible"))
        for mask in (valid, visible):
            if mask is None or mask.dtype != torch.uint8 or mask.shape != (*vector.shape[:-1], 1) or (mask > 1).any():
                raise ValueError(f"{name} requires binary uint8 valid/visible masks")
        _check_correspondence(vector, valid, visible)
