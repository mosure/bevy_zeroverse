"""Affine-normalized XYZ and the independent hit bit of a position capture."""
import torch


def from_rgba(values):
    """Split live and native-size RGBA pixels. Keep legacy XYZ-only input readable."""
    pixels = values.detach() if torch.is_tensor(values) else torch.tensor(values)
    if pixels.ndim < 3 or pixels.shape[-1] not in (3, 4) or not torch.isfinite(pixels).all():
        raise ValueError("position requires finite XYZ or XYZA pixels")
    result = {"position": pixels[..., :3].to(torch.float32).contiguous()}
    if pixels.shape[-1] == 4:
        alpha = pixels[..., 3:]
        if not ((alpha == 0) | (alpha == 1)).all():
            raise ValueError("position hit alpha must be binary")
        result["position_valid"] = alpha.to(torch.uint8).contiguous()
    return result


def validate(planes):
    xyz = planes.get("position")
    if xyz is None:
        if "position_valid" in planes:
            raise ValueError("position_valid requires position")
        return
    if (xyz.dtype != torch.float32 or xyz.ndim < 3 or xyz.shape[-1] != 3
            or not torch.isfinite(xyz).all()):
        raise ValueError("position must be finite float32 XYZ")
    if "position_valid" in planes:
        valid = planes["position_valid"]
        if valid.dtype != torch.uint8 or valid.shape != (*xyz.shape[:-1], 1) or (valid > 1).any():
            raise ValueError("position_valid must be binary uint8 with one channel per pixel")


def to_rgba(planes):
    """Native-size chunks always contain alpha, even for legacy dense sources."""
    xyz = planes["position"]
    valid = planes.get("position_valid")
    if valid is None:
        # A hit at the minimum corner is ambiguous in old three-channel files.
        valid = (xyz != 0).any(dim=-1, keepdim=True)
    return torch.cat([xyz, valid.to(xyz.device)], dim=-1)
