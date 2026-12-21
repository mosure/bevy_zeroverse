"""H.264 visual previews. Use folder or chunk storage for numeric annotations."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.utils.data import Dataset

from . import flow, rasters
from .storage import sample_order
from .writer import export_loader

PLANES = ("color", "depth", "normal", "position", "semantic")
CAMERA = ("world_from_view", "fovy", "near", "far", "time", "aabb")


def prepare_video_frames(tensor: torch.Tensor) -> np.ndarray:
    """One HWC image, also accepting unambiguous channel-first input."""
    if tensor.ndim != 3:
        raise ValueError(f"unexpected video image dimensions {tensor.shape}")
    if tensor.shape[-1] not in (1, 3, 4):
        if tensor.shape[0] not in (1, 3, 4):
            raise ValueError("video requires one, three or four channels")
        tensor = tensor.permute(1, 2, 0)
    tensor = tensor.detach().cpu()
    if tensor.dtype != torch.uint8:
        tensor = rasters.normalize_color_float01(tensor).mul(255).round().to(torch.uint8)
    return tensor[..., :3].expand(-1, -1, 3).contiguous().numpy()


def _encode(path, frames, fps):
    import av
    height, width = frames.shape[1:3]
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height = width, height
        # 4:2:0 requires even dimensions. Never rescale a calibrated sensor.
        codec.pix_fmt = "yuv444p" if (width | height) & 1 else "yuv420p"
        codec.thread_count = 2
        for frame in frames:
            rgb = prepare_video_frames(frame)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        output.mux(stream.encode())


def _preview(sample, name):
    data = sample[name].detach().cpu()
    if name == "color":
        return rasters.storage_rgb(data, sample.get("color_encoding", 0), jpeg=True)
    # Avoid overflow in signed ranges and integer subtraction. Even finite
    # half-precision extrema can have a span wider than a half can hold.
    data = data.float()
    if not torch.isfinite(data).all():
        raise ValueError(f"non-finite {name} preview")
    # One mapping per burst and plane. Per-frame normalization causes
    # brightness changes when a new object enters just one camera.
    lo, hi = torch.aminmax(data)
    if lo < 0 or hi > 1:
        low = min(0., lo.item())
        high = max(1., hi.item())
        scale = 1. / (high - low)
        return data.mul(scale).sub_(low * scale)
    return data


def save_to_mp4(dataset, output_dir: Path, fps: int = 24, n_workers: int = 1):
    """Publish one complete directory per room. Video planes are lossy previews."""
    rate = Fraction(fps).limit_denominator(100000)
    if rate <= 0:
        raise ValueError("video frame rate must be positive")
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    for index, (sample,) in enumerate(export_loader(dataset, 1, n_workers)):
        path = root / f"{index:06}"
        if path.exists():
            raise FileExistsError(path)
        if "native_views" in sample or any(name in sample for name in (*flow.NAMES, "co_visibility")):
            raise ValueError("mixed cameras and numeric visibility or flow require chunk or folder storage")
        shape = rasters.shape(sample)
        if shape is None:
            raise ValueError("no camera planes for video")
        _, views, _, _ = shape
        metadata = {name: sample[name].detach().cpu().contiguous() for name in CAMERA}
        enabled = [name in sample for name in PLANES]
        metadata["preview_shape"] = torch.tensor(shape, dtype=torch.int64)
        metadata["preview_planes"] = torch.tensor(enabled, dtype=torch.uint8)
        with TemporaryDirectory(prefix=".video-", dir=root) as stage:
            directory = Path(stage) / path.name
            directory.mkdir()
            for name in PLANES:
                if name not in sample:
                    continue
                frames = _preview(sample, name)
                for view in range(views):
                    _encode(directory / f"{name}_view_{view:02}.mp4", frames[:, view], rate)
                del frames
            save_file(metadata, str(directory / "meta.safetensors"))
            if path.exists():
                raise FileExistsError(path)
            directory.rename(path)


def _decode(path, steps, extent):
    import av
    frames = []
    with av.open(str(path)) as source:
        for frame in source.decode(video=0):
            size = frame.height, frame.width
            if len(frames) >= steps or extent and size != extent:
                raise ValueError(f"unexpected preview dimensions or frame count in {path}")
            frames.append(frame.to_ndarray(format="rgb24"))
    if len(frames) != steps:
        raise ValueError(f"incomplete preview in {path}")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)


class MP4Dataset(Dataset):
    """Read visualization planes as float32 [time, view, channels, height, width]."""

    def __init__(self, output_dir: Path):
        self.scene_dirs = sorted(
            (d for d in Path(output_dir).iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=sample_order,
        )

    def __len__(self):
        return len(self.scene_dirs)

    def __getitem__(self, idx):
        directory = self.scene_dirs[idx]
        data = load_file(str(directory / "meta.safetensors"))
        steps, views = data["fovy"].shape[:2]
        shape = data.pop("preview_shape", None)
        enabled = data.pop("preview_planes", None)
        extent = None
        if shape is not None or enabled is not None:
            if (shape is None or shape.dtype != torch.int64 or tuple(shape.shape) != (4,)
                    or tuple(shape[:2].tolist()) != (steps, views) or (shape <= 0).any()
                    or enabled is None or enabled.dtype != torch.uint8
                    or tuple(enabled.shape) != (len(PLANES),) or (enabled > 1).any()):
                raise ValueError("invalid preview camera metadata")
            extent = tuple(shape[2:].tolist())
        files = set(directory.glob("*_view_*.mp4"))
        if not files:
            raise ValueError("no preview camera files")
        for i, name in enumerate(PLANES):
            paths = [directory / f"{name}_view_{v:02}.mp4" for v in range(views)]
            if enabled is not None and not enabled[i] or enabled is None and not files.intersection(paths):
                continue
            if not files.issuperset(paths):
                raise ValueError(f"incomplete {name} preview camera bank")
            files.difference_update(paths)
            images = [_decode(path, steps, extent) for path in paths]
            data[name] = torch.stack(images, dim=1).float().div_(255.)
        if files:
            raise ValueError("unexpected video files or numeric annotations in preview")
        return data
