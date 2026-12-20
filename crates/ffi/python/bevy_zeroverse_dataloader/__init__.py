from functools import partial
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate
from torchvision.transforms.functional import to_tensor

import bevy_zeroverse_ffi
from . import flow as numeric_flow
from . import co_visibility as numeric_cov
from . import calibration as numeric_calibration
from . import native_views, position as numeric_position, rasters, folders
from .storage import ChunkDataError, byte_tensor as _byte_tensor, sample_order
from .reader import ChunkedIteratorDataset, get_chunk_sample_count, load_chunk, load_single_sample
from .editing import write_sample
from .rasters import encode_tensor_to_jpg, normalize_color_float01, storage_rgb
from .live import BevyZeroverseDataset
from .video import MP4Dataset, prepare_video_frames, save_to_mp4
from .writer import chunk_and_save, export_loader, numeric_prefix


def _chunk_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}
    samples = native_views.native_batch(samples)
    membership = ['co_visibility' in sample for sample in samples]
    if any(membership) and not all(membership):
        raise ValueError('co-visibility must be present for every sample in a batch')
    calibration = ['intrinsics' in sample for sample in samples]
    if any(calibration) and not all(calibration):
        raise ValueError('cannot mix calibrated and legacy samples')
    collated: dict[str, Any] = {}
    ragged_prefixes = ("capture_sampling", "ovoxel_", "object_obb_", "human_", "indoor_", "co_visibility_metadata")
    for key in dict.fromkeys(key for sample in samples for key in sample):
        values = [s.get(key) for s in samples]
        if key == "native_views" or key.startswith(ragged_prefixes):
            collated[key] = values
        else:
            collated[key] = default_collate(values)
    return collated


def _move_to_device(value: Any, device: str, non_blocking: bool = False) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device, non_blocking) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_to_device(v, device, non_blocking) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device, non_blocking) for v in value)
    return value


def chunk_collate(
    samples: list[dict[str, Any]],
    *,
    device: Optional[str] = None,
    non_blocking: bool = False,
) -> dict[str, Any]:
    """
    Collate chunked samples with ragged field support.
    Optionally moves tensors to a target device (e.g. "cuda").
    """
    batch = _chunk_collate(samples)
    if device is None:
        return batch
    return _move_to_device(batch, device, non_blocking)


def _as_numpy_array(data, dtype, width: Optional[int] = None) -> np.ndarray:
    """
    Coerce python/ffi payloads (lists, bytes, tensors) into a predictable numpy array.
    Handles ragged ovoxel fields that may arrive as bytes objects.
    """
    if data is None:
        if width is None:
            return np.zeros((0,), dtype=dtype)
        return np.zeros((0, width), dtype=dtype)

    if isinstance(data, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(data, dtype=dtype).copy()
        if width:
            arr = arr.reshape(-1, width)
        return arr

    if isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (bytes, bytearray, memoryview)):
        inferred = width or len(data[0])
        blob = b"".join(data)
        arr = np.frombuffer(blob, dtype=dtype).copy()
        if inferred:
            arr = arr.reshape(len(data), inferred)
        return arr

    arr = np.asarray(data, dtype=dtype)
    if width:
        arr = arr.reshape(-1, width)
    return arr


def normalize_hdr_image_tonemap(hdr_image: torch.Tensor) -> torch.Tensor:
    """
    normalizes an HDR image using reinhard tone mapping to handle high dynamic range values.

    Args:
        hdr_image (torch.Tensor): the input HDR image with shape (time, view, height, width, channel).

    Returns:
        torch.Tensor: normalized HDR image with values in [0, 1].
    """
    assert hdr_image.dim() == 5, "expected input shape to be (time, view, height, width, channel)."

    # apply reinhard tone mapping: L/(1 + L), where L is the luminance value
    tonemapped_image = hdr_image / (hdr_image + 1.0)

    min_val = torch.amin(tonemapped_image, dim=(1, 2, 3), keepdim=True)
    max_val = torch.amax(tonemapped_image, dim=(1, 2, 3), keepdim=True)

    normalized_image = (tonemapped_image - min_val) / (max_val - min_val + 1e-8)

    return normalized_image.clamp(0.0, 1.0)


class View:
    def __init__(
        self,
        color,
        depth,
        normal,
        optical_flow,
        position,
        world_from_view,
        fovy,
        near,
        far,
        time,
        width,
        height,
        semantic=None,
        motion_vectors=None,
        co_visibility=None,
        calibration=None,
        trajectory_progress=None,
        time_seconds=None,
    ):
        self.color = color
        self.depth = depth
        self.normal = normal
        self.semantic = semantic
        self.optical_flow = optical_flow
        self.motion_vectors = motion_vectors
        self.co_visibility = co_visibility
        self.position = position
        self.world_from_view = world_from_view
        self.fovy = fovy
        self.near = near
        self.far = far
        self.time = time
        self.width = width
        self.height = height
        self.calibration = calibration
        self.trajectory_progress = trajectory_progress
        self.time_seconds = time_seconds

    @classmethod
    def from_rust(cls, rust_view, width, height):
        raw_calibration = getattr(rust_view, "calibration", None)
        calibration = json.loads(raw_calibration) if raw_calibration else None
        width, height = calibration["image_size"] if calibration else (int(width), int(height))

        # Reading a PyO3 image property materializes an owned Python bytes
        # object. Inspect and reshape that one buffer, including empty planes.
        def plane(data):
            if data is None or not len(data):
                return None
            return np.frombuffer(data, dtype=np.float32).reshape(height, width, 4)

        optical_flow = plane(rust_view.optical_flow)
        motion_vectors = getattr(rust_view, "motion_vectors", None)
        if optical_flow is not None and motion_vectors is None:
            raise ValueError("numeric flow requires the updated FFI; older optical_flow buffers contain a color visualization")
        return cls(
            plane(rust_view.color),
            plane(rust_view.depth),
            plane(rust_view.normal),
            optical_flow,
            plane(rust_view.position),
            np.array(rust_view.world_from_view),
            rust_view.fovy,
            rust_view.near,
            rust_view.far,
            rust_view.time,
            width,
            height,
            semantic=plane(getattr(rust_view, "semantic", None)),
            motion_vectors=plane(motion_vectors),
            co_visibility=plane(getattr(rust_view, "co_visibility", None)),
            calibration=calibration,
            trajectory_progress=getattr(rust_view, "trajectory_progress", None),
            time_seconds=getattr(rust_view, "time_seconds", None),
        )

    def to_tensors(self):
        batch = {}

        if self.color is not None:
            color_tensor = torch.tensor(self.color, dtype=torch.float32)
            batch['color'] = color_tensor[..., :3]

        if self.depth is not None:
            depth_tensor = torch.tensor(self.depth, dtype=torch.float32)
            batch['depth'] = depth_tensor[..., 0:1]

        if self.normal is not None:
            normal_tensor = torch.tensor(self.normal, dtype=torch.float32)
            batch['normal'] = normal_tensor[..., :3]

        if self.semantic is not None:
            batch['semantic'] = torch.tensor(self.semantic[..., :3], dtype=torch.float32)

        for name in numeric_flow.NAMES:
            if getattr(self, name) is not None:
                batch.update(numeric_flow.from_rgba(name, getattr(self, name)))

        if self.co_visibility is not None:
            batch.update({k: torch.from_numpy(v) for k, v in numeric_cov.from_rgba(self.co_visibility).items()})

        if self.position is not None:
            batch.update(numeric_position.from_rgba(self.position))

        batch['far'] = torch.tensor(self.far, dtype=torch.float32).unsqueeze(-1)
        batch['fovy'] = torch.tensor(self.fovy, dtype=torch.float32).unsqueeze(-1)
        batch['near'] = torch.tensor(self.near, dtype=torch.float32).unsqueeze(-1)
        batch['time'] = torch.tensor(self.time, dtype=torch.float32).unsqueeze(-1)
        batch['world_from_view'] = torch.tensor(self.world_from_view, dtype=torch.float32)
        if self.calibration is not None:
            c = self.calibration
            if (c['schema_version'], c['lens_model']) not in ((1, 'pinhole'), (2, 'angular_fisheye4')) or c['lens_model_version'] != 1 or c['pixel_convention'] != 'top_left_corner_half_pixel_centers' or c['image_size'] != [self.width, self.height]:
                raise ValueError('unsupported or mismatched camera calibration')
            if self.trajectory_progress is None or not 0 <= self.trajectory_progress <= 1:
                raise ValueError('calibrated views require trajectory progress')
            k = np.asarray(c['k'])
            if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0, 0, 1]):
                raise ValueError('invalid calibration K')
            if self.time_seconds is not None and (not np.isfinite(self.time_seconds) or self.time_seconds < 0):
                raise ValueError('invalid physical time')
            angular = c.get('fisheye')
            if (angular is not None) != (c['lens_model'] == 'angular_fisheye4'):
                raise ValueError('lens parameters do not match model')
            batch['lens_model'] = torch.tensor([int(angular is not None)], dtype=torch.uint8)
            batch['lens_parameters'] = torch.tensor([*angular['coefficients'], angular['max_angle']] if angular else [0.] * 5, dtype=torch.float32)
            batch['intrinsics'] = torch.tensor(c['k'], dtype=torch.float32)
            batch['image_size'] = torch.tensor(c['image_size'], dtype=torch.int64)
            batch['trajectory_progress'] = torch.tensor([self.trajectory_progress], dtype=torch.float32)
            batch['time_seconds'] = torch.tensor([self.time_seconds or 0.0], dtype=torch.float32)
            batch['time_seconds_valid'] = torch.tensor([self.time_seconds is not None], dtype=torch.uint8)

        return batch

class Sample:
    def __init__(
        self,
        views,
        view_dim,
        aabb,
        object_obbs,
        human_poses,
        human_pose_steps,
        human_bone_names,
        human_bone_parents,
        ovoxel=None,
        indoor_manifest=None,
        color_encoding="legacy",
        annotation_precision="float16_hdr",
        human_instance_ids=None,
        indoor_render_metadata=None,
        co_visibility_metadata=None,
        annotation_glass="surface",
        sampling=None,
    ):
        self.views = views
        self.view_dim = view_dim
        self.aabb = aabb
        self.object_obbs = object_obbs
        self.human_poses = human_poses
        self.human_pose_steps = human_pose_steps or []
        self.human_bone_names = human_bone_names
        self.human_bone_parents = human_bone_parents
        self.ovoxel = ovoxel
        self.indoor_manifest = indoor_manifest
        self.color_encoding = color_encoding
        self.annotation_precision = annotation_precision
        self.annotation_glass = annotation_glass
        self.sampling = sampling
        self.human_instance_ids = human_instance_ids
        self.indoor_render_metadata = indoor_render_metadata
        self.co_visibility_metadata = co_visibility_metadata

    @classmethod
    def from_rust(cls, rust_sample, width, height):
        if hasattr(rust_sample, "take_views"):
            rust_views = rust_sample.take_views()
        else:
            rust_views = rust_sample.views

        views = [View.from_rust(view, width, height) for view in rust_views]
        view_dim = rust_sample.view_dim
        aabb = np.array(rust_sample.aabb)
        ovoxel = None
        ov = getattr(rust_sample, "ovoxel", None)
        if ov is not None:
            coords = _as_numpy_array(getattr(ov, "coords", None), np.uint32, width=3)
            dual_vertices = _as_numpy_array(getattr(ov, "dual_vertices", None), np.uint8, width=3)
            intersected = _as_numpy_array(getattr(ov, "intersected", None), np.uint8).reshape(-1)
            base_color = _as_numpy_array(getattr(ov, "base_color", None), np.uint8, width=4)
            semantic = _as_numpy_array(getattr(ov, "semantics", None), np.uint16).reshape(-1)

            semantic_labels = list(getattr(ov, "semantic_labels", []))
            semantic_label_bytes = json.dumps(semantic_labels).encode("utf-8") if semantic_labels else b""
            semantic_label_tensor = (
                np.frombuffer(semantic_label_bytes, dtype=np.uint8)
                if len(semantic_label_bytes) > 0
                else np.zeros((0,), dtype=np.uint8)
            )

            ovoxel = {
                "coords": coords,
                "dual_vertices": dual_vertices,
                "intersected": intersected,
                "base_color": base_color,
                "semantic": semantic,
                "semantic_labels": semantic_label_tensor,
                "semantic_label_offsets": np.array([[0, semantic_label_tensor.shape[0]]], dtype=np.int64),
                "offsets": np.array([[0, coords.shape[0]]], dtype=np.int64),
                "resolution": np.array([getattr(ov, "resolution", 0)], dtype=np.uint32),
                "aabb": np.array([getattr(ov, "aabb", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])], dtype=np.float32),
            }
        object_obbs = [
            {
                'center': np.array(obb.center, dtype=np.float32),
                'scale': np.array(obb.scale, dtype=np.float32),
                'rotation': np.array(obb.rotation, dtype=np.float32),
                'class_name': obb.class_name,
                'instance_id': getattr(obb, 'instance_id', None),
            }
            for obb in getattr(rust_sample, "object_obbs", ())
        ]

        def pose_arrays(pose):
            return {
                "bone_positions": np.array(pose.bone_positions, dtype=np.float32),
                "bone_rotations": np.array(pose.bone_rotations, dtype=np.float32),
            }

        human_poses = [pose_arrays(p) for p in getattr(rust_sample, "human_poses", ())]
        human_pose_steps = [
            [pose_arrays(p) for p in step]
            for step in getattr(rust_sample, "human_pose_steps", ())
        ]
        human_bone_names = list(getattr(rust_sample, "human_bone_names", ()))
        human_bone_parents = list(getattr(rust_sample, "human_bone_parents", ()))
        return cls(
            views,
            view_dim,
            aabb,
            object_obbs,
            human_poses,
            human_pose_steps,
            human_bone_names,
            human_bone_parents,
            ovoxel,
            indoor_manifest=getattr(rust_sample, "indoor_manifest", None),
            color_encoding=getattr(rust_sample, "color_encoding", "legacy"),
            annotation_precision=getattr(rust_sample, "annotation_precision", "float16_hdr"),
            annotation_glass=getattr(rust_sample, "annotation_glass", "surface"),
            sampling=getattr(rust_sample, "sampling", None),
            human_instance_ids=getattr(rust_sample, "human_instance_ids", None),
            indoor_render_metadata=getattr(rust_sample, "indoor_render_metadata", None),
            co_visibility_metadata=getattr(rust_sample, "co_visibility_metadata", None),
        )

    def to_tensors(self, color_encoding=None):
        return self._to_tensors(color_encoding)

    def _to_tensors(self, color_encoding=None, *, packed=None):
        color_encoding = color_encoding or self.color_encoding
        sample = {}
        if len(self.views) == 0:
            print("empty views")
            return sample

        if self.view_dim <= 0 or len(self.views) % self.view_dim:
            raise ValueError("incomplete camera/timestep group")
        mixed_sizes = len({(v.width, v.height) for v in self.views}) > 1
        if mixed_sizes and any(view.calibration is None for view in self.views):
            raise ValueError("mixed camera formats require pixel-space calibration for every view")
        native = []
        for view in self.views:
            tensors = view.to_tensors()
            if mixed_sizes:
                planes = {key: tensors.pop(key) for key in list(tensors) if key in native_views.IMAGE_FIELDS}
                if color_encoding == "tonemapped_linear" and "color" in planes:
                    planes["color"] = rasters.linear_to_srgb(planes["color"])
                elif color_encoding == "legacy" and "color" in planes:
                    raise ValueError("mixed camera formats require an explicit RGB color encoding")
                native.append(planes)
            for key in tensors.keys():
                if key not in sample:
                    sample[key] = []
                sample[key].append(tensors[key])

        for key in sample:
            if len(sample[key]) != len(self.views):
                raise ValueError(f"incomplete {key} camera/timestep group")
            sample[key] = torch.stack(sample[key], dim=0)

            new_shape = (-1, self.view_dim, *sample[key].shape[1:])
            sample[key] = sample[key].reshape(new_shape)

        if packed:
            sample.update(rasters.dense_tensors(packed, self.views, self.view_dim))
        sample['aabb'] = torch.tensor(self.aabb, dtype=torch.float32)
        if self.ovoxel is not None:
            sample['ovoxel_coords'] = torch.as_tensor(self.ovoxel["coords"], dtype=torch.int32)
            sample['ovoxel_dual_vertices'] = torch.as_tensor(self.ovoxel["dual_vertices"], dtype=torch.uint8)
            sample['ovoxel_intersected'] = torch.as_tensor(self.ovoxel["intersected"], dtype=torch.uint8)
            sample['ovoxel_base_color'] = torch.as_tensor(self.ovoxel["base_color"], dtype=torch.uint8)
            sample['ovoxel_semantic'] = torch.as_tensor(self.ovoxel["semantic"], dtype=torch.int32)
            labels_np = np.array(self.ovoxel["semantic_labels"], copy=True)
            sample['ovoxel_semantic_labels'] = torch.tensor(labels_np, dtype=torch.uint8)
            sample['ovoxel_semantic_label_offsets'] = torch.as_tensor(self.ovoxel["semantic_label_offsets"], dtype=torch.int64)
            sample['ovoxel_offsets'] = torch.as_tensor(self.ovoxel["offsets"], dtype=torch.int64)
            sample['ovoxel_resolution'] = torch.as_tensor(self.ovoxel["resolution"], dtype=torch.int32)
            sample['ovoxel_aabb'] = torch.as_tensor(self.ovoxel["aabb"], dtype=torch.float32)
            self.ovoxel = None

        if len(self.object_obbs) > 0:
            class_to_idx = {}
            centers = []
            scales = []
            rotations = []
            class_idxs = []
            instance_ids = []
            for obb in self.object_obbs:
                cls_idx = class_to_idx.setdefault(obb['class_name'], len(class_to_idx))
                centers.append(obb['center'])
                scales.append(obb['scale'])
                rotations.append(obb['rotation'])
                class_idxs.append(cls_idx)
                instance_ids.append(obb.get('instance_id') if obb.get('instance_id') is not None else -1)

            sample['object_obb_center'] = torch.tensor(np.stack(centers, axis=0), dtype=torch.float32)
            sample['object_obb_scale'] = torch.tensor(np.stack(scales, axis=0), dtype=torch.float32)
            sample['object_obb_rotation'] = torch.tensor(np.stack(rotations, axis=0), dtype=torch.float32)
            sample['object_obb_class_idx'] = torch.tensor(class_idxs, dtype=torch.int64)
            sample['object_obb_instance_ids'] = torch.tensor(instance_ids, dtype=torch.int64)
            names_bytes = json.dumps(list(class_to_idx.keys())).encode("utf-8")
            sample['object_obb_class_names'] = _byte_tensor(names_bytes)

        if self.human_pose_steps:
            steps = 1
            if 'time' in sample:
                steps = int(sample['time'].shape[0])
            elif self.view_dim:
                steps = max(1, len(self.views) // int(self.view_dim))

            pose_steps = list(self.human_pose_steps)

            if len(pose_steps) < steps:
                pad_step = pose_steps[-1] if pose_steps else []
                pose_steps.extend([pad_step for _ in range(steps - len(pose_steps))])
            elif len(pose_steps) > steps:
                pose_steps = pose_steps[:steps]

            bone_count = len(self.human_bone_names)
            max_humans = 0
            for step in pose_steps:
                max_humans = max(max_humans, len(step))
                for pose in step:
                    pos = _as_numpy_array(pose["bone_positions"], np.float32, width=3)
                    rot = _as_numpy_array(pose["bone_rotations"], np.float32, width=4)
                    bone_count = max(bone_count, pos.shape[0], rot.shape[0])

            if max_humans > 0 and bone_count > 0:
                pose_positions = np.zeros((steps, max_humans, bone_count, 3), dtype=np.float32)
                pose_rotations = np.zeros((steps, max_humans, bone_count, 4), dtype=np.float32)

                for step_idx, step in enumerate(pose_steps):
                    for human_idx, pose in enumerate(step[:max_humans]):
                        pos = _as_numpy_array(pose["bone_positions"], np.float32, width=3)
                        rot = _as_numpy_array(pose["bone_rotations"], np.float32, width=4)
                        if pos.shape[0] < bone_count:
                            pad = np.zeros((bone_count - pos.shape[0], 3), dtype=np.float32)
                            pos = np.concatenate([pos, pad], axis=0)
                        if rot.shape[0] < bone_count:
                            pad = np.zeros((bone_count - rot.shape[0], 4), dtype=np.float32)
                            rot = np.concatenate([rot, pad], axis=0)
                        pose_positions[step_idx, human_idx, :, :] = pos
                        pose_rotations[step_idx, human_idx, :, :] = rot

                sample['human_pose_position'] = torch.tensor(pose_positions, dtype=torch.float32)
                sample['human_pose_rotation'] = torch.tensor(pose_rotations, dtype=torch.float32)

                if len(self.human_bone_names) > 0:
                    names_bytes = json.dumps(self.human_bone_names).encode("utf-8")
                    sample['human_pose_bone_names'] = _byte_tensor(names_bytes)
                if len(self.human_bone_parents) > 0:
                    sample['human_pose_bone_parents'] = torch.tensor(self.human_bone_parents, dtype=torch.int64)

        if color_encoding == "tonemapped_linear" and 'color' in sample:
            sample['color'] = rasters.linear_to_srgb(sample['color'], consume=True)
        normalize_keys = [] if color_encoding in ("tonemapped_linear", "srgb", "linear_hdr") else ['color']
        for key in normalize_keys:
            if key in sample:
                sample[key] = normalize_hdr_image_tonemap(sample[key])

        if any(name in sample for name in numeric_flow.NAMES):
            sample['flow_metadata'] = numeric_flow.metadata_tensor()
            numeric_flow.validate(sample)

        if 'intrinsics' in sample:
            mixed = bool((sample['lens_model'] != 0).any())
            sample['camera_calibration'] = numeric_calibration.metadata_tensor(mixed)
            if not mixed:
                sample.pop('lens_model', None)
                sample.pop('lens_parameters', None)
            numeric_calibration.validate(sample)
        if self.co_visibility_metadata is not None:
            sample["co_visibility_metadata"] = _byte_tensor(self.co_visibility_metadata.encode())
        numeric_cov.validate(sample)
        if mixed_sizes:
            frames = [native[i:i+self.view_dim] for i in range(0, len(native), self.view_dim)]
            if any(name in native[0] for name in numeric_flow.NAMES):
                sample["flow_metadata"] = numeric_flow.metadata_tensor()
            native_views.validate(frames, sample["image_size"], sample.get("co_visibility_metadata"), sample.get("flow_metadata"))
            sample["native_views"] = frames

        if self.sampling is not None:
            sample["capture_sampling"] = _byte_tensor(self.sampling.encode("utf-8"))
            rasters.validate_sampling(sample["capture_sampling"])
        if self.indoor_manifest is not None:
            sample['indoor_manifest'] = _byte_tensor(self.indoor_manifest.encode("utf-8"))
        if self.indoor_manifest is not None or color_encoding != "legacy":
            sample['color_encoding'] = torch.tensor(3 if color_encoding == "linear_hdr" else 2, dtype=torch.uint8)

        if self.indoor_render_metadata is not None:
            sample['indoor_render_metadata'] = _byte_tensor(self.indoor_render_metadata.encode("utf-8"))
        people = len(self.human_pose_steps[0]) if self.human_pose_steps else 0
        sample['human_count'] = torch.tensor(people, dtype=torch.int64)
        manifest_people = json.loads(self.indoor_manifest).get('humans', []) if self.indoor_manifest else []
        sample['human_instance_ids'] = torch.tensor(self.human_instance_ids if self.human_instance_ids is not None else ([p['id'] for p in manifest_people] if manifest_people else list(range(people))), dtype=torch.int64)
        sample['annotation_glass'] = torch.tensor({'surface': 0, 'through': 1}[self.annotation_glass], dtype=torch.uint8)
        sample['annotation_precision'] = torch.tensor({"float16_hdr": 0, "float32_geometry": 1}[self.annotation_precision], dtype=torch.uint8)

        self.views.clear()
        self.object_obbs.clear()
        self.human_poses.clear()
        self.human_pose_steps.clear()

        return sample


def decode_jpg_tensor(jpg_tensor: torch.Tensor) -> torch.Tensor:
    buffer = BytesIO(jpg_tensor.numpy().tobytes())
    img = Image.open(buffer).convert("RGB")
    return to_tensor(img).permute(1, 2, 0)

def crop(tensor, shape, channels_last=True):
    if channels_last:
        if tensor.ndim == 3:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.ndim == 4:
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.ndim == 5:
            tensor = tensor.permute(0, 1, 4, 2, 3)  # (B, V, C, H, W)
        elif tensor.ndim == 6:
            tensor = tensor.permute(0, 1, 2, 5, 3, 4)  # (B, T, V, C, H, W)
        else:
            raise ValueError(f"invalid number of dimensions: {tensor.ndim}")

    *_, H, W = tensor.shape
    h_out, w_out = shape

    row = (H - h_out) // 2
    col = (W - w_out) // 2

    tensor_cropped = tensor[..., row:row + h_out, col:col + w_out]

    if channels_last:
        if tensor.ndim == 3:
            tensor_cropped = tensor_cropped.permute(1, 2, 0)
        elif tensor.ndim == 4:
            tensor_cropped = tensor_cropped.permute(0, 2, 3, 1)
        elif tensor.ndim == 5:
            tensor_cropped = tensor_cropped.permute(0, 1, 3, 4, 2)
        elif tensor.ndim == 6:
            tensor_cropped = tensor_cropped.permute(0, 1, 2, 4, 5, 3)

    return tensor_cropped


def save_to_folders(dataset, output_dir: Path, n_workers: int = 1):
    """Write complete calibrated samples; NPZ geometric labels are lossless.

    Folders are published only after every requested plane and metadata is written.
    Existing sample folders are never overwritten.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    dataloader = export_loader(dataset, 1, n_workers)
    for idx, (sample,) in enumerate(dataloader):
        preview = partial(storage_rgb, encoding=sample.get("color_encoding", 0), jpeg=True)
        folders.publish(output_dir / f"{idx:06d}", sample, preview)


class FolderDataset(Dataset):
    """Read folder samples without inventing missing modalities or dropping image rows."""
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        for directory in self.output_dir.iterdir():
            if directory.is_dir() and directory.name.isdecimal() and not (directory / 'meta.safetensors').is_file():
                raise ValueError(f"incomplete indexed sample directory: {directory}")
        self.scene_dirs = sorted(
            (d for d in self.output_dir.iterdir() if d.is_dir()
             and not d.name.startswith('.') and (d / 'meta.safetensors').is_file()),
            key=sample_order,
        )

    def __len__(self):
        return len(self.scene_dirs)

    def __getitem__(self, idx):
        return folders.read(self.scene_dirs[idx])
