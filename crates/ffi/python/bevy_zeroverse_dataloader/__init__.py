from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from itertools import takewhile
import gc
import json
import math
import os
import shutil
import warnings
from pathlib import Path
from PIL import Image
import random
from typing import Any, Literal, Optional

import imageio
import numpy as np
from safetensors import safe_open
from safetensors.torch import load as load_bytes, load_file, save as serialize, save_file
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info, default_collate
from torchvision.io import decode_jpeg
import torchvision.transforms as transforms
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import save_image
from tqdm.auto import tqdm

import lz4.frame as lz4
import zstandard as zstd

import bevy_zeroverse_ffi
from . import flow as numeric_flow
from . import co_visibility as numeric_cov
from . import calibration as numeric_calibration
from . import native_views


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
    ragged_prefixes = ("ovoxel_", "object_obb_", "human_", "indoor_", "co_visibility_metadata")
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
        calibration = json.loads(rust_view.calibration) if getattr(rust_view, "calibration", None) else None
        width, height = calibration["image_size"] if calibration else (int(width), int(height))

        def reshape_data(data, dtype):
            return np.frombuffer(data, dtype=dtype).reshape(height, width, 4)

        if len(rust_view.color) != 0:
            color = reshape_data(rust_view.color, np.float32)
        else:
            color = None

        if len(rust_view.depth) != 0:
            depth = reshape_data(rust_view.depth, np.float32)
        else:
            depth = None

        if len(rust_view.normal) != 0:
            normal = reshape_data(rust_view.normal, np.float32)
        else:
            normal = None

        if len(rust_view.optical_flow) != 0 and not hasattr(rust_view, "motion_vectors"):
            raise ValueError("numeric flow requires the updated FFI; older optical_flow buffers contain a color visualization")
        if len(rust_view.optical_flow) != 0:
            optical_flow = reshape_data(rust_view.optical_flow, np.float32)
        else:
            optical_flow = None

        if len(rust_view.position) != 0:
            position = reshape_data(rust_view.position, np.float32)
        else:
            position = None

        world_from_view = np.array(rust_view.world_from_view)
        fovy = rust_view.fovy
        near = rust_view.near
        far = rust_view.far
        time = rust_view.time
        return cls(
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
            semantic=reshape_data(rust_view.semantic, np.float32) if getattr(rust_view, "semantic", b"") else None,
            motion_vectors=reshape_data(rust_view.motion_vectors, np.float32) if getattr(rust_view, "motion_vectors", b"") else None,
            co_visibility=reshape_data(rust_view.co_visibility, np.float32) if getattr(rust_view, "co_visibility", b"") else None,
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
            position_tensor = torch.tensor(self.position, dtype=torch.float32)
            batch['position'] = position_tensor[..., :3]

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
        if hasattr(rust_sample, "ovoxel") and rust_sample.ovoxel is not None:
            ov = rust_sample.ovoxel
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
        object_obbs = []
        if hasattr(rust_sample, "object_obbs"):
            for obb in rust_sample.object_obbs:
                object_obbs.append(
                    {
                        'center': np.array(obb.center, dtype=np.float32),
                        'scale': np.array(obb.scale, dtype=np.float32),
                        'rotation': np.array(obb.rotation, dtype=np.float32),
                        'class_name': obb.class_name,
                        'instance_id': getattr(obb, 'instance_id', None),
                    }
                )
        human_poses = []
        if hasattr(rust_sample, "human_poses"):
            for pose in rust_sample.human_poses:
                human_poses.append(
                    {
                        "bone_positions": np.array(pose.bone_positions, dtype=np.float32),
                        "bone_rotations": np.array(pose.bone_rotations, dtype=np.float32),
                    }
                )
        human_pose_steps = []
        if hasattr(rust_sample, "human_pose_steps"):
            for step in rust_sample.human_pose_steps:
                step_poses = []
                for pose in step:
                    step_poses.append(
                        {
                            "bone_positions": np.array(pose.bone_positions, dtype=np.float32),
                            "bone_rotations": np.array(pose.bone_rotations, dtype=np.float32),
                        }
                    )
                human_pose_steps.append(step_poses)
        human_bone_names = (
            list(getattr(rust_sample, "human_bone_names", []))
            if hasattr(rust_sample, "human_bone_names")
            else []
        )
        human_bone_parents = (
            list(getattr(rust_sample, "human_bone_parents", []))
            if hasattr(rust_sample, "human_bone_parents")
            else []
        )
        # drop rust_views to release lock earlier
        del rust_views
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
            human_instance_ids=getattr(rust_sample, "human_instance_ids", None),
            indoor_render_metadata=getattr(rust_sample, "indoor_render_metadata", None),
            co_visibility_metadata=getattr(rust_sample, "co_visibility_metadata", None),
        )

    def to_tensors(self, color_encoding=None):
        color_encoding = color_encoding or self.color_encoding
        sample = {}
        if len(self.views) == 0:
            print("empty views")
            return sample

        mixed_sizes = len({(v.width, v.height) for v in self.views}) > 1
        if mixed_sizes and any(view.calibration is None for view in self.views):
            raise ValueError("mixed camera formats require pixel-space calibration for every view")
        native = []
        for view in self.views:
            tensors = view.to_tensors()
            if mixed_sizes:
                planes = {key: tensors.pop(key) for key in list(tensors) if key in native_views.IMAGE_FIELDS}
                if color_encoding == "tonemapped_linear" and "color" in planes:
                    linear = planes["color"].clamp(0., 1.)
                    planes["color"] = torch.where(linear <= 0.0031308, linear*12.92, 1.055*linear.pow(1./2.4)-0.055)
                elif color_encoding == "legacy" and "color" in planes:
                    raise ValueError("mixed camera formats require an explicit RGB color encoding")
                native.append(planes)
            for key in tensors.keys():
                if key not in sample:
                    sample[key] = []
                sample[key].append(tensors[key])

        for key in sample:
            sample[key] = torch.stack(sample[key], dim=0)

            new_shape = (-1, self.view_dim, *sample[key].shape[1:])
            sample[key] = sample[key].reshape(new_shape)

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
            sample['object_obb_class_names'] = torch.tensor(list(names_bytes), dtype=torch.uint8)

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
                    sample['human_pose_bone_names'] = torch.tensor(list(names_bytes), dtype=torch.uint8)
                if len(self.human_bone_parents) > 0:
                    sample['human_pose_bone_parents'] = torch.tensor(self.human_bone_parents, dtype=torch.int64)

        if color_encoding == "tonemapped_linear" and 'color' in sample:
            linear = sample['color'].clamp(0.0, 1.0)
            sample['color'] = torch.where(
                linear <= 0.0031308, linear * 12.92,
                1.055 * torch.pow(linear, 1.0 / 2.4) - 0.055,
            )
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
            sample["co_visibility_metadata"] = torch.tensor(list(self.co_visibility_metadata.encode()), dtype=torch.uint8)
        numeric_cov.validate(sample)
        if mixed_sizes:
            frames = [native[i:i+self.view_dim] for i in range(0, len(native), self.view_dim)]
            if any(name in native[0] for name in numeric_flow.NAMES):
                sample["flow_metadata"] = numeric_flow.metadata_tensor()
            native_views.validate(frames, sample["image_size"], sample.get("co_visibility_metadata"), sample.get("flow_metadata"))
            sample["native_views"] = frames

        if self.indoor_manifest is not None:
            sample['indoor_manifest'] = torch.tensor(list(self.indoor_manifest.encode("utf-8")), dtype=torch.uint8)
        if self.indoor_manifest is not None or color_encoding != "legacy":
            sample['color_encoding'] = torch.tensor(3 if color_encoding == "linear_hdr" else 2, dtype=torch.uint8)

        if self.indoor_render_metadata is not None:
            sample['indoor_render_metadata'] = torch.tensor(list(self.indoor_render_metadata.encode("utf-8")), dtype=torch.uint8)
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


# TODO: add dataset seed parameter to config
class BevyZeroverseDataset(Dataset):
    render_mode_map = {
        'color': bevy_zeroverse_ffi.RenderMode.Color,
        'depth': bevy_zeroverse_ffi.RenderMode.Depth,
        'normal': bevy_zeroverse_ffi.RenderMode.Normal,
        'optical_flow': bevy_zeroverse_ffi.RenderMode.OpticalFlow,
        'motion_vectors': bevy_zeroverse_ffi.RenderMode.MotionVectors,
        'co_visibility': bevy_zeroverse_ffi.RenderMode.CoVisibility,
        'position': bevy_zeroverse_ffi.RenderMode.Position,
        'semantic': bevy_zeroverse_ffi.RenderMode.Semantic,
    }

    scene_map = {
        'cornell_cube': bevy_zeroverse_ffi.ZeroverseSceneType.CornellCube,
        'human': bevy_zeroverse_ffi.ZeroverseSceneType.Human,
        'object': bevy_zeroverse_ffi.ZeroverseSceneType.Object,
        'room': bevy_zeroverse_ffi.ZeroverseSceneType.Room,
        'semantic_room': bevy_zeroverse_ffi.ZeroverseSceneType.SemanticRoom,
        'procedural_indoor': bevy_zeroverse_ffi.ZeroverseSceneType.ProceduralIndoor,
    }

    ov_mode_map = {
        "disabled": bevy_zeroverse_ffi.OvoxelMode.Disabled,
        "cpu_async": bevy_zeroverse_ffi.OvoxelMode.CpuAsync,
        "gpu_compute": bevy_zeroverse_ffi.OvoxelMode.GpuCompute,
    }

    def __init__(
        self,
        editor,
        headless,
        num_cameras,
        width,
        height,
        num_samples,
        root_asset_folder=None,
        scene_type='object',
        max_camera_radius=0.0,
        playback_step=0.1,
        playback_steps=5,
        render_modes=['color'],
        rotation_augmentation=True,
        regenerate_scene_material_shuffle_period=256,
        cuboid_only=False,
        ovoxel_mode: str = "cpu_async",
        indoor_seed=None,
        indoor_layout="mixed",
        indoor_density=0.65,
        indoor_human_density=0.25,
        indoor_gi_rays=256,
        indoor_quality="auto",
        depth_format=None,
        indoor_camera=None,
    ):
        self.editor = editor
        self.headless = headless
        self.num_cameras = num_cameras
        self.width = width
        self.height = height
        self.num_samples = int(num_samples)
        self.initialized = False
        self.root_asset_folder = root_asset_folder
        self.scene_type = scene_type
        self.max_camera_radius = max_camera_radius
        self.playback_step = playback_step
        self.playback_steps = playback_steps
        self.render_modes = render_modes
        self.rotation_augmentation = rotation_augmentation
        self.regenerate_scene_material_shuffle_period = regenerate_scene_material_shuffle_period
        self.cuboid_only = cuboid_only
        self.ovoxel_mode = ovoxel_mode
        self.indoor_seed = indoor_seed
        self.indoor_camera = json.dumps(indoor_camera) if isinstance(indoor_camera, dict) else indoor_camera
        if self.indoor_camera is not None and scene_type != "procedural_indoor":
            raise ValueError("indoor_camera requires procedural_indoor")
        self.indoor_layout = indoor_layout
        self.indoor_density = indoor_density
        self.indoor_human_density = indoor_human_density
        self.indoor_gi_rays = indoor_gi_rays
        self.indoor_quality = indoor_quality
        if indoor_quality not in {"auto", "portable"}:
            raise ValueError("indoor_quality must be auto or portable")
        self.depth_format = depth_format or ("linear" if scene_type == "procedural_indoor" else "normalized")
        if not render_modes or any(mode not in self.render_mode_map for mode in render_modes):
            raise ValueError("render_modes must contain supported capture modes")
        if "co_visibility" in render_modes and not 1 <= num_cameras <= 16:
            raise ValueError("co_visibility requires 1..16 capture cameras")
        if width <= 0 or height <= 0 or int(width) != width or int(height) != height:
            raise ValueError("width and height must be positive integers")
        if playback_steps < 1 or not math.isfinite(playback_step) or playback_step < 0 or playback_step * (playback_steps - 1) > 1:
            raise ValueError("playback progress must be finite and remain in [0, 1]")
        if scene_type == "procedural_indoor":
            if indoor_seed is None:
                # Chosen in the parent before DataLoader forks/spawns; every worker receives the same base.
                import secrets
                self.indoor_seed = secrets.randbits(64)
            if not isinstance(self.indoor_seed, int) or not 0 <= self.indoor_seed < (1 << 64):
                raise ValueError("indoor_seed must be a uint64")
            if indoor_layout not in {"mixed", "conference", "open_office", "lounge", "training"}:
                raise ValueError("unsupported indoor_layout")
            if not math.isfinite(indoor_density) or not 0 <= indoor_density <= 1:
                raise ValueError("indoor_density must be finite and in [0, 1]")
            if not math.isfinite(indoor_human_density) or not 0 <= indoor_human_density <= 1:
                raise ValueError("indoor_human_density must be finite and in [0, 1]")
            if not isinstance(indoor_gi_rays, int) or not 64 <= indoor_gi_rays <= 16384:
                raise ValueError("indoor_gi_rays must be an integer in [64, 16384]")
            if not 1 <= num_cameras <= 256:
                raise ValueError("procedural_indoor requires 1 to 256 cameras")

    def initialize(self):
        config = bevy_zeroverse_ffi.BevyZeroverseConfig()
        config.editor = self.editor
        config.headless = self.headless
        config.image_copiers = True
        config.num_cameras = self.num_cameras
        config.width = self.width
        config.height = self.height
        config.scene_type = BevyZeroverseDataset.scene_map[self.scene_type]
        config.indoor_seed = self.indoor_seed
        config.indoor_camera = self.indoor_camera
        config.indoor_layout = {
            "mixed": bevy_zeroverse_ffi.IndoorLayout.Mixed,
            "conference": bevy_zeroverse_ffi.IndoorLayout.Conference,
            "open_office": bevy_zeroverse_ffi.IndoorLayout.OpenOffice,
            "lounge": bevy_zeroverse_ffi.IndoorLayout.Lounge,
            "training": bevy_zeroverse_ffi.IndoorLayout.Training,
        }[self.indoor_layout]
        config.indoor_density = self.indoor_density
        config.indoor_human_density = self.indoor_human_density
        config.indoor_gi_rays = self.indoor_gi_rays
        config.indoor_quality = {
            "auto": bevy_zeroverse_ffi.IndoorQuality.Auto,
            "portable": bevy_zeroverse_ffi.IndoorQuality.Portable,
        }[self.indoor_quality]
        config.depth_format = {
            "linear": bevy_zeroverse_ffi.DepthFormat.Linear,
            "normalized": bevy_zeroverse_ffi.DepthFormat.Normalized,
            "colorized": bevy_zeroverse_ffi.DepthFormat.Colorized,
            "turbo": bevy_zeroverse_ffi.DepthFormat.Turbo,
        }[self.depth_format]
        config.playback_mode = bevy_zeroverse_ffi.PlaybackMode.Still
        config.max_camera_radius = self.max_camera_radius
        config.regenerate_scene_material_shuffle_period = self.regenerate_scene_material_shuffle_period
        config.playback_step = self.playback_step
        config.playback_steps = self.playback_steps
        config.render_modes = [BevyZeroverseDataset.render_mode_map[mode] for mode in self.render_modes]
        config.render_mode = config.render_modes[0]
        config.rotation_augmentation = self.rotation_augmentation
        config.cuboid_only = self.cuboid_only
        config.ovoxel_mode = BevyZeroverseDataset.ov_mode_map[self.ovoxel_mode]
        bevy_zeroverse_ffi.initialize(
            config,
            self.root_asset_folder,
        )
        self.initialized = True

    def __len__(self):
        return self.num_samples

    def __getstate__(self):
        state = self.__dict__.copy()
        state['initialized'] = False
        return state

    def __getitem__(self, idx):
        if not isinstance(idx, int) or not 0 <= idx < self.num_samples:
            raise IndexError(idx)
        if not self.initialized:
            self.initialize()

        requested_seed = ((self.indoor_seed + idx) % (1 << 64)) if self.scene_type == "procedural_indoor" else None
        rust_sample = bevy_zeroverse_ffi.next(indoor_seed=requested_seed)
        sample = Sample.from_rust(rust_sample, self.width, self.height)
        if requested_seed is not None and (sample.indoor_manifest is None or json.loads(sample.indoor_manifest)["seed"] != requested_seed):
            raise RuntimeError("capture seed does not match the requested dataset index")
        del rust_sample
        return sample.to_tensors()


def _compress(data: bytes, codec: str, level: int = 0) -> bytes:
    if codec == "lz4":
        return lz4.compress(data, compression_level=level)
    if codec == "zstd":
        c = zstd.ZstdCompressor(level=level)
        return c.compress(data)
    return data


class ChunkDataError(RuntimeError):
    def __init__(self, path: Path, message: str):
        super().__init__(f"{path}: {message}")
        self.path = path


def _warn_chunk_error(path: Path, exc: Exception, context: str) -> None:
    warnings.warn(
        f"skipping chunk {path} while {context}: {exc}",
        RuntimeWarning,
    )


def _decompress_bytes(path: Path) -> bytes:
    try:
        raw = path.read_bytes()
    except Exception as exc:
        raise ChunkDataError(path, f"failed to read chunk bytes ({exc})") from exc

    if not raw:
        raise ChunkDataError(path, "chunk file is empty")

    if path.suffix == ".lz4":
        try:
            decompressed = lz4.decompress(raw)
        except Exception as exc:
            raise ChunkDataError(path, f"failed to decompress lz4 ({exc})") from exc
        if not decompressed:
            raise ChunkDataError(path, "lz4 decompressed to empty payload")
        return decompressed
    if path.suffix == ".zst":
        try:
            d = zstd.ZstdDecompressor()
            decompressed = d.decompress(raw)
        except Exception as exc:
            raise ChunkDataError(path, f"failed to decompress zstd ({exc})") from exc
        if not decompressed:
            raise ChunkDataError(path, "zstd decompressed to empty payload")
        return decompressed
    return raw


def decode_jpg_tensor(jpg_tensor: torch.Tensor) -> torch.Tensor:
    buffer = BytesIO(jpg_tensor.numpy().tobytes())
    img = Image.open(buffer).convert("RGB")
    return to_tensor(img).permute(1, 2, 0)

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
    color = torch.nan_to_num(color, nan=0.0, posinf=1.0, neginf=0.0)
    return color.clamp_(0.0, 1.0)


def storage_rgb(tensor, encoding, *, jpeg):
    if int(encoding) != 3:
        return normalize_color_float01(tensor) if not jpeg else tensor
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError("Linear HDR RGB must be finite floating-point data")
    if not jpeg:
        return tensor.to(torch.float32)
    linear = tensor.clamp(0, 1)
    return torch.where(linear <= 0.0031308, linear * 12.92,
                       1.055 * linear.pow(1 / 2.4) - 0.055)


def numeric_prefix(s: str) -> int | None:
    digits = ''.join(takewhile(str.isdigit, s))
    return int(digits) if digits else None

def chunk_and_save(
    dataset,
    output_dir: Path,
    bytes_per_chunk: Optional[int] = int(256 * 1024 * 1024),
    samples_per_chunk: Optional[int] = None,
    n_workers: int = 0,
    jpg_quality: int = 75,
    color_codec: Literal["jpeg", "raw"] = "jpeg",
    compression: Optional[Literal["lz4", "zstd"]] = "lz4",
    full_size_only: bool = False,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
    persistent_workers: bool = True,
    memory_cleanup: bool = False,
    append: bool = False,
):
    """Save samples to chunk files, optionally batching by size or sample count."""

    output_dir.mkdir(exist_ok=True, parents=True)
    if color_codec not in {"jpeg", "raw", "jpg"}:
        raise ValueError(f"color_codec must be 'jpeg' or 'raw', got {color_codec!r}")
    if color_codec == "jpg":
        color_codec = "jpeg"

    cache_file = output_dir / "chunk_sizes_cache.json"
    if cache_file.exists():
        os.remove(cache_file)

    existing_chunks = sorted(output_dir.glob("*.safetensors*"))
    if existing_chunks:
        if not append:
            raise ValueError("output already contains chunks; use a new directory, or append=True with a dataset containing only additional samples")
        latest_chunk = existing_chunks[-1]
        chunk_index = numeric_prefix(latest_chunk.stem) + 1
    else:
        chunk_index = 0

    chunk_size = 0
    chunk: list[dict[str, torch.Tensor]] = []
    chunk_file_paths = list(existing_chunks)

    total_chunks = len(dataset)
    if samples_per_chunk is not None and samples_per_chunk > 0:
        total_chunks = max(1, len(dataset) // samples_per_chunk)


    def save_chunk_sync(
        chunk_samples: list[dict[str, torch.Tensor]],
        chunk_idx: int,
    ) -> Path:
        key = f"{chunk_idx:0>6}"
        estimate_mb = sum(map(native_views.byte_count, chunk_samples)) / 1e6
        print(f"saving chunk {key} of {total_chunks} ({estimate_mb:.2f} MB).")
        base_name = f"{key}.safetensors"

        # Pose-bearing and empty scenes must retain the same batch dimension.
        # Missing poses have zero people, never omitted rows in a mixed chunk.
        chunk_samples = [dict(sample) for sample in native_views.native_batch(chunk_samples)]
        membership = ["co_visibility" in sample for sample in chunk_samples]
        if any(membership) and not all(membership):
            raise ValueError("co-visibility must be present for every sample in a chunk")
        # OBB class IDs are local to each source sample; remap them to a shared
        # chunk dictionary before padding/stacking, preserving class identity.
        class_names = []
        for sample in chunk_samples:
            if 'object_obb_class_names' in sample:
                names = json.loads(bytes(sample['object_obb_class_names'].tolist()))
                remap = []
                for name in names:
                    if name not in class_names:
                        class_names.append(name)
                    remap.append(class_names.index(name))
                indices = sample['object_obb_class_idx']
                sample['object_obb_class_idx'] = torch.tensor([remap[i] if i >= 0 else -1 for i in indices.tolist()], dtype=torch.int64)
        if class_names:
            names_tensor = torch.tensor(list(json.dumps(class_names).encode()), dtype=torch.uint8)
            for sample in chunk_samples:
                sample['object_obb_class_names'] = names_tensor
                for name, width in [('object_obb_center', 3), ('object_obb_scale', 3), ('object_obb_rotation', 4)]:
                    sample.setdefault(name, torch.empty((0, width), dtype=torch.float32))
                sample.setdefault('object_obb_class_idx', torch.empty(0, dtype=torch.int64))
                sample.setdefault('object_obb_instance_ids', torch.full((sample['object_obb_class_idx'].numel(),), -1, dtype=torch.int64))
        pose_reference = next((sample for sample in chunk_samples if 'human_pose_position' in sample), None)
        if pose_reference is not None:
            for sample in chunk_samples:
                if 'human_pose_position' not in sample:
                    for name in ('human_pose_position', 'human_pose_rotation'):
                        reference = pose_reference[name]
                        sample[name] = torch.zeros((reference.shape[0], 0, *reference.shape[2:]), dtype=reference.dtype)
                for name in ('human_pose_bone_names', 'human_pose_bone_parents'):
                    if name in pose_reference:
                        sample[name] = pose_reference[name]
        batch: dict[str, Any] = {}
        offset = 0
        has_ovoxel = any(any(key.startswith("ovoxel_") for key in sample.keys()) for sample in chunk_samples)
        max_obbs = 0
        for sample in chunk_samples:
            center = sample.get("object_obb_center")
            if center is not None:
                max_obbs = max(max_obbs, int(center.shape[0]))
        max_humans = 0
        for sample in chunk_samples:
            pose = sample.get("human_pose_position")
            if pose is not None:
                if pose.dim() >= 4:
                    max_humans = max(max_humans, int(pose.shape[1]))
                else:
                    max_humans = max(max_humans, int(pose.shape[0]))

        ov_coords: list[torch.Tensor] = []
        ov_dual: list[torch.Tensor] = []
        ov_intersected: list[torch.Tensor] = []
        ov_base: list[torch.Tensor] = []
        ov_semantic: list[torch.Tensor] = []
        ov_offsets: list[torch.Tensor] = []
        ov_resolutions: list[torch.Tensor] = []
        ov_aabb: list[torch.Tensor] = []
        ov_label_offsets: list[torch.Tensor] = []
        ov_label_blob: bytearray = bytearray()
        ov_cursor = 0
        obb_class_names_tensor: torch.Tensor | None = None
        human_bone_names_tensor: torch.Tensor | None = None
        human_bone_parents_tensor: torch.Tensor | None = None

        def pad_obb_tensor(tensor: torch.Tensor, target: int, fill: float | int = 0) -> torch.Tensor:
            if target <= 0:
                return tensor.new_zeros((0, *tensor.shape[1:]), dtype=tensor.dtype)
            if tensor.shape[0] == target:
                return tensor
            pad_shape = (target - tensor.shape[0], *tensor.shape[1:])
            pad = torch.full(pad_shape, fill, dtype=tensor.dtype, device=tensor.device)
            return torch.cat([tensor, pad], dim=0)

        def pad_pose_tensor(tensor: torch.Tensor, target: int) -> torch.Tensor:
            if target <= 0:
                if tensor.dim() >= 4:
                    return tensor.new_zeros((tensor.shape[0], 0, *tensor.shape[2:]), dtype=tensor.dtype)
                return tensor.new_zeros((0, *tensor.shape[1:]), dtype=tensor.dtype)
            if tensor.dim() >= 4:
                if tensor.shape[1] == target:
                    return tensor
                pad_shape = (tensor.shape[0], target - tensor.shape[1], *tensor.shape[2:])
                pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                return torch.cat([tensor, pad], dim=1)
            if tensor.shape[0] == target:
                return tensor
            pad_shape = (target - tensor.shape[0], *tensor.shape[1:])
            pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
            return torch.cat([tensor, pad], dim=0)

        # Lift all calibrated views in a mixed chunk to the same v2 tensor
        # contract; pinhole entries retain zero angular coefficients.
        mixed_lenses = any('lens_model' in sample for sample in chunk_samples)
        if mixed_lenses:
            for sample in chunk_samples:
                if 'intrinsics' not in sample:
                    raise ValueError('cannot mix calibrated and legacy views')
                prefix = sample['fovy'].shape[:-1]
                sample.setdefault('lens_model', torch.zeros((*prefix, 1), dtype=torch.uint8))
                sample.setdefault('lens_parameters', torch.zeros((*prefix, 5), dtype=torch.float32))
                sample['camera_calibration'] = numeric_calibration.metadata_tensor(True)

        for sample_index, sample in enumerate(chunk_samples):
            numeric_flow.validate(sample)
            numeric_cov.validate(sample)
            numeric_calibration.validate(sample)
            for field in (*numeric_flow.NAMES, "co_visibility"):
                if field in sample:
                    batch.setdefault("color_shape", torch.tensor([len(chunk_samples), *sample[field].shape[:-1], 3], dtype=torch.int64))
            encoding = sample.get("color_encoding", 0)
            for name, tensor in sample.items():
                if name == "color_encoding" and int(encoding) == 3 and color_codec != "raw":
                    tensor = torch.full_like(tensor, 2)
                if name == "native_views":
                    def encode_color(plane):
                        rgb = storage_rgb(plane, encoding, jpeg=color_codec == "jpeg")
                        return encode_tensor_to_jpg(rgb, quality=jpg_quality) if color_codec == "jpeg" else rgb
                    native_views.encode_chunk_room(batch, sample, sample_index, len(chunk_samples), color_codec, encode_color)
                    continue
                if name == "flow_metadata" and "native_views" in sample:
                    name = "native_flow_metadata"
                if name in {"indoor_manifest", "indoor_render_metadata", "co_visibility_metadata"}:
                    batch[f"{name}_{sample_index}"] = tensor.cpu().contiguous()
                elif name in {"flow_metadata", "native_flow_metadata", "camera_calibration"}:
                    if name in batch and not torch.equal(batch[name], tensor.cpu()):
                        raise ValueError(f"{name} conventions differ within a chunk")
                    batch[name] = tensor.cpu().contiguous()
                elif name == "color":
                    if color_codec == "raw":
                        batch.setdefault("color_shape", torch.tensor([len(chunk_samples), *tensor.shape], dtype=torch.int64))
                        batch.setdefault(name, []).append(storage_rgb(tensor, encoding, jpeg=False).cpu())
                        continue
                    T, V, H, W, C = tensor.shape
                    flat_views = storage_rgb(tensor, encoding, jpeg=True).view(-1, H, W, C)
                    for idx, view in enumerate(flat_views):
                        view_jpg = encode_tensor_to_jpg(view, quality=jpg_quality)
                        batch[f"{name}_jpg_{offset + idx}"] = view_jpg

                    if f"{name}_shape" not in batch:
                        batch[f"{name}_shape"] = torch.tensor([len(chunk_samples), T, V, H, W, C])
                    offset += flat_views.shape[0]
                elif name.startswith("object_obb_"):
                    if max_obbs == 0:
                        continue
                    if name == "object_obb_class_names":
                        if obb_class_names_tensor is None:
                            obb_class_names_tensor = tensor.cpu()
                        continue
                    tensor = tensor.cpu()
                    fill = -1 if name in {"object_obb_class_idx", "object_obb_instance_ids"} else 0
                    padded = pad_obb_tensor(tensor, max_obbs, fill=fill)
                    batch.setdefault(name, []).append(padded)
                    continue
                elif name == "human_instance_ids":
                    padded = torch.full((max_humans,), -1, dtype=torch.int64)
                    padded[:tensor.numel()] = tensor.cpu()
                    batch.setdefault(name, []).append(padded)
                    continue
                elif name.startswith("human_pose_"):
                    if max_humans == 0:
                        continue
                    if name == "human_pose_bone_names":
                        if human_bone_names_tensor is None:
                            human_bone_names_tensor = tensor.cpu()
                        continue
                    if name == "human_pose_bone_parents":
                        if human_bone_parents_tensor is None:
                            human_bone_parents_tensor = tensor.cpu()
                        continue
                    tensor = tensor.cpu()
                    padded = pad_pose_tensor(tensor, max_humans)
                    batch.setdefault(name, []).append(padded)
                    continue
                elif name.startswith("ovoxel_"):
                    continue
                else:
                    batch.setdefault(name, []).append(tensor)

            if has_ovoxel:
                coords = sample.get("ovoxel_coords")
                coords = coords.reshape(-1, 3).cpu() if coords is not None else None
                num_vox = int(coords.shape[0]) if coords is not None else 0
                ov_offsets.append(torch.tensor([ov_cursor, num_vox], dtype=torch.int64))
                ov_cursor += num_vox

                if coords is not None and num_vox > 0:
                    ov_coords.append(coords)
                    dual = sample.get("ovoxel_dual_vertices")
                    if dual is not None:
                        ov_dual.append(dual.reshape(num_vox, 3).cpu())
                    intersect = sample.get("ovoxel_intersected")
                    if intersect is not None:
                        ov_intersected.append(intersect.reshape(-1).cpu())
                    base = sample.get("ovoxel_base_color")
                    if base is not None:
                        ov_base.append(base.reshape(num_vox, 4).cpu())
                    semantic = sample.get("ovoxel_semantic")
                    if semantic is not None:
                        ov_semantic.append(semantic.reshape(-1).cpu())

                res = sample.get("ovoxel_resolution")
                res_tensor = res.reshape(-1)[0].cpu() if res is not None else torch.tensor(0, dtype=torch.int32)
                ov_resolutions.append(res_tensor)

                aabb = sample.get("ovoxel_aabb")
                aabb_tensor = aabb.reshape(1, 2, 3).cpu() if aabb is not None else torch.zeros((1, 2, 3), dtype=torch.float32)
                ov_aabb.append(aabb_tensor)

                labels = sample.get("ovoxel_semantic_labels")
                labels_tensor = labels.reshape(-1).to(torch.uint8).cpu() if labels is not None else None
                label_len = int(labels_tensor.numel()) if labels_tensor is not None else 0
                ov_label_offsets.append(torch.tensor([len(ov_label_blob), label_len], dtype=torch.int64))
                if labels_tensor is not None and label_len > 0:
                    ov_label_blob.extend(labels_tensor.numpy().tobytes())

        if has_ovoxel:
            batch["ovoxel_offsets"] = torch.stack(ov_offsets, dim=0)
            batch["ovoxel_resolution"] = torch.stack(ov_resolutions, dim=0)
            batch["ovoxel_aabb"] = torch.cat(ov_aabb, dim=0)
            batch["ovoxel_semantic_label_offsets"] = torch.stack(ov_label_offsets, dim=0)
            batch["ovoxel_semantic_labels"] = (
                torch.tensor(list(ov_label_blob), dtype=torch.uint8)
                if len(ov_label_blob) > 0
                else torch.zeros((0,), dtype=torch.uint8)
            )
            if len(ov_coords) > 0:
                batch["ovoxel_coords"] = torch.cat(ov_coords, dim=0)
            if len(ov_dual) > 0:
                batch["ovoxel_dual_vertices"] = torch.cat(ov_dual, dim=0)
            if len(ov_intersected) > 0:
                batch["ovoxel_intersected"] = torch.cat(ov_intersected, dim=0)
            if len(ov_base) > 0:
                batch["ovoxel_base_color"] = torch.cat(ov_base, dim=0)
            if len(ov_semantic) > 0:
                batch["ovoxel_semantic"] = torch.cat(ov_semantic, dim=0)
        if max_obbs > 0 and obb_class_names_tensor is not None:
            batch["object_obb_class_names"] = obb_class_names_tensor
        if max_humans > 0 and human_bone_names_tensor is not None:
            batch["human_pose_bone_names"] = human_bone_names_tensor
        if max_humans > 0 and human_bone_parents_tensor is not None:
            batch["human_pose_bone_parents"] = human_bone_parents_tensor

        flat_tensors: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, list):
                flat_tensors[key] = torch.stack(value, dim=0)
            else:
                flat_tensors[key] = value

        if compression is None:
            final_path = output_dir / base_name
            encoded = serialize(flat_tensors)
        else:
            blob = serialize(flat_tensors)
            encoded = _compress(blob, compression)
            ext = ".lz4" if compression == "lz4" else ".zst"
            final_path = output_dir / (base_name + ext)
        temporary = final_path.with_name(f".{final_path.name}.tmp.{os.getpid()}")
        try:
            with temporary.open('xb') as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, final_path)  # Atomic, refuses overwriting an existing chunk.
        finally:
            temporary.unlink(missing_ok=True)

        if memory_cleanup:
            torch.cuda.empty_cache()
            gc.collect()
        return final_path

    max_save_workers = min(max(1, (os.cpu_count() or 4) // 2), 8)
    pending: list[Any] = []

    dl_bs = samples_per_chunk if samples_per_chunk else 1
    dataloader_kwargs = dict(
        batch_size=dl_bs,
        num_workers=n_workers,
        shuffle=False,
        pin_memory=pin_memory,
        collate_fn=_chunk_collate,
    )
    if n_workers > 0:
        dataloader_kwargs["prefetch_factor"] = max(1, prefetch_factor)
        dataloader_kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **dataloader_kwargs)
    pbar = tqdm(total=len(dataset), unit="sample", desc="processing", smoothing=0.99)

    with ThreadPoolExecutor(max_workers=max_save_workers) as executor:
        for idx, batch in enumerate(dataloader):
            first_val = next(iter(batch.values()))
            bsz = len(first_val) if isinstance(first_val, list) else first_val.shape[0]
            pbar.update(bsz)
            for i in range(bsz):
                sample = {
                    name: (tensor[i] if not isinstance(tensor, list) else tensor[i])
                    for name, tensor in batch.items() if tensor[i] is not None
                }
                sample_size = native_views.byte_count(sample)
                chunk.append(sample)
                chunk_size += sample_size

                flush_by_samples = samples_per_chunk and len(chunk) >= samples_per_chunk
                flush_by_bytes = not samples_per_chunk and chunk_size >= bytes_per_chunk

                if flush_by_samples or flush_by_bytes:
                    chunk_copy = chunk
                    current_index = chunk_index
                    future = executor.submit(save_chunk_sync, chunk_copy, current_index)
                    pending.append(future)
                    if len(pending) >= max_save_workers * 2:
                        chunk_file_paths.append(pending.pop(0).result())
                    chunk = []
                    chunk_size = 0
                    chunk_index += 1

            pbar.set_postfix(chunk_mb=f"{chunk_size/1e6:,.1f}", idx=idx)

        if chunk_size > 0 and not full_size_only:
            chunk_copy = chunk
            current_index = chunk_index
            future = executor.submit(save_chunk_sync, chunk_copy, current_index)
            pending.append(future)
            chunk = []
            chunk_index += 1

        for future in pending:
            final_path = future.result()
            chunk_file_paths.append(final_path)

    return chunk_file_paths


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


# TODO: support optional compression of chunks
def load_chunk(
    path: Path,
    *,
    jpeg_device: Optional[str] = None,
    keep_jpeg_on_device: bool = False,
):
    raw = _decompress_bytes(path)
    meta = {}
    try:
        with safe_open(BytesIO(raw), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
    except Exception:
        meta = {}
    try:
        tensors = load_bytes(raw)
    except Exception as exc:
        raise ChunkDataError(path, f"failed to load safetensors ({exc})") from exc
    batch = {}

    try:
        jpeg_groups = {}
        for key in tensors:
            if '_jpg_' in key:
                parent, idx = key.rsplit('_jpg_', 1)
                jpeg_groups.setdefault(parent, []).append((int(idx), tensors[key]))

        for parent, indexed_jpegs in jpeg_groups.items():
            indexed_jpegs.sort()
            shape = tensors[f'{parent}_shape'].tolist()
            images_count = shape[0] * shape[1] * shape[2]

            jpeg_data = [data for _, data in indexed_jpegs[:images_count]]
            if jpeg_device is None:
                jpeg_device = 'cuda' if torch.cuda.is_available() else 'cpu'
            decoded_images = decode_jpeg(
                jpeg_data,
                device=jpeg_device,
                mode='RGB',
            )
            target_device = jpeg_device if keep_jpeg_on_device else 'cpu'
            decoded_images = [
                img.to(target_device).float().div(255.0).permute(1, 2, 0) for img in decoded_images
            ]

            height = min(img.shape[0] for img in decoded_images)
            width = min(img.shape[1] for img in decoded_images)
            perform_crop = any(img.shape[0] != height or img.shape[1] != width for img in decoded_images)

            if perform_crop:
                if 'intrinsics' in tensors:
                    raise ValueError('calibrated captures cannot be silently cropped')
                decoded_images = [
                    crop(img, (height, width)) for img in decoded_images
                ]

            shape[3] = height
            shape[4] = width

            batch[parent] = torch.stack(decoded_images).reshape(shape)

        for key, tensor in tensors.items():
            if '_jpg_' not in key and '_shape' not in key and not key.startswith(('native_', 'indoor_manifest_', 'indoor_render_metadata_', 'co_visibility_metadata_')):
                batch[key] = tensor

        if "native_camera_shape_v1" in tensors:
            batch["native_views"] = native_views.read_chunk(tensors, jpeg_device, keep_jpeg_on_device)
            if "native_flow_metadata" in tensors:
                batch["flow_metadata"] = tensors["native_flow_metadata"]
        numeric_flow.validate(batch)
        numeric_calibration.validate(batch)
        for name in ('indoor_manifest', 'indoor_render_metadata', 'co_visibility_metadata'):
            prefix = name + '_'
            manifests = {int(key.removeprefix(prefix)): value for key, value in tensors.items() if key.startswith(prefix)}
            if manifests:
                count = int(tensors['color_shape'][0]) if 'color_shape' in tensors else int(tensors['near'].shape[0])
                if min(manifests) < 0 or max(manifests) >= count:
                    raise ValueError(f'{name} index is outside the chunk')
                batch[name] = [manifests.get(i, torch.empty(0, dtype=torch.uint8)) for i in range(count)]

        numeric_cov.validate(batch)

        if "object_obb_class_names" in meta:
            try:
                names_bytes = meta["object_obb_class_names"].encode("utf-8")
                batch["object_obb_class_names"] = torch.tensor(list(names_bytes), dtype=torch.uint8)
            except Exception:
                pass
        elif "object_obb_class_names" in tensors:
            batch["object_obb_class_names"] = tensors["object_obb_class_names"]

        # Optional batched O-Voxel tensors (parity with Rust generator).
        if "ovoxel_coords" in tensors:
            batch["ovoxel_coords"] = tensors["ovoxel_coords"]
            if "ovoxel_dual_vertices" in tensors:
                batch["ovoxel_dual_vertices"] = tensors["ovoxel_dual_vertices"]
            if "ovoxel_intersected" in tensors:
                batch["ovoxel_intersected"] = tensors["ovoxel_intersected"]
            if "ovoxel_base_color" in tensors:
                batch["ovoxel_base_color"] = tensors["ovoxel_base_color"]
            if "ovoxel_semantic" in tensors:
                batch["ovoxel_semantic"] = tensors["ovoxel_semantic"]
            if "ovoxel_offsets" in tensors:
                batch["ovoxel_offsets"] = tensors["ovoxel_offsets"]
            if "ovoxel_resolution" in tensors:
                batch["ovoxel_resolution"] = tensors["ovoxel_resolution"]
            if "ovoxel_aabb" in tensors:
                batch["ovoxel_aabb"] = tensors["ovoxel_aabb"]
            if "ovoxel_semantic_labels" in tensors:
                batch["ovoxel_semantic_labels"] = tensors["ovoxel_semantic_labels"]
            if "ovoxel_semantic_label_offsets" in tensors:
                batch["ovoxel_semantic_label_offsets"] = tensors["ovoxel_semantic_label_offsets"]

        return batch
    except Exception as exc:
        if isinstance(exc, ChunkDataError):
            raise
        raise ChunkDataError(path, f"failed to decode chunk ({exc})") from exc


def load_single_sample(
    chunk_path: Path,
    sample_idx: int,
):
    chunk = load_chunk(chunk_path)
    meta_keys = {
        "camera_calibration",
        "flow_metadata",
        "object_obb_class_names",
        "human_pose_bone_names",
        "human_pose_bone_parents",
    }
    sample = {
        k: v[sample_idx]
        for k, v in chunk.items()
        if k not in meta_keys
    }
    for key in meta_keys:
        if key in chunk:
            sample[key] = chunk[key]
    sample['_chunk_path'] = str(chunk_path)
    sample['_sample_idx'] = sample_idx
    return sample


def get_chunk_sample_count(path: Path, *, strict: bool = False) -> int:
    try:
        if path.suffix in {".lz4", ".zst"}:
            tensors = load_bytes(_decompress_bytes(path))
        else:
            if path.stat().st_size == 0:
                raise ChunkDataError(path, "chunk file is empty")
            tensors = load_file(str(path))

        if "color_shape" in tensors:
            return int(tensors["color_shape"][0].item())
        if "near" in tensors:
            return int(tensors["near"].shape[0])

        raise ChunkDataError(path, "no shape key found in chunk file")
    except Exception as exc:
        if strict:
            raise
        _warn_chunk_error(path, exc, "reading sample count")
        return 0



class ChunkedIteratorDataset(IterableDataset):
    def __init__(
        self,
        output_dir: Path,
        shuffle: bool = False,
        prefetch_chunks: int = 1,
        load_chunk_fn=None,
        cache_dir: Optional[Path] = None,
        jpeg_device: Optional[str] = None,
        keep_jpeg_on_device: bool = False,
        skip_corrupt_chunks: bool = False,
    ):
        self.output_dir = Path(output_dir)
        self.shuffle = shuffle
        self.prefetch_chunks = max(0, int(prefetch_chunks))
        self.skip_corrupt_chunks = skip_corrupt_chunks
        if load_chunk_fn is None:
            self._load_chunk_fn = partial(
                load_chunk,
                jpeg_device=jpeg_device,
                keep_jpeg_on_device=keep_jpeg_on_device,
            )
        else:
            self._load_chunk_fn = load_chunk_fn
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.cache_file = self.output_dir / "chunk_sizes_cache.json"

        self.chunk_files: list[Path] = []
        self.chunk_sizes: list[int] = []
        self.total_samples: int = 0
        self._bad_chunk_indices: set[int] = set()

        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r") as f:
                    cache = json.load(f)

                self.chunk_files = [Path(p) for p in cache.get("files", [])]
                self.chunk_sizes = [max(0, int(s)) for s in cache.get("chunk_sizes", [])]

                if (
                    not self.chunk_files
                    or not self.chunk_sizes
                    or len(self.chunk_files) != len(self.chunk_sizes)
                    or any(not p.exists() for p in self.chunk_files)
                    or self.chunk_files != sorted(self.output_dir.glob("*.safetensors*"))
                    or cache.get("fingerprints") != [[p.stat().st_size, p.stat().st_mtime_ns] for p in self.chunk_files]
                    or (not self.skip_corrupt_chunks and any(size <= 0 for size in self.chunk_sizes))
                ):
                    self._refresh_cache()
                else:
                    self.total_samples = sum(s for s in self.chunk_sizes if s > 0)
            except Exception:
                self._refresh_cache()
        else:
            self._refresh_cache()


    def _resolve_cached_path(self, chunk_path: Path) -> Path:
        if self.cache_dir is None:
            return chunk_path

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached_path = self.cache_dir / chunk_path.name

        if cached_path.exists():
            try:
                if cached_path.stat().st_size == chunk_path.stat().st_size:
                    return cached_path
            except OSError:
                pass

        tmp_path = cached_path.with_suffix(cached_path.suffix + f".tmp.{os.getpid()}")
        try:
            shutil.copy2(chunk_path, tmp_path)
            os.replace(tmp_path, cached_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return cached_path


    def _load_chunk(self, chunk_path: Path):
        target_path = self._resolve_cached_path(chunk_path)
        try:
            return self._load_chunk_fn(target_path)
        except Exception:
            if target_path != chunk_path:
                return self._load_chunk_fn(chunk_path)
            raise


    def _write_cache(self) -> None:
        cache_data = {
            "files": [str(f.resolve()) for f in self.chunk_files],
            "chunk_sizes": self.chunk_sizes,
        }
        invalid_files = [
            str(f.resolve())
            for f, size in zip(self.chunk_files, self.chunk_sizes)
            if size <= 0
        ]
        if invalid_files:
            cache_data["invalid_files"] = invalid_files
        cache_data["fingerprints"] = [[p.stat().st_size, p.stat().st_mtime_ns] for p in self.chunk_files]
        tmp_path = self.cache_file.with_suffix(self.cache_file.suffix + f".tmp.{os.getpid()}")
        try:
            with open(tmp_path, "w") as f:
                json.dump(cache_data, f)
            os.replace(tmp_path, self.cache_file)
        except Exception:
            pass
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


    def _mark_bad_chunk(self, chunk_idx: int, exc: Exception) -> None:
        if chunk_idx in self._bad_chunk_indices:
            return
        self._bad_chunk_indices.add(chunk_idx)
        if 0 <= chunk_idx < len(self.chunk_sizes):
            old_size = self.chunk_sizes[chunk_idx]
            if old_size > 0:
                self.total_samples = max(0, self.total_samples - old_size)
            self.chunk_sizes[chunk_idx] = 0
        if 0 <= chunk_idx < len(self.chunk_files):
            _warn_chunk_error(self.chunk_files[chunk_idx], exc, "loading chunk")
        self._write_cache()


    def _refresh_cache(self):
        self.chunk_files = sorted(self.output_dir.glob("*.safetensors*"))
        self.chunk_sizes = []
        self.total_samples = 0
        for chunk_file in self.chunk_files:
            samples = get_chunk_sample_count(chunk_file, strict=not self.skip_corrupt_chunks)
            if samples < 0:
                samples = 0
            self.chunk_sizes.append(samples)
            if samples > 0:
                self.total_samples += samples

        self._write_cache()


    def _iter_chunks(self, chunk_indices: list[int]):
        def _load_or_skip(idx: int):
            try:
                return self._load_chunk(self.chunk_files[idx])
            except Exception as exc:
                if not self.skip_corrupt_chunks:
                    raise
                self._mark_bad_chunk(idx, exc)
                return None

        if self.prefetch_chunks <= 0 or len(chunk_indices) <= 1:
            for idx in chunk_indices:
                chunk_data = _load_or_skip(idx)
                if chunk_data is None:
                    continue
                yield idx, chunk_data
            return

        max_workers = min(self.prefetch_chunks, len(chunk_indices))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            iterator = iter(chunk_indices)
            pending = []
            for _ in range(max_workers):
                try:
                    idx = next(iterator)
                except StopIteration:
                    break
                pending.append((idx, executor.submit(_load_or_skip, idx)))

            while pending:
                idx, future = pending.pop(0)
                chunk_data = future.result()
                try:
                    next_idx = next(iterator)
                    pending.append(
                        (next_idx, executor.submit(_load_or_skip, next_idx))
                    )
                except StopIteration:
                    pass
                if chunk_data is None:
                    continue
                yield idx, chunk_data


    def __iter__(self):
        worker_info = get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0

        total_workers = world_size * num_workers
        worker_global_id = rank * num_workers + worker_id

        worker_chunks = [[] for _ in range(total_workers)]
        worker_samples = [0] * total_workers

        for idx, chunk_size in enumerate(self.chunk_sizes):
            if chunk_size <= 0:
                continue
            current_worker = min(range(total_workers), key=worker_samples.__getitem__)
            worker_chunks[current_worker].append(idx)
            worker_samples[current_worker] += chunk_size

        chunk_files = worker_chunks[worker_global_id]

        if self.shuffle:
            random.shuffle(chunk_files)

        emitted_samples = 0

        for chunk_idx, chunk_data in self._iter_chunks(chunk_files):
            chunk_path = self.chunk_files[chunk_idx]
            ov_offsets = chunk_data.get("ovoxel_offsets")
            ov_label_offsets = chunk_data.get("ovoxel_semantic_label_offsets")
            ov_labels = chunk_data.get("ovoxel_semantic_labels")
            ov_coords = chunk_data.get("ovoxel_coords")
            ov_dual = chunk_data.get("ovoxel_dual_vertices")
            ov_intersected = chunk_data.get("ovoxel_intersected")
            ov_base = chunk_data.get("ovoxel_base_color")
            ov_semantic = chunk_data.get("ovoxel_semantic")
            ov_resolution = chunk_data.get("ovoxel_resolution")
            ov_aabb = chunk_data.get("ovoxel_aabb")
            local_indices = list(range(self.chunk_sizes[chunk_idx]))

            if self.shuffle:
                random.shuffle(local_indices)

            for sample_idx in local_indices:
                meta_keys = {
                    "camera_calibration",
                    "flow_metadata",
                    "object_obb_class_names",
                    "human_pose_bone_names",
                    "human_pose_bone_parents",
                }
                sample = {
                    key: tensor[sample_idx]
                    for key, tensor in chunk_data.items()
                    if not key.startswith("ovoxel_") and key not in meta_keys
                }
                for key in meta_keys:
                    if key in chunk_data:
                        sample[key] = chunk_data[key]

                if ov_offsets is not None and sample_idx < len(ov_offsets):
                    start, length = ov_offsets[sample_idx].tolist()
                    start = int(start)
                    length = int(length)

                    sample["ovoxel_offsets"] = ov_offsets[sample_idx]
                    if ov_resolution is not None:
                        sample["ovoxel_resolution"] = ov_resolution[sample_idx]
                    if ov_aabb is not None:
                        sample["ovoxel_aabb"] = ov_aabb[sample_idx]
                    if ov_coords is not None and length > 0:
                        sample["ovoxel_coords"] = ov_coords[start:start + length]
                    if ov_dual is not None and length > 0:
                        sample["ovoxel_dual_vertices"] = ov_dual[start:start + length]
                    if ov_intersected is not None and length > 0:
                        sample["ovoxel_intersected"] = ov_intersected[start:start + length]
                    if ov_base is not None and length > 0:
                        sample["ovoxel_base_color"] = ov_base[start:start + length]
                    if ov_semantic is not None and length > 0:
                        sample["ovoxel_semantic"] = ov_semantic[start:start + length]
                    if ov_label_offsets is not None and ov_labels is not None:
                        l_start, l_len = ov_label_offsets[sample_idx].tolist()
                        l_start = int(l_start)
                        l_len = int(l_len)
                        sample["ovoxel_semantic_label_offsets"] = ov_label_offsets[sample_idx]
                        sample["ovoxel_semantic_labels"] = ov_labels[l_start:l_start + l_len]

                sample["_chunk_path"] = str(chunk_path)
                sample["_sample_idx"] = sample_idx
                yield sample
                emitted_samples += 1



def write_sample(sample: dict, *, jpg_quality: int = 75) -> None:
    """
    overwrite *one* sample inside its original chunk.

    required keys (they are removed before saving):
        sample["_chunk_path"] : Path to the chunk file
        sample["_sample_idx"]  : integer position of the sample in that chunk
    any remaining (key, tensor) pairs are written back.

    jpeg-backed groups (e.g. `color`) touch ONLY the views that belong to
    `_sample_idx`; the rest of the chunk stays byte-for-byte identical.
    """

    assert {"_chunk_path", "_sample_idx"} <= sample.keys(), \
        "`_chunk_path` and `_sample_idx` must be present"
    meta_keys = {
        "camera_calibration",
        "flow_metadata",
        "object_obb_class_names",
        "human_pose_bone_names",
        "human_pose_bone_parents",
    }
    for key in list(sample.keys()):
        if key.startswith("ovoxel_") or key in meta_keys:
            sample.pop(key)

    chunk_path = Path(sample.pop("_chunk_path"))
    idx = int(sample.pop("_sample_idx"))

    codec = (
        "lz4" if chunk_path.suffix == ".lz4" else
        "zstd" if chunk_path.suffix == ".zst" else
        None
    )

    tensors = load_bytes(_decompress_bytes(chunk_path))

    def _update_jpeg_group(parent: str, tensor: torch.Tensor) -> None:
        shape = tensors[f"{parent}_shape"].tolist()  # [B,T,V,H,W,C]
        B, T, V, H, W, C = shape
        assert idx < B, f"idx {idx} >= batch {B}"

        n_views = T * V
        offset = idx * n_views
        views = tensor.view(n_views, H, W, C)

        for v_i, view in enumerate(views):
            key = f"{parent}_jpg_{offset + v_i}"
            tensors[key] = encode_tensor_to_jpg(view, quality=jpg_quality)

    encoding = sample.get("color_encoding", tensors.get("color_encoding", [0] * (idx + 1))[idx])
    for key, val in sample.items():
        if key == "color" and "color" not in tensors:
            val = storage_rgb(val, encoding, jpeg=True)
        elif key == "color_encoding" and int(encoding) == 3 and "color" not in tensors:
            val = torch.full_like(val, 2)
        if key in tensors:
            if key == "color":
                val = storage_rgb(val, encoding, jpeg=False)
            tensors[key][idx] = val.to(tensors[key].dtype)
            continue

        shape_key = f"{key}_shape"
        if shape_key in tensors:
            _update_jpeg_group(key, val)
            continue

        raise KeyError(f"unrecognised tensor key: {key}")

    blob = serialize(tensors)
    data_out = _compress(blob, codec) if codec else blob
    chunk_path.write_bytes(data_out)



def save_to_folders(dataset, output_dir: Path, n_workers: int = 1):
    """Write complete calibrated samples; NPZ geometric labels are lossless.

    Folders are published only after every requested plane and metadata is written.
    Existing sample folders are never overwritten.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    dataloader = DataLoader(dataset, batch_size=1, num_workers=n_workers,
                            shuffle=False, collate_fn=_chunk_collate)
    planes = {"color", "depth", "normal", "semantic", "position", *numeric_flow.NAMES}
    for idx, batch in enumerate(dataloader):
        sample = {key: value[0] for key, value in batch.items()}
        final_dir = output_dir / f"{idx:06d}"
        if final_dir.exists():
            raise FileExistsError(final_dir)
        scene_dir = output_dir / f".{idx:06d}.tmp.{os.getpid()}"
        scene_dir.mkdir()
        steps, views = sample['fovy'].shape[:2]
        numeric_flow.validate(sample)
        numeric_calibration.validate(sample)
        frames = sample.pop("native_views", None)
        if frames is None:
            numeric_cov.save_folder(sample, scene_dir)
        else:
            native_views.validate(frames, sample["image_size"], sample.get("co_visibility_metadata"), sample.get("flow_metadata"))
            if "co_visibility" in frames[0][0]:
                (scene_dir / "co_visibility_metadata.json").write_bytes(bytes(sample["co_visibility_metadata"].tolist()))
                for t, frame in enumerate(frames):
                    for i, view in enumerate(frame):
                        mask = view["co_visibility"].cpu().numpy()
                        stem = scene_dir / f"co_visibility_{t:03d}_{i:02d}"
                        np.savez_compressed(stem.with_suffix(".npz"), co_visibility=mask,
                                            co_visibility_valid=view["co_visibility_valid"].cpu().numpy())
                        Image.fromarray(numeric_cov.mask_to_rgb(mask[..., 0], views)).save(stem.with_suffix(".png"))
        if 'flow_metadata' in sample:
            (scene_dir / 'flow_metadata.json').write_bytes(bytes(sample['flow_metadata'].tolist()))
        for name in planes.intersection(sample if frames is None else frames[0][0]):
            tensor = sample[name].detach().cpu() if frames is None else None
            if tensor is not None and (tuple(tensor.shape[:2]) != (steps, views) or tensor.ndim != 5):
                raise ValueError(f"invalid {name} capture shape: {tensor.shape}")
            for timestep in range(steps):
                for camera in range(views):
                    view = frames[timestep][camera] if frames is not None else None
                    plane = tensor[timestep, camera] if view is None else view[name].detach().cpu()
                    if not torch.isfinite(plane).all():
                        raise ValueError(f"non-finite {name} capture")
                    stem = scene_dir / f"{name}_{timestep:03d}_{camera:02d}"
                    if name in numeric_flow.NAMES:
                        masks = [(sample[name+k][timestep, camera] if view is None else view[name+k]).cpu() for k in ('_valid', '_visible')]
                        rgba = torch.cat([plane, *masks], dim=-1)
                        np.savez_compressed(stem.with_suffix('.npz'), **{name: rgba.numpy()})
                    elif name == 'color':
                        np.savez_compressed(stem.with_suffix('.npz'), color=plane.numpy())
                        preview = storage_rgb(plane, sample.get('color_encoding', 0), jpeg=True)
                        save_image(preview.permute(2, 0, 1), str(stem.with_suffix('.jpg')))
                    else:
                        data = plane[..., 0] if name == 'depth' else plane
                        np.savez_compressed(stem.with_suffix('.npz'), **{name: data.numpy()})
                        if name == 'semantic':
                            rgb = plane.clamp(0, 1)
                            rgb = torch.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb.pow(1 / 2.4) - 0.055)
                            save_image(rgb.permute(2, 0, 1), str(stem.with_suffix('.png')))
        flow_masks = {name + suffix for name in numeric_flow.NAMES for suffix in ('_valid', '_visible')}
        metadata = {key: value.cpu().contiguous() for key, value in sample.items() if key not in planes | flow_masks | {"co_visibility", "co_visibility_valid", "co_visibility_metadata"}}
        if 'indoor_manifest' in sample:
            manifest = json.loads(bytes(sample['indoor_manifest'].tolist()))
            (scene_dir / 'render_metadata.json').write_text(json.dumps(['LinearHdr' if int(sample.get('color_encoding', 0)) == 3 else 'Srgb', manifest]))
        save_file(metadata, str(scene_dir / 'meta.safetensors'))
        scene_dir.rename(final_dir)


class FolderDataset(Dataset):
    """Read folder samples without inventing missing modalities or dropping image rows."""
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        for directory in self.output_dir.iterdir():
            if directory.is_dir() and directory.name.isdecimal() and not (directory / 'meta.safetensors').is_file():
                raise ValueError(f"incomplete indexed sample directory: {directory}")
        self.scene_dirs = sorted(d for d in self.output_dir.iterdir()
                                 if d.is_dir() and not d.name.startswith('.') and (d / 'meta.safetensors').exists())

    def __len__(self):
        return len(self.scene_dirs)

    def __getitem__(self, idx):
        scene_dir = self.scene_dirs[idx]
        metadata = load_file(str(scene_dir / 'meta.safetensors'))
        steps, cameras = metadata['fovy'].shape[:2]
        if native_views.mixed_dimensions(metadata.get("image_size")):
            native_views.read_folder(scene_dir, metadata)
        else:
            for name in ['color', 'depth', 'normal', 'semantic', 'position', *numeric_flow.NAMES]:
                available = list(scene_dir.glob(f'{name}_*.npz'))
                extension = '.npz' if available else '.jpg'
                if not available:
                    available = list(scene_dir.glob(f'{name}_*.jpg'))
                if not available:
                    continue
                if name in numeric_flow.NAMES and extension != '.npz':
                    raise ValueError("legacy flow JPEG is a visualization, not numeric flow")
                frames = []
                for step in range(steps):
                    views = []
                    for camera in range(cameras):
                        path = scene_dir / f'{name}_{step:03d}_{camera:02d}{extension}'
                        if extension == '.npz':
                            with np.load(path) as archive:
                                data = np.array(archive[name], dtype=np.float32, copy=True)
                            if name == 'depth' and data.ndim == 2:
                                data = data[..., None]
                            view = torch.from_numpy(data)
                        else:
                            view = torch.from_numpy(np.array(Image.open(path).convert('RGB'), copy=True)).float() / 255.0
                        views.append(view)
                    frames.append(torch.stack(views))
                if name in numeric_flow.NAMES:
                    metadata.update(numeric_flow.from_rgba(name, torch.stack(frames)))
                    flow_meta = scene_dir / 'flow_metadata.json'
                    if flow_meta.exists():
                        metadata['flow_metadata'] = torch.tensor(list(flow_meta.read_bytes()), dtype=torch.uint8)
                else:
                    metadata[name] = torch.stack(frames)
            numeric_flow.validate(metadata)
            metadata.update({k: torch.from_numpy(v) for k, v in numeric_cov.load_folder(scene_dir, steps, cameras).items()})
            numeric_cov.validate(metadata)
        numeric_calibration.validate(metadata)
        path = scene_dir / 'render_metadata.json'
        if path.exists() and 'indoor_manifest' not in metadata:
            encoding, manifest = json.loads(path.read_text())
            metadata['color_encoding'] = torch.tensor({'Legacy': 0, 'TonemappedLinear': 1, 'Srgb': 2, 'LinearHdr': 3}[encoding], dtype=torch.uint8)
            if manifest is not None:
                metadata['indoor_manifest'] = torch.tensor(list(json.dumps(manifest).encode()), dtype=torch.uint8)
        provenance_path = scene_dir / 'indoor_render_metadata.json'
        if provenance_path.exists():
            metadata['indoor_render_metadata'] = torch.tensor(list(provenance_path.read_bytes()), dtype=torch.uint8)
        glass_path = scene_dir / 'annotation_glass.json'
        glass = json.loads(glass_path.read_text()) if glass_path.exists() else 'surface'
        metadata['annotation_glass'] = torch.tensor({'surface': 0, 'through': 1}[glass], dtype=torch.uint8)
        precision_path = scene_dir / 'annotation_precision.json'
        if precision_path.exists():
            metadata['annotation_precision'] = torch.tensor({"float16_hdr": 0, "float32_geometry": 1}[json.loads(precision_path.read_text())], dtype=torch.uint8)
        return metadata


def prepare_video_frames(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dim() == 3:
        if tensor.shape[0] in [1, 3, 4]:
            tensor = tensor.permute(1, 2, 0)
        elif tensor.shape[2] not in [1, 3, 4]:
            raise ValueError(f"Unexpected channel size: {tensor.shape[2]}")
    else:
        raise ValueError(f"Unexpected tensor dimensions: {tensor.dim()}")

    tensor = tensor.numpy()

    if tensor.shape[2] == 1:
        tensor = np.repeat(tensor, 3, axis=2)
    elif tensor.shape[2] > 3:
        tensor = tensor[:, :, :3]

    if tensor.dtype != np.uint8:
        tensor = (tensor * 255).astype(np.uint8)

    return tensor

def save_to_mp4(dataset, output_dir: Path, fps: int = 24, n_workers: int = 1):
    output_dir.mkdir(exist_ok=True, parents=True)
    dataloader = DataLoader(dataset, batch_size=1, num_workers=n_workers, shuffle=False)

    for idx, sample in enumerate(dataloader):
        sample = {k: v.squeeze(0) for k, v in sample.items()}

        if any(name in sample for name in (*numeric_flow.NAMES, "co_visibility")):
            raise ValueError("numeric annotations cannot be saved to lossy MP4; use safetensors or NPZ")
        scene_dir = output_dir / f"{idx:06d}"
        scene_dir.mkdir(exist_ok=True)

        planes = ['color', 'depth', 'normal', 'position']

        for plane in planes:
            if plane in sample:
                plane_tensor = sample[plane]  # (T, V, H, W, C)
                plane_tensor_normalized = normalize_hdr_image_tonemap(plane_tensor)
                num_views = plane_tensor.shape[1]

                for view_idx in range(num_views):
                    plane_video = [
                        prepare_video_frames(plane_tensor_normalized[t, view_idx])
                        for t in range(plane_tensor.shape[0])
                    ]

                    video_path = scene_dir / f"{plane}_view_{view_idx:02d}.mp4"
                    imageio.mimwrite(video_path, plane_video, fps=fps, codec='libx264')

        meta_tensors = {
            'world_from_view': sample['world_from_view'],
            'fovy': sample['fovy'],
            'near': sample['near'],
            'far': sample['far'],
            'time': sample['time'],
            'aabb': sample['aabb'],
        }
        meta_filename = scene_dir / "meta.safetensors"
        save_file(meta_tensors, str(meta_filename))

        print(f"Saved sample {idx} to {scene_dir}")


class MP4Dataset(Dataset):
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.scene_dirs = sorted([d for d in self.output_dir.iterdir() if d.is_dir()])

    def __len__(self):
        return len(self.scene_dirs)

    def __getitem__(self, idx):
        scene_dir = self.scene_dirs[idx]
        meta_filename = scene_dir / "meta.safetensors"
        with safe_open(str(meta_filename), framework="pt", device="cpu") as f:
            meta_tensors = {key: f.get_tensor(key) for key in f.keys()}

        if any(list(scene_dir.glob(f"{name}_view_*.mp4")) for name in (*numeric_flow.NAMES, "co_visibility")):
            raise ValueError("legacy flow MP4 is a visualization, not numeric flow")
        planes = ['color', 'depth', 'normal', 'position']

        for plane in planes:
            video_files = sorted(scene_dir.glob(f"{plane}_view_*.mp4"))

            if not video_files:
                continue

            plane_tensors = []
            for video_file in video_files:
                reader = imageio.get_reader(video_file, 'ffmpeg')
                frames = [to_tensor(frame) for frame in reader]
                plane_tensors.append(torch.stack(frames, dim=0))
                reader.close()

            meta_tensors[plane] = torch.stack(plane_tensors, dim=1)  # [T, V, C, H, W]

        return meta_tensors
