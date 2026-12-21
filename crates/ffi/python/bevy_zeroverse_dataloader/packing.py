"""Turn one group of CPU or device samples into a safetensors tensor map."""
import json
from typing import Any

import torch

from . import calibration, co_visibility, flow, native_views, rasters, voxels


def pack(chunk_samples, color_codec, jpg_quality):
    # Pose-bearing and empty scenes must retain the same batch dimension.
    # Missing poses have zero people, never omitted rows in a mixed chunk.
    chunk_samples = [dict(sample) for sample in native_views.native_batch(chunk_samples)]
    for field in ("intrinsics", "co_visibility"):
        if len({field in sample for sample in chunk_samples}) > 1:
            raise ValueError(f"{field} must be present for every sample in a chunk")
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
        names_tensor = torch.frombuffer(bytearray(json.dumps(class_names).encode()), dtype=torch.uint8)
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
            sample['camera_calibration'] = calibration.metadata_tensor(True)

    fields = native_views.IMAGE_FIELDS.intersection(chunk_samples[0])
    grid = None
    for sample_index, sample in enumerate(chunk_samples):
        if native_views.IMAGE_FIELDS.intersection(sample) != fields:
            raise ValueError("capture planes must agree across a chunk")
        grid = rasters.shape(sample, expected=grid)
        if "capture_sampling" in sample:
            rasters.validate_sampling(sample["capture_sampling"])
        flow.validate(sample)
        co_visibility.validate(sample)
        calibration.validate(sample)
        if grid is not None and sample_index == 0:
            batch["color_shape"] = torch.tensor([len(chunk_samples), *grid, 3], dtype=torch.int64)
        encoding = sample.get("color_encoding", 0)
        for name, tensor in sample.items():
            if name == "color_encoding" and int(encoding) == 3 and color_codec != "raw":
                tensor = torch.full_like(tensor, 2)
            if name == "native_views":
                def encode_color(plane):
                    rgb = rasters.storage_rgb(plane, encoding, jpeg=color_codec == "jpeg")
                    return rasters.encode_tensor_to_jpg(rgb, quality=jpg_quality) if color_codec == "jpeg" else rgb
                native_views.encode_chunk_room(batch, sample, sample_index, len(chunk_samples), color_codec, encode_color)
                continue
            if name == "flow_metadata" and "native_views" in sample:
                name = "native_flow_metadata"
            if name in rasters.PER_ROOM:
                # Repeated rooms may reference identical JSON tensors. Each
                # indexed safetensors entry must own a distinct byte range.
                batch[f"{name}_{sample_index}"] = tensor.to("cpu", copy=True).contiguous()
            elif name in {"flow_metadata", "native_flow_metadata", "camera_calibration"}:
                if name in batch and not torch.equal(batch[name], tensor.cpu()):
                    raise ValueError(f"{name} conventions differ within a chunk")
                batch[name] = tensor.cpu().contiguous()
            elif name == "color":
                if color_codec == "raw":
                    batch.setdefault(name, []).append(rasters.storage_rgb(tensor, encoding, jpeg=False).cpu())
                    continue
                T, V, H, W, C = tensor.shape
                flat_views = rasters.storage_rgb(tensor, encoding, jpeg=True).view(-1, H, W, C)
                for idx, view in enumerate(flat_views):
                    view_jpg = rasters.encode_tensor_to_jpg(view, quality=jpg_quality)
                    batch[f"{name}_jpg_{offset + idx}"] = view_jpg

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
                batch.setdefault(name, []).append(tensor.cpu())

    batch.update(voxels.pack(chunk_samples))
    if max_obbs > 0 and obb_class_names_tensor is not None:
        batch["object_obb_class_names"] = obb_class_names_tensor
    if max_humans > 0 and human_bone_names_tensor is not None:
        batch["human_pose_bone_names"] = human_bone_names_tensor
    if max_humans > 0 and human_bone_parents_tensor is not None:
        batch["human_pose_bone_parents"] = human_bone_parents_tensor

    flat_tensors: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, list):
            if len(value) != len(chunk_samples):
                raise ValueError(f"incomplete room axis for {key}")
            flat_tensors[key] = torch.stack(value, dim=0)
        else:
            flat_tensors[key] = value

    return flat_tensors
