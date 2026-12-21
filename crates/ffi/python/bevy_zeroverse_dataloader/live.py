"""Process-local live PyTorch datasets backed by the native renderer."""

import json
import math
import operator
import os
import re
import secrets

from torch.utils.data import Dataset

import bevy_zeroverse_ffi as ffi


def _choices(enum):
    """Derive snake_case options from the linked Rust enum, including new layouts."""
    return {
        re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower(): value
        for name, value in vars(enum).items() if isinstance(value, enum)
    }


def _policy(name, value, indoor):
    if value is None:
        return None
    if not indoor:
        raise ValueError(f"{name} requires procedural_indoor")
    if isinstance(value, dict):
        return json.dumps(value, allow_nan=False)
    if not isinstance(value, str) or not isinstance(json.loads(value), dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


class BevyZeroverseDataset(Dataset):
    """Generate samples on demand. One native renderer is owned by each process.

    Indoor indices are global seed offsets. PyTorch batch fetch may prepare
    consecutive requested indices ahead of use. Single indexing, shuffled
    gaps and the end of each batch never trigger additional speculation.
    """

    render_mode_map = _choices(ffi.RenderMode)
    scene_map = _choices(ffi.ZeroverseSceneType)
    scene_map.pop("custom", None)  # Requires a Rust scene plugin.
    ov_mode_map = _choices(ffi.OvoxelMode)
    indoor_layout_map = _choices(ffi.IndoorLayout)
    indoor_quality_map = _choices(ffi.IndoorQuality)
    depth_format_map = _choices(ffi.DepthFormat)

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
        render_modes=('color',),
        rotation_augmentation=True,
        regenerate_scene_material_shuffle_period=256,
        cuboid_only=False,
        ovoxel_mode=None,
        indoor_seed=None,
        indoor_layout="mixed",
        indoor_density=0.65,
        indoor_human_density=0.25,
        indoor_gi_rays=256,
        indoor_quality="auto",
        depth_format=None,
        indoor_camera=None,
        *,
        indoor_clutter=None,
        indoor_appearance=None,
        indoor_motion=None,
        indoor_gpu_materials=None,
        ssaa_factor=0,
        prefetch_indoor=2,
        timeout_secs=None,
    ):
        indoor = scene_type == "procedural_indoor"
        if scene_type not in self.scene_map:
            raise ValueError(f"unsupported scene_type: {scene_type}")
        if not isinstance(num_cameras, int) or num_cameras < 1:
            raise ValueError("num_cameras must be a positive integer")
        if not isinstance(playback_steps, int) or playback_steps < 1:
            raise ValueError("playback_steps must be a positive integer")
        if int(num_samples) != num_samples or num_samples < 0:
            raise ValueError("num_samples must be a nonnegative integer")
        if not isinstance(prefetch_indoor, int) or not 0 <= prefetch_indoor <= 4:
            raise ValueError("prefetch_indoor must be an integer in [0, 4]")
        if timeout_secs is not None:
            timeout_secs = float(timeout_secs)
            if not 1e-9 <= timeout_secs < 2**64:
                raise ValueError("timeout_secs must be a finite duration in [1e-9, 2**64)")
        if not isinstance(ssaa_factor, int) or not 0 <= ssaa_factor <= 4:
            raise ValueError("ssaa_factor must be an integer in [0, 4]")
        if ovoxel_mode is None:
            # Preserve the historical single-step output where it is valid.
            ovoxel_mode = "cpu_async" if playback_steps == 1 and indoor_motion is None else "disabled"
        if ovoxel_mode not in self.ov_mode_map:
            raise ValueError("unsupported ovoxel_mode")
        if ovoxel_mode != "disabled" and playback_steps != 1:
            raise ValueError("O-voxel requires playback_steps=1")
        if indoor_layout not in self.indoor_layout_map:
            raise ValueError("unsupported indoor_layout")
        self.prefetch_indoor = prefetch_indoor
        self.timeout_secs = timeout_secs
        self.ssaa_factor = ssaa_factor
        self.indoor_gpu_materials = indoor_gpu_materials
        self.editor = editor
        self.headless = headless
        self.num_cameras = num_cameras
        self.width = width
        self.height = height
        self.num_samples = int(num_samples)
        self.initialized = False
        self.root_asset_folder = os.fspath(root_asset_folder) if root_asset_folder is not None else None
        self.scene_type = scene_type
        self.max_camera_radius = max_camera_radius
        self.playback_step = playback_step
        self.playback_steps = playback_steps
        self.render_modes = list(render_modes) if render_modes is not None else []
        self.rotation_augmentation = rotation_augmentation
        self.regenerate_scene_material_shuffle_period = regenerate_scene_material_shuffle_period
        self.cuboid_only = cuboid_only
        self.ovoxel_mode = ovoxel_mode
        self.indoor_seed = indoor_seed
        self.indoor_camera = _policy("indoor_camera", indoor_camera, indoor)
        self.indoor_clutter = _policy("indoor_clutter", indoor_clutter, indoor)
        self.indoor_appearance = _policy("indoor_appearance", indoor_appearance, indoor)
        self.indoor_motion = _policy("indoor_motion", indoor_motion, indoor)
        self.indoor_layout = indoor_layout
        self.indoor_density = indoor_density
        self.indoor_human_density = indoor_human_density
        self.indoor_gi_rays = indoor_gi_rays
        self.indoor_quality = indoor_quality
        if indoor_quality not in self.indoor_quality_map:
            raise ValueError("indoor_quality must be auto or portable")
        self.depth_format = depth_format or ("linear" if scene_type == "procedural_indoor" else "normalized")
        if self.depth_format not in self.depth_format_map:
            raise ValueError("unsupported depth_format")
        if not self.render_modes or any(mode not in self.render_mode_map for mode in self.render_modes):
            raise ValueError("render_modes must contain supported capture modes")
        if "co_visibility" in self.render_modes and not 1 <= num_cameras <= 16:
            raise ValueError("co_visibility requires 1..16 capture cameras")
        if any(not 1 <= n <= 16384 or int(n) != n for n in (width, height)):
            raise ValueError("width and height must be integers in [1, 16384]")
        if not math.isfinite(playback_step) or playback_step < 0 or playback_step * (playback_steps - 1) > 1:
            raise ValueError("playback progress must be finite and remain in [0, 1]")
        if scene_type == "procedural_indoor":
            if indoor_seed is None:
                # Chosen in the parent before DataLoader forks/spawns; every worker receives the same base.
                self.indoor_seed = secrets.randbits(64)
            if not isinstance(self.indoor_seed, int) or not 0 <= self.indoor_seed < (1 << 64):
                raise ValueError("indoor_seed must be a uint64")
            if not math.isfinite(indoor_density) or not 0 <= indoor_density <= 1:
                raise ValueError("indoor_density must be finite and in [0, 1]")
            if not math.isfinite(indoor_human_density) or not 0 <= indoor_human_density <= 1:
                raise ValueError("indoor_human_density must be finite and in [0, 1]")
            if not isinstance(indoor_gi_rays, int) or not 64 <= indoor_gi_rays <= 16384:
                raise ValueError("indoor_gi_rays must be an integer in [64, 16384]")
            if not 1 <= num_cameras <= 256:
                raise ValueError("procedural_indoor requires 1 to 256 cameras")

    def to_config(self):
        """Build an independent native settings object without starting a renderer."""
        config = ffi.BevyZeroverseConfig()
        config.ssaa_factor = self.ssaa_factor
        config.editor = self.editor
        config.headless = self.headless
        config.image_copiers = True
        config.num_cameras = self.num_cameras
        config.width = self.width
        config.height = self.height
        config.scene_type = self.scene_map[self.scene_type]
        config.indoor_seed = self.indoor_seed
        config.indoor_camera = self.indoor_camera
        config.indoor_appearance = self.indoor_appearance
        config.indoor_clutter = self.indoor_clutter
        config.indoor_motion = self.indoor_motion
        if self.indoor_gpu_materials is not None:
            config.indoor_gpu_materials = self.indoor_gpu_materials
        config.indoor_layout = self.indoor_layout_map[self.indoor_layout]
        config.indoor_density = self.indoor_density
        config.indoor_human_density = self.indoor_human_density
        config.indoor_gi_rays = self.indoor_gi_rays
        config.indoor_quality = self.indoor_quality_map[self.indoor_quality]
        config.depth_format = self.depth_format_map[self.depth_format]
        config.playback_mode = ffi.PlaybackMode.Still
        config.max_camera_radius = self.max_camera_radius
        config.regenerate_scene_material_shuffle_period = self.regenerate_scene_material_shuffle_period
        config.playback_step = self.playback_step
        config.playback_steps = self.playback_steps
        config.render_modes = [self.render_mode_map[mode] for mode in self.render_modes]
        config.render_mode = config.render_modes[0]
        config.rotation_augmentation = self.rotation_augmentation
        config.cuboid_only = self.cuboid_only
        config.ovoxel_mode = self.ov_mode_map[self.ovoxel_mode]
        return config

    def initialize(self):
        if not self.initialized:
            ffi.initialize(self.to_config(), self.root_asset_folder)
            self.initialized = True

    def close(self):
        """Join the renderer in this process. Starting another needs a new process."""
        if self.initialized:
            ffi.shutdown()
            self.initialized = False

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self):
        return self.num_samples

    def __getstate__(self):
        state = self.__dict__.copy()
        state['initialized'] = False
        return state

    def _index(self, index):
        try:
            index = operator.index(index)
        except TypeError:
            raise IndexError(index) from None
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        return index

    def __getitem__(self, idx):
        return self._capture(self._index(idx), 0)

    def __getitems__(self, indices):
        # Validate the whole batch before dispatching any work. Only prefetch
        # the exact contiguous prefix following this request, in this worker.
        indices = [self._index(i) for i in indices]
        ahead = [0] * len(indices)
        if self.scene_type == "procedural_indoor" and self.prefetch_indoor:
            for i in range(len(indices) - 2, -1, -1):
                if indices[i] + 1 == indices[i + 1]:
                    ahead[i] = min(self.prefetch_indoor, 1 + ahead[i + 1])
        return [self._capture(idx, depth) for idx, depth in zip(indices, ahead)]

    def _capture(self, idx, depth):
        from . import Sample, rasters

        if not self.initialized:
            self.initialize()
        seed = (self.indoor_seed + idx) % (1 << 64) if self.scene_type == "procedural_indoor" else None
        options = {"prefetch_indoor": depth} if depth else {}
        if self.timeout_secs is not None:
            options["timeout_secs"] = self.timeout_secs
        rust_sample = ffi.next(indoor_seed=seed, **options)
        packed = rasters.take_dense_rasters(rust_sample, self.width, self.height)
        sample = Sample.from_rust(rust_sample, self.width, self.height)
        if seed is not None and (sample.indoor_manifest is None or json.loads(sample.indoor_manifest)["seed"] != seed):
            raise RuntimeError("capture seed does not match the requested dataset index")
        del rust_sample
        return sample.to_tensors() if packed is None else sample._to_tensors(packed=packed)
