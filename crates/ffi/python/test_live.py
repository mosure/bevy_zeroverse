"""Live dataset settings and ordered PyTorch batch handoff."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import numpy as np
import torch
import bevy_zeroverse_ffi as ffi
from bevy_zeroverse_dataloader import BevyZeroverseDataset, View


def dataset(**kwargs):
    return BevyZeroverseDataset(False, True, 2, 96, 64, 10, **kwargs)


class LiveTests(unittest.TestCase):
    def test_rgb_transfer_preserves_rounding_ownership_and_gradients(self):
        from bevy_zeroverse_dataloader import rasters

        values = torch.cat([torch.linspace(-1., 3., 8193), torch.tensor([0.0031308])])
        linear = values.clamp(0., 1.)
        expected = torch.where(linear <= 0.0031308, linear * 12.92,
                               1.055 * linear.pow(1 / 2.4) - 0.055)
        source = values.clone()
        self.assertTrue(torch.equal(rasters.linear_to_srgb(source), expected))
        self.assertTrue(torch.equal(source, values))
        self.assertEqual(rasters.linear_to_srgb(source, consume=True).data_ptr(), source.data_ptr())
        self.assertTrue(torch.equal(source, expected))
        grad = torch.tensor([0.25, 0.5, 0.75], requires_grad=True)
        rasters.linear_to_srgb(grad, consume=True).sum().backward()
        self.assertTrue(torch.isfinite(grad.grad).all())

    def test_dense_handoff_owns_the_writable_timestep_major_storage(self):
        from types import SimpleNamespace
        from bevy_zeroverse_dataloader import rasters

        views = [SimpleNamespace(width=3, height=2) for _ in range(4)]
        values = np.arange(24, dtype=np.float32)
        packed = {"depth": bytearray(values.tobytes()), "position_valid": bytearray([0, 1] * 12)}
        data = rasters.dense_tensors(packed, views, 2)
        del packed
        self.assertEqual(tuple(data["depth"].shape), (2, 2, 2, 3, 1))
        self.assertEqual(data["depth"][1, 0, 0, 0, 0].item(), 12.)
        self.assertEqual(data["position_valid"].dtype, torch.uint8)
        data["depth"].zero_()
        self.assertEqual(values[-1], 23.)
        self.assertIsNone(rasters.take_dense_rasters(object(), 3, 2))

    def test_config_without_renderer_uses_the_linked_catalog(self):
        cfg = dataset().to_config()
        self.assertEqual(cfg.playback_steps, 5)
        self.assertEqual(cfg.ovoxel_mode, ffi.OvoxelMode.Disabled)
        self.assertEqual(dataset(playback_steps=1).to_config().ovoxel_mode, ffi.OvoxelMode.CpuAsync)
        indoor = dict(scene_type="procedural_indoor", indoor_seed=72)
        choices = BevyZeroverseDataset.indoor_layout_map
        self.assertEqual(choices["elevator_landing"], ffi.IndoorLayout.ElevatorLanding)
        for name, native in vars(ffi.IndoorLayout).items():
            if isinstance(native, ffi.IndoorLayout):
                self.assertIn(native, choices.values(), name)
        for name, native in choices.items():
            self.assertEqual(dataset(**indoor, indoor_layout=name).to_config().indoor_layout, native)
        data = dataset(**indoor, ssaa_factor=3, indoor_gpu_materials=False,
                       indoor_appearance={"exposure_ev100_offset": 0.6}, indoor_clutter="{}")
        cfg = data.to_config()
        self.assertEqual(cfg.ssaa_factor, 3)
        self.assertFalse(cfg.indoor_gpu_materials)
        self.assertEqual(json.loads(cfg.indoor_appearance)["exposure_ev100_offset"], 0.6)
        self.assertFalse(data.initialized)

    def test_invalid_options_fail_before_startup(self):
        for fields in (dict(ssaa_factor=6), dict(ovoxel_mode="cpu_async"),
                       dict(scene_type="missing"), dict(depth_format="wrong"),
                       dict(indoor_layout="unknown"), dict(indoor_appearance={}),
                       dict(prefetch_indoor=5), dict(playback_steps=0),
                       dict(timeout_secs=0), dict(timeout_secs=float("nan")),
                       dict(timeout_secs=float("inf")), dict(timeout_secs=2**64)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                dataset(**fields)

    def test_timeout_is_forwarded_with_the_indexed_request(self):
        data = dataset(scene_type="procedural_indoor", indoor_seed=70, timeout_secs=0.25)
        data.initialized = True
        with patch.object(ffi, "next", side_effect=TimeoutError) as capture:
            with self.assertRaises(TimeoutError):
                data.__getitems__([1, 2])
            capture.assert_called_once_with(indoor_seed=71, prefetch_indoor=1, timeout_secs=0.25)

    def test_prefetch_stays_inside_each_ordered_run_in_the_batch(self):
        data = dataset(scene_type="procedural_indoor", indoor_seed=(1 << 64) - 1)
        with patch.object(data, "_capture", side_effect=lambda i, n: (i, n)) as capture:
            self.assertEqual(data.__getitems__([0, 1, 2, 3, 8, 8, 9]),
                             [(0, 2), (1, 2), (2, 1), (3, 0), (8, 0), (8, 1), (9, 0)])
            self.assertEqual(data[np.int64(1)], (1, 0))
            capture.reset_mock()
            with self.assertRaises(IndexError):
                data.__getitems__([3, 4, 10])
            capture.assert_not_called()
            data.prefetch_indoor = 0
            self.assertEqual(data.__getitems__([1, 2]), [(1, 0), (2, 0)])

    def test_image_properties_are_fetched_once_and_survive_the_view(self):
        class Raw:
            reads = 0
            depth = normal = optical_flow = position = b""
            world_from_view = np.eye(4)
            fovy = near = far = time = 1.

            @property
            def color(self):
                self.reads += 1
                return np.ones((2, 3, 4), dtype=np.float32).tobytes()

        raw = Raw()
        view = View.from_rust(raw, 3, 2)
        self.assertEqual(raw.reads, 1)
        del raw
        self.assertTrue(torch.equal(view.to_tensors()["color"], torch.ones(2, 3, 3)))

    @unittest.skipUnless(os.environ.get("BEVY_ZEROVERSE_TEST_RENDERER") == "1", "requires native rendering")
    def test_spawned_live_batches_survive_worker_reuse_and_exit(self):
        from torch.utils.data import DataLoader
        from bevy_zeroverse_dataloader import chunk_collate

        data = dataset(scene_type="procedural_indoor", indoor_layout="breakroom",
                       indoor_quality="portable", indoor_human_density=0, indoor_seed=70,
                       ssaa_factor=1, playback_steps=2, render_modes=["color", "depth", "position"])
        loader = DataLoader(data, batch_size=2, sampler=[0, 1, 3, 4], num_workers=1,
                            multiprocessing_context="spawn", persistent_workers=True,
                            prefetch_factor=1, collate_fn=chunk_collate, timeout=180)
        first = list(loader)
        first[0]["color"].fill_(-1.)
        second = list(loader)
        del loader
        self.assertFalse(data.initialized)
        self.assertTrue((first[0]["color"] == -1.).all())
        self.assertTrue((second[0]["color"] >= 0.).all())
        for batches in (first, second):
            seeds = [json.loads(m.numpy().tobytes())["seed"]
                     for batch in batches for m in batch["indoor_manifest"]]
            self.assertEqual(seeds, [70, 71, 73, 74])
        for before, after in zip(first, second):
            for key in ("depth", "position", "position_valid"):
                self.assertTrue(torch.equal(before[key], after[key]), key)

    @unittest.skipUnless(os.environ.get("BEVY_ZEROVERSE_TEST_RENDERER") == "1", "requires native rendering")
    def test_real_batches_keep_index_order_and_owned_outputs(self):
        # A single renderer configuration per interpreter, just like spawned workers.
        for mode in ("object", "breakroom", "single"):
            script = """
            import json, sys, torch
            from torch.utils.data import DataLoader
            from bevy_zeroverse_dataloader import BevyZeroverseDataset as Dataset, chunk_collate

            mode = sys.argv[1]
            options = {}
            if mode != "object":
                options.update(scene_type="procedural_indoor", indoor_layout="breakroom",
                               indoor_quality="portable", indoor_human_density=0, indoor_seed=70,
                               ssaa_factor=1, indoor_appearance={"exposure_ev100_offset": 0.5})
                if mode == "single":
                    options.update(playback_steps=1)
                else:
                    options.update(playback_steps=2, render_modes=list(Dataset.render_mode_map))
            with Dataset(False, True, 2, 160, 128, 2, **options) as data:
                if mode == "breakroom":
                    import bevy_zeroverse_ffi as ffi
                    from bevy_zeroverse_dataloader import View, rasters
                    raw = ffi.next(indoor_seed=70)
                    views = [View.from_rust(v, 160, 128) for v in raw.views]
                    original = [v.to_tensors() for v in views]
                    packed = rasters.take_dense_rasters(raw, 160, 128)
                    assert set(packed) == {"color", "normal", "position", "position_valid",
                                           "depth", "semantic"}
                    dense = rasters.dense_tensors(packed, views, 2)
                    assert all(not v.color and v.optical_flow for v in raw.views)
                    del raw, packed
                    for name, values in dense.items():
                        ref = torch.stack([v[name] for v in original]).view_as(values)
                        assert torch.equal(ref, values) and ref.dtype == values.dtype, name
                    mixed = ffi.next(indoor_seed=71, camera_extents=[(97, 64), (64, 97)])
                    assert rasters.take_dense_rasters(mixed, 160, 128) is None
                    assert all(v.color for v in mixed.take_views())
                batch = next(iter(DataLoader(data, batch_size=2, collate_fn=chunk_collate)))
            assert not data.initialized
            assert batch["color"].shape == (2, data.playback_steps, 2, 128, 160, 3)
            assert torch.isfinite(batch["color"]).all()
            if mode != "object":
                assert [json.loads(m.numpy().tobytes())["seed"] for m in batch["indoor_manifest"]] == [70, 71]
            if mode == "single":
                assert "ovoxel_coords" in batch
            if mode == "breakroom":
                assert set(Dataset.render_mode_map).issubset(batch)
            """
            with self.subTest(mode=mode):
                result = subprocess.run(
                    [sys.executable, "-c", textwrap.dedent(script), mode],
                    cwd=Path(__file__).resolve().parents[3],
                    capture_output=True, text=True, timeout=240,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
