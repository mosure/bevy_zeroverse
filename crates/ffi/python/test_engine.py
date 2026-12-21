"""Process isolation tests for the Python extension. No training stack required."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[3]
RENDER = os.environ.get("BEVY_ZEROVERSE_TEST_RENDERER") == "1"


class EngineTests(unittest.TestCase):
    def run_extension(self, program):
        # Give the embedding interpreter arguments that aren't viewer flags.
        # The extension must never invoke clap's process exit path.
        script = "import bevy_zeroverse_ffi as api\n" + textwrap.dedent(program)
        result = subprocess.run(
            [sys.executable, "-c", script, "--training-application-argument"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_preflight_before_claiming_engine(self):
        self.run_extension("""
            import unittest
            check = unittest.TestCase()
            api.shutdown()
            with check.assertRaisesRegex(RuntimeError, "initialize"):
                api.next()
            cfg = api.BevyZeroverseConfig()
            cfg.ssaa_factor = 9
            with check.assertRaisesRegex(RuntimeError, "ssaa_factor"):
                api.initialize(cfg)
            cfg.ssaa_factor = 1
            with check.assertRaisesRegex(RuntimeError, "image_copiers"):
                api.initialize(cfg)
            cfg.num_cameras = 1
            cfg.image_copiers = True
            for invalid in [float("nan"), float("inf"), 102.5, 0.0]:
                cfg.width = invalid
                with check.assertRaisesRegex(RuntimeError, "dimensions"):
                    api.initialize(cfg)
            cfg.width = 128
            cfg.scene_type = api.ZeroverseSceneType.ProceduralIndoor
            for field, value in [
                ("indoor_gi_rays", 63),
                ("indoor_human_density", 1.1),
                ("indoor_density", float("nan")),
                ("playback_steps", 0),
                ("playback_step", 0.75),
                ("num_cameras", 257),
            ]:
                default = getattr(cfg, field)
                setattr(cfg, field, value)
                with check.assertRaisesRegex(ValueError, field):
                    cfg.validate_readback_config()
                with check.assertRaisesRegex(RuntimeError, field):
                    api.initialize(cfg)
                setattr(cfg, field, default)
            cfg.validate_readback_config()
            with check.assertRaisesRegex(ValueError, "prefetch_indoor"):
                api.next(prefetch_indoor=1)
            with check.assertRaisesRegex(ValueError, "prefetch_indoor"):
                api.next(indoor_seed=70, prefetch_indoor=5)
            for invalid in (0, -1, 1e-11, float("nan"), float("inf"), 2**64):
                with check.assertRaisesRegex(ValueError, "timeout_secs"):
                    api.next(timeout_secs=invalid)
            with check.assertRaisesRegex(RuntimeError, "initialize"):
                api.next(timeout_secs=0.25)
        """)

    @unittest.skipUnless(RENDER and sys.platform == "linux", "forces unavailable DX12 on Linux")
    def test_backend_failure_reaches_python_and_can_be_joined(self):
        self.run_extension("""
            import os
            import unittest
            os.environ["WGPU_BACKEND"] = "dx12"
            check = unittest.TestCase()
            with check.assertRaisesRegex(RuntimeError, "Renderer initialization failed.*DX12"):
                api.initialize()
            api.shutdown()
            with check.assertRaisesRegex(RuntimeError, "shut down"):
                api.next()
        """)

    @unittest.skipUnless(RENDER, "requires native rendering")
    def test_default_capture_does_not_parse_host_arguments(self):
        self.run_extension("""
            import unittest
            check = unittest.TestCase()
            invalid = api.BevyZeroverseConfig()
            invalid.indoor_gi_rays = 63
            with check.assertRaisesRegex(RuntimeError, "indoor_gi_rays"):
                api.initialize(invalid)
            api.initialize()
            try:
                with check.assertRaisesRegex(RuntimeError, "one Bevy engine"):
                    api.initialize()
                with check.assertRaisesRegex(RuntimeError, "procedural_indoor"):
                    api.next(indoor_seed=70)
                sample = api.next()
            finally:
                api.shutdown()
            api.shutdown()
            with check.assertRaisesRegex(RuntimeError, "shut down"):
                api.next()
            check.assertLess(len(repr(sample)), 256)
            views = sample.take_views()
            check.assertEqual(len(views), 1)
            check.assertLess(len(str(views[0])), 256)
            check.assertEqual(len(views[0].color), 256 * 256 * 16)
        """)

    @unittest.skipUnless(RENDER, "requires native rendering")
    def test_indexed_requests_retain_their_seed_and_camera_extents(self):
        self.run_extension("""
            from concurrent.futures import ThreadPoolExecutor
            import json
            import unittest
            check = unittest.TestCase()
            cfg = api.BevyZeroverseConfig()
            cfg.editor = False
            cfg.headless = cfg.image_copiers = True
            cfg.num_cameras = 2
            cfg.width = cfg.height = 128
            cfg.ssaa_factor = cfg.playback_steps = 1
            cfg.playback_mode = api.PlaybackMode.Still
            cfg.scene_type = api.ZeroverseSceneType.ProceduralIndoor
            cfg.indoor_human_density = 0.
            cfg.indoor_quality = api.IndoorQuality.Portable
            cfg.indoor_seed = 70
            cfg.render_modes = [api.RenderMode.Color, api.RenderMode.Depth]
            api.initialize(cfg)
            def capture(seed):
                extents = [(160, 128), (128, 192)]
                if seed % 2:
                    extents.reverse()
                sample = api.next(indoor_seed=seed, camera_extents=extents, timeout_secs=120)
                check.assertEqual(json.loads(sample.indoor_manifest)["seed"], seed)
                views = sample.take_views()
                check.assertEqual(len(views), 2)
                for view, (width, height) in zip(views, extents):
                    check.assertEqual(len(view.color), width * height * 16)
                    check.assertEqual(len(view.depth), width * height * 16)
            try:
                with check.assertRaisesRegex(RuntimeError, "camera_extents"):
                    api.next(indoor_seed=70, camera_extents=[(64, 64)])
                # Leave a real render in flight. The next client must drain
                # it before receiving its own seed and matching dimensions.
                with check.assertRaises(TimeoutError):
                    api.next(indoor_seed=73, timeout_secs=1e-9)
                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(capture, [70, 71, 72]))
            finally:
                api.shutdown()
        """)


if __name__ == "__main__":
    unittest.main()
