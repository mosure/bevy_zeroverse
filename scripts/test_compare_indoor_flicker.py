"""Known motion and illumination controls for the offline shadow check."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from compare_indoor_flicker import compare, differences


class TemporalDetail(unittest.TestCase):
    def test_visibility_and_footprint_are_checked_at_fractional_coordinates(self):
        valid = np.ones((7, 7), dtype=bool)
        labels = np.zeros((7, 7, 3), dtype=np.uint8)
        a = np.zeros((7, 7, 2))
        b = np.zeros_like(a)
        b[4, 4] = (1.0, 0.5)
        flow = np.zeros((7, 7, 4))
        flow[2, 2] = (1.5, 1.5, 1, 1)
        flow[3, 3] = (1.0, 1.0, 1, 0)  # projected but occluded
        target = labels.copy()
        args = (valid, labels, a), (valid, target, b), flow
        np.testing.assert_array_equal(differences(*args), [[0.25, 0.125]])
        target[3, 4] = 1
        self.assertEqual(len(differences(*args)), 0)

    def test_translation_and_one_flash_on_an_interleaved_rig(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / s for s in ("old", "new")]
            for root in roots:
                root.mkdir()
                views = []
                for index in range(6):
                    step, camera = divmod(index, 3)
                    views.append(dict(step_index=step, camera_index=camera, time=step,
                                      time_seconds=step, trajectory_progress=step,
                                      world_from_view=[camera, step], calibration=[9], near=0.1, far=8))
                    pixels = np.zeros((9, 12, 3), dtype=np.uint8)
                    for kind in ("normal", "depth", "semantic"):
                        Image.fromarray(pixels).save(root / f"view_{index:02}_{kind}.png")
                    pixels[4, 3 + camera + step] = 255
                    if root == roots[0] and index == 5:
                        pixels[5, 4] = 255
                    Image.fromarray(pixels).save(root / f"view_{index:02}_color.png")
                    if step == 0:
                        flow = np.full((9, 12, 4), [1, 0, 1, 1], dtype="<f4")
                        flow.tofile(root / f"flow_{index:02}.f32")
                capture = dict(seed=123, image_size=[12, 9], views=views)
                (root / "capture.json").write_text(json.dumps(capture))
            report = compare(*roots)
            self.assertEqual((report["pairs"], report["before"], report["after"]), (3, 1, 0))
            views[-1]["time"] = 0.9
            (roots[1] / "capture.json").write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "different time"):
                compare(*roots)
            (roots[1] / "capture.json").write_bytes((roots[0] / "capture.json").read_bytes())
            flow.fill(0)
            flow.tofile(roots[1] / "flow_00.f32")
            with self.assertRaisesRegex(ValueError, "different flow"):
                compare(*roots)


if __name__ == "__main__":
    unittest.main()
