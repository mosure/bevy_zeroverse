"""Camera contract parity for live, chunk and folder paths (no GPU needed)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from bevy_zeroverse_dataloader import View, Sample, chunk_and_save, load_single_sample, save_to_folders, FolderDataset
from bevy_zeroverse_dataloader import calibration, co_visibility


def sample(extents=((7, 5), (7, 5)), annotations=False):
    c = dict(schema_version=1, lens_model='pinhole', lens_model_version=1,
             pixel_convention='top_left_corner_half_pixel_centers', image_size=[7, 5],
             k=[[6., 0., 3.5], [0., 6., 2.5], [0., 0., 1.]])
    views = []
    for time in range(2):
        for camera, (w, h) in enumerate(extents):
            calibration = dict(c, image_size=[w, h], k=[[6., .1, w/2], [0., 6., h/2], [0., 0., 1.]])
            flow = np.full((h, w, 4), [.25, -.5, 1., 1.] if time == 0 else [0.] * 4,
                           dtype=np.float32) if annotations else None
            membership = np.full((h, w, 4), [1 << (1-camera), 1, 1, 0],
                                 dtype=np.float32) if annotations else None
            views.append(View(color=np.full((h, w, 4), .2+.1*(time+camera), np.float32),
                              depth=None, normal=None, optical_flow=flow, position=None, co_visibility=membership,
                              world_from_view=np.eye(4), fovy=1., near=.1, far=50.,
                              time=time, width=w, height=h, calibration=calibration,
                              trajectory_progress=time, time_seconds=0. if time == 0 else None))
    legend = [dict(bit=i, mask=1 << i, camera_index=i, rgb8=color.tolist())
              for i, color in enumerate(co_visibility.palette(2))]
    metadata = json.dumps(dict(schema_version=1, camera_count=2, legend=legend)) if annotations else None
    return Sample(views, 2, [[-1]*3, [1]*3], [], [], [], [], [], color_encoding='srgb',
                  co_visibility_metadata=metadata).to_tensors()


class CalibrationTests(unittest.TestCase):
    def test_full_k_and_unspecified_time_survive_all_export_paths(self):
        item = sample()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for codec in ('raw', 'jpeg'):
                paths = chunk_and_save([item, sample()], root/codec, samples_per_chunk=2,
                                       color_codec=codec, compression=None, persistent_workers=False, n_workers=0)
                restored = load_single_sample(paths[0], 1)
                calibration.validate(restored)
                for name in calibration.NAMES:
                    self.assertTrue(torch.equal(item[name], restored[name]), name)
            save_to_folders([item], root/'folders', n_workers=0)
            restored = FolderDataset(root/'folders')[0]
            for name in calibration.NAMES:
                self.assertTrue(torch.equal(item[name], restored[name]), name)

    def test_mixed_native_formats_roundtrip_and_batch_with_a_uniform_room(self):
        first = sample(((7, 5), (5, 7)), annotations=True)
        second = sample(annotations=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_to_folders([first], root/'folders', n_workers=0)
            restores = [FolderDataset(root/'folders')[0]]
            for codec in ("raw", "jpeg"):
                paths = chunk_and_save([second, first], root/codec, samples_per_chunk=2,
                                       color_codec=codec, compression=None, n_workers=0)
                uniform = load_single_sample(paths[0], 0)
                self.assertTrue(torch.equal(uniform["image_size"], second["image_size"]))
                restored = load_single_sample(paths[0], 1)
                self.assertEqual(tuple(restored["native_views"][0][1]["color"].shape), (7, 5, 3))
                self.assertTrue(torch.equal(restored["intrinsics"], first["intrinsics"]))
                if codec == "raw":
                    restores.append(restored)
            for restored in restores:
                for t in range(2):
                    for camera in range(2):
                        for name, plane in first["native_views"][t][camera].items():
                            self.assertTrue(torch.equal(restored["native_views"][t][camera][name], plane), name)

    def test_invalid_or_partial_labels_are_rejected(self):
        for name in calibration.NAMES:
            item = sample()
            del item[name]
            with self.assertRaises(ValueError):
                calibration.validate(item)
        for name in ('intrinsics', 'trajectory_progress', 'time_seconds'):
            item = sample()
            item[name].flatten()[0] = float('nan')
            with self.assertRaises(ValueError):
                calibration.validate(item)
        item = sample()
        item['image_size'][0, 0, 0] = 8
        with self.assertRaises(ValueError):
            calibration.validate(item)
        calibration.validate({'fovy': torch.zeros((1, 1, 1))})


if __name__ == '__main__':
    unittest.main()
