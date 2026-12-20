"""Checks on lossy preview video, never a ground-truth label store."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from bevy_zeroverse_dataloader import FolderDataset, MP4Dataset, prepare_video_frames, save_to_mp4
from bevy_zeroverse_dataloader.storage import chunk_files
from bevy_zeroverse_dataloader.video import _preview
from test_archive import fixture


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_video_folder_and_chunk_indices_agree_past_six_digits(self):
        order = ["000002", "999999", "1000000"]
        for name in reversed(order):
            sample = self.root / name
            sample.mkdir()
            (sample / "meta.safetensors").touch()
            (self.root / f"{name}.safetensors.lz4").touch()
        (self.root / "000001.safetensors.partial").touch()
        self.assertEqual([p.name.split(".")[0] for p in chunk_files(self.root)], order)
        for dataset in (MP4Dataset(self.root), FolderDataset(self.root)):
            self.assertEqual([d.name for d in dataset.scene_dirs], order)

    def test_frame_layout_and_quantization(self):
        pixels = torch.tensor([-.5, .5, 2.]).expand(3, 7, 3)
        frame = prepare_video_frames(pixels)
        self.assertEqual(frame.shape, (3, 7, 3))
        self.assertEqual(frame[0, 0].tolist(), [0, 128, 255])
        with self.assertRaises(ValueError):
            prepare_video_frames(torch.full((5, 7, 3), float("nan")))

    def test_cannot_silently_drop_native_views_or_flow(self):
        for sample in (fixture(mixed=True), dict(fixture(), optical_flow=torch.zeros(1))):
            with self.assertRaises(ValueError):
                save_to_mp4([sample], self.root, n_workers=0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_preview_range_cannot_wrap_or_overflow(self):
        for dtype in (torch.int16, torch.float16, torch.float32):
            limit = torch.finfo(dtype).max if dtype.is_floating_point else torch.iinfo(dtype).max
            source = torch.tensor([-limit, 0, limit], dtype=dtype)
            torch.testing.assert_close(_preview({"normal": source}, "normal"),
                                       torch.tensor([0., .5, 1.]))

    def test_single_color_no_resize_and_incomplete_bank(self):
        item = fixture(value=.5)
        item.pop("position")
        item.pop("position_valid")
        item["color"][1, 1] = .75
        save_to_mp4([item], self.root, n_workers=0)
        dataset = MP4Dataset(self.root)
        restored = dataset[0]
        self.assertEqual(tuple(restored["color"].shape), (2, 2, 3, 5, 7))
        self.assertAlmostEqual(restored["color"][0, 1].mean().item(), .5, delta=.025)
        self.assertAlmostEqual(restored["color"][1, 1].mean().item(), .75, delta=.025)
        with self.assertRaises(FileExistsError):
            save_to_mp4([item], self.root, n_workers=0)
        (self.root/"000000/color_view_00.mp4").unlink()
        with self.assertRaises(ValueError):
            dataset[0]

    def test_failed_encoder_never_publishes_partial_room(self):
        with patch("bevy_zeroverse_dataloader.video._encode", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_to_mp4([fixture()], self.root, n_workers=0)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
