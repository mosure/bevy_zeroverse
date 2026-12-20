"""Capture integrity across dense, mixed-camera, compressed and filesystem datasets."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file, save, save_file
import torch
import zstandard as zstd

from bevy_zeroverse_dataloader import (
    ChunkDataError, ChunkedIteratorDataset, FolderDataset, Sample, View, chunk_and_save,
    encode_tensor_to_jpg, load_chunk, load_single_sample, save_to_folders, write_sample,
)


def fixture(mixed=False, value=0.25, factor=2):
    views = []
    for t in range(2):
        for i in range(2):
            w, h = (5, 7) if mixed and i else (7, 5)
            xyz = np.full((h, w, 4), [-.5, 1.25, 0., 1.], dtype=np.float32)
            xyz[0, 0] = [0., 0., 0., 1.]
            xyz[0, 1] = [0.] * 4
            calibration = dict(
                schema_version=1, lens_model="pinhole", lens_model_version=1,
                pixel_convention="top_left_corner_half_pixel_centers", image_size=[w, h],
                k=[[6., 0., w/2], [0., 6., h/2], [0., 0., 1.]],
            )
            views.append(View(
                color=np.full((h, w, 4), value, dtype=np.float32), depth=None, normal=None,
                optical_flow=None, position=xyz, world_from_view=np.eye(4), fovy=1., near=.1, far=50.,
                time=t, width=w, height=h, calibration=calibration, trajectory_progress=t,
            ))
    return Sample(views, 2, [[-1]*3, [1]*3], [], [], [], [], [], color_encoding="srgb",
                  annotation_glass="through", annotation_precision="float32_geometry",
                  sampling=json.dumps(dict(schema_version=1, ssaa_factor=factor))).to_tensors()


def voxels(n):
    return dict(
        ovoxel_coords=torch.arange(n * 3, dtype=torch.int32).reshape(n, 3),
        ovoxel_dual_vertices=torch.zeros((n, 3), dtype=torch.uint8),
        ovoxel_intersected=torch.zeros(n, dtype=torch.uint8),
        ovoxel_base_color=torch.zeros((n, 4), dtype=torch.uint8),
        ovoxel_semantic=torch.ones(n, dtype=torch.int32),
        ovoxel_semantic_labels=torch.tensor(list(b'["unlabeled","wall"]'), dtype=torch.uint8),
        ovoxel_resolution=torch.tensor([128], dtype=torch.int32),
        ovoxel_aabb=torch.tensor([[[-1.]*3, [1.]*3]]),
    )


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def chunk(self, samples, directory="chunk", codec="raw", compression=None):
        return chunk_and_save(samples, self.root/directory, samples_per_chunk=len(samples),
                              color_codec=codec, compression=compression, n_workers=0)[0]

    def test_position_hits_and_policies_survive_dense_and_mixed_roundtrips(self):
        for mixed in [False, True]:
            items = [fixture(mixed), fixture(mixed, factor=3)]
            folders = self.root/f"folders_{mixed}"
            save_to_folders(items, folders, n_workers=0)
            restored = [FolderDataset(folders)[1]]
            for codec, compression in [("raw", None), ("jpeg", "lz4"), ("raw", "zstd")]:
                path = self.chunk(items, f"{mixed}-{codec}-{compression}", codec, compression)
                restored.append(load_single_sample(path, 1))
            for item in restored:
                self.assertEqual(json.loads(bytes(item["capture_sampling"].tolist()))["ssaa_factor"], 3)
                self.assertEqual(item["annotation_glass"].item(), 1)
                self.assertEqual(item["annotation_precision"].item(), 1)
                for t in range(2):
                    for v in range(2):
                        for name in ["position", "position_valid"]:
                            expected = items[1]["native_views"][t][v][name] if mixed else items[1][name][t, v]
                            actual = item["native_views"][t][v][name] if mixed else item[name][t, v]
                            self.assertTrue(torch.equal(expected, actual))
                        validity = actual[0, :2, 0]
                        self.assertEqual(validity.dtype, torch.uint8)
                        self.assertEqual(validity.tolist(), [1, 0])

    def test_position_only_and_legacy_no_mask(self):
        item = fixture()
        del item["color"]
        path = self.chunk([item])
        tensors = load_file(path)
        self.assertEqual(tensors["color_shape"].tolist(), [1, 2, 2, 5, 7, 3])
        self.assertTrue(torch.equal(load_single_sample(path, 0)["position_valid"], item["position_valid"]))
        item.pop("position_valid")
        legacy = load_single_sample(self.chunk([item], "legacy"), 0)
        self.assertTrue(torch.equal(legacy["position"], item["position"]))
        self.assertNotIn("position_valid", legacy)

    def test_partial_invalid_position_or_policy_cannot_be_written_or_loaded(self):
        item = fixture()
        for key, value in [("position_valid", torch.zeros(1, dtype=torch.uint8)),
                           ("position_valid", torch.full_like(item["position_valid"], 2)),
                           ("position_valid", item["position_valid"].float()),
                           ("capture_sampling", torch.tensor(list(b"{}"), dtype=torch.uint8))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.chunk([{**item, key: value}])
        path = self.chunk([item])
        original = load_file(path)
        for i, value in enumerate((original["position_valid"].float(), original["position_valid"] * 2)):
            bad = self.root/f"{i}.safetensors"
            save_file(dict(original, position_valid=value), bad)
            with self.assertRaises(ChunkDataError):
                load_chunk(bad)
        for mixed in [False, True]:
            root = self.root/str(mixed)
            save_to_folders([fixture(mixed)], root, n_workers=0)
            np.savez(root/"000000/position_000_00.npz", position=np.zeros((5, 7, 3), np.float32))
            with self.assertRaises(ValueError):
                FolderDataset(root)[0]

    def test_broken_jpegs_are_not_reordered_or_cropped(self):
        original = load_file(self.chunk([fixture()], codec="jpeg"))
        for i, replacement in enumerate([None, "color_jpg_00", "color_jpg_-1", "color_jpg_4",
                                          "color_jpg_1", "color", "color_shape"]):
            data = dict(original)
            removed = data.pop("color_jpg_1")
            if replacement == "color_jpg_1":
                data[replacement] = encode_tensor_to_jpg(torch.zeros(6, 7, 3))
            elif replacement == "color":
                data["color_jpg_1"] = removed
                data["color"] = torch.zeros((1, 2, 2, 5, 7, 3))
            elif replacement == "color_shape":
                data["color_jpg_1"] = removed
                data[replacement] = torch.tensor([1, 2, 2, 7, 5, 3])
            elif replacement:
                data[replacement] = removed
            path = self.root/f"{i}.safetensors"
            save_file(data, path)
            with self.subTest(replacement=replacement), self.assertRaises(ChunkDataError):
                load_chunk(path)

    def test_zstd_unknown_frame_size_is_supported_but_truncation_is_not(self):
        path = self.root/"legacy.safetensors.zst"
        data = load_file(self.chunk([fixture()]))
        blob = zstd.ZstdCompressor(write_content_size=False).compress(save(data))
        path.write_bytes(blob)
        self.assertTrue(torch.equal(load_chunk(path)["color"], data["color"]))
        path.write_bytes(blob[:-1])
        with self.assertRaises(ChunkDataError):
            load_chunk(path)

    def test_sparse_fields_are_sliced_by_their_own_offsets_for_both_read_apis(self):
        samples = [dict(fixture(), **voxels(3)), fixture(), dict(fixture(), **voxels(7))]
        path = self.chunk(samples)
        items = list(ChunkedIteratorDataset(path.parent))
        for i, original in enumerate(samples):
            for item in (items[i], load_single_sample(path, i)):
                if i == 1:
                    self.assertNotIn("ovoxel_coords", item)
                    continue
                for name in ("ovoxel_coords", "ovoxel_semantic", "ovoxel_semantic_labels"):
                    self.assertTrue(torch.equal(original[name], item[name].to(original[name].dtype)))
        tensors = load_file(path)
        tensors["ovoxel_offsets"][2, 0] = 0
        invalid = self.root/"overlap.safetensors"
        save_file(tensors, invalid)
        with self.assertRaises(ChunkDataError):
            load_chunk(invalid)

    def test_failed_folder_write_can_be_retried(self):
        with patch("bevy_zeroverse_dataloader.folders.save_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_to_folders([fixture()], self.root, n_workers=0)
        self.assertEqual(list(self.root.iterdir()), [])
        save_to_folders([fixture()], self.root, n_workers=0)
        self.assertEqual(len(FolderDataset(self.root)), 1)

    def test_dense_and_native_edits_preserve_neighbours_and_inputs(self):
        for mixed in [False, True]:
            for codec, compression in [("jpeg", "lz4"), ("raw", None)]:
                path = self.chunk([fixture(mixed, .25), fixture(mixed, .75)], f"{mixed}-{codec}", codec, compression)
                before = load_single_sample(path, 0)
                room = load_single_sample(path, 1)
                if mixed:
                    room["native_views"][0][0]["color"].zero_()
                else:
                    room["color"].zero_()
                write_sample(room)
                self.assertEqual(room["_sample_idx"], 1)
                after, edited = (load_single_sample(path, i) for i in range(2))
                def first(sample, name):
                    return sample["native_views"][0][0][name] if mixed else sample[name]
                self.assertTrue(torch.equal(first(before, "color"), first(after, "color")))
                self.assertEqual(first(edited, "color").mean().item(), 0.)
                self.assertTrue(torch.equal(first(edited, "position_valid"), first(room, "position_valid")))
                self.assertTrue(torch.equal(room["capture_sampling"], edited["capture_sampling"]))

    def test_failed_or_concurrent_edits_preserve_committed_rooms(self):
        path = self.chunk([fixture(), fixture()])
        before = path.read_bytes()
        def edit(index, **fields):
            write_sample(dict(_chunk_path=str(path), _sample_idx=index, **fields))
        with self.assertRaises(IndexError):
            edit(-1, near=torch.tensor(0.))
        with self.assertRaises(ValueError):
            edit(0, near=torch.tensor(0.))
        with self.assertRaises(ValueError):
            edit(0, position_valid=torch.full((2, 2, 5, 7, 1), 2, dtype=torch.uint8))
        with patch("bevy_zeroverse_dataloader.storage.save_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                edit(1, near=torch.ones(2, 2, 1))
        self.assertEqual(before, path.read_bytes())
        with ThreadPoolExecutor(max_workers=2) as workers:
            edits = [workers.submit(edit, i, near=torch.full((2, 2, 1), i + .25)) for i in range(2)]
            for future in edits:
                future.result()
        self.assertEqual(load_chunk(path)["near"][:, 0, 0, 0].tolist(), [.25, 1.25])

    def test_cache_cannot_return_a_different_room_of_identical_size(self):
        first = self.chunk([fixture(value=.25)], "a")
        second = self.chunk([fixture(value=.75)], "b")
        self.assertEqual(first.stat().st_size, second.stat().st_size)
        def read(path):
            data = ChunkedIteratorDataset(path.parent, cache_dir=self.root/"cache")
            return next(iter(data))["color"].mean().item()
        self.assertEqual(read(first), .25)
        self.assertEqual(read(second), .75)
        second.write_bytes(first.read_bytes())
        self.assertEqual(read(second), .25)


if __name__ == "__main__":
    unittest.main()
