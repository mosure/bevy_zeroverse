"""Exercise the chunk export queue and re-encoding through public APIs."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from bevy_zeroverse_dataloader import (
    ChunkedIteratorDataset, FolderDataset, chunk_and_save, load_single_sample, save_to_folders,
)
from bevy_zeroverse_dataloader import storage
from test_archive import fixture, voxels


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, samples, directory="out", size=1, **options):
        return chunk_and_save(samples, self.root/directory, samples_per_chunk=size,
                              color_codec="raw", compression=None, **options)

    def test_failed_chunk_never_publishes_later_results_and_can_resume(self):
        # Arrange for a later chunk to finish before an earlier failed chunk.
        later = threading.Event()
        save = storage.save_file
        def simulate(tensors, path, **kwargs):
            if Path(path).name.startswith("000001"):
                self.assertTrue(later.wait(timeout=5))
                raise OSError("disk full")
            save(tensors, path, **kwargs)
            if Path(path).name.startswith("000002"):
                later.set()
        rooms = [fixture(value=i/4) for i in range(4)]
        with patch.object(storage, "save_file", side_effect=simulate):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.write(rooms)
        self.assertEqual([p.name for p in (self.root/"out").iterdir()], ["000000.safetensors"])
        paths = self.write(rooms[1:], append=True)
        self.assertEqual([load_single_sample(p, 0)["color"].mean().item() for p in paths],
                         [0., .25, .5, .75])

    def test_budget_backpressure_and_bad_options(self):
        # A chunk larger than the byte budget must be allowed through alone.
        published = self.root/"out"/"000000.safetensors"
        options = dict(max_pending_bytes=1, writer_workers=3)
        class Sequential:
            def __len__(self):
                return 2
            def __getitem__(self, index):
                if index == 1 and not published.exists():
                    raise RuntimeError("reader ran ahead of the writer byte budget")
                return fixture()
        self.assertEqual(len(self.write(Sequential(), **options)), 2)
        for key in options:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write([fixture()], "bad", **{key: 0})
        with self.assertRaises(ValueError):
            self.write([fixture()], "bad", size=0)

    def test_exportable_iterator_does_not_leak_source_paths_or_fabricate_metadata(self):
        rooms = [fixture(), fixture()]
        del rooms[1]["capture_sampling"]
        self.write(rooms, "source", size=2)
        dataset = ChunkedIteratorDataset(self.root/"source")
        saved, = self.write(dataset, size=2)
        self.assertNotIn("capture_sampling", load_single_sample(saved, 1))
        self.assertEqual(json.loads(bytes(load_single_sample(saved, 0)["capture_sampling"]))["ssaa_factor"], 2)
        save_to_folders(dataset, self.root/"folders", n_workers=0)
        restored = FolderDataset(self.root/"folders")
        self.assertEqual(len(restored), 2)
        self.assertNotIn("_chunk_path", restored[0])
        self.assertNotIn("capture_sampling", restored[1])

    def test_mixed_unsigned_widths_and_unsorted_cells_stay_aligned(self):
        a = dict(fixture(), **voxels(2))
        b = dict(fixture(), **voxels(2))
        a["ovoxel_coords"] = a["ovoxel_coords"].to(torch.uint8)
        b["ovoxel_coords"] = torch.tensor([[300, 2, 1], [4, 5, 6]], dtype=torch.uint16)
        b["ovoxel_semantic"] = torch.tensor([400, 5], dtype=torch.uint16)
        b["ovoxel_resolution"] = torch.tensor([512], dtype=torch.uint32)
        b["ovoxel_base_color"][:, 0] = torch.tensor([5, 11], dtype=torch.uint8)
        path, = self.write([a, b], size=2)
        item = load_single_sample(path, 1)
        self.assertEqual(item["ovoxel_coords"].tolist(), [[4, 5, 6], [300, 2, 1]])
        self.assertEqual(item["ovoxel_base_color"][:, 0].tolist(), [11, 5])
        self.assertEqual(item["ovoxel_semantic"].tolist(), [5, 400])
        del b["ovoxel_coords"]
        with self.assertRaises(ValueError):
            self.write([b], "orphan")

    def test_index_reuses_unchanged_sizes_but_rechecks_modified_files(self):
        paths = chunk_and_save([fixture() for _ in range(3)], self.root, samples_per_chunk=1,
                               color_codec="raw", compression="zstd")
        with patch.object(storage, "_decompress", wraps=storage._decompress) as decompressions:
            self.assertEqual(ChunkedIteratorDataset(self.root).total_samples, 3)
            decompressions.assert_not_called()
            paths[0].write_bytes(paths[0].read_bytes())
            self.assertEqual(ChunkedIteratorDataset(self.root).total_samples, 3)
            decompressions.assert_called_once_with(paths[0])
            paths[1].write_bytes(paths[1].read_bytes()[:-3])
            with self.assertRaises(storage.ChunkDataError):
                ChunkedIteratorDataset(self.root)

    def test_prefetch_keeps_order_and_every_failed_chunk_is_counted_once(self):
        self.write([fixture(value=i/5) for i in range(5)])
        def load(path):
            i = int(path.stem)
            if i in [1, 3]:
                raise OSError("failed to read")
            return {"index": torch.tensor([i])}
        for depth in (0, 3):
            dataset = ChunkedIteratorDataset(self.root/"out", load_chunk_fn=load,
                                             prefetch_chunks=depth, skip_corrupt_chunks=True)
            with self.assertWarnsRegex(RuntimeWarning, "failed to read"):
                items = list(dataset)
            self.assertEqual([r["index"].item() for r in items], [0, 2, 4])
            self.assertEqual(dataset.total_samples, 3)
            self.assertEqual(dataset.chunk_sizes, [1, 0, 1, 0, 1])
            self.assertEqual(len(list(dataset)), 3)
        self.assertEqual(ChunkedIteratorDataset(self.root/"out").total_samples, 5)

    def test_local_cache_cannot_overwrite_replaced_dataset_files(self):
        path, = self.write([fixture(value=.25)])
        local = self.root/"local"
        data = ChunkedIteratorDataset(path.parent, cache_dir=local)
        self.assertEqual(next(iter(data))["color"].mean().item(), .25)
        other = local/path.name
        other.write_bytes(b"unrelated file")
        self.assertEqual(next(iter(data))["color"].mean().item(), .25)
        self.assertEqual(other.read_bytes(), b"unrelated file")

    def test_writer_keeps_partial_tail_unless_explicitly_excluded(self):
        items = [fixture()] * 5
        self.assertEqual(len(self.write(items, size=2, writer_workers=1)), 3)
        self.assertEqual(len(self.write(items, "exact", size=2, full_size_only=True)), 2)
        self.assertEqual(len(self.write(items, "empty", size=6, full_size_only=True)), 0)


if __name__ == "__main__":
    unittest.main()
