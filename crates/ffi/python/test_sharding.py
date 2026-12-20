"""Each archived room reaches exactly one worker, including after spawn."""
import json
import os
import pickle
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from bevy_zeroverse_dataloader import ChunkedIteratorDataset, chunk_and_save
from test_indoor import sample


def seeds(items):
    return [json.loads(bytes(item["indoor_manifest"].tolist()))["seed"] for item in items]


def _train(rank, root):
    dist.init_process_group(
        backend="gloo", init_method=(root / "store").as_uri(), rank=rank,
        world_size=2, timeout=timedelta(seconds=60),
    )
    try:
        dataset = ChunkedIteratorDataset(root, shuffle=True, shuffle_seed=91)
        loader = DataLoader(dataset, batch_size=None, num_workers=rank + 1,
                            multiprocessing_context="spawn", persistent_workers=True)
        runs = []
        for epoch in (0, 1, 0):
            dataset.set_epoch(epoch)
            runs.append(seeds(loader))
        (root / f"rank-{rank}.json").write_text(json.dumps(runs))
        del loader
    finally:
        dist.destroy_process_group()


class ShardingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        chunk_and_save([sample(i) for i in range(17)], cls.root, samples_per_chunk=6,
                       color_codec="raw", compression=None, n_workers=0)

    def test_spawned_loader_keeps_its_parents_distributed_rank(self):
        # torch.distributed is initialized in the training process. Spawned
        # DataLoader workers import PyTorch with a fresh process group state.
        combined = []
        for rank in range(2):
            with (patch("torch.distributed.is_initialized", return_value=True),
                  patch("torch.distributed.get_rank", return_value=rank),
                  patch("torch.distributed.get_world_size", return_value=2)):
                dataset = ChunkedIteratorDataset(self.root)
            rows = seeds(DataLoader(dataset, batch_size=None, num_workers=1, multiprocessing_context="spawn"))
            combined.extend(rows)
        self.assertEqual(sorted(combined), list(range(17)))

    def test_balanced_rank_ranges_survive_different_local_worker_counts(self):
        for count in [1, 2, 4, 18]:
            ranks = []
            for rank in range(count):
                dataset = ChunkedIteratorDataset(self.root, rank=rank, world_size=count)
                local = []
                for wid in range(1 + rank % 3):
                    info = SimpleNamespace(id=wid, num_workers=1 + rank % 3)
                    with patch("torch.utils.data.get_worker_info", return_value=info):
                        local.extend(seeds(pickle.loads(pickle.dumps(dataset))))
                self.assertEqual(len(local), dataset.local_samples)
                ranks.append(local)
            self.assertLessEqual(max(map(len, ranks)) - min(map(len, ranks)), 1)
            self.assertEqual(sorted(i for rank in ranks for i in rank), list(range(17)))

    def test_invalid_rank_arguments(self):
        for rank, count in [(-1, 2), (1, 1), (2, 0), (0, None), (None, 2), (0, 2.5), (True, 2)]:
            with self.subTest(rank=rank, count=count), self.assertRaises(ValueError):
                ChunkedIteratorDataset(self.root, rank=rank, world_size=count)

    def test_persistent_workers_shuffle_reproducibly_without_dropping_samples(self):
        dataset = ChunkedIteratorDataset(self.root, shuffle=True, shuffle_seed=91)
        loader = DataLoader(dataset, batch_size=None, num_workers=1,
                            multiprocessing_context="spawn", persistent_workers=True)
        initial = seeds(loader)
        dataset.set_epoch(1)
        second = seeds(loader)
        self.assertNotEqual(initial, second)
        self.assertEqual(sorted(second), list(range(17)))
        dataset.set_epoch(0)
        self.assertEqual(initial, seeds(loader))

    @unittest.skipUnless(os.getenv("BEVY_ZEROVERSE_TEST_DISTRIBUTED") == "1"
                         and dist.is_available() and dist.is_gloo_available(),
                         "requires two local Gloo ranks and spawned data workers")
    def test_two_training_ranks_share_uneven_chunks(self):
        mp.spawn(_train, args=(self.root,), nprocs=2)
        left, right = (json.loads((self.root / f"rank-{r}.json").read_text()) for r in range(2))
        self.assertEqual(left[0], left[2])
        self.assertEqual(right[0], right[2])
        self.assertNotEqual(left[0], left[1])
        self.assertNotEqual(right[0], right[1])
        for l, r in zip(left, right, strict=True):
            self.assertEqual(sorted(l + r), list(range(17)))


if __name__ == "__main__":
    unittest.main()
