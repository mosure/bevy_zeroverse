"""Live renderer, archive, pose and memory checks for an installed loader."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import tempfile
import time

import torch
from torch.utils.data import DataLoader
import unittest
import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

from bevy_zeroverse_dataloader import BevyZeroverseDataset, \
    ChunkedIteratorDataset, FolderDataset, MP4Dataset, \
    chunk_and_save, load_chunk, save_to_folders, save_to_mp4, write_sample, Sample, View, chunk_collate

def benchmark(dataloader):
    start = time.perf_counter()
    count = 0
    for batch in dataloader:
        count += 1
        if count == 100:
            break
    end = time.perf_counter()
    if count == 0:
        raise AssertionError("dataloader returned no batches")
    print(f"{count} batches in {end - start:.3f}s ({(end-start)/count:.4f}s per batch)")


class TestChunkedDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.editor = True
        cls.headless = True
        cls.num_cameras = 4
        cls.width = 640
        cls.height = 480
        cls.num_samples = 10
        cls.bytes_per_chunk = int(256 * 1024 * 1024)
        cls.samples_per_chunk = 3
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.output_dir = Path(temp.name)

        cls.dataset = BevyZeroverseDataset(
            cls.editor,
            cls.headless,
            cls.num_cameras,
            cls.width,
            cls.height,
            cls.num_samples,
            scene_type='room',
        )

        cls.addClassCleanup(cls.dataset.close)
        cls.chunk_paths = chunk_and_save(
            cls.dataset,
            cls.output_dir / 'chunk',
            bytes_per_chunk=cls.bytes_per_chunk,
            samples_per_chunk=cls.samples_per_chunk,
            n_workers=0,
        )

        save_to_folders(
            cls.dataset,
            cls.output_dir / 'fs',
            n_workers=0,
        )

        save_to_mp4(
            cls.dataset,
            cls.output_dir / 'mp4',
            n_workers=0,
        )

    def setUp(self):
        self.output_dir = type(self).output_dir
        self.chunk_paths = type(self).chunk_paths

    def test_benchmark_chunked_dataloader(self):
        chunked_dataset = ChunkedIteratorDataset(self.output_dir / 'chunk')
        dataloader = DataLoader(chunked_dataset, batch_size=1, shuffle=False)

        print("\nBenchmarking chunks:")
        benchmark(dataloader)

    def test_benchmark_folder_dataloader(self):
        chunked_dataset = FolderDataset(self.output_dir / 'fs')
        dataloader = DataLoader(chunked_dataset, batch_size=1, shuffle=False)

        print("\nBenchmarking folder:")
        benchmark(dataloader)

    def test_benchmark_mp4_dataloader(self):
        chunked_dataset = MP4Dataset(self.output_dir / 'mp4')
        dataloader = DataLoader(chunked_dataset, batch_size=1, shuffle=False)

        print("\nBenchmarking mp4:")
        benchmark(dataloader)

    def test_update_sample_in_chunk(self):
        """
        ensure `write_sample` edits exactly one sample in-place, including jpeg
        payloads, without disturbing its neighbours.
        """
        chunked_ds = ChunkedIteratorDataset(self.output_dir / 'chunk', shuffle=False)
        sample = next(iter(chunked_ds))

        chunk_path = Path(sample["_chunk_path"])
        sample_idx = sample["_sample_idx"]

        chunk_before = load_chunk(chunk_path)
        B = chunk_before["color"].shape[0]

        self.assertGreaterEqual(B, 1, "chunk unexpectedly empty")

        other_idx = (sample_idx + 1) % B if B > 1 else None
        if other_idx is not None:
            other_color_before = chunk_before["color"][other_idx].clone()

        new_color = torch.zeros_like(sample["color"])
        mod_sample = {
            **{k: v for k, v in sample.items() if k[0] != "_"},
            "color": new_color,
            "_chunk_path": str(chunk_path),
            "_sample_idx": sample_idx,
        }

        write_sample(mod_sample)

        chunk_after = load_chunk(chunk_path)
        updated_color = chunk_after["color"][sample_idx]

        self.assertLess(
            updated_color.mean().item(),
            0.05,
            "updated sample did not change as expected",
        )

        if other_idx is not None:
            other_color_after = chunk_after["color"][other_idx]
            self.assertTrue(
                torch.equal(other_color_before, other_color_after),
                "neighbouring sample was unintentionally modified",
            )

    def test_chunk_prefetch_overlap(self):
        if len(self.chunk_paths) < 2:
            self.skipTest("need at least two chunks to test prefetch")

        load_starts = {}

        def delayed_load(path: Path):
            load_starts[str(path)] = time.time()
            time.sleep(0.05)
            return load_chunk(path)

        chunked_ds = ChunkedIteratorDataset(
            self.output_dir / 'chunk',
            shuffle=False,
            prefetch_chunks=1,
            load_chunk_fn=delayed_load,
        )

        first_chunk = None
        first_chunk_end_time = None
        second_chunk = None

        for sample in chunked_ds:
            if first_chunk is None:
                first_chunk = sample["_chunk_path"]
            elif sample["_chunk_path"] != first_chunk:
                second_chunk = sample["_chunk_path"]
                first_chunk_end_time = time.time()
                break

        self.assertIsNotNone(second_chunk, "did not advance to a second chunk")
        self.assertIn(second_chunk, load_starts, "prefetch did not start next chunk load")
        self.assertLess(
            load_starts[second_chunk],
            first_chunk_end_time,
            "next chunk load did not start before finishing current chunk iteration",
        )

    def test_chunk_cache_local(self):
        cache_dir = self.output_dir / "chunk_cache"
        if cache_dir.exists():
            shutil.rmtree(cache_dir)

        def load_from_cache(path: Path):
            self.assertEqual(path.parent.resolve(), cache_dir.resolve())
            return load_chunk(path)

        chunked_ds = ChunkedIteratorDataset(
            self.output_dir / 'chunk',
            shuffle=False,
            prefetch_chunks=0,
            load_chunk_fn=load_from_cache,
            cache_dir=cache_dir,
        )

        sample = next(iter(chunked_ds))
        cached_path = cache_dir / Path(sample["_chunk_path"]).name
        self.assertTrue(cached_path.exists(), "chunk was not cached locally")

    def test_chunked_default_collate_cpu(self):
        chunked_dataset = ChunkedIteratorDataset(self.output_dir / 'chunk')
        dataloader = DataLoader(chunked_dataset, batch_size=1, shuffle=False)
        batch = next(iter(dataloader))
        self.assertFalse(
            batch["color"].is_cuda,
            "default collate should keep decoded JPEG batches on CPU",
        )

    def test_chunked_gpu_collate_keeps_jpeg_on_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available for GPU collate test")

        chunked_dataset = ChunkedIteratorDataset(
            self.output_dir / 'chunk',
            jpeg_device="cuda",
            keep_jpeg_on_device=True,
        )
        dataloader = DataLoader(
            chunked_dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda samples: chunk_collate(samples, device="cuda", non_blocking=True),
        )
        batch = next(iter(dataloader))
        self.assertTrue(
            batch["color"].is_cuda,
            "GPU collate should keep decoded JPEG batches on CUDA",
        )



class TestPoseTensorization(unittest.TestCase):
    def test_multistep_pose_shapes(self):
        world = np.eye(4, dtype=np.float32)
        views = [
            View(
                None,
                None,
                None,
                None,
                None,
                world,
                fovy=1.0,
                near=0.1,
                far=10.0,
                time=0.0,
                width=1,
                height=1,
            ),
            View(
                None,
                None,
                None,
                None,
                None,
                world,
                fovy=1.0,
                near=0.1,
                far=10.0,
                time=0.5,
                width=1,
                height=1,
            ),
        ]
        human_pose_steps = [
            [
                {
                    "bone_positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
                    "bone_rotations": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                },
                {
                    "bone_positions": np.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32),
                    "bone_rotations": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                },
            ],
            [
                {
                    "bone_positions": np.array([[2.0, 0.0, 0.0]], dtype=np.float32),
                    "bone_rotations": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                },
                {
                    "bone_positions": np.array([[3.0, 0.0, 0.0]], dtype=np.float32),
                    "bone_rotations": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                },
            ],
        ]
        sample = Sample(
            views,
            view_dim=1,
            aabb=np.zeros((2, 3), dtype=np.float32),
            object_obbs=[],
            human_poses=[],
            human_pose_steps=human_pose_steps,
            human_bone_names=["root", "spine"],
            human_bone_parents=[-1, 0],
            ovoxel=None,
        )
        tensors = sample.to_tensors()
        self.assertEqual(tuple(tensors["human_pose_position"].shape), (2, 2, 2, 3))
        self.assertEqual(tuple(tensors["human_pose_rotation"].shape), (2, 2, 2, 4))


def _measure_repeated_exports():
    # Allocate the renderer and its permanent pipelines once. Each run
    # thereafter exercises the same number of generated and written rooms.
    proc = psutil.Process()
    measurements = []
    with tempfile.TemporaryDirectory() as root, BevyZeroverseDataset(
            editor=False, headless=True, num_cameras=2, width=640, height=480,
            num_samples=6, scene_type="room") as dataset:
        for idx in range(4):
            paths = chunk_and_save(
                dataset, Path(root) / f"run_{idx}", samples_per_chunk=3,
                n_workers=0, memory_cleanup=True,
            )
            if len(paths) != 2:
                raise RuntimeError("incomplete memory benchmark")
            time.sleep(0.1)
            measurements.append(proc.memory_info().rss)
    return measurements


class TestMemoryUsage(unittest.TestCase):
    @unittest.skipIf(psutil is None, "psutil is required for memory checks")
    def test_chunk_generation_memory_stability(self):
        # The suite uses a different camera count elsewhere. Bevy supports
        # one renderer configuration per process, including after shutdown.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            warm, *runs = pool.submit(_measure_repeated_exports).result()
        self.assertLess(max(runs) - warm, 512 * 1024**2,
                        f"RSS after warmup and repeated exports: {[warm, *runs]}")


def main():
    unittest.main(module=__name__)

if __name__ == "__main__":
    main()
