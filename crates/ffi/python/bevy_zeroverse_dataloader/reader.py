"""Read individual captures or stream whole chunks through a PyTorch DataLoader."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import random
from typing import Optional
import warnings

import torch
from torch.utils import data as torch_data

from . import calibration, co_visibility, flow, native_views, rasters, storage, voxels
from .editing import SHARED
from .sharding import Shard
from .storage import ChunkDataError


def _warn_chunk_error(path: Path, exc: Exception, context: str) -> None:
    warnings.warn(
        f"skipping chunk {path} while {context}: {exc}",
        RuntimeWarning,
    )


def load_chunk(
    path: Path,
    *,
    jpeg_device: Optional[str] = None,
    keep_jpeg_on_device: bool = False,
):
    tensors, meta = storage.read(path)
    try:
        count = rasters.room_count(tensors)
        batch = rasters.decode_jpegs(tensors, jpeg_device, keep_jpeg_on_device)
        indexed = tuple(name + "_" for name in rasters.PER_ROOM)
        for key, tensor in tensors.items():
            if "_jpg_" not in key and not key.endswith("_shape") and not key.startswith(("native_", *indexed)):
                batch[key] = tensor

        if "native_camera_shape_v1" in tensors:
            if "color_shape" in tensors or native_views.IMAGE_FIELDS.intersection(batch):
                raise ValueError("mixed dense and native camera archive")
            batch["native_views"] = native_views.read_chunk(tensors, jpeg_device, keep_jpeg_on_device)
            if "native_flow_metadata" in tensors:
                batch["flow_metadata"] = tensors["native_flow_metadata"]
        else:
            grid = rasters.stored_shape(tensors["color_shape"])[:-1] if "color_shape" in tensors else None
            rasters.shape(batch, batched=True, expected=grid)
        flow.validate(batch)
        calibration.validate(batch)
        rasters.read_per_room(tensors, batch, count)
        co_visibility.validate(batch)
        voxels.validate(batch, count)

        if "object_obb_class_names" in meta and "object_obb_class_names" not in batch:
            batch["object_obb_class_names"] = storage.byte_tensor(meta["object_obb_class_names"].encode("utf-8"))
        return batch
    except Exception as exc:
        if isinstance(exc, ChunkDataError):
            raise
        raise ChunkDataError(path, f"failed to decode chunk ({exc})") from exc


def _sample_at(chunk, chunk_path, index):
    if index < 0:
        raise IndexError("negative chunk sample index")
    sample = {
        key: value if key in SHARED else value[index]
        for key, value in chunk.items() if not key.startswith("ovoxel_")
    }
    for key in rasters.PER_ROOM:
        if key in sample and not sample[key].numel():
            del sample[key]
    voxels.unpack(chunk, index, sample)
    sample["_chunk_path"] = str(chunk_path)
    sample["_sample_idx"] = index
    return sample


def load_single_sample(chunk_path: Path, sample_idx: int):
    return _sample_at(load_chunk(chunk_path), chunk_path, sample_idx)


def get_chunk_sample_count(path: Path, *, strict: bool = False) -> int:
    try:
        tensors, _ = storage.read(path)
        return rasters.room_count(tensors)
    except Exception as exc:
        if strict:
            raise
        _warn_chunk_error(path, exc, "reading sample count")
        return 0



class ChunkedIteratorDataset(torch_data.IterableDataset):
    """Stream each room once across ranks and DataLoader workers.

    Supply rank and world_size together, or construct on the training process
    after initializing torch.distributed. The default is a single rank.
    Global room counts can differ by one between ranks. No padding or dropping
    is performed here. Use shuffle_seed and set_epoch for repeatable shuffles.
    """

    def __init__(
        self,
        output_dir: Path,
        shuffle: bool = False,
        prefetch_chunks: int = 1,
        load_chunk_fn=None,
        cache_dir: Optional[Path] = None,
        jpeg_device: Optional[str] = None,
        keep_jpeg_on_device: bool = False,
        skip_corrupt_chunks: bool = False,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        shuffle_seed: Optional[int] = None,
    ):
        self._shard = Shard.resolve(rank, world_size)
        if shuffle_seed is not None and type(shuffle_seed) is not int:
            raise ValueError("shuffle_seed must be an integer")
        self.shuffle_seed = shuffle_seed
        # Spawned and persistent DataLoader workers observe the same epoch.
        self._epoch = (torch.zeros((), dtype=torch.int64).share_memory_()
                       if shuffle and shuffle_seed is not None else None)
        self.output_dir = Path(output_dir).resolve()
        self.shuffle = shuffle
        self.prefetch_chunks = max(0, int(prefetch_chunks))
        self.skip_corrupt_chunks = skip_corrupt_chunks
        if load_chunk_fn is None:
            self._load_chunk_fn = partial(
                load_chunk,
                jpeg_device=jpeg_device,
                keep_jpeg_on_device=keep_jpeg_on_device,
            )
        else:
            self._load_chunk_fn = load_chunk_fn
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.cache_file = self.output_dir / storage.INDEX

        self.chunk_files = storage.chunk_files(self.output_dir)
        self._rows = {}
        previous = storage.index_rows(self.output_dir)
        for path in self.chunk_files:
            identity = storage.fingerprint(path)
            row = previous.get(path)
            if row is None or row[0] != identity:
                count = get_chunk_sample_count(path, strict=not self.skip_corrupt_chunks)
                row = (identity, count)
            self._rows[path] = row
        self.chunk_sizes = [row[1] for row in self._rows.values()]
        # A local read failure must never move good rows to another rank or
        # worker in later epochs. Each process can skip a different bad file.
        self._partition_sizes = tuple(self.chunk_sizes)
        self.total_samples = sum(self.chunk_sizes)
        if previous != self._rows:
            storage.save_sizes(self.output_dir, self._rows)

    def __getstate__(self):
        # A dataset can also be built before distributed initialization and
        # serialized later, when the training rank is known.
        state = self.__dict__.copy()
        if self._shard is None:
            state["_shard"] = Shard.resolve()
        return state

    def _ranges(self, worker=None):
        shard = self._shard or Shard.resolve() or Shard(0, 1)
        return shard.ranges(self._partition_sizes, worker)

    @property
    def local_samples(self):
        """Number of indexed samples assigned to this rank, across its workers."""
        return sum(len(rows) for i, rows in self._ranges().items() if self.chunk_sizes[i])

    def set_epoch(self, epoch):
        """Choose the shuffle for the next iteration when shuffle_seed is set."""
        if type(epoch) is not int or not 0 <= epoch < (1 << 63):
            raise ValueError("epoch must be a nonnegative signed 64-bit integer")
        if self._epoch is not None:
            self._epoch.fill_(epoch)

    def _load_chunk(self, chunk_path: Path):
        return storage.cached_read(chunk_path, self.cache_dir, self._load_chunk_fn)

    def _result(self, idx, read):
        # Handle failures on the iterator thread so concurrent prefetches
        # cannot overwrite each other's size changes or double-decrement.
        path = self.chunk_files[idx]
        try:
            data = read()
            for key in ("fovy", "native_views", "color", "near"):
                if key in data and len(data[key]) != self.chunk_sizes[idx]:
                    raise ChunkDataError(path, "room count differs from the size index")
            return data
        except Exception as exc:
            if not self.skip_corrupt_chunks:
                raise
            self.total_samples -= self.chunk_sizes[idx]
            self.chunk_sizes[idx] = 0
            self._rows[path] = (self._rows[path][0], 0)
            _warn_chunk_error(path, exc, "loading chunk")
            storage.save_sizes(self.output_dir, self._rows)
            return None

    def _iter_chunks(self, chunk_indices: list[int]):
        if self.prefetch_chunks <= 0 or len(chunk_indices) <= 1:
            for idx in chunk_indices:
                chunk_data = self._result(idx, partial(self._load_chunk, self.chunk_files[idx]))
                if chunk_data is None:
                    continue
                yield idx, chunk_data
            return

        max_workers = min(self.prefetch_chunks, len(chunk_indices))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            iterator = iter(chunk_indices)
            pending = deque()
            for _ in range(max_workers):
                try:
                    idx = next(iterator)
                except StopIteration:
                    break
                pending.append((idx, executor.submit(self._load_chunk, self.chunk_files[idx])))

            while pending:
                idx, future = pending.popleft()
                chunk_data = self._result(idx, future.result)
                try:
                    next_idx = next(iterator)
                    pending.append(
                        (next_idx, executor.submit(self._load_chunk, self.chunk_files[next_idx]))
                    )
                except StopIteration:
                    pass
                if chunk_data is None:
                    continue
                yield idx, chunk_data

    def __iter__(self):
        worker = torch_data.get_worker_info()
        rows = self._ranges(worker)
        indices = [i for i in rows if self.chunk_sizes[i]]
        rng = random
        if self.shuffle:
            if self._epoch is not None:
                rng = random.Random(f"{self.shuffle_seed}:{int(self._epoch)}:{worker.id if worker else 0}")
            rng.shuffle(indices)
        for idx, chunk in self._iter_chunks(indices):
            local = rows[idx]
            if self.shuffle:
                local = list(local)
                rng.shuffle(local)
            for row in local:
                yield _sample_at(chunk, self.chunk_files[idx], row)
