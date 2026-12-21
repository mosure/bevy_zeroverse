"""Bounded, ordered chunk export. Encoding can run ahead of disk publication."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
from itertools import takewhile
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Optional

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import native_views, packing, storage


def numeric_prefix(s: str) -> int | None:
    digits = "".join(takewhile(str.isdigit, s))
    return int(digits) if digits else None


def _export_batch(samples):
    # Keep batched __getitems__ for live lookahead, but don't stack every
    # plane only to unstack and copy it again in the writer.
    return [{name: value for name, value in sample.items()
             if name not in ("_sample_idx", "_chunk_path") and value is not None}
            for sample in samples]


def export_loader(dataset, batch_size, workers, prefetch_factor=2, pin_memory=False,
                  persistent_workers=False):
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      pin_memory=pin_memory, collate_fn=_export_batch,
                      prefetch_factor=max(1, prefetch_factor) if workers else None,
                      persistent_workers=bool(workers and persistent_workers))


def _chunks(batches, progress, samples_per_chunk, bytes_per_chunk, full_size_only):
    chunk, size = [], 0
    for batch in batches:
        progress.update(len(batch))
        for sample in batch:
            chunk.append(sample)
            size += native_views.byte_count(sample)
            if (len(chunk) >= samples_per_chunk if samples_per_chunk else size >= bytes_per_chunk):
                yield chunk, size
                chunk, size = [], 0
    if chunk and not full_size_only:
        yield chunk, size


def _stage(path, samples, codec, quality):
    storage.write(path, packing.pack(samples, codec, quality))
    return path


def chunk_and_save(
    dataset,
    output_dir: Path,
    bytes_per_chunk: Optional[int] = 256 * 1024**2,
    samples_per_chunk: Optional[int] = None,
    n_workers: int = 0,
    jpg_quality: int = 75,
    color_codec: Literal["jpeg", "raw"] = "jpeg",
    compression: Optional[Literal["lz4", "zstd"]] = "lz4",
    full_size_only: bool = False,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
    persistent_workers: bool = True,
    memory_cleanup: bool = False,
    append: bool = False,
    *,
    writer_workers: int = 2,
    max_pending_bytes: int = 512 * 1024**2,
) -> list[Path]:
    """Encode chunks concurrently and publish only the completed prefix.

    samples_per_chunk takes precedence over bytes_per_chunk. The pending
    byte limit counts source tensors in submitted jobs. One oversized chunk
    runs alone. Reader prefetch, the current batch and codec scratch buffers
    need additional space. append=True expects only additional rooms.
    """
    if compression not in {None, "lz4", "zstd"}:
        raise ValueError(f"unsupported compression {compression!r}")
    if color_codec not in {"jpeg", "raw", "jpg"}:
        raise ValueError(f"color_codec must be 'jpeg' or 'raw', got {color_codec!r}")
    if color_codec == "jpg":
        color_codec = "jpeg"
    limit = bytes_per_chunk if samples_per_chunk is None else samples_per_chunk
    if any(type(n) is not int or n <= 0 for n in (limit, writer_workers, max_pending_bytes)):
        raise ValueError("chunk size, writer_workers and max_pending_bytes must be positive integers")

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    paths = storage.chunk_files(output_dir)
    rows = storage.index_rows(output_dir) if paths else {}
    first = 0
    if paths:
        if not append:
            raise ValueError("output already contains chunks; use a new directory, or append=True with a dataset containing only additional samples")
        indices = [numeric_prefix(p.name) for p in paths]
        if None in indices or len(set(indices)) != len(indices):
            raise ValueError("append requires unique numeric chunk indices")
        first = max(indices) + 1

    suffix = {None: "", "lz4": ".lz4", "zstd": ".zst"}[compression]
    loader = export_loader(dataset, samples_per_chunk or 1, n_workers, prefetch_factor,
                           pin_memory, persistent_workers)
    try:
        total = len(dataset)
    except TypeError:
        total = None  # IterableDataset may have no length.
    pending = deque()
    queued = 0

    def commit_next():
        nonlocal queued
        future, size, count = pending.popleft()
        staged = future.result()
        final = output_dir / staged.name
        os.link(staged, final)  # atomic create without replacing another writer's file
        staged.unlink()
        paths.append(final)
        rows[final.resolve()] = storage.fingerprint(final), count
        queued -= size
        if memory_cleanup:
            torch.cuda.empty_cache()
            gc.collect()

    with TemporaryDirectory(prefix=".chunks-", dir=output_dir) as staging, \
            tqdm(total=total, unit="sample", desc="processing") as progress, \
            ThreadPoolExecutor(max_workers=writer_workers) as executor:
        chunks = _chunks(loader, progress, samples_per_chunk, bytes_per_chunk, full_size_only)
        try:
            for index, (samples, size) in enumerate(chunks, first):
                while pending and queued + size > max_pending_bytes:
                    commit_next()
                path = Path(staging) / f"{index:06}.safetensors{suffix}"
                job = executor.submit(_stage, path, samples, color_codec, jpg_quality)
                pending.append((job, size, len(samples)))
                queued += size
                while pending and (len(pending) >= 2 * writer_workers or queued >= max_pending_bytes
                                   or pending[0][0].done()):
                    commit_next()
            while pending:
                commit_next()
        finally:
            for future, _, _ in pending:
                future.cancel()
    if rows:
        storage.save_sizes(output_dir, rows)
    return paths
