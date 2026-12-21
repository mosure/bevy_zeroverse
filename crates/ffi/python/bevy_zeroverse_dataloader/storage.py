"""Serialization and same-filesystem publication of complete capture archives."""
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import torch
import lz4.frame as lz4
from safetensors import safe_open
from safetensors.torch import load, save, save_file
import zstandard as zstd


def byte_tensor(data: bytes):
    """Writable, owned metadata without a temporary list of Python integers."""
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


class ChunkDataError(RuntimeError):
    def __init__(self, path: Path, message: str):
        super().__init__(f"{path}: {message}")
        self.path = path


def _decompress(path):
    raw = path.read_bytes()
    if path.suffix == ".lz4":
        data, consumed = lz4.decompress(raw, return_bytes_read=True)
        if consumed != len(raw):
            raise ValueError("trailing LZ4 data")
        return data
    # Rust's streaming encoder can omit the uncompressed size. Check EOF
    # explicitly so a truncated trailer cannot pass as a complete capture.
    decoder = zstd.ZstdDecompressor().decompressobj()
    data = decoder.decompress(raw)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("incomplete or trailing zstd frame")
    return data


def read(path):
    """Use memory mapping for raw chunks. Keep optional safetensors metadata."""
    path = Path(path)
    try:
        if path.suffix not in {".lz4", ".zst"}:
            with safe_open(str(path), framework="pt", device="cpu") as file:
                return {key: file.get_tensor(key) for key in file.keys()}, file.metadata() or {}
        raw = _decompress(path)
        tensors = load(raw)
        # load() has validated the header, but unlike safe_open() doesn't
        # expose the metadata for an in-memory buffer.
        end = 8 + int.from_bytes(raw[:8], "little")
        meta = json.loads(raw[8:end]).get("__metadata__", {}) if raw.find(b'"__metadata__"', 8, end) >= 0 else {}
        return tensors, meta
    except Exception as exc:
        raise ChunkDataError(path, f"failed to read safetensors ({exc})") from exc


def write(path: Path, tensors, *, metadata=None):
    """Write and flush a private staging file. The owner publishes or removes it."""
    if path.suffix in {".lz4", ".zst"}:
        payload = memoryview(save(tensors, metadata=metadata))
        with path.open("xb") as file:
            if path.suffix == ".lz4":
                writer = lz4.open(file, "wb", content_checksum=True, source_size=len(payload))
            else:
                writer = zstd.ZstdCompressor(write_checksum=True).stream_writer(
                    file, size=len(payload), closefd=False)
            # Bound the compressed temporary bytes even for raw RGB
            # chunks which do not compress particularly well.
            with writer:
                block = 1024 * 1024
                for offset in range(0, len(payload), block):
                    writer.write(payload[offset:offset+block])
            file.flush()
            os.fsync(file.fileno())
    else:
        save_file(tensors, str(path), metadata=metadata)
        with path.open("rb+") as file:
            os.fsync(file.fileno())


def publish(path, tensors, *, metadata=None, replace=False):
    """Stage under a unique name so concurrent writers cannot unlink each other's files."""
    path = Path(path)
    with TemporaryDirectory(prefix=".chunk-", dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        write(tmp, tensors, metadata=metadata)
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)


def fingerprint(path):
    """Include replacement and modification, even if size and mtime were preserved."""
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size]


def write_index(path, data):
    """The size index is optional on read-only datasets."""
    try:
        with TemporaryDirectory(prefix=".index-", dir=path.parent) as parent:
            tmp = Path(parent) / path.name
            tmp.write_text(json.dumps(data))
            tmp.replace(path)
    except OSError:
        pass


def cached_read(source, directory, reader):
    """Recheck source identity under the lock and hold it through opening the cached data."""
    if directory is None or directory == source.parent.resolve():
        return reader(source)
    target = directory / source.name
    records = directory / ".zeroverse-cache"
    stamp = records / (source.name + ".json")
    try:
        records.mkdir(parents=True, exist_ok=True)
        with FileLock(stamp.with_suffix(".lock"), timeout=30):
            # A plain file at this path could itself be another dataset.
            # Only replace an entry created by this cache.
            identity = [str(source.resolve()), *fingerprint(source)]
            reuse = False
            if target.exists():
                try:
                    owner, previous = json.loads(stamp.read_text())
                except (OSError, TypeError, ValueError):
                    return reader(source)
                if previous != fingerprint(target):
                    return reader(source)
                reuse = owner == identity
            if not reuse:
                with TemporaryDirectory(prefix=".copy-", dir=directory) as stage:
                    tmp = Path(stage) / target.name
                    shutil.copyfile(source, tmp)
                    if fingerprint(source) != identity[1:]:
                        raise OSError("source changed during local copy")
                    tmp.replace(target)
                    marker = Path(stage) / "source.json"
                    marker.write_text(json.dumps([identity, fingerprint(target)]))
                    marker.replace(stamp)
            try:
                return reader(target)
            except Exception:
                stamp.unlink(missing_ok=True)
    except (OSError, TimeoutError):
        # Cache access is optional. Errors on the authoritative source
        # are handled by the caller's normal corrupt-chunk policy.
        pass
    return reader(source)


def sample_order(path):
    """Keep chunks, folders and videos in numeric order across padding boundaries."""
    prefix = path.name.split(".", 1)[0]
    if prefix.isascii() and prefix.isdecimal():
        return 0, int(prefix), path.name
    return 1, 0, path.name


def chunk_files(directory):
    suffixes = (".safetensors", ".safetensors.lz4", ".safetensors.zst")
    return sorted(
        (p for p in directory.iterdir() if p.name.endswith(suffixes) and p.is_file()),
        key=sample_order,
    )


INDEX = "chunk_sizes_cache.json"


def index_rows(directory):
    """Reuse only sizes for the same file at the same location.

    A single edit or appended chunk should not force decompression of a
    whole dataset on the next open.
    """
    try:
        data = json.loads((directory / INDEX).read_text())
        return {Path(path): (identity, size) for path, identity, size in zip(
            data["files"], data["fingerprints"], data["chunk_sizes"], strict=True)
            if type(size) is int and size > 0}
    except (OSError, TypeError, ValueError, KeyError):
        return {}


def save_sizes(directory, rows):
    write_index(directory / INDEX, {
        "files": list(map(str, rows)),
        "fingerprints": [identity for identity, _ in rows.values()],
        "chunk_sizes": [size for _, size in rows.values()],
        "invalid_files": [str(p) for p, (_, size) in rows.items() if size <= 0],
    })
