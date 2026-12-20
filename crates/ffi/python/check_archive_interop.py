"""Python side of bevy_zeroverse_burn's opt-in CPU archive interoperability test."""
import argparse
import json
from pathlib import Path

import torch

from bevy_zeroverse_dataloader import (
    FolderDataset, chunk_and_save, load_single_sample, save_to_folders,
)
from test_archive import voxels
from test_calibration import sample


def capture(mixed, index):
    item = sample(((7, 5), (5, 7) if mixed else (7, 5)), annotations=True)
    views = (view for frame in item["native_views"] for view in frame) if mixed else [item]
    for view in views:
        xyz = torch.zeros_like(view["color"])
        xyz[..., 0] = -.5 * (index + 1)
        xyz[..., 0, :] = 0.
        valid = torch.ones_like(xyz[..., :1], dtype=torch.uint8)
        valid[..., 0, 0, :] = 0  # Also include a *valid* (0,0,0) in each exposure.
        view.update(position=xyz, position_valid=valid)
    policy = json.dumps(dict(schema_version=1, ssaa_factor=index + 1))
    item["capture_sampling"] = torch.tensor(list(policy.encode()), dtype=torch.uint8)
    item.update(voxels(index + 2))
    return item


def compare(expected, actual):
    keys = ("intrinsics", "world_from_view", "image_size", "time_seconds_valid",
            "annotation_glass", "annotation_precision", "ovoxel_coords", "ovoxel_semantic")
    for name in keys:
        torch.testing.assert_close(actual[name], expected[name], check_dtype=False, rtol=0, atol=0)
    assert json.loads(bytes(actual["capture_sampling"])) == json.loads(bytes(expected["capture_sampling"]))
    for t in range(2):
        for v in range(2):
            for name in ("color", "position", "position_valid", "co_visibility", "co_visibility_valid",
                         "optical_flow", "optical_flow_valid", "optical_flow_visible"):
                def plane(room):
                    if "native_views" in room:
                        return room["native_views"][t][v][name]
                    return room[name][t, v]
                # The two JPEG encoders may round solid grey to adjacent bytes.
                torch.testing.assert_close(plane(actual), plane(expected), rtol=0,
                                           atol=2/255 if name == "color" else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "check"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for mixed in (False, True):
        root = args.directory / ("mixed" if mixed else "dense")
        rooms = [capture(mixed, i) for i in range(2)]
        if args.mode == "write":
            save_to_folders(rooms, root/"folders", n_workers=0)
            for name, codec, compression in (("raw", "raw", None), ("jpg", "jpeg", None),
                                              ("lz4", "raw", "lz4"), ("zst", "raw", "zstd")):
                chunk_and_save(rooms, root/name, samples_per_chunk=2, color_codec=codec,
                               compression=compression, n_workers=0)
        else:
            outputs = root/"rust"
            folders = FolderDataset(outputs)
            chunks = list(outputs.glob("*.safetensors*"))
            assert len(chunks) == 4 and len(folders) == 2
            for i, room in enumerate(rooms):
                compare(room, folders[i])
                for path in chunks:
                    compare(room, load_single_sample(path, i))


if __name__ == "__main__":
    main()
