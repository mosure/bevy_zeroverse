"""Compare lossless dumps from gpu_selective_rgb, including full rig metadata."""
import argparse
from array import array
import json
import math
from pathlib import Path


def check_sample(reference, candidate, expected_count):
    full = json.loads((reference / "metadata.json").read_bytes())
    actual = json.loads((candidate / "metadata.json").read_bytes())
    expected_meta = full.pop("indoor_render_metadata")
    meta = actual.pop("indoor_render_metadata")
    # Includes the manifest, calibration, clocks, world transforms and animation.
    if full != actual or full["view_dim"] != 16 or len(full["views"]) != 128:
        raise ValueError(f"{candidate} changed the admitted rig or world")
    for key in ("camera_sensor", "camera_formats", "temporal_clip", "ssaa",
                "gi_settings", "shadows", "rgb_artifact_eligibility_sha256"):
        if meta[key] != expected_meta[key]:
            raise ValueError(f"{candidate} changed {key}")
    rows = meta.get("output_cameras_by_timestep", [list(range(16))] * 8)
    for key, values in expected_meta["rgb_artifacts"].items():
        if "applied_cameras" in key:
            values = [[i for i in row if i in emitted]
                      for row, emitted in zip(values, rows, strict=True)]
        if meta["rgb_artifacts"][key] != values:
            raise ValueError(f"{candidate} changed {key}")
    files = {f"{t}-{c}.rgb" for t, row in enumerate(rows) for c in row}
    if len(files) != expected_count or files != {p.name for p in candidate.glob("*.rgb")}:
        raise ValueError(f"{candidate} has missing or unexpected outputs")
    if reference.resolve() == candidate.resolve():
        raise ValueError("Choose a separate reference capture")
    differences = []
    for name in sorted(files):
        left, right = [(folder / name).read_bytes() for folder in (reference, candidate)]
        if left == right:
            continue
        if len(left) != len(right) or not left:
            raise ValueError(f"{candidate / name} has an incorrect size")
        peak = squared = 0.0
        for x, y in zip(array("f", left), array("f", right), strict=True):
            peak = max(peak, abs(x - y))
            squared += (x - y) ** 2
        differences.append(dict(plane=name, peak=peak, rmse=math.sqrt(squared / (len(left) // 4))))
    return dict(planes=len(files), identical=len(files)-len(differences), differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("planes", type=int, nargs="+", help="one expected count or one per clip")
    args = parser.parse_args()

    def clips(folder):
        return {p.parent.name for p in folder.glob("*/metadata.json")}

    indices = clips(args.reference)
    if not indices or indices != clips(args.candidate):
        raise ValueError("Expected matching nonempty capture sequences")
    counts = args.planes * len(indices) if len(args.planes) == 1 else args.planes
    result = {i: check_sample(args.reference / i, args.candidate / i, count)
              for i, count in zip(sorted(indices, key=int), counts, strict=True)}
    print(json.dumps(result, indent=2))
    if any(v["differences"] for v in result.values()):
        raise SystemExit("Pixel differences detected. Check the full-bank repeat separately.")


if __name__ == "__main__":
    main()
