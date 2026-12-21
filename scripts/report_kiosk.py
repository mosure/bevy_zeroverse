#!/usr/bin/env python3
"""Summarize a running or interrupted kiosk or viewer_profile trace.

Window returns include initial clears. They do not measure display scanout.
Keep Metal allocations, physical footprint, RSS and reserved blocks separate.
"""

import argparse
import json
from pathlib import Path

from kiosk_events import Preparations, analyze_trace


def measurements(row):
    values = {}
    for section, fields in (
        (None, ("resident_bytes", "footprint_bytes", "metal_allocated_bytes",
                "metal_recommended_bytes")),
        ("heap", ("live_heap_bytes",)),
        ("allocator", ("live_bytes", "reserved_bytes")),
        ("render", ("mesh_slab_bytes", "texture_bytes", "buffer_bytes", "buffers",
                    "textures", "texture_views", "bind_groups", "render_pipelines",
                    "pooled_and_live_encoders")),
    ):
        data = row if section is None else row.get(section) or {}
        for key in fields:
            value = data.get(key)
            if value is None:
                continue
            name = f"{section}_{key}" if section == "allocator" else key
            if name.endswith("_bytes"):
                name = name.removesuffix("_bytes") + "_MiB"
                value = round(value / 2**20, 2)
            values[name] = value
    return values


def summarize(lines, seed=None):
    """Keep constant space even for a long unattended kiosk run."""
    last = first_repeat = last_repeat = previous = None
    root = waiting = last_missed = slowest = None
    missed = 0
    rows = visits = matches = 0
    peaks = {}
    gap = None
    incomplete = False
    preparations = Preparations()
    for line in lines:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            incomplete = True  # Interrupted during the final write.
            break
        r = row["render"]
        if last is not None and r["frames"] <= last["frames"]:
            raise ValueError("expected a single run in increasing frame order")
        rows += 1
        preparations.observe(row)
        last = dict(seed=row["seed"], root=row.get("root"), generation=row["generation"], stage=row["stage"],
                    frames=r["frames"], window_returns=r["window_returns"],
                    elapsed_s=r["return_s"], last_window_return_s=r["last_window_return_s"])
        if "retained_drawable_updates" in r:
            last["retained_drawable_updates"] = r["retained_drawable_updates"]
        # A final room can still be warming, even in a gracefully stopped run.
        # Count a missing first exposure only once another root is installed.
        if last["root"] is not None and last["stage"] is not None and last["seed"] is not None:
            if root != last["root"]:
                if waiting is not None:
                    last_missed = waiting
                    missed += 1
                root = last["root"]
                waiting = dict(root=root, seed=last["seed"], first_seen_s=row["extract_s"])
            if waiting is not None:
                waiting["stage"] = last["stage"]
                waiting["observed_s"] = round(row["extract_s"] - waiting["first_seen_s"], 4)
                if last["stage"] == "Ready" and last["generation"] is not None:
                    if slowest is None or waiting["observed_s"] > slowest["observed_s"]:
                        slowest = waiting
                    waiting = None
        duration = r.get("longest_window_gap_s")
        if duration is not None and (gap is None or duration > gap["seconds"]):
            gap = dict(seconds=duration, observed_by_frame=r["frames"], seed=row["seed"])
        values = measurements(row)
        for key, value in values.items():
            if key not in peaks or value > peaks[key]["value"]:
                peaks[key] = dict(value=value, seed=row["seed"], frame=r["frames"])
        if row["stage"] != "Ready" or row["generation"] is None:
            continue
        visit = row["seed"], row["generation"]
        if visit != previous:
            visits += 1
            previous = visit
        if seed is None:
            seed = row["seed"]
        if row["seed"] == seed and row.get("ready_update") == 3:
            matches += 1
            last_repeat = dict(generation=row["generation"], frame=r["frames"], values=values)
            if first_repeat is None:
                first_repeat = last_repeat
    if not rows:
        raise ValueError("no completed residency records")
    result = dict(records=rows, partial_final_line=incomplete, ready_visits=visits,
                  last=last, longest_window_gap=gap, peaks=peaks)
    if preparations.count or preparations.latest or preparations.last_skipped:
        result["preparation"] = preparations.summary()
    if root is not None:
        result["first_exposure"] = dict(replaced_before_ready=missed, last_replaced=last_missed,
                                        still_waiting=waiting, longest_completed=slowest)
    if matches >= 2:
        result["repeated_room"] = dict(seed=seed, visits_at_ready_update_3=matches,
                                       first=first_repeat, last=last_repeat)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="viewer_profile .residency.jsonl or launcher trace.log")
    parser.add_argument("--launcher", action="store_true", help="read a native kiosk log from soak_kiosk.py")
    parser.add_argument("--seed", type=int, help="compare visits for this seed (default first ready)")
    args = parser.parse_args()
    if args.launcher and args.seed is not None:
        parser.error("--seed compares ready updates in viewer_profile traces only")
    try:
        if args.launcher:
            with args.trace.open(errors="replace") as file:
                result = analyze_trace(file)
        else:
            with args.trace.open("rb") as file:
                result = summarize(file, args.seed)
        print(json.dumps(result, indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
