"""Known resource lifetimes and interrupted output for the kiosk report."""
import json
import unittest

from report_kiosk import summarize


def sample(frame, seed, generation, update, mib, gap=None, root=None):
    row = {
        "seed": seed, "generation": generation, "ready_update": update,
        "root": root, "extract_s": 0.1 * frame,
        "stage": "Ready" if generation is not None else "Compiling",
        "resident_bytes": mib << 20,
        "footprint_bytes": (mib - 1) << 20,
        "metal_allocated_bytes": (mib + 1) << 20,
        "heap": None,
        "render": {
            "frames": frame, "return_s": frame * 0.1, "window_returns": frame - 1,
            "last_window_return_s": None, "longest_window_gap_s": gap,
            "textures": 31, "texture_bytes": None,
        },
    }
    return (json.dumps(row) + "\n").encode()


class KioskTrace(unittest.TestCase):
    def test_failed_attempts_before_first_installed_root_survive_interrupt_and_reset(self):
        def traced(frame, count, reason):
            row = json.loads(sample(frame, None, None, 0, 22))
            row["render"]["retained_drawable_updates"] = frame - 1
            if count:
                row["last_skipped"] = dict(count=count, reason=reason,
                                            progress=dict(seed=frame, stage="uploads"))
            return json.dumps(row).encode() + b"\n"

        report = summarize([
            traced(1, 1, "rejected"), traced(2, 1, "rejected"),
            traced(3, 2, "failed"), traced(4, 0, None),
            traced(5, 1, "timed_out"), b'{"extract_s":',
        ])
        self.assertEqual(report["last"]["retained_drawable_updates"], 4)
        self.assertEqual(report["ready_visits"], 0)
        result = report["preparation"]
        self.assertEqual(result["completed"], 0)
        self.assertEqual(result["skipped_by_reason"], dict(rejected=1, failed=1, timed_out=1))
        self.assertEqual(result["last_skipped"]["progress"]["seed"], 5)

    def test_preparation_counts_repeated_roots_once_and_keeps_pending_seed_separate(self):
        def traced(frame, root, cpu, uploads, fallback=False):
            row = json.loads(sample(frame, 70, None, 0, 92, root=root))
            row["last_prepared"] = dict(seed=70, elapsed_ms=cpu + uploads, stage="ready",
                                        stage_ms=dict(preparation=cpu, uploads=uploads),
                                        cpu_material_fallback=fallback)
            row["preparation"] = dict(seed=71, stage="uploads", remaining_assets=12)
            return json.dumps(row).encode() + b"\n"

        report = summarize([
            traced(1, "3v0", 200, 70), traced(2, "3v0", 200, 70),
            traced(3, "3v1", 50, 100, True), b'{"render":',
        ])
        self.assertEqual(report["ready_visits"], 0)
        result = report["preparation"]
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["pending"]["seed"], 71)
        self.assertEqual(result["mean_ms"], 210)
        self.assertEqual(result["mean_stage_ms"], dict(preparation=125, uploads=85))
        self.assertEqual(result["max_stage_ms"]["uploads"], dict(ms=100, seed=70))
        self.assertEqual(result["longest_completed"]["elapsed_ms"], 270)
        self.assertEqual(result["cpu_material_fallbacks"], 1)

        self.assertNotIn("staging", result)

    def test_background_uploads_ignore_startup_and_count_the_whole_retry_only_once(self):
        def traced(frame, seed, batches, mib):
            row = json.loads(sample(frame, seed, 1, 1, 92, root=f"3v{seed}"))
            row["last_prepared"] = dict(seed=seed, elapsed_ms=120, stage="ready",
                                        stage_ms=dict(uploads=120), upload_batches=batches,
                                        staged_bytes=mib * 2**20, cpu_material_fallback=seed == 73)
            return json.dumps(row).encode() + b"\n"

        report = summarize([
            traced(1, 71, 0, 0), traced(2, 72, 5, 36),
            traced(3, 72, 5, 36), traced(4, 73, 7, 48),
        ])
        self.assertEqual(report["preparation"]["staging"], dict(
            rooms=2, batches=12, bytes=84 * 2**20, mean_batches_per_room=6,
            mean_MiB_per_batch=7, largest_room=dict(seed=73, batches=7, bytes=48 * 2**20),
        ))

    def test_align_revisits_and_keep_overlapping_memory_readings_separate(self):
        rows = [
            sample(1, 72, None, 0, 20),
            sample(3, 72, 1, 1, 40, 1.2),
            sample(5, 72, 1, 3, 28),
            sample(9, 72, 2, 3, 29),
            sample(14, 73, 3, 3, 35),
            sample(15, 72, 4, 1, 32, 2.1),
            sample(17, 72, 4, 3, 30),
            sample(22, 72, 4, 8, 24),
        ]
        report = summarize(rows)
        self.assertEqual(report["ready_visits"], 4)
        self.assertEqual(report["peaks"]["resident_MiB"]["value"], 40)
        self.assertEqual(report["peaks"]["metal_allocated_MiB"]["value"], 41)
        self.assertEqual(report["peaks"]["footprint_MiB"]["value"], 39)
        self.assertNotIn("texture_MiB", report["peaks"])
        self.assertEqual(report["longest_window_gap"]["observed_by_frame"], 15)
        repeat = report["repeated_room"]
        self.assertEqual(repeat["visits_at_ready_update_3"], 3)
        self.assertEqual(repeat["first"]["values"]["resident_MiB"], 28)
        self.assertEqual(repeat["last"]["values"]["resident_MiB"], 30)
        self.assertNotIn("repeated_room", summarize(rows, 73))

    def test_accept_only_an_unfinished_final_record(self):
        start = sample(1, None, None, 0, 20)
        report = summarize([start, b'{"seed":'])
        self.assertTrue(report["partial_final_line"])
        self.assertEqual(report["ready_visits"], 0)
        for bad in ([], [start, b"bad\n"], [start, start]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_replacement_before_first_draw_is_distinct_from_a_pending_last_room(self):
        report = summarize([
            sample(1, 232, None, 0, 28, root="3v0"),
            sample(12, 232, None, 0, 29, root="3v0"),
            sample(13, 232, None, 0, 30, root="3v1"),
            sample(24, 232, 2, 1, 33, root="3v1"),
            sample(25, 232, None, 0, 34, root="3v1"),
            sample(27, 233, None, 0, 27, root="4v0"),
        ])
        self.assertEqual(report["ready_visits"], 1)
        first = report["first_exposure"]
        self.assertEqual(first["replaced_before_ready"], 1)
        self.assertEqual(first["last_replaced"]["root"], "3v0")
        self.assertEqual(first["longest_completed"]["root"], "3v1")
        self.assertEqual(first["longest_completed"]["observed_s"], 1.1)
        self.assertEqual(first["still_waiting"]["seed"], 233)
