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
