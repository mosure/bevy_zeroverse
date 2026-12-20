import math
import unittest
from qualify_indoor_stability import PROTOCOL, align_gpu_memory, blocked_trend, qualify


def complete_run():
    count = PROTOCOL["minimum_scenes"]
    warmup = PROTOCOL["minimum_warmup"]
    measured = count - warmup
    summary = dict(schema_version=2, pid=123, run_id="test", capture_engine="fixture",
                   scenes=count, warmup_scenes=warmup, total_wall_seconds=count,
                   config=dict(num_cameras=1, playback_steps=1), adapter="test",
                   measured_capture_seconds=measured, measured_completed_views=measured,
                   scenes_per_second=1., views_per_second=1.)
    rows = [dict(index=i, pid=123, run_id="test", wall_elapsed_seconds=i+1,
                 elapsed_seconds=1., preparation_seconds=.2, capture_seconds=.8,
                 views=1, completed_capture_requests=i+1, annotation_precision="float32_geometry",
                 staging_bytes=128, rss_bytes=2048, heap=dict(live_heap_bytes=512, mapped_bytes=128),
                 hal_memory=dict(command_encoders=12),
                 gpu_registry={key: dict(kept_from_user=8) for key in ("bind_groups","textures","buffers")})
            for i in range(count)]
    return summary, rows


class StabilityTests(unittest.TestCase):
    def test_all_annotations_needs_evidence_for_every_view_including_warmup(self):
        summary, rows = complete_run()
        protocol = dict(PROTOCOL, require_annotations=True)
        self.assertFalse(qualify(summary, rows, protocol)["accepted"])
        check = dict(checked_pixels=128, depth_position_p99_metres=1e-6,
                     depth_position_max_metres=2e-6, reprojection_p99_pixels=.0001,
                     reprojection_max_pixels=.001, normal_length_max_error=1e-7,
                     position_quantization_budget_p99_ratio=.25)
        for stride in (None, 16, 1):
            summary["annotation_validation_stride"] = stride
            for row in rows:
                row["annotation_alignment"] = [check] if stride and row["index"] % stride == 0 else []
            report = qualify(summary, rows, protocol)
            self.assertEqual(report["accepted"], stride == 1)
        self.assertEqual(report["annotation_coverage"]["checked_pixels"], 128 * len(rows))
        self.assertEqual(report["annotation_coverage"]["checked_views"], len(rows))
        rows[0]["annotation_alignment"] = [dict(check, reprojection_max_pixels=222.75)]
        report = qualify(summary, rows, protocol)
        self.assertFalse(report["accepted"])
        self.assertFalse(report["gates"]["checked_annotations_aligned"])
        for malformed in ([], [check, check], [dict(check, checked_pixels=True)],
                          [dict(check, depth_position_max_metres=float('nan'))]):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                rows[0]["annotation_alignment"] = malformed
                qualify(summary, rows, protocol)

    def test_shadow_control_is_preserved_for_matched_runs(self):
        summary, rows = complete_run()
        self.assertNotIn("individual_shadows", qualify(summary, rows)["workload"])
        for individual in (False, True):
            summary["individual_shadows"] = individual
            self.assertIs(qualify(summary, rows)["workload"]["individual_shadows"], individual)

    def test_a_finished_summary_cannot_hide_a_lost_intermediate_capture(self):
        summary, rows = complete_run()
        self.assertTrue(qualify(summary, rows)["accepted"])
        rows[137]["completed_capture_requests"] -= 1
        report = qualify(summary, rows)
        self.assertFalse(report["accepted"])
        self.assertFalse(report["gates"]["all_requested_captures"])

    def test_each_clip_needs_one_complete_camera_bank_per_timestep(self):
        summary, rows = complete_run()
        summary["config"].update(playback_steps=2, num_cameras=3)
        summary["measured_completed_views"] *= 6
        summary["views_per_second"] = 6.
        for row in rows:
            row.update(views=6, completed_capture_requests=(row["index"] + 1) * 2)
        self.assertTrue(qualify(summary, rows)["accepted"])
        rows[0]["completed_capture_requests"] = 1
        self.assertFalse(qualify(summary, rows)["gates"]["all_requested_captures"])

    def test_missing_or_impossible_memory_counters_do_not_certify_an_adapter(self):
        summary, rows = complete_run()
        for bad in (dict(heap=None), dict(hal_memory=None),
                    dict(hal_memory=dict(command_encoders=-1)),
                    dict(gpu_registry=dict(bind_groups=dict(kept_from_user=False)))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qualify(summary, rows[:-1] + [dict(rows[-1], **bad)])


    def test_noise_is_not_mistaken_for_growth(self):
        values = [1_500_000_000 + 20_000_000 * math.sin(i * .37) for i in range(2048)]
        self.assertLess(blocked_trend(values)["approximate_95pct_upper_slope"], 8192)

    def test_linear_leak_and_late_step_are_detected(self):
        for values in ([1_000_000_000 + i * 100_000 for i in range(2048)],
                       [1_000_000_000 + (200_000_000 if i >= 1500 else 0) for i in range(2048)]):
            self.assertGreater(blocked_trend(values)["approximate_95pct_upper_slope"], 8192)

    def test_short_windows_are_rejected(self):
        with self.assertRaises(ValueError):
            blocked_trend([1_000_000_000] * 128)

    def test_gpu_memory_uses_only_recent_preceding_observations(self):
        scenes = [{"completed_unix_seconds": t} for t in (1.1, 1.3, 1.6)]
        polls = [{"wall_unix_seconds": t, "process_gpu_memory_bytes": n}
                 for t, n in ((1, 100), (1.5, 200), (2, 300))]
        self.assertEqual(align_gpu_memory(scenes, polls, .6), [100, 100, 200])
        with self.assertRaisesRegex(ValueError, "missing or stale"):
            align_gpu_memory(scenes, polls, .2)
        polls[0]["process_gpu_memory_bytes"] = None
        with self.assertRaisesRegex(ValueError, "unavailable"):
            align_gpu_memory(scenes, polls, .6)


if __name__ == "__main__":
    unittest.main()
