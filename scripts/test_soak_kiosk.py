"""Check the native window sampler independently of the renderer."""
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from kiosk_frames import Frames, Probes, Snapshots, sample_pixels
from smoke_kiosk_window import white_edge
from soak_kiosk import RoomIntervals, StudioToggles, TraceTail, analyze_trace, parse_args, qualifies


class TestKioskSampler(unittest.TestCase):
    def test_resize_detects_full_exposed_strips_but_allows_bright_fixture_and_letterbox(self):
        from PIL import Image

        frame = Image.new('L', (120, 80), 33)
        frame.paste(255, (90, 5, 120, 32))
        self.assertFalse(white_edge(frame))
        for strip in [(110, 0, 120, 80), (0, 60, 120, 80)]:
            frame.paste(255, strip)
            self.assertTrue(white_edge(frame))
            frame.paste(0, strip)
            self.assertFalse(white_edge(frame))

    def test_submitted_grids_are_independent_of_installations_and_retries(self):
        def draw(seed, milliseconds, outcome="submitted", render=None):
            event = dict(seed=seed, outcome=outcome, elapsed_ms=milliseconds, render=render)
            return f"DEBUG bevy_zeroverse::studio_progress: Kiosk RGB {json.dumps(event)}"

        trace = analyze_trace([
            "INFO procedural_indoor seed=101 version=516",
            draw(101, 5000, render=dict(frames_missing_assets=1, frames_waiting_pipelines=23)),
            draw(102, 18000, "timed_out"),
            draw(103, 70, "failed"),
            draw(104, 225, render=dict(frames_waiting_pipelines=4)),
            draw(105, 75),
            'DEBUG Kiosk RGB {"seed":106,',
        ])
        self.assertEqual(trace["rooms_installed"], 1)
        self.assertEqual(trace["incomplete_draw_events"], 1)
        draws = trace["first_draws"]
        self.assertEqual((draws["submitted"], draws["failed"], draws["timed_out"]), (3, 1, 1))
        self.assertEqual(draws["mean_transition_ms"], 150)
        self.assertEqual(draws["longest_transition"]["seed"], 104)
        self.assertEqual(draws["last_failure"]["seed"], 103)
        self.assertEqual(draws["rooms_waiting_for_assets"], 1)
        self.assertEqual(draws["rooms_waiting_for_pipelines"], 2)
        self.assertNotIn("first_draws", analyze_trace(["INFO procedural_indoor seed=7 version=516"]))

    def test_exit_on_install_requires_the_requested_edge_and_a_clean_exit(self):
        args = parse_args(['--output', 'unused', '--exit-on-install', '2'])
        result = dict(elapsed_s=8, exit_code=0, escape_sent=True, missed_toggles=0,
                      panics=0, restart_attempts=0, rooms_installed=2, exit_install=2,
                      first_picture_s=4, flat_samples_after_start=0)
        self.assertTrue(qualifies(args, result))
        for change in (dict(exit_install=None, elapsed_s=args.seconds), dict(exit_install=3),
                       dict(first_picture_s=None), dict(exit_code=-11), dict(escape_sent=False)):
            self.assertFalse(qualifies(args, dict(result, **change)))
        args.exit_on_install = 1
        self.assertTrue(qualifies(args, dict(result, first_picture_s=None, exit_install=1, rooms_installed=1)))

    def test_tail_counts_split_messages_once(self):
        tail = TraceTail()
        first = tail.read(io.StringIO("INFO procedural_indoor seed=12"))
        self.assertEqual(first["rooms_installed"], 0)
        second = tail.read(io.StringIO("34 version=516\nINFO procedural_indoor seed=1235 version=516\n"))
        self.assertEqual((second["rooms_installed"], second["first_seed"], second["last_seed"]), (2, 1234, 1235))
        self.assertEqual(tail.read(io.StringIO(""))["rooms_installed"], 0)

    def test_installs_skips_and_upload_times_remain_separate(self):
        complete = dict(seed=200, elapsed_ms=90, stage_ms=dict(uploads=0, preparation=90),
                        cpu_material_fallback=False, staged_bytes=0, upload_batches=0)
        skipped = dict(count=1, reason="timed_out", progress=dict(seed=201, elapsed_ms=60001))
        next_room = dict(complete, seed=202, elapsed_ms=160, stage_ms=dict(uploads=120, preparation=40),
                         upload_batches=2, staged_bytes=8 << 20)
        result = analyze_trace([
            f"DEBUG bevy_zeroverse::studio_progress: Studio prepared {json.dumps(complete)}",
            "INFO procedural_indoor seed=200 version=516",
            "ERROR Studio room exceeded the 60-second generation deadline, skipping seed",
            f"DEBUG bevy_zeroverse::studio_progress: Studio skipped {json.dumps(skipped)}",
            f"DEBUG bevy_zeroverse::studio_progress: Studio prepared {json.dumps(next_room)}",
            "INFO procedural_indoor seed=202 version=516",
            'DEBUG bevy_zeroverse::studio_progress: Studio prepared {"seed":203,',
        ])
        self.assertEqual((result["rooms_installed"], result["skip_messages"]), (2, 1))
        self.assertEqual(result["incomplete_preparation_events"], 1)
        p = result["preparation"]
        self.assertEqual((p["completed"], p["mean_ms"]), (2, 125))
        self.assertEqual(p["max_stage_ms"]["uploads"], dict(seed=202, ms=120))
        self.assertEqual(p["max_stage_ms"]["preparation"], dict(seed=200, ms=90))
        self.assertEqual(p["staging"]["mean_MiB_per_batch"], 4)
        self.assertEqual(p["last_skipped"], skipped)

    def test_letterboxed_startup_is_separate_from_playback_and_fails_if_it_returns(self):
        from PIL import Image

        frames = Frames()
        display = Image.new('RGB', (640, 360))
        probe = (0., 0., 1., 1.)
        display.paste((6, 7, 8), (0, 12, 480, 288))
        loading = sample_pixels(display, probe)
        for t in [1, 3, 4]:
            self.assertTrue(frames.observe(t, loading)['flat'])
        self.assertIsNone(frames.first)
        display.paste((180, 141, 120), (10, 30, 250, 250))
        image = sample_pixels(display, probe)
        frames.observe(6, image)
        frames.observe(6.9, image)
        args = parse_args(['--output', 'unused', '--max-first-picture', '6', '--max-still', '1'])
        result = dict(elapsed_s=args.seconds, exit_code=0, escape_sent=True, missed_toggles=0,
                      panics=0, restart_attempts=0, rooms_installed=1, **frames.summary())
        self.assertTrue(qualifies(args, result))
        self.assertFalse(qualifies(args, dict(result, first_picture_s=6.1)))
        self.assertFalse(qualifies(args, dict(result, max_unchanged_s=1.1)))
        frames.observe(7, loading)
        self.assertEqual(frames.flat, 1)
        result.update(frames.summary())
        self.assertFalse(qualifies(args, result))

    def test_f1_on_install_skips_startup_and_counts_missed_transitions(self):
        hotkeys = StudioToggles(SimpleNamespace(toggle_every=None, toggle_on_install=True))
        sent = []

        def press():
            sent.append('F1')
            return True

        self.assertFalse(hotkeys.update(1, 1, press))
        self.assertFalse(hotkeys.update(2, 0, press))
        self.assertFalse(hotkeys.update(3, 1, lambda: False))
        self.assertTrue(hotkeys.update(4, 0, press))
        self.assertFalse(hotkeys.update(5, 0, press))
        self.assertTrue(hotkeys.update(6, 3, press))
        self.assertEqual((sent, hotkeys.count, hotkeys.missed), (['F1', 'F1'], 2, 2))

    def test_timer_retries_a_missing_window_without_catch_up_bursts(self):
        hotkeys = StudioToggles(SimpleNamespace(toggle_every=2, toggle_on_install=False))
        self.assertFalse(hotkeys.update(1, 1, lambda: True))
        self.assertFalse(hotkeys.update(2, 1, lambda: False))
        self.assertTrue(hotkeys.update(9, 1, lambda: True))
        self.assertFalse(hotkeys.update(9.1, 0, lambda: True))
        self.assertTrue(hotkeys.update(11, 0, lambda: True))
        self.assertEqual((hotkeys.count, hotkeys.missed), (2, 0))

    def test_each_tile_must_start_move_and_stay_visible(self):
        from PIL import Image

        args = parse_args(['--output', 'unused', '--tile', '0', '0', '.49', '1',
                           '--tile', '.51', '0', '1', '1', '--max-still', '1'])
        probes = Probes(args.probe, args.tile)
        frame = Image.new('RGB', (800, 400))
        frame.paste('red', (10, 10, 200, 200))
        base = dict(elapsed_s=args.seconds, exit_code=0, escape_sent=True, missed_toggles=0,
                    panics=0, restart_attempts=0, rooms_installed=1)
        probes.observe(0, frame)
        self.assertFalse(qualifies(args, dict(base, **probes.summary())))
        frame.paste('white', (450, 20, 750, 380))
        probes.observe(.4, frame)
        self.assertTrue(qualifies(args, dict(base, **probes.summary())))
        for t in [.8, 1.2, 1.6]:
            frame.paste('blue' if t == 1.2 else 'red', (20, 0, 220, 220))
            probes.observe(t, frame)
        result = dict(base, **probes.summary())
        self.assertLess(result['max_unchanged_s'], 1)
        self.assertGreater(result['tiles'][1]['max_unchanged_s'], 1)
        self.assertFalse(qualifies(args, result))
        frame.paste('black', (400, 0, 800, 400))
        row = probes.observe(1.7, frame)
        self.assertFalse(row['flat'])
        self.assertTrue(row['tiles'][1]['flat'])
        args.max_still = None
        self.assertFalse(qualifies(args, dict(base, **probes.summary())))

    def test_progress_labels_cannot_mask_a_stalled_or_blank_view(self):
        from PIL import Image

        frames = Frames()
        display = Image.new('RGB', (640, 360))
        display.paste('white', (330, 80, 550, 230))
        probe = (.45, .20, .9, .8)
        frames.observe(0, sample_pixels(display, probe))
        display.paste('red', (0, 0, 250, 360))
        self.assertEqual(frames.observe(4, sample_pixels(display, probe))['gap'], 4)
        display.paste('gray', (0, 0, 250, 360))
        row = frames.observe(9, sample_pixels(display, probe))
        self.assertEqual(row['delta'], 0)
        self.assertEqual(row['gap'], 9)
        display.paste('black', (330, 80, 550, 230))
        self.assertTrue(frames.observe(10, sample_pixels(display, probe))['flat'])
        self.assertEqual(frames.flat, 1)

    def test_long_run_reserves_images_for_late_flashes_and_preserves_aspect(self):
        from PIL import Image

        with TemporaryDirectory() as path:
            frames = Snapshots(SimpleNamespace(output=Path(path), max_snapshots=4,
                                               period=1, seconds=60, snapshot_every=5))
            sample = dict(delta=12., flat=False, previous_flash=0.)
            for t in range(58):
                frames.record(t, Image.new('RGB', (12, 8), (t, 0, 0)), dict(sample, t=t))
            self.assertEqual(frames.count, 3)
            row = dict(sample, t=58, previous_flash=12.)
            frames.record(58, Image.new('RGB', (12, 8), (58, 0, 0)), row)
            frames.record(59, None, dict(row, t=59))
            self.assertEqual(frames.count, 4)
            self.assertEqual(len(list(frames.folder.glob('*.png'))), 4)
            with Image.open(frames.folder / row['snapshot']) as strip:
                self.assertEqual(strip.size, (1920, 427))
                self.assertEqual([strip.getpixel((x, 50))[0] for x in (320, 960, 1600)],
                                 [56, 57, 58])

    def test_a_skipped_room_is_not_a_restart(self):
        result = analyze_trace([
            'INFO procedural_indoor seed=40 version=516',
            'WARN Studio could not prepare seed 41',
            'INFO procedural_indoor seed=42 version=516',
            'Kiosk: reopening the viewer at seed Some(43) (recovery 1)',
            'Kiosk lost the graphics device. Reopening at seed Some(44) (recovery 2)',
            "thread 'main' panicked at file.rs",
        ])
        self.assertEqual(result, dict(first_seed=40, last_seed=42, rooms_installed=2,
                                      restart_attempts=2, panics=1, skip_messages=1,
                                      seed_discontinuities=1))

    def test_sequence_wraps_at_u64_and_counts_repeats_and_jumps(self):
        result = analyze_trace(f'INFO procedural_indoor seed={seed} version=516'
                               for seed in [(1 << 64) - 1, 0, 1, 1, 4, 3])
        self.assertEqual(result['seed_discontinuities'], 3)
        self.assertEqual(result['skip_messages'], 0)

    def test_cold_rejection_is_counted_before_any_room_is_installed(self):
        result = analyze_trace([
            'ERROR procedural_indoor generation rejected: seed 10509: unable to place camera 0',
            'INFO procedural_indoor seed=10510 version=516',
        ])
        self.assertEqual(result['skip_messages'], 1)
        self.assertEqual(result['seed_discontinuities'], 0)

    def test_room_intervals_include_startup_and_a_stalled_final_room(self):
        intervals = RoomIntervals()
        intervals.observe(4., 1)
        intervals.observe(6., 1)
        self.assertEqual(intervals.longest, 4.)
        intervals.observe(12., 0)
        intervals.observe(13., 1)
        self.assertEqual(intervals.longest, 7.)
        intervals.observe(31., 0)
        self.assertEqual(intervals.longest, 18.)

    def test_transient_pixels_static_intervals_and_cuts(self):
        import numpy as np
        frames = Frames()
        black = np.zeros((4, 4, 3), dtype=np.int16)
        bright = black.copy()
        bright[1:] = 130
        dark = bright // 3
        frames.observe(0, black)
        frames.observe(.5, black)
        frames.observe(1, bright)
        frames.observe(2, bright)
        frames.observe(5, dark)
        frames.observe(6, dark)
        self.assertEqual(frames.first, 1)
        self.assertEqual(frames.longest_gap, 4)
        self.assertEqual(frames.flat, 0)
        self.assertEqual(frames.flashes, 0)
        frames.observe(7, black)
        row = frames.observe(8, dark)
        self.assertGreater(row['previous_flash'], 8)
        self.assertEqual(frames.flat, 1)
        self.assertEqual(frames.flashes, 1)
        # No update arrived after the last picture.
        frames.observe(20, dark)
        self.assertEqual(frames.longest_gap, 12)


if __name__ == '__main__':
    unittest.main()
