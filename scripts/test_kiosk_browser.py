"""Device-independent checks for the packaged kiosk qualification script."""
import argparse
import contextlib
import io
import unittest

from smoke_kiosk_browser import extent, kiosk_query, parse_args, qualify


def draws():
    return [dict(frame=i, levels=42, contrast=18, values=[30, 180, 20]) for i in range(1, 5)]


class BrowserProbeTests(unittest.TestCase):
    def test_stationary_fixture_detects_transient_corruption(self):
        samples = draws()
        samples[1]['values'] = [80, 10, 60]
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            qualify(70, samples, True)
        self.assertEqual(qualify(71, samples, False)['frame'], 1)

    def test_blank_anywhere_in_the_handoff_fails(self):
        for frame in range(4):
            samples = draws()
            samples[frame].update(levels=1, contrast=0)
            with self.assertRaisesRegex(RuntimeError, f'flat frame {frame + 1}'):
                qualify(48, samples, False)
        with self.assertRaisesRegex(RuntimeError, 'expected four'):
            qualify(48, draws()[:3], False)

    def test_low_light_is_allowed_outside_controlled_fixtures(self):
        samples = draws()
        samples[-1].update(levels=12, contrast=2)
        self.assertNotIn('values', qualify(44, samples, False))
        with self.assertRaisesRegex(RuntimeError, 'flat'):
            qualify(70, samples, False)

    def test_each_occupied_grid_tile_must_render_on_every_draw(self):
        samples = draws()
        for sample in samples:
            sample['tiles'] = [dict(levels=42, contrast=18) for _ in range(3)]
        # The fourth cell of this two-by-two grid is deliberately empty.
        self.assertEqual(len(qualify(4700, samples, False, 3)['tiles']), 3)
        with self.assertRaisesRegex(RuntimeError, '3 tiles, expected 4'):
            qualify(4700, samples, False, 4)
        samples[1]['tiles'][2].update(levels=1, contrast=0)
        with self.assertRaisesRegex(RuntimeError, 'flat tile 2 on frame 2'):
            qualify(4700, samples, False, 3)

    def test_default_query_and_explicit_grid_overrides(self):
        self.assertEqual(kiosk_query(parse_args([])), '?kiosk')
        args = parse_args(['--seed', '0', '--cameras', '3', '--resolution', '384x216',
                           '--density', '.95', '--human-density', '0', '--regenerate-ms', '6000'])
        self.assertEqual(kiosk_query(args), '?kiosk&indoor_seed=0&width=384&height=216'
                         '&num_cameras=3&indoor_density=0.95&indoor_human_density=0.0&regenerate_ms=6000')

    def test_fixed_and_widescreen_sessions(self):
        self.assertEqual(parse_args(['--transitions']).resolution, (192, 192))
        args = parse_args(['--resolution', '320', '--viewport', '1024x768'])
        self.assertEqual((args.resolution, args.viewport), ((320, 320), (1024, 768)))
        self.assertEqual(extent('384x216'), (384, 216))
        for bad in ('-6', '0x320', '200x', '320x240x4'):
            with self.assertRaises(argparse.ArgumentTypeError):
                extent(bad)

    def test_invalid_bounds_and_conflicting_playback(self):
        for args in (['--max-gap-ms', 'inf'], ['--max-gap-ms', 'nan'], ['--max-gap-ms', '-1'],
                     ['--seed', str(1 << 64)], ['--rooms', '0'],
                     ['--cameras', '0'], ['--cameras', '257'], ['--human-density', 'nan'],
                     ['--density', '1.1'], ['--transitions', '--cameras', '3'],
                     ['--transitions', '--human-density', '0'],
                     ['--transitions', '--regenerate-ms', '4000']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
