"""Measure the native kiosk's presented pixels on an isolated Linux X display.

Requires Xvfb, xauth, NumPy, Pillow with XCB and python-xlib. All screenshots
and key events target the private X server. Window samples complement the
submission-level instrumentation in viewer_profile and report_kiosk.py.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from kiosk_events import analyze_trace
from kiosk_x11 import kiosk, on_private_display, tap
from kiosk_frames import Probes, Snapshots


class RoomIntervals:
    """Measure room progress even while the previous camera keeps moving."""
    def __init__(self):
        self.last = self.longest = 0.

    def observe(self, t, installed):
        self.longest = max(self.longest, t - self.last)
        if installed:
            self.last = t


class StudioToggles:
    """Exercise F1 either on a timer or at the start of an optical handoff."""
    def __init__(self, args):
        self.interval = self.next = args.toggle_every
        self.on_install = args.toggle_on_install
        self.rooms = self.count = self.missed = 0

    def update(self, t, installed, send):
        self.rooms += installed
        if self.on_install:
            # Startup has no preceding room. Never count skipped seeds as
            # transitions or send a burst of keys to catch up on a slow poll.
            due = max(0, self.rooms - 1) - self.count - self.missed
            if due <= 0:
                return False
            self.missed += due - 1
        elif self.next is None or t < self.next:
            return False
        if not send():
            return False
        self.count += 1
        if self.interval:
            self.next = t + self.interval
        return True


def press(display, pid, key):
    from Xlib import X
    atom = display.intern_atom('_NET_WM_PID')
    for window in display.screen().root.query_tree().children:
        if window.get_attributes().map_state != X.IsViewable:
            continue
        owner = window.get_full_property(atom, X.AnyPropertyType)
        if owner is None or list(owner.value) != [pid]:
            continue
        tap(display, window, key)
        return True
    return False


class TraceTail:
    """Never split a seed or JSON event when polling a file as it grows."""

    def __init__(self):
        self.partial = ''

    def read(self, trace):
        data = self.partial + trace.read()
        lines = data.split('\n')
        self.partial = lines.pop()
        return analyze_trace(lines)


def sample(args, display, proc):
    from PIL import ImageGrab

    snapshots = Snapshots(args)
    start = time.monotonic()
    frames = Probes(args.probe, args.tile)
    peak_rss = last_report = 0
    toggles = StudioToggles(args)
    rooms = RoomIntervals()
    tail = TraceTail()
    installed = 0
    exit_install = None
    with (snapshots.folder / 'frames.jsonl').open('w') as log, \
            (args.output / 'trace.log').open(errors='replace') as trace:
        seed = None
        while proc.poll() is None:
            tick = time.monotonic()
            t = tick - start
            if t >= args.seconds:
                break
            trace_update = tail.read(trace)
            rooms.observe(t, trace_update['rooms_installed'])
            installed += trace_update['rooms_installed']
            if trace_update['last_seed'] is not None:
                seed = trace_update['last_seed']
            if args.exit_on_install and installed >= args.exit_on_install:
                exit_install = installed
                break
            if toggles.update(t, trace_update['rooms_installed'],
                              lambda: press(display, proc.pid, 'F1')):
                print(f'F1 at {t:.2f}s, installed seed {seed}', flush=True)
            frame = ImageGrab.grab(xdisplay=os.environ['DISPLAY']).convert('RGB')
            row = frames.observe(time.monotonic() - start, frame)
            row['installed_seed'] = seed
            row['f1_toggles'] = toggles.count
            try:
                pages = int(Path(f'/proc/{proc.pid}/statm').read_text().split()[1])
            except FileNotFoundError:
                break
            row['rss'] = round(pages * os.sysconf('SC_PAGE_SIZE') / 2**20, 1)
            peak_rss = max(peak_rss, row['rss'])
            snapshots.record(frames.samples, frame, row)
            print(json.dumps(row), file=log, flush=True)
            if t >= last_report:
                print(json.dumps(dict(**frames.summary(), t=row['t'], peak_rss_mib=peak_rss)), flush=True)
                last_report = t + 30
            time.sleep(max(0, args.period - (time.monotonic() - tick)))
    closing = time.monotonic()
    duration = closing - start
    rooms.observe(duration, 0)
    requested = proc.poll() is None and press(display, proc.pid, 'Escape')
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    return dict(**frames.summary(), elapsed_s=duration, peak_rss_mib=peak_rss,
                max_room_gap_s=rooms.longest,
                toggles=toggles.count, missed_toggles=toggles.missed,
                exit_code=proc.poll(), escape_sent=requested, snapshots=snapshots.count,
                shutdown_s=time.monotonic() - closing, exit_install=exit_install)


def measure(args):
    with kiosk(args) as (private, proc):
        result = sample(args, private, proc)
    log = args.output / 'trace.log'
    with log.open(errors='replace') as lines:
        result.update(analyze_trace(lines))
    result['passed'] = qualifies(args, result)
    report = json.dumps(result, indent=2)
    (args.output / 'summary.json').write_text(report + '\n')
    print(report)
    return int(not result['passed'])


def qualifies(args, result):
    finished = (result.get('exit_install') == args.exit_on_install
                if args.exit_on_install else result['elapsed_s'] >= args.seconds)
    tiles = result.get('tiles', [])
    if len(tiles) != len(args.tile):
        return False
    for region in (result, *tiles):
        # Closing on the first installation deliberately interrupts cold startup.
        picture = region['first_picture_s']
        if args.exit_on_install != 1 or args.max_first_picture is not None:
            if picture is None or (args.max_first_picture is not None and picture > args.max_first_picture):
                return False
        if region['flat_samples_after_start']:
            return False
        if args.max_still is not None and region['max_unchanged_s'] > args.max_still:
            return False
    return (
        finished and result['exit_code'] == 0 and result['escape_sent']
        and (not (args.toggle_every or args.toggle_on_install) or result['toggles'] > 0)
        and result['missed_toggles'] == 0
        and not result['panics'] and not result['restart_attempts']
        and (args.max_room_gap is None or result['max_room_gap_s'] <= args.max_room_gap)
        and (not args.require_sequential or
             not (result['skip_messages'] or result['seed_discontinuities']))
        and result['rooms_installed'] >= args.min_rooms
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('target/release/bevy_zeroverse'))
    parser.add_argument('--output', type=Path, required=True, help='new directory for measurements')
    parser.add_argument('--seconds', type=float, default=3600.)
    parser.add_argument('--period', type=float, default=.25, help='seconds between screenshots')
    parser.add_argument('--screen', default='1920x1080')
    parser.add_argument('--probe', nargs=4, type=float, default=(0., 0., 1., 1.),
                        metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
                        help='measure pixels inside these fractions of the display (default all)')
    parser.add_argument('--tile', nargs=4, type=float, action='append', default=[],
                        metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
                        help='apply picture and motion checks to an additional tile (repeatable)')
    parser.add_argument('--min-rooms', type=int, default=1)
    parser.add_argument('--exit-on-install', type=int, metavar='N',
                        help='send Escape as room N is installed, using --seconds as the time limit')
    parser.add_argument('--max-first-picture', type=float, help='limit seconds until visible content')
    parser.add_argument('--max-still', type=float, help='limit unchanged seconds after the first picture')
    parser.add_argument('--max-room-gap', type=float,
                        help='limit seconds without an installation, including startup and tail')
    parser.add_argument('--require-sequential', action='store_true',
                        help='fail on a skipped room, repeated seed or gap in installed seeds')
    toggle = parser.add_mutually_exclusive_group()
    toggle.add_argument('--toggle-every', type=float, help='toggle Studio with F1 every N seconds')
    toggle.add_argument('--toggle-on-install', action='store_true',
                        help='toggle Studio with F1 as each successor begins rendering')
    parser.add_argument('--snapshot-every', type=float, default=60.)
    parser.add_argument('--max-snapshots', type=int, default=500)
    parser.add_argument('options', nargs=argparse.REMAINDER, help='pass viewer arguments after --')
    args = parser.parse_args(argv)
    if args.options[:1] == ['--']:
        args.options.pop(0)
    for value in [args.seconds, args.period, args.snapshot_every, args.max_first_picture, args.max_still,
                  args.max_room_gap, args.toggle_every]:
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error('durations must be positive and finite')
    if not re.fullmatch(r'[1-9][0-9]*x[1-9][0-9]*', args.screen):
        parser.error('expected --screen WIDTHxHEIGHT')
    for x, y, right, bottom in (args.probe, *args.tile):
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
            parser.error('--probe and --tile require rectangles within [0,1] with positive area')
    if args.min_rooms < 0 or args.max_snapshots < 0:
        parser.error('counts must be nonnegative')
    if args.exit_on_install is not None and args.exit_on_install < max(1, args.min_rooms):
        parser.error('--exit-on-install must be positive and at least --min-rooms')
    return args


if __name__ == '__main__':
    sys.exit(on_private_display('soak_kiosk', parse_args()))
