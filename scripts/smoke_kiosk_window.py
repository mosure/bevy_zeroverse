"""Exercise a real X11 kiosk window on an isolated Xvfb display with Openbox.

Use the ordinary kiosk soak to check continuous playback. Here a window can
legitimately lose its contents while unmapped. Measure the first picture after
each restore and require subsequent room progress and a graceful Escape exit.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kiosk_events import analyze_trace
from kiosk_x11 import kiosk, on_private_display, tap


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('target/release/bevy_zeroverse'))
    parser.add_argument('--output', type=Path, required=True, help='new directory for measurements')
    parser.add_argument('--cycles', type=int, default=4)
    parser.add_argument('options', nargs=argparse.REMAINDER, help='viewer arguments after --')
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error('--cycles must be positive')
    args.screen = '1440x900'
    if args.options[:1] == ['--']:
        args.options.pop(0)
    return args


def wait_for(predicate, label, process, timeout=15):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f'process exited with {process.returncode} during {label}')
        if value := predicate():
            return value
        time.sleep(.06)
    raise TimeoutError(f'waited {timeout}s for {label}')


def property_values(display, window, name):
    from Xlib import X
    prop = window.get_full_property(display.intern_atom(name), X.AnyPropertyType)
    return [] if prop is None else list(prop.value)


def white_edge(image):
    """Detect a solid white strip all the way across a newly exposed edge."""
    width, height = image.size
    strips = [(width - 8, 0, width, height), (0, height - 8, width, height)]
    return any(image.crop(box).getextrema()[0] >= 252 for box in strips)


@contextmanager
def window_manager(output):
    from Xlib import display

    home = output.resolve() / 'wm'
    home.mkdir()
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home))
    for key in ['WAYLAND_DISPLAY', 'WAYLAND_SOCKET', 'DBUS_SESSION_BUS_ADDRESS', 'SESSION_MANAGER']:
        env.pop(key, None)
    with (home / 'trace.log').open('w') as log:
        wm = subprocess.Popen(['openbox'], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            server = display.Display()
            try:
                root = server.screen().root
                wait_for(lambda: property_values(server, root, '_NET_SUPPORTING_WM_CHECK'),
                         'window manager startup', wm)
            finally:
                server.close()
            yield
        finally:
            wm.terminate()
            try:
                wm.wait(timeout=5)
            except subprocess.TimeoutExpired:
                wm.kill()
                wm.wait()


def exercise(args, display, proc):
    from PIL import ImageChops, ImageGrab, ImageStat
    from Xlib import X, protocol

    root = display.screen().root
    atom = display.intern_atom
    log = args.output / 'trace.log'

    def draws():
        with log.open(errors='replace') as trace:
            return analyze_trace(trace).get('first_draws', {}).get('submitted', 0)

    def client():
        for wid in property_values(display, root, '_NET_CLIENT_LIST'):
            window = display.create_resource_object('window', wid)
            if property_values(display, window, '_NET_WM_PID') == [proc.pid]:
                return window
        return None

    window = wait_for(client, 'kiosk window', proc, 60)

    def visible():
        return window.get_attributes().map_state == X.IsViewable

    def fullscreen():
        return atom('_NET_WM_STATE_FULLSCREEN') in property_values(display, window, '_NET_WM_STATE')

    def picture(previous=None):
        image = ImageGrab.grab(xdisplay=os.environ['DISPLAY']).convert('L')
        if ImageStat.Stat(image).stddev[0] <= 4:
            return None
        if previous is not None and ImageStat.Stat(ImageChops.difference(image, previous)).mean[0] < 1:
            return None
        return image

    def check_resize():
        pos = root.translate_coords(window, 0, 0)
        size = window.get_geometry()
        box = pos.x, pos.y, pos.x + size.width, pos.y + size.height
        frame = ImageGrab.grab(bbox=box, xdisplay=os.environ['DISPLAY']).convert('L')
        if white_edge(frame):
            frame.save(args.output / 'exposed-edge.png')
            raise RuntimeError('solid white strip after resize')

    def key(name):
        tap(display, window, name)

    wait_for(lambda: visible() and fullscreen() and draws() and picture(), 'first RGB', proc, 90)
    if window.get_attributes().bit_gravity != X.NorthWestGravity:
        raise RuntimeError('X11 window discards the entire frame during resize')
    restores = []
    for index in range(args.cycles):
        key('F1')
        key('F11')
        wait_for(lambda: not fullscreen(), 'leave fullscreen', proc)
        for width, height in [(906, 621), (1368, 767), (930, 690), (1200, 800)]:
            window.configure(width=width, height=height)
            display.sync()
            time.sleep(.2)
            wait_for(lambda: window.get_geometry().width == width, 'window resize', proc)
            check_resize()
        key('r')
        key('F11')
        wait_for(fullscreen, 'enter fullscreen', proc)
        key('F1')
        root.send_event(protocol.event.ClientMessage(
            window=window, client_type=atom('WM_CHANGE_STATE'), data=(32, [3, 0, 0, 0, 0])),
            event_mask=X.SubstructureNotifyMask | X.SubstructureRedirectMask)
        display.sync()
        wait_for(lambda: not visible(), 'minimize', proc)
        time.sleep(2)
        start = time.monotonic()
        window.map()
        display.sync()
        restored = wait_for(lambda: visible() and fullscreen() and picture(), 'picture on restore', proc)
        restores.append(round(time.monotonic() - start, 3))
        before = draws()
        key('r')
        wait_for(lambda: draws() > before, 'new RGB after restore', proc, 60)
        frame = wait_for(lambda: picture(restored), 'changed picture after submission', proc)
        frame.save(args.output / f'restored-{index:03d}.png')
        print(f'Cycle {index + 1} restored in {restores[-1]}s', flush=True)
    key('Escape')
    return dict(exit_code=proc.wait(timeout=30), restore_seconds=restores)


def measure(args):
    with window_manager(args.output), kiosk(args) as (display, proc):
        result = exercise(args, display, proc)
    with (args.output / 'trace.log').open(errors='replace') as trace:
        result.update(analyze_trace(trace))
    draws = result['first_draws']
    result['passed'] = not (result['exit_code'] or result['panics'] or result['restart_attempts']
                            or draws['failed'] or draws['timed_out'])
    report = json.dumps(result, indent=2)
    (args.output / 'summary.json').write_text(report + '\n')
    print(report)
    return int(not result['passed'])


if __name__ == '__main__':
    sys.exit(on_private_display('smoke_kiosk_window', parse_args()))
