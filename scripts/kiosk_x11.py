"""Private Xvfb display, XTEST input and process lifetime shared by native kiosk checks."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def on_private_display(module, args):
    args.output.mkdir(parents=True)
    # Only the private Xvfb child captures pixels or synthesizes input.
    worker = (
        'import importlib, sys; sys.path.insert(0, sys.argv.pop(1)); '
        'driver = importlib.import_module(sys.argv.pop(1)); '
        'sys.exit(driver.measure(driver.parse_args()))'
    )
    return subprocess.call([
        'xvfb-run', '-a', '-s', f'-screen 0 {args.screen}x24 -nolisten tcp',
        sys.executable, '-c', worker, str(Path(__file__).resolve().parent), module, *sys.argv[1:],
    ])


def tap(display, window, key):
    from Xlib import X, XK
    from Xlib.ext import xtest

    window.set_input_focus(X.RevertToParent, X.CurrentTime)
    code = display.keysym_to_keycode(XK.string_to_keysym(key))
    xtest.fake_input(display, X.KeyPress, code)
    display.sync()
    time.sleep(.12)
    xtest.fake_input(display, X.KeyRelease, code)
    display.sync()


@contextmanager
def kiosk(args):
    from Xlib import display
    command = [str(args.binary.resolve()), '--kiosk', *args.options]
    options = dict(vars(args), command=command)
    (args.output / 'command.json').write_text(json.dumps(options, default=str, indent=2))
    log = args.output / 'trace.log'
    env = os.environ.copy()
    env.setdefault('BEVY_ASSET_ROOT', str(Path(__file__).resolve().parents[1]))
    # Seed installation is an info-level event. A parent RUST_LOG=warn
    # must not make a successful soak appear to have installed zero rooms.
    env['RUST_LOG'] = f"{env.get('RUST_LOG', 'warn')},bevy_render::renderer=info,bevy_zeroverse=info,bevy_zeroverse::studio_progress=debug"
    env.pop('WAYLAND_DISPLAY', None)
    env.pop('WAYLAND_SOCKET', None)
    with closing(display.Display()) as private, log.open('w') as trace:
        proc = subprocess.Popen(command, stdout=trace, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            yield private, proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
