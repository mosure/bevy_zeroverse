#!/usr/bin/env python3
"""Boot the packaged Studio in Chrome/WebGPU and read its presented kiosk image."""
import argparse
import asyncio
import functools
import http.server
import json
import math
import shutil
import sys
import threading
from pathlib import Path
from statistics import mean

from kiosk_events import room_failure
from webgpu_smoke import chromium_options

GPU_HOOK = Path(__file__).with_name('kiosk_probe.js').read_text()
SOFTWARE_PACING = """
// Pace just the software adapter so its command queue cannot starve the test.
const raf = window.requestAnimationFrame.bind(window);
const cancel = window.cancelAnimationFrame.bind(window);
const waiting = new Set();
window.requestAnimationFrame = cb => {
    const id = raf(async () => {
        // During this await the browser has consumed the request, but
        // winit can still cancel it and release the Wasm closure on exit.
        waiting.add(id);
        try {
            if (probe.device && !probe.destroying) await probe.device.queue.onSubmittedWorkDone();
            if (waiting.has(id)) cb(performance.now());
        } finally {
            waiting.delete(id);
        }
    });
    return id;
};
window.cancelAnimationFrame = id => {
    waiting.delete(id);
    cancel(id);
};
"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def flat(sample):
    return sample['levels'] < 3 or (sample['contrast'] == 0 and sample['levels'] < 10)


def qualify(seed, samples, transitions, cameras=1):
    if len(samples) != 4:
        raise RuntimeError(f'Seed {seed} has {len(samples)} draws, expected four')
    first = samples[0]
    summary = {key: value for key, value in first.items() if key != 'values'}
    # Unconstrained rooms can legitimately be very dark. Use the stricter
    # contrast threshold for the deployment fixture and stationary panel.
    for sample in samples:
        levels, contrast = sample['levels'], sample['contrast']
        fixture = transitions or (int(seed) == 70 and cameras == 1)
        if flat(sample) or (fixture and (levels < 20 or contrast < 10)):
            raise RuntimeError(f"Seed {seed} has a flat frame {sample['frame']}: {levels=} {contrast=}")
        if cameras > 1:
            tiles = sample.get('tiles', [])
            if len(tiles) != cameras:
                raise RuntimeError(f'Seed {seed} has {len(tiles)} tiles, expected {cameras}')
            for index, tile in enumerate(tiles):
                if flat(tile):
                    raise RuntimeError(f"Seed {seed} has a flat tile {index} on frame {sample['frame']}: {tile}")
    if transitions:
        # The pinned fixture has a stationary camera and no moving subjects.
        # Allow subpixel AA variation, but catch an old room or missing light.
        deltas = [mean(abs(a - b) for a, b in zip(first['values'], s['values'], strict=True))
                  for s in samples[1:]]
        summary['mean_delta'] = round(deltas[-1], 3)
        summary['max_mean_delta'] = round(max(deltas), 3)
        if max(deltas) > 5:
            raise RuntimeError(f'Seed {seed} changed after its first draw: {summary}')
    return summary


async def read_room(page, errors, cameras=1):
    while True:
        state = await page.evaluate("""() => {
            const p = kioskProbe;
            const status = document.querySelector('#status');
            const room = p.rooms[0];
            return {message: status && !status.hidden && status.innerText,
                    startup_error: status?.dataset.error, errors: p.errors,
                    frames: p.frames, adapter: p.adapter, seed: room?.seed, cameras: room?.cameras,
                    samples: room?.samples.filter(Boolean).length, queued: p.rooms.length,
                    max_acquire_gap_ms: room?.max_acquire_gap_ms, wasm_bytes: room?.wasm_bytes};
        }""")
        if errors or state['errors'] or state.get('startup_error'):
            raise RuntimeError(f'Kiosk startup or playback failed: {state} {errors}')
        if state['queued'] and state.get('cameras') != cameras:
            raise RuntimeError(f'Expected {cameras} kiosk cameras, got {state}')
        if state.get('samples') == 4:
            if state.get('message'):
                raise RuntimeError(f'Loading card still covers the rendered image: {state}')
            return state, await page.evaluate('kioskProbe.rooms.shift().samples')
        if state['queued'] > 1:
            raise RuntimeError(f'Room changed before four successful draws: {state}')
        await asyncio.sleep(0.5)


async def check_device_loss(page, args, errors):
    """Stop a real device. Require a visible failure and new rendered pixels on retry."""
    await page.evaluate("""() => {
        kioskProbe.destroying = true;
        kioskProbe.device.destroy();
    }""")
    await page.get_by_text('Studio lost its connection to the graphics device.', exact=False).wait_for()
    # Studio can update the URL at each handoff. A reload should honor
    # the current address even after several successful transitions.
    expected = await page.evaluate("new URLSearchParams(location.search).get('indoor_seed')")
    retry = page.get_by_role('button', name='Reload Studio')
    async with page.expect_navigation(wait_until='domcontentloaded'):
        await retry.click()
    state, samples = await asyncio.wait_for(read_room(page, errors, args.cameras), 300)
    if expected is not None and state['seed'] != expected:
        raise RuntimeError(f'Reload lost requested seed {expected}: {state}')
    return {'seed': state['seed'], **qualify(state['seed'], samples, args.transitions, args.cameras)}


def kiosk_query(args):
    query = '?kiosk'
    if args.seed is not None:
        query += f'&indoor_seed={args.seed}'
    if args.resolution:
        query += f'&width={args.resolution[0]}&height={args.resolution[1]}'
    if args.cameras != 1:
        query += f'&num_cameras={args.cameras}'
    if args.density is not None:
        query += f'&indoor_density={args.density}'
    if args.human_density is not None:
        query += f'&indoor_human_density={args.human_density}'
    if args.regenerate_ms:
        query += f'&regenerate_ms={args.regenerate_ms}'
    if args.transitions:
        query += ('&regenerate_ms=3000&ssaa_factor=1&indoor_human_density=0&indoor_density=0.2'
                  '&indoor_quality=portable&dynamic_scene=false&playback_mode=still')
    return query


async def check(chrome, url, args):
    from playwright.async_api import async_playwright

    seed = args.seed
    transitions, vulkan = args.transitions, args.vulkan
    width, height = args.viewport
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            executable_path=chrome, **chromium_options(software=not vulkan, vulkan=vulkan))
        try:
            page = await browser.new_page(viewport={'width': width, 'height': height})
            errors = []
            def log(msg):
                if ('panicked at' in msg.text or room_failure(msg.text)
                        or 'generation deadline' in msg.text
                        or msg.type == 'error' and 'unreachable' in msg.text):
                    errors.append(msg.text)
            page.on('console', log)
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('crash', lambda _: errors.append('renderer process crashed'))
            await page.add_init_script(GPU_HOOK + ('' if vulkan else SOFTWARE_PACING))
            await page.goto(url + kiosk_query(args), wait_until='commit')
            report = {}
            # Bound each room independently. A single hang in an overnight
            # playback test should not consume the budget of every later seed.
            startup = 300
            interval = (args.regenerate_ms or (3000 if transitions else 30000)) / 1000
            while len(report) < args.rooms:
                budget = max(100, interval + 30) if report else startup
                expected = None if seed is None else (seed + len(report)) % (1 << 64)
                try:
                    state, samples = await asyncio.wait_for(read_room(page, errors, args.cameras), budget)
                except asyncio.TimeoutError as error:
                    raise RuntimeError(f'No complete image from seed {expected} within {budget}s') from error
                room = state['seed']
                if seed is None:
                    seed = int(room)
                elif int(room) != expected:
                    raise RuntimeError(f'Expected seed {expected}, got {state}')
                gap = state['max_acquire_gap_ms']
                report[room] = dict(qualify(room, samples, transitions, args.cameras),
                                    max_acquire_gap_ms=round(gap, 2), wasm_bytes=state.get('wasm_bytes'))
                if args.rooms > 1:
                    print(json.dumps({'seed': room, **report[room]}), file=sys.stderr, flush=True)
                if args.max_gap_ms is not None and gap > args.max_gap_ms:
                    raise RuntimeError(f'Seed {room} exceeded the canvas interval limit: {gap:.2f} ms')
            await page.mouse.click(width // 2, height // 2)
            await page.wait_for_function('Boolean(document.fullscreenElement)', timeout=15_000)
            late_errors = errors + await page.evaluate('kioskProbe.errors')
            if late_errors:
                raise RuntimeError(str(late_errors))
            first = next(iter(report))
            result = {'seed': first, 'fullscreen_after_click': True, 'frames': state['frames'],
                      'adapter': state['adapter'], 'rooms': report, **report[first]}
            if args.device_loss:
                result['retry_after_device_loss'] = await check_device_loss(page, args, errors)
            await page.goto(url + '?kiosk=invalid', wait_until='domcontentloaded')
            await page.get_by_text('Invalid viewer URL: kiosk must be true or false', exact=True).wait_for()
            reset = page.get_by_role('link', name='Open Studio with default settings')
            assert await reset.evaluate('(a) => (new URL(a.href)).search === ""')
            if errors:
                raise RuntimeError(str(errors))
            print(json.dumps(result), flush=True)
        finally:
            await browser.close()


def extent(value):
    parts = value.lower().split('x')
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or not all(p.isdecimal() and int(p) > 0 for p in parts):
        raise argparse.ArgumentTypeError('expected a positive size or WIDTHxHEIGHT')
    return tuple(map(int, parts))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=Path('www'))
    parser.add_argument('--chrome', default='google-chrome')
    parser.add_argument('--seed', type=int, help='Pin the first room for reproducible tests')
    parser.add_argument('--cameras', type=int, default=1, help='Check every occupied camera grid tile')
    parser.add_argument('--density', type=float, help='Override indoor furniture density')
    parser.add_argument('--human-density', type=float, help='Override indoor human density')
    parser.add_argument('--resolution', type=extent, help='Offscreen camera side length or WIDTHxHEIGHT')
    parser.add_argument('--viewport', type=extent, default=(360, 280), help='Browser viewport in CSS pixels')
    parser.add_argument('--max-gap-ms', type=float, help='Fail on a longer canvas acquisition interval during playback')
    parser.add_argument('--rooms', type=int, help='Check this many successive rooms, starting at --seed')
    parser.add_argument('--regenerate-ms', type=int, help='Override the display interval for a playback soak')
    parser.add_argument('--transitions', action='store_true',
                        help='Check first and settled pixels over three fixed stationary rooms')
    parser.add_argument('--device-loss', action='store_true',
                        help='Destroy the browser GPU device and verify the retry controls and replacement image')
    parser.add_argument('--vulkan', action='store_true',
                        help='Use windowed Chrome with Vulkan instead of paced software WebGPU')
    args = parser.parse_args(argv)
    if args.seed is not None and not 0 <= args.seed < (1 << 64):
        parser.error('--seed must be an unsigned 64-bit integer')
    if not 1 <= args.cameras <= 256:
        parser.error('--cameras must be between 1 and 256')
    if any(v is not None and not 0 <= v <= 1 for v in (args.density, args.human_density)):
        parser.error('densities must be finite values between 0 and 1')
    if args.max_gap_ms is not None and not (math.isfinite(args.max_gap_ms) and args.max_gap_ms > 0):
        parser.error('--max-gap-ms must be positive and finite')
    if args.rooms is not None and args.rooms < 1:
        parser.error('--rooms must be positive')
    if args.regenerate_ms is not None and args.regenerate_ms < 1:
        parser.error('--regenerate-ms must be positive')
    if args.transitions:
        if args.cameras != 1 or args.density is not None or args.human_density is not None:
            parser.error('--transitions fixes camera count and room densities')
        if args.rooms not in (None, 3) or args.regenerate_ms is not None:
            parser.error('--transitions uses three rooms with a fixed display interval')
        args.rooms = 3
        if args.seed not in (None, 70):
            parser.error('--transitions uses seeds 70 through 72')
        args.seed = 70
        args.resolution = args.resolution or (192, 192)
    args.rooms = args.rooms or 1
    return args


if __name__ == '__main__':
    args = parse_args()
    handler = functools.partial(Handler, directory=str(args.site.resolve()))
    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            chrome = shutil.which(args.chrome)
            if not chrome:
                raise SystemExit(f'Chrome executable not found: {args.chrome}')
            url = f'http://127.0.0.1:{server.server_port}/'
            asyncio.run(check(chrome, url, args))
        finally:
            server.shutdown()
