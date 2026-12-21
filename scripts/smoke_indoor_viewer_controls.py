#!/usr/bin/env python3
"""Exercise Sine selection and editor/grid compositing in a real WebGPU browser.

Serve www with current WASM bindings and assets first. Requires Playwright,
Pillow and numpy. Coordinates target the default inspector at a fixed viewport;
screenshots retain the dropdown for visual review.
"""
import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright

from webgpu_smoke import (
    GPU_HOOK, GPU_INFO, capture_tile, chromium_options, find_setting, studio_click, studio_viewport,
)


def grid_pixels(path):
    viewport = studio_viewport(np.asarray(Image.open(path)))
    occupied = [float(capture_tile(viewport, i, 420 / 256).std(axis=(0, 1)).max()) for i in range(3)]
    assert min(occupied) > 5, f"blank capture in grid: {occupied=}"
    pixels = capture_tile(viewport, 3, 420 / 256)
    spread = int(np.ptp(pixels, axis=(0, 1)).max())
    mean = float(pixels.mean())
    # Allow the dark clear's sRGB/compositor rounding; geometry would introduce
    # spatial variation in this unoccupied cell, regardless of its mean color.
    assert spread <= 2 and mean < 24, f"editor leaked into empty grid cell: {spread=} {mean=}"
    return {"capture_std": occupied, "empty_cell_channel_spread": spread, "empty_cell_mean": mean}


def editor_pixels(path):
    pixels = studio_viewport(np.asarray(Image.open(path)))
    std = float(pixels.std())
    visible = float((pixels > 10).mean())
    assert std > 5 and visible > .05, f"blank editor after grid switch: {std=} {visible=}"
    return {"editor_std": std, "editor_visible_fraction": visible}


async def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=args.chrome,
            **chromium_options(vulkan=True))
        reports = []
        try:
            for initial_grid in {'both': (True, False), 'grid': (True,), 'editor': (False,)}[args.start]:
                prefix = 'grid_start' if initial_grid else 'editor_start'
                page = await browser.new_page(viewport={'width': 1000, 'height': 760})
                logs = []
                def record(kind, text):
                    logs.append({'kind': kind, 'text': text})
                    (args.output / f'{prefix}_logs.json').write_text(json.dumps(logs, indent=2) + '\n')
                page.on('console', lambda message: record(message.type, message.text))
                page.on('pageerror', lambda error: record('pageerror', str(error)))
                await page.add_init_script(GPU_HOOK)
                query = urlencode(dict(scene_type='procedural-indoor', indoor_seed=5, indoor_layout='lounge',
                    indoor_human_density=0, editor='true', camera_grid=str(initial_grid).lower(),
                    playback_mode='loop', num_cameras=3, width=420, height=256, gizmos='false', regenerate_ms=0))
                await page.goto(args.url.rstrip('/') + '/?' + query)
                for _ in range(180):
                    if any('procedural_indoor seed=' in x['text'] for x in logs):
                        break
                    if any(x['kind'] == 'pageerror' or '%cERROR' in x['text'] for x in logs):
                        await page.screenshot(path=str(args.output / f'{prefix}_error.png'))
                        raise RuntimeError(f'{prefix}: browser error; see retained logs')
                    await page.wait_for_timeout(500)
                assert any('procedural_indoor seed=' in x['text'] for x in logs), 'scene not ready'
                await page.wait_for_function(
                    '() => window.submissions > 150 && performance.now() - window.lastPipeline > 1500',
                    timeout=90000)
                async def shot(name):
                    path = args.output / f'{prefix}_{name}.png'
                    await page.screenshot(path=str(path))
                    return path
                checks = {"initial": (grid_pixels if initial_grid else editor_pixels)(await shot('initial'))}
                await studio_click(page, 99, 237)  # View & playback
                await find_setting(page, 'Playback curve')
                await studio_click(page, 109, 376)
                dropdown = await shot('sin_dropdown')
                await studio_click(page, 66, 506)  # Sine, fifth enum option
                await page.mouse.move(185, 635)
                await page.wait_for_timeout(400)
                selected = await shot('sin_selected')
                # The former Loop label extends well beyond the Sine label.
                old, new = [np.asarray(Image.open(path))[366:384, 70:126, :3]
                            for path in (dropdown, selected)]
                assert (old > 185).sum() > 50 and (new > 185).sum() < 8, "curve did not change"
                await page.mouse.wheel(0, -1240)
                await page.wait_for_timeout(800)

                async def set_grid(enabled):
                    await studio_click(page, 120, 457)  # Viewport dropdown
                    await studio_click(page, 80, 516 if enabled else 490)
                    await page.wait_for_timeout(1800)

                await set_grid(not initial_grid)
                checks['switched'] = (editor_pixels if initial_grid else grid_pixels)(await shot('switched'))
                await set_grid(initial_grid)
                checks['restored'] = (grid_pixels if initial_grid else editor_pixels)(await shot('restored'))
                info = await page.evaluate(GPU_INFO)
                assert info['submissions'] > 150 and not info['errors'], info
                assert not any(x['kind'] == 'pageerror' or '%cERROR' in x['text'] for x in logs), logs
                assert sum('procedural_indoor seed=' in x['text'] for x in logs) == 1, 'controls regenerated scene'
                reports.append(dict(initial_grid=initial_grid, checks=checks, **info, logs=logs))
                (args.output / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')
                print(prefix, 'passed', checks, flush=True)
                await page.close()
        finally:
            await browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8766')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--start', choices=('both', 'grid', 'editor'), default='both')
    asyncio.run(run(parser.parse_args()))
