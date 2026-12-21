#!/usr/bin/env python3
"""Exercise a failed Studio successor, F1, and continued WebGPU submissions.

Serve www with the matching wasm-bindgen output and assets. Requires Playwright
and msgpack. Use --software for a GPU-independent Chrome smoke test.
"""
import argparse
import asyncio
import base64
import json
import re
import sys
from urllib.parse import urlencode

import msgpack
from playwright.async_api import async_playwright

from webgpu_smoke import chromium_options


async def run(args):
    rejection = {"Err": {"Rejected": {"rejection": {
        "seed": 71, "kind": "CameraPlacement", "reason": "Studio smoke fixture",
    }, "retired": False}}}
    payload = base64.b64encode(msgpack.packb(rejection, use_bin_type=True)).decode()
    # Hold one job for the second room to exercise input and observe the old room.
    # After the injected failure the real worker must still build seed 72.
    hook = """
    window.studioSmoke = {plans: 0, frames: 0, submits: 0, workers: 0, jobs: {}, pending: null};
    const smoke = studioSmoke;
    function frame() { smoke.frames++; requestAnimationFrame(frame); }
    requestAnimationFrame(frame);
    const submit = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function(...args) {
        smoke.submits++; return submit.apply(this, args);
    };
    const RealWorker = window.Worker;
    window.Worker = class extends RealWorker {
        constructor(...args) {
            super(...args);
            smoke.workers++;
            this.addEventListener('message', ({data}) => {
                if (!data.ready) smoke.pending = null;
            });
        }
        postMessage(job, ...args) {
            if (job.operation) {
                smoke.pending = job.operation;
                smoke.jobs[job.operation] = (smoke.jobs[job.operation] || 0) + 1;
            }
            if (job.operation === 'plan') smoke.plans++;
            if (!smoke.release && smoke.plans === 2 && job.operation === 'OPERATION') {
                const failures = {
                    rejection: {result: Uint8Array.from(atob('PAYLOAD'), c => c.charCodeAt(0))},
                    trap: {error: 'simulated OPERATION trap'},
                    corrupt: {result: new Uint8Array([0xc1])},
                };
                smoke.release = () => {
                    // Let Studio's real deadline cancel the outstanding job.
                    if ('FAILURE' === 'stall') return;
                    this.dispatchEvent(new MessageEvent('message', {
                        data: {id: job.id, ...failures['FAILURE']}
                    }));
                };
                return;
            }
            return super.postMessage(job, ...args);
        }
    };
    """.replace("PAYLOAD", payload).replace("FAILURE", args.failure).replace("OPERATION", args.operation)
    params = dict(scene_type="procedural-indoor", indoor_seed=70, regenerate_ms=1200,
                  num_cameras=1, width=192, height=192, ssaa_factor=1,
                  indoor_density=0.15, indoor_human_density=0, indoor_quality="portable",
                  playback_mode="loop", room_schematic=str(args.view == "schematic").lower(),
                  camera_grid=str(args.view == "grid").lower())
    # Static rooms place cameras during planning. A dynamic room has a
    # separate rig job after fitting the moving parts.
    if args.operation == "rig":
        params["dynamic_scene"] = "true"
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path=args.chrome,
            **chromium_options(software=args.software, vulkan=args.vulkan))
        try:
            page = await browser.new_page(viewport={"width": 520, "height": 350})
            timeout = args.timeout if args.timeout is not None else (300 if args.software else 120)
            page.set_default_timeout(timeout * 1000)
            errors, rooms = [], []
            def record(message):
                match = re.search(r"procedural_indoor seed=(\d+)", message.text)
                if match:
                    rooms.append(int(match[1]))
                    print(f"Displayed seed {match[1]}", file=sys.stderr, flush=True)
                elif "Studio" in message.text or message.type in ("error", "warning"):
                    print(message.text, file=sys.stderr, flush=True)
            page.on("console", record)
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.add_init_script(hook)
            await page.goto(args.url.rstrip("/") + "/?" + urlencode(params))
            await page.wait_for_function("typeof window.studioSmoke?.release === 'function'")
            await page.locator("canvas").focus()
            start = await page.evaluate("([studioSmoke.frames, studioSmoke.submits])")
            progress = await page.evaluate("new URLSearchParams(location.search).get('view.progress')")
            await page.keyboard.press("F1")
            await page.wait_for_function(
                "new URLSearchParams(location.search).get('view.viewport_only') === 'true'")
            await page.keyboard.press("F1")
            await page.wait_for_function(
                "!new URLSearchParams(location.search).has('view.viewport_only')")
            await page.wait_for_function(
                "([f,s]) => studioSmoke.frames >= f+3 && studioSmoke.submits >= s+3", arg=start)
            await page.wait_for_function(
                "p => { const v = new URLSearchParams(location.search).get('view.progress'); "
                "return v !== null && v !== p; }", arg=progress)
            assert rooms == [70], rooms
            released, first_frame = await page.evaluate(
                "() => { studioSmoke.release(); return [performance.now(), studioSmoke.frames]; }")
            await page.wait_for_function(
                "new URLSearchParams(location.search).get('indoor_seed') === '72'", polling=150)
            assert rooms[:2] == [70, 72] and not errors, (rooms, errors)
            workers, plans = await page.evaluate("[studioSmoke.workers, studioSmoke.plans]")
            assert plans >= 3, "successor planning fell back to the UI thread"
            if args.failure in ("trap", "stall"):
                assert workers >= 2, "failed worker was reused"
            assert not await page.locator("#status[data-error]").count(), "recovery left a terminal error"
            elapsed, frames = await page.evaluate(
                "([t,f]) => [(performance.now()-t)/1000, studioSmoke.frames-f]", [released, first_frame])
            print(json.dumps({"view": args.view, "rooms": rooms, "f1": "passed",
                              "rendered_while_preparing": True,
                              "frames_during_replacement": frames,
                              "failure": args.failure, "operation": args.operation, "workers": workers,
                              "failure_to_replacement_seconds": round(elapsed, 2)}))
        except Exception:
            if not page.is_closed():
                counters = await page.evaluate("() => window.studioSmoke && "
                    "({frames: studioSmoke.frames, submissions: studioSmoke.submits, "
                    "plans: studioSmoke.plans, jobs: studioSmoke.jobs, pending: studioSmoke.pending})")
                print(json.dumps({"rooms": rooms, "url": page.url, "errors": errors,
                                  "counters": counters}), file=sys.stderr)
            raise
        finally:
            await browser.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:8766")
    cli.add_argument("--chrome", default="/usr/bin/google-chrome")
    adapter = cli.add_mutually_exclusive_group()
    adapter.add_argument("--software", action="store_true")
    adapter.add_argument("--vulkan", action="store_true")
    cli.add_argument("--failure", choices=["rejection", "trap", "corrupt", "stall"], default="rejection",
                     help="A stall waits for the room's 60-second deadline. Allow time for the replacement.")
    cli.add_argument("--operation", choices=["plan", "rig", "materialMaps", "probeTree", "tangents"],
                     default="plan", help="Second-room worker operation to interrupt.")
    cli.add_argument("--view", choices=["editor", "grid", "schematic"], default="schematic")
    cli.add_argument("--timeout", type=int, help="Seconds per wait. Defaults to 300 in software Chrome and 120 on hardware.")
    args = cli.parse_args()
    if args.failure == "rejection" and args.operation not in ("plan", "rig"):
        cli.error("Only plan and rig operations can reject a seed. Use --failure trap or corrupt.")
    asyncio.run(run(args))
