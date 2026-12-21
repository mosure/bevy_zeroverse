# bevy_zeroverse for web

## Project page and whitepaper

`www/project/` is a self-contained static project page. It needs no npm build,
external font service or embedded GPU runtime. The existing Pages workflow
rebuilds and verifies it alongside the viewer. Keep media and the compiled PDF in the checkout;
deployment rebuilds HTML/PDF from the verified shipped measurements and runs no model inference.

Preview from the repository root:

```sh
python3 -m http.server 8770 --directory www
# http://127.0.0.1:8770/project/
```

The main page presents the **current architectural generator**: all 32 rendered
rooms, four synchronized views, both trajectory endpoints and six matched
channels, with per-room plans/sections and 512-room distributions. Feature
shortcuts expose mezzanines, stairs, floor levels, chamfers, cut-ins and arches.
All displayed RGB comes from actual native captures.

`project/reference.html` preserves the earlier camera-baseline sweep,
eight-mode annotation explorer, exact co-visibility masks, traversal video and
ARDY motion video. It labels their original capture scope explicitly. Those
studies are not measurements of the current architectural cohort.

The whitepaper's main figures show current architectural captures and metrics;
its reference appendix retains the older baseline and co-visibility evidence.
The PDF and complete LaTeX source archive are downloadable from both pages.

The page and paper are built by one Rust pipeline:

```sh
cargo run --locked -p bevy_zeroverse_publication -- refresh
cargo run --locked -p bevy_zeroverse_publication -- verify
cargo run --locked -p bevy_zeroverse_publication -- rebuild
```

Refresh validates and stages the current generator's complete captures, all six
annotations, figures, HTML, PDF and exact downloads. Rebuild uses the verified
self-contained shipped capture bundle without a GPU or raw `out/` files. The
Pages workflow rebuilds and verifies this bundle before deployment. Source or
version upgrades require fresh current captures; stale metrics fail the gate.

The recipe is [publication.toml](../publication.toml), and authored templates live
in [the publication crate](../crates/publication/README.md). See the
[publication protocol](../docs/project_page.md) for source identity, exact mask
formats, release requirements and separate browser/runtime qualification.

## Interactive scene controller

The native and WebGPU viewers share Bevy Feathers controls: Scene, Cameras,
Materials & light, People & motion, View & playback, and Advanced. Apply keeps the
room seed; Next / R advances it. Scene edits are staged, so dragging a slider does
not regenerate. Render and playback controls update live.

Open `?kiosk` for a full-window, single-camera indoor presentation. The first
click can enter browser fullscreen. F1 restores Studio controls. To verify a
packaged site locally, run `python scripts/smoke_kiosk_browser.py --site www`
with Playwright and Chrome installed.

Valid edits and the active room seed update the browser URL automatically, along
with the editor camera and timeline. Copy the URL to reproduce the configuration.
The versioned `viewer_state` parameter records display state; `indoor_camera`
continues to accept JSON such as `{"baseline":0.8}`.

## Build and test WebGPU

Run these commands from the repository root with the pinned Rust toolchain,
the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` 0.2.129. They match
the motion-enabled Pages build, including its 100 MiB file limit.

```sh
cargo build --locked --target wasm32-unknown-unknown --bin bevy_zeroverse \
  --profile wasm-release --no-default-features --features web,human_motion
wasm-bindgen --out-name viewer --out-dir www/out --target web \
  --remove-name-section --remove-producers-section \
  target/wasm32-unknown-unknown/wasm-release/bevy_zeroverse.wasm
test "$(wc -c < www/out/viewer_bg.wasm)" -lt 104857600
mkdir -p www/assets
rsync -a --exclude='/embedded/' assets/ www/assets/
python3 -m http.server --bind 127.0.0.1 --directory www 8766
```

Open `http://127.0.0.1:8766/?kiosk`. Serve the entire generated `out`
directory together. The browser imports the worker scripts alongside the
matching glue and reuses the compiled WebAssembly module. A missing worker
can force work onto the UI thread.

The loading card stays up through shader compilation and the first live
presentation. A lost WebGPU device, an unrecoverable render error or a
main-thread WebAssembly trap brings the card back. **Reload Studio** uses
the current URL, which can differ from the initial seed after a transition.
Edits missing from the URL are lost. The default-settings link clears the
query. Recoverable worker failures leave the current room playing.

In another terminal, use the stationary three-room panel to catch blank,
stale or incomplete first images. The smoke script serves its own copy of
the site. By default it paces software WebGPU. Add `--vulkan` for a hardware
Chrome session on a Vulkan desktop. The longer command below uses normal
camera motion and a shorter display interval.

```sh
node --test tests/browser*.mjs
python scripts/smoke_kiosk_browser.py --site www --transitions --device-loss
python scripts/smoke_kiosk_browser.py --site www --vulkan \
  --seed 228 --resolution 384x216 --viewport 1024x670 --rooms 24 --regenerate-ms 4000
python scripts/smoke_kiosk_browser.py --site www --vulkan --device-loss \
  --seed 4700 --resolution 384x216 --viewport 800x600 --rooms 5 --regenerate-ms 6000 \
  --cameras 3 --density 0.95 --human-density 0.85
python scripts/smoke_studio_automation.py --url http://127.0.0.1:8766 \
  --vulkan --view grid --failure trap
python scripts/smoke_studio_automation.py --url http://127.0.0.1:8766 \
  --vulkan --view grid --failure stall
```

The kiosk probe checks the first four submitted images per room. For multiple
cameras it verifies the installed camera count and samples each occupied grid
tile separately, including the image after a device-loss retry. The stationary
panel also compares each image to the first to catch a transient that clears
before the last draw. For overnight tests, increase `--rooms` and omit
`--regenerate-ms` for the normal cadence. Progress goes to stderr as one JSON
record per seed and the final report goes to stdout. Both include the main
module's linear memory capacity in bytes, when available, and the longest
interval between canvas texture acquisitions. The interval includes the
handoff from the previous room and excludes cold startup. It measures browser
frame scheduling, including time waiting on the GPU. Use `--max-gap-ms` to
enforce a limit specific to your hardware. Keep the test tab visible.

The following checks use a separately served copy of the site, for example
`python -m http.server 8766 --directory www`. Install Playwright, Pillow and
NumPy. The controls test starts in each of the two camera views, changes
playback, switches twice and checks every occupied and empty cell. The other
checks verify co-visibility membership, legend colors, a staged motion edit,
pose overlays and optical flow.

```sh
python scripts/smoke_indoor_viewer_controls.py --output out/web_controls
python scripts/smoke_co_visibility_browser.py --output out/web_visibility
python scripts/smoke_viewer_annotations_browser.py --output out/web_annotations
```

The `web` feature includes the viewer's reflection registration and picking
support, which the default editor requires. Keep the editor enabled in browser
startup checks: disabling it skips inspector initialization.

With Playwright, Pillow, and a WebGPU-capable Chrome installed, validate both the
default demo URL and an indoor scene with the inspector enabled:

```bash
python scripts/validate_indoor_web.py --url-only \
  --url 'http://127.0.0.1:8765/?scene_type=procedural-indoor&num_cameras=4&camera_grid=true&regenerate_ms=0' \
  --observe-seconds 10 --output out/web_default_editor
python scripts/validate_indoor_web.py --editor --seeds 6 --profiles auto portable \
  --regenerate --output out/web_indoor_editor
```

`--url-only` preserves the URL and its defaults exactly. Browser checks retain console logs and canvas screenshots and
fail on inspector-registration warnings, missing picking, and browser/GPU errors.

The [documentation index](../docs/README.md) describes current capabilities.
The [architectural evaluation](../docs/architecture_v22.md) supplies the latest
512-room structural audit and 256-view rendered cohort. The
[camera-baseline study](../docs/camera_baseline_v21.md) preserves its separate
2,048-layout / 512-rendered-room reference population. Rebuilding a report from
stored captures does not update the generator that produced them.
