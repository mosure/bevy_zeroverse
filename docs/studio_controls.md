# Scene Studio configuration

Scene Studio uses the same validated policies as native generation and the browser viewer. Geometry, population, camera sampling, and quality changes are drafts until **Apply** (same seed) or **Next** (new seed). **Discard** restores the active configuration. Annotation selection, overlays, editor navigation, and timeline controls update live.

| Page | Purpose |
| --- | --- |
| Scene | Room program, furnishing density, table belongings, seed, regeneration |
| Cameras | Multi-view placement, baseline, lens distributions, ceiling rigs, trajectories |
| Appearance | Materials, lighting, camera augmentation distributions and render quality |
| People & motion | People population, human trajectories, articulated furniture and portable-item motion |
| View & playback | Editor/grid/schematic, annotations, overlays, timeline |
| Capture & tools | Image dimensions and timesteps, O-voxel, complete policy import, qualification evidence |

**F1** hides every Studio control and expands the selected editor, grid or schematic view to the window edges. Press it again to restore the same panel and scroll position. A shared browser link can open directly in this mode with `view.viewport_only=true`.

**F11** toggles fullscreen independently of F1. The same setting is in **View & playback → Viewport & annotation**. Start the native viewer with `--fullscreen` or open the browser with `?fullscreen=true`. A browser needs a click or keypress to enter fullscreen from a link.

In a native `--kiosk` session, press **Escape** once to close the viewer, even when a Studio control has focus. Use **F11** to leave fullscreen and keep watching. Start with `--press-esc-close=false` to disable the Escape shortcut.

In the kiosk’s viewport-only RGB grid, the current room keeps playing while the next room stages its assets. In the native kiosk this includes computing indirect light. At handoff Studio holds the last picture until every camera in the replacement grid has drawn. The grid can use the submitted textures directly on the same GPU queue. External texture consumers still wait for completion.

You can open the controls with **F1** during the switch. **Showing seed**
identifies the room still in view. The footer names the replacement seed and
reports preparation, uploads, lighting or rendering. **Active seed** changes
with the displayed picture. Pressing **Next** again advances from the last
request, even if that room has yet to appear.

In an indoor RGB kiosk, **View & playback → Fade light switches** eases
instantaneous on/off changes as the camera travels back and forth. The
fades overlap for short pulses so a brief switch may only dim the room.
This preview setting defaults to on. Turn it off or set
`?kiosk&view.fade_light_switches=false` to see the original switching
instants. Recorded samples and exported timelines always use the original
curves. To generate a scene with steady fixtures, use
`--indoor-motion '{"light_change_fraction":0}'`.

On native builds with asynchronous shader compilation, the single-camera kiosk can prepare shaders for the first switch between a pinhole and a fisheye while the current room plays. It requests at most 48 variants once, after the current pipelines have finished. This applies to Auto and TAA preview filtering. The incoming room still passes the normal first-draw checks.

With automation enabled, Studio allows 18 seconds for the first optical draw after installation. The first room gets up to 45 seconds when indirect lighting is enabled. Cold WebGPU shader compilation can consume a whole animation frame, so the first four browser checks can extend the first-room wait up to 120 seconds. Studio logs the skipped seed and readiness stage. A late draw from a skipped room cannot reopen the grid. With automation off, Studio keeps the selected seed and returns to live display after the 18-second hold.

When the OS reports that the window is covered or suspended, the kiosk pauses playback and room deadlines. Losing keyboard focus leaves a visible kiosk running. On macOS the kiosk rechecks the primary window’s visibility with AppKit during recovery. If Metal temporarily runs out of display buffers, the grid retries with the last camera colors. Three consecutive timeouts trigger one reconfiguration of the existing surface. See [Kiosk rendering and lighting checks](qualification/kiosk_lighting.md) to record a memory and frame trace, including Metal allocation readings on macOS.

On dense indoor scenes the kiosk fits the shared spotlight and sun shadow array to a 384 MiB budget. A room with 41 shadow layers uses 1024 × 1024 per layer in place of 2048 × 2048. All shadow-casting lights stay active. Resolution stays fixed as the camera moves. Ordinary Studio and dataset captures keep the profile's original resolution.

In a fisheye RGB grid, adjacent faces can share a directional shadow map when
their visible regions fit at the same texel size. This works in native and
WebGPU kiosks. Rust hosts can insert
`bevy_zeroverse::app::KioskSunShadows::PerFace` on the viewer app to compare
independent shadow maps. Switch back with `KioskSunShadows::Shared`. This
setting has no effect on dataset cameras.

**View & playback → RGB display & anti-aliasing** offers **RGB tone mapping** and **HDR RGB output**. Automatic uses Tony McMapface for SDR and Bevy’s linear curve for HDR. You can also pick any of Bevy’s ten curves. **Linear** retains grading and exposure, while **None** bypasses the tone-mapping stage. Changes apply immediately to the editor and capture grid, including fisheye views. Numeric annotations keep their own rendering path.

Automatic indoor color uses one partial white balance for the entire room. On displays that report current HDR headroom, the automatic RGB grid also compresses the brightest highlights to fit the panel. This last adjustment applies only to the displayed tile. Choose **Linear** for an uncompressed HDR preview.

Native builds with `--features solari` also offer **RGB preview lighting** in this section. Select **Solari · experimental** to preview ray-traced opaque surfaces, or launch with `--preview-lighting solari`. Raster PBR is the default for Studio and dataset generation. [Lighting support and costs](procedural_indoor_gi.md#experimental-solari-preview).

Use `--hdr --tonemapping auto` or `?hdr=true&tonemapping=agx`. The Studio reports the negotiated output in the footer. HDR requires a compatible monitor, OS display mode and adapter. On an SDR display the automatic preview retains the SDR curve. Windowless HDR capture is independent of the monitor and retains highlights above 1.0 in floating-point RGB. JPEG previews use the SDR range.

`zeroverse_gen --output ./captures --scene-type procedural-indoor --samples 1 --hdr` exports floating-point, display-linear RGB with the automatic curve. Its `--tonemapping` option accepts the same names as the viewer. The optional archive `--rgb-sensor` applies sRGB-domain augmentations and exports SDR. Use the scene's `indoor_appearance.sensor` policy for sensor artifacts on HDR captures.

**Next scene interval** is the minimum time each room stays on screen. Studio prepares one successor during playback. The status bar shows the pending seed, stage and elapsed time. A rejected seed or a room that spends 60 active seconds waiting for prerequisites, preparation, uploads and baking is skipped. A ready room can wait for any configured display interval. The console records the attempted seed and the phase of a timeout. The browser URL follows the displayed room. Setting the interval to zero cancels the pending automatic transition.

In a background browser tab the preparation deadline and worker timers pause. A failed worker can be replaced for the next room while the current room keeps playing. If the WebGPU device is lost, **Reload Studio** reopens the URL. Use **Open Studio with default settings** to clear the query. Unsaved changes outside the URL are lost.

The kiosk preset (`--kiosk` or `?kiosk`) presents one RGB camera fullscreen, requests HDR and TAA, and keeps each room on screen for at least 30 seconds. Its camera follows a smoothstep trajectory with a 2 m minimum path length and up to 10° of roll in either direction. It samples pinhole and full-frame fisheye lenses. Kiosk also enables **Scene → Dynamic scene**. The preset animates people with the procedural CPU solver and enables moving furniture, screen changes and changing lights. On average, 5% of cameras use depth-of-field blur, 20% use frame-wide blur and 75% capture clean RGB. Adjust **Affected cameras** and **Depth-of-field share** under **Appearance → Capture-camera optics**. Tune motion under **People** and sensor effects under **Appearance**. The capture request still controls which cameras may receive artifacts at each instant.

**Appearance → Capture-camera optics** previews the expected camera mix as you edit. Open **Frame-wide blur**, **Lens smudges**, **Highlight flare** or **Sensor noise** to change that effect’s probability and strength distribution. **Depth of field & bokeh** has separate focus and aperture distributions, plus an optional physical sensor-size range. The histograms follow the draft. **Apply** uses it for the room, and shared URLs carry the edited values.

In a dynamic kiosk room, people, furnishings and the camera share an eight-second Smoothstep leg (16 seconds out and back). A static kiosk takes 30 seconds per leg. Set **View & playback → Timeline & playback → Playback speed** to change the pace. For example, `--kiosk --playback-speed 0.1` or `?kiosk&playback_speed=0.1` gives a ten-second leg.

Use `--dynamic-scene` or `?dynamic_scene=true` to enable the same preset without kiosk. For a static kiosk use `--kiosk --dynamic-scene=false` or `?kiosk&dynamic_scene=false`. To keep the room dynamic with clean RGB, use `?kiosk&appearance.sensor.probability=0`. Camera trajectories, actor density and capture timestep count retain their own settings.

The standalone automated native kiosk requests a redraw if its window loop goes quiet for three seconds. If a visible kiosk goes 60 seconds without presenting a live frame, it reopens with the current settings and advances past the last attempted seed. Holding an unwritten drawable or retrying a frozen grid leaves that deadline running. Three expired room preparation deadlines without a successful transition also trigger recovery. After three unsuccessful restarts the process exits with a diagnostic. Closing the window exits normally.

A confirmed graphics-device loss during live playback uses the same restart budget. Retries wait 2, 4 and 8 seconds. Two different displayed seeds and at least two minutes of uptime reset the budget. Validation, internal and allocation errors stop the renderer. An embedded app retains control of its own process.

Controls are declared in `src/app/editor/fields/`, separate from retained Feathers widgets, distribution previews, validated editor state, and URL encoding. Updating a continuous control preserves its widget identity, focus and scroll position. Human motion controls do not initialize models until an enabled policy is applied.

## Preview and capture anti-aliasing

Search **Find setting** for **Preview anti-aliasing** to change the Studio RGB view live.
For fine patterns in a kiosk grid, run `bevy_zeroverse --kiosk --ssaa-factor 2`
or open `?kiosk&ssaa_factor=2`. Studio shows the active filters and supersampling
factor for each distinct camera configuration.

For an interactive fisheye grid, Studio sizes the source faces to the picture
inside each tile. The bars above or beside a fitted image use no lens samples.
Opening the controls with **F1** can shrink the faces. Hiding them expands
the faces up to the camera's native limit. Capture restores full source
resolution and keeps the same sensor calibration.

| Preview choice | Behavior |
| --- | --- |
| Automatic | Uses TAA for the editor and kiosk. Ordinary capture grids use the scene default. |
| TAA (kiosk default) | Full-viewport pinhole views accumulate jittered frames. Fisheye views use SMAA High on the source faces and filter the final lens warp. Inset pinhole views use SMAA Ultra. |
| TAA + FXAA (`--preview-aa taa-fxaa`, `?preview_aa=taa-fxaa`) | Smooths residual high-contrast pinhole edges after tone mapping. This adds a fullscreen pass and can soften small text. Fisheye views use SMAA Ultra and the filtered lens warp. Inset pinhole views use SMAA Ultra. |
| MSAA 2×, 4× or 8× | Uses the highest supported sample count up to the request, with SMAA High as a fallback. Native screen-space ambient occlusion requires a single-sample view. |
| Off, FXAA, SMAA High or SMAA Ultra | Selects the preview filter directly. |

Bevy requires MSAA to be off for TAA. Both temporal preview choices can be combined with
`--ssaa-factor 2` for fine blinds and railings. This doubles the grid camera raster in
each dimension and costs more GPU time and memory. A larger RGB tile can display the
extra raster detail directly. Cameras with sensor artifacts display the processed image
at the configured output resolution. Use `--width` and `--height` to match that
resolution to a fullscreen display.

For dataset RGB, **Capture & tools → Capture & export → Capture supersampling (SSAA)**
sets the sampling factor. Auto (`--ssaa-factor 0`) uses 2× per dimension for images
under 921,600 pixels (1280 × 720) and can select 3× or 4× for fine window shades in small
indoor captures. Set 1 for native resolution or 2, 3 or 4 for a fixed factor.
The GPU averages RGB samples. Geometry and class labels use the final pixel-center rays.

## Navigating groups

Each page starts with its primary controls open. Click a group header to expand or collapse it, use **Jump to group…** to open and scroll directly to a topic, or use **Expand all / Collapse all** to browse the whole page. Headers show the number of controls inside. Switching pages remembers each page's scroll position. Group visibility is retained in shared URLs; opening, closing or navigating groups does not apply pending settings or regenerate the scene.

- **Cameras:** placement and baseline; perspective lenses; fisheye FOV; fisheye sensor shape and distortion; optical-center variation; trajectories and timing; advanced visibility, spacing and overlap sampling. Ceiling mounting exposes its own clearance controls and hides inapplicable travel controls.
- **Appearance** groups materials, lighting, RGB augmentation, optical distributions and rendering quality.
- **People & motion:** population, human trajectories, model quality, behavior sampling and custom trajectories are separate from furnishing selection, travel limits and fan speed. Model controls appear only when supported and enabled.
- **View & playback:** viewport and annotation selection, depth and glass, overlays, playback, editor navigation, optical flow and the co-visibility legend. Schematic mode hides controls that cannot affect its drawing.
- **Capture & tools:** capture resolution and timesteps come first; voxel export, full configuration, detailed policy JSON and qualification evidence are collapsed until needed.

The navigation layer in `src/app/editor/navigation.rs` retains controls when groups fold, so slider drags, text drafts and keyboard focus do not require rebuilding the UI. Stable group keys are independent of visible titles. Older links using `ADVANCED RIG`, `PROMPT DISTRIBUTION` or `OPTICAL FLOW` remain readable. The serialized page key for **Capture & tools** remains `advanced`.

For a bounded native visual review (one room, including a compact window), run:

```sh
cargo run --example review_studio -- out/studio_review --groups
```

## Table belongings

`indoor_clutter` accepts a typed `items::distribution::ClutterSettings` policy as an object in configuration files or JSON in the native CLI. For example:

```sh
cargo run --bin bevy_zeroverse -- --scene-type procedural_indoor \
  --indoor-clutter '{"probability":0.6,"minimum":0.05,"maximum":0.85,"bias":-0.3,"spread":0.8}'
```

- `probability`: fraction of table surfaces selected to carry loose belongings. The default is **0.75**, leaving a 25% proposal probability of a clear table.
- `minimum`, `maximum`: normalized amount bounds for selected tables, default **0.05–1**.
- `bias`: continuous preference from **−1** (light) to **+1** (busy), default **−0.15**.
- `spread`: **0** fixes the amount at its median; **1** spans the configured interval, the default.

Each table has a stable seeded draw shared by seated belongings and loose dressing. A zero probability or zero maximum suppresses loose table belongings. Clear desks can retain installed monitors, laptops and input devices.

On selected tables, the continuous logistic-quantile distribution controls the amount of clutter to try. Usable area, linked chairs, room activity and clearance determine how much actually fits. A shared table can have several stations with supplies, while an individual desk typically has at most one of each shared tool. Writing implements sometimes lie beside a pad, with varied side, gap and angle. Meal service has its own place settings and drink limits.

The native/Burn generator configuration and `zeroverse_gen --indoor-clutter` expose the same policy. Manifests and metric reports record it. The preparation cache includes it in the exact request identity, preventing reuse of a room prepared with different clutter settings.

## Readable browser URLs

Generated links contain only settings differing from browser defaults. Nested policies use dotted keys rather than encoded JSON documents:

```text
?scene_type=ProceduralIndoor&indoor_seed=400
&clutter.probability=0.6&clutter.bias=-0.3
&camera.lenses.probability=0.8
&camera.lenses.fov_degrees.0=140&camera.lenses.fov_degrees.1=210
```

(Line breaks above are for readability.) Policy prefixes are `camera`, `clutter`, `appearance`, `human_motion`, `object_motion`, and `view`. Other top-level settings retain their CLI names with underscores. Arrays use numeric components such as `.0` and `.1`. Explicit `null` disables an optional policy. Empty-object `{}` and empty-array `[]` markers enable/reset groups when necessary; values are percent-encoded normally. Unapplied edits travel under `view.pending` and do not silently become active on reload.

Old `indoor_camera={...}`, `human_motion={...}`, and `viewer_state={...}` links remain readable. Dotted fields override legacy whole-policy values independently of URL order. Duplicate keys, malformed paths, invalid typed values and excessively large inputs are rejected. The active seed and view state are synchronized with `history.replaceState`, preserving browser history and the page fragment without reloading.

## RGB overlays from capture cameras

In **View & playback → Capture-camera RGB overlays**, select object oriented bounding boxes, human skeletons, other cameras’ frustums, or camera trajectories independently. Switch the viewport to **Camera grid** to see the result from each capture camera. The switches take effect in Color mode without regenerating the room. All four default off.

Frustums use the camera’s calibrated pinhole or fisheye outline and its schematic ID color. Each camera can see its peers’ frustums and the paths of moving cameras, including its own path wherever it enters the frame. The frustum size control scales the drawing in meters. Skeletons show through clothing and retain occlusion by furnishings and walls.

For example, add `--rgb-object-obbs --rgb-camera-trajectories` to `zeroverse_gen` or the native viewer. In a browser URL use `?camera_grid=true&rgb_gizmos.object_obbs=true&rgb_gizmos.camera_trajectories=true`. In Rust, set the corresponding fields on `BevyZeroverseConfig::rgb_gizmos` or `GenConfig::rgb_gizmos`. Enabled drawings become part of the exported color pixels. Numeric annotations, object bounds, camera calibration and joint coordinates describe the underlying scene.
