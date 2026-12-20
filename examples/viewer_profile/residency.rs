//! One record per second and on room changes. Sample on extraction and append
//! after render returns so a hang leaves useful evidence. No pixel maps, driver
//! waits or frame history. Resource counts come from wgpu's registry. HAL
//! byte estimates, process memory and Metal allocations are separate readings.
use bevy::{
    pbr::ViewShadowBindings,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        mesh::{allocator::MeshAllocator, RenderMesh},
        render_asset::RenderAssets,
        render_resource::TextureId,
        renderer::{render_system, RenderDevice, RenderInstance},
        view::window::ExtractedWindow,
        Extract, ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
    },
    window::PrimaryWindow,
};
use bevy_zeroverse::{
    render::residency::RenderResidencyDiagnostics,
    scene::{
        capture_ready::SceneCaptureState,
        procedural_indoor::{layout::IndoorManifest, StudioProgress},
        ZeroverseSceneRoot,
    },
};
use std::{fs::File, io::Write, path::Path, time::Instant};

#[cfg(target_os = "macos")]
#[path = "residency/apple.rs"]
mod apple;
#[path = "../support/heap.rs"]
mod heap;

pub fn install(app: &mut App, output: &Path, start: Instant) {
    let path = output.with_extension("residency.jsonl");
    let file = File::create(&path).expect("create viewer residency log");
    println!("Writing residency trace to {}", path.display());
    app.sub_app_mut(RenderApp)
        .insert_resource(Trace {
            start,
            file: Some(file),
            room: None,
            ready_updates: 0,
            next: 0.,
            record: None,
            acquired: None,
            retained: 0,
            last_skip: None,
            frames: 0,
            presents: 0,
            last_present: None,
            longest_gap: None,
            shadow_arrays: None,
            shadow_changes: 0,
        })
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            (
                acquired.in_set(RenderSystems::Render).before(render_system),
                append.in_set(RenderSystems::Cleanup),
            ),
        );
}

#[derive(Resource)]
struct Trace {
    start: Instant,
    file: Option<File>,
    room: Option<(u64, Option<Entity>, Option<u64>)>,
    ready_updates: u64,
    next: f64,
    record: Option<serde_json::Value>,
    acquired: Option<Entity>,
    retained: u64,
    last_skip: Option<u64>,
    frames: u64,
    presents: u64,
    last_present: Option<f64>,
    longest_gap: Option<f64>,
    shadow_arrays: Option<(TextureId, TextureId)>,
    shadow_changes: u64,
}

#[allow(clippy::too_many_arguments)]
fn extract(
    mut trace: ResMut<Trace>,
    main: Res<MainWorld>,
    scene: Extract<Option<Res<IndoorManifest>>>,
    roots: Extract<Query<Entity, With<ZeroverseSceneRoot>>>,
    capture: Extract<Option<Res<SceneCaptureState>>>,
    images: Extract<Res<Assets<Image>>>,
    meshes: Extract<Res<Assets<Mesh>>>,
    materials: Extract<Res<Assets<StandardMaterial>>>,
) {
    let now = trace.start.elapsed().as_secs_f64();
    let root = roots.single().ok();
    let ready = capture
        .as_ref()
        .and_then(|c| c.ready())
        .filter(|r| Some(r.root) == root && scene.as_ref().is_some_and(|s| s.seed == r.seed));
    // The capture ticket only exists after the first successful exposure.
    // Track the installed root independently, even on same-seed replacement.
    let room = scene
        .as_ref()
        .map(|s| (s.seed, root, ready.map(|r| r.generation)));
    // A wall-clock sample might land on different poses or miss a short
    // visit altogether. Always sample the third ready update for comparing
    // repeat visits after both the handoff and first live update.
    trace.ready_updates = if ready.is_none() {
        0
    } else if trace.room == room {
        trace.ready_updates + 1
    } else {
        1
    };
    let skipped = StudioProgress::last_skipped(&main);
    let skip_count = skipped.map(|s| s.count);
    if trace.file.is_none()
        || (trace.room == room
            && trace.last_skip == skip_count
            && trace.next > now
            && trace.ready_updates != 3)
    {
        return;
    }
    trace.room = room;
    trace.last_skip = skip_count;
    trace.next = now + 1.;
    trace.record = Some(serde_json::json!({
        "extract_s": now, "seed": room.map(|r| r.0), "generation": room.and_then(|r| r.2),
        "root": root.map(|entity| entity.to_string()),
        "ready_update": trace.ready_updates,
        "stage": capture.as_ref().map(|c| format!("{:?}", c.stage())),
        "preparation": StudioProgress::current(&main),
        "last_prepared": StudioProgress::last_prepared(&main),
        "last_skipped": skipped,
        "layout": scene.as_ref().map(|s| s.layout),
        "people": scene.as_ref().map(|s| s.humans.len()),
        "assets": { "images": images.len(), "meshes": meshes.len(), "materials": materials.len() },
    }));
}

fn acquired(
    mut trace: ResMut<Trace>,
    window: Query<(Entity, &ExtractedWindow), With<PrimaryWindow>>,
) {
    trace.acquired = window
        .single()
        .ok()
        .and_then(|(id, w)| w.swap_chain_texture.as_ref().map(|_| id));
}

#[allow(clippy::too_many_arguments)]
fn append(
    mut trace: ResMut<Trace>,
    windows: Query<&ExtractedWindow, With<PrimaryWindow>>,
    instance: Res<RenderInstance>,
    device: Res<RenderDevice>,
    meshes: Res<MeshAllocator>,
    draws: Res<RenderAssets<RenderMesh>>,
    views: Query<&ViewShadowBindings, With<ExtractedCamera>>,
    diagnostics: Option<Res<RenderResidencyDiagnostics>>,
) {
    trace.frames += 1;
    let now = trace.start.elapsed().as_secs_f64();
    // An unwritten drawable stays acquired across redraws. It cannot
    // account for a window return until the renderer consumes it.
    if let Some(window) = trace.acquired.and_then(|id| windows.get(id).ok()) {
        if window.swap_chain_texture.is_some() {
            trace.retained += 1;
        } else {
            trace.presents += 1;
            if let Some(last) = trace.last_present.replace(now) {
                trace.longest_gap = Some(trace.longest_gap.unwrap_or_default().max(now - last));
            }
        }
    }
    // Bevy shares the two depth arrays across the views of a frame. Count
    // replacements even between samples without retaining GPU handles.
    let binding = views.iter().next();
    if let Some(shadows) = binding {
        let ids = (
            shadows.directional_light_depth_texture.id(),
            shadows.point_light_depth_texture.id(),
        );
        if trace
            .shadow_arrays
            .replace(ids)
            .is_some_and(|old| old != ids)
        {
            trace.shadow_changes += 1;
        }
    }
    let Some(mut record) = trace.record.take() else {
        return;
    };
    let h = device.wgpu_device().get_internal_counters().hal;
    if let Some(shadows) = binding {
        let spot = shadows.directional_light_depth_texture.size();
        let point = shadows.point_light_depth_texture.size();
        record["shadows"] = serde_json::json!({
            "directional_spot": [spot.width, spot.height, spot.depth_or_array_layers],
            "point": [point.width, point.height, point.depth_or_array_layers],
            "binding_changes": trace.shadow_changes,
        });
    }
    record["heap"] = heap::heap_memory();
    #[cfg(target_os = "macos")]
    apple::sample(&mut record, &device);
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for (label, field) in [
            ("VmRSS:", "resident_bytes"),
            ("RssAnon:", "resident_anonymous_bytes"),
            ("RssShmem:", "resident_shared_bytes"),
        ] {
            if let Some(kib) = status.lines().find_map(|line| {
                line.strip_prefix(label)?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            }) {
                record[field] = (kib * 1024).into();
            }
        }
    }
    if let Some(report) = device.wgpu_device().generate_allocator_report() {
        // Reserved blocks can remain large after the live room has retired.
        // Keep only the totals. The per-allocation list can be substantial.
        record["allocator"] = serde_json::json!({
            "live_bytes": report.total_allocated_bytes,
            "reserved_bytes": report.total_reserved_bytes,
            "allocations": report.allocations.len(),
            "blocks": report.blocks.len(),
        });
    }
    // wgpu-hal 30's Vulkan texture counter can go negative as ordinary
    // images are freed. Count occupied wgpu registry slots consistently
    // across backends, independently of the HAL allocation estimates.
    let hub = instance.generate_report().map(|r| r.hub);
    let longest_gap = trace.longest_gap.take();
    record["render"] = serde_json::json!({
        "return_s": now, "frames": trace.frames, "window_returns": trace.presents,
        "retained_drawable_updates": trace.retained,
        "last_window_return_s": trace.last_present,
        "longest_window_gap_s": longest_gap,
        "mesh_slab_bytes": meshes.slabs_size(), "mesh_slabs": meshes.slab_count(),
        "resident_mesh_vertices": draws.iter().map(|(_, mesh)| u64::from(mesh.vertex_count)).sum::<u64>(),
        "buffers": hub.as_ref().map(|r| r.buffers.num_kept_from_user),
        "textures": hub.as_ref().map(|r| r.textures.num_kept_from_user),
        // wgpu pools encoders across submissions. A pool entry can own
        // several native command buffers even after a room was retired.
        "pooled_and_live_encoders": (h.command_encoders.read() > 0).then(|| h.command_encoders.read()),
        // Metal in wgpu 30 does not implement these memory counters.
        "buffer_bytes": (h.buffer_memory.read() > 0).then(|| h.buffer_memory.read()),
        "texture_bytes": (h.texture_memory.read() > 0).then(|| h.texture_memory.read()),
        "texture_views": hub.as_ref().map(|r| r.texture_views.num_kept_from_user),
        "bind_groups": hub.as_ref().map(|r| r.bind_groups.num_kept_from_user),
        "render_pipelines": hub.as_ref().map(|r| r.render_pipelines.num_kept_from_user),
        "entities": diagnostics.as_ref().map(|d| d.snapshot().render_world_entities),
    });
    if let Some(file) = &mut trace.file {
        if let Err(error) = writeln!(file, "{record}") {
            eprintln!("Disabling viewer residency trace after write failure {error}");
            trace.file = None;
        }
    }
}
