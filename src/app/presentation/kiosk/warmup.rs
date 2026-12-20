//! A full pinhole preview uses temporal jitter and motion vectors. The
//! fisheye rig uses spatial filtering and two different face projections.
//! On the first switch this can put dozens of PBR compilations between the
//! last picture of one room and the first picture of its successor.
//!
//! Ask Bevy's existing specializers for likely keys while the current room
//! is playing. This only populates the pipeline cache. The actual views
//! still select and validate all their pipelines at draw time.
use super::{BevyZeroverseConfig, KioskPlayback};
use crate::{
    render::anti_alias::PreviewAa,
    scene::procedural_indoor::{layout::IndoorManifest, StudioProgress},
};
use bevy::{
    material::{
        key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
        MaterialProperties,
    },
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        MeshPipelineKey as Key, PreparedMaterial, PrepassFragmentShader, PrepassVertexShader,
        RenderMaterialInstances, RenderMeshInstances, ViewKeyCache,
    },
    platform::collections::HashSet,
    prelude::*,
    render::{
        erased_render_asset::ErasedRenderAssets, mesh::RenderMesh, render_asset::RenderAssets,
        render_resource::PipelineCache, ExtractSchedule, MainWorld, Render, RenderSystems,
    },
};
use std::{any::TypeId, sync::Arc};

// One speculative batch per viewer. Use only common opaque material
// variants, even if an editor has added a large number of custom meshes.
const MAX_REQUESTS: usize = 48;

#[derive(Resource, Default)]
struct Warmup {
    first_angular: Option<bool>,
    next_angular: Option<bool>,
    finished: bool,
}

pub(super) fn install(render: &mut bevy::app::SubApp) {
    render
        .init_resource::<Warmup>()
        .add_systems(
            ExtractSchedule,
            watch.run_if(|state: Res<Warmup>| !state.finished),
        )
        .add_systems(
            Render,
            prepare
                .in_set(RenderSystems::Cleanup)
                .run_if(|state: Res<Warmup>| state.next_angular.is_some()),
        );
}

fn eligible(config: &BevyZeroverseConfig, playback: &KioskPlayback) -> bool {
    playback.full_grid
        && !playback.paused()
        && config.num_cameras == 1
        && config.regenerate_ms != 0
        && matches!(config.preview_aa, PreviewAa::Auto | PreviewAa::Taa)
}

fn watch(main: Res<MainWorld>, mut state: ResMut<Warmup>) {
    state.next_angular = None;
    if !eligible(main.resource(), main.resource()) {
        return;
    }
    let Some(room) = main.get_resource::<IndoorManifest>() else {
        return;
    };
    let [camera] = &room.cameras[..] else { return };
    let angular = camera.fisheye.is_some();
    if *state.first_angular.get_or_insert(angular) != angular {
        // Both families have already rendered.
        state.finished = true;
        return;
    }
    let Some(next) = StudioProgress::current(&main) else {
        return;
    };
    let target = room.camera_settings.lens_for(next.seed, 0).is_some();
    if angular != target && next.seed != room.seed {
        state.next_angular = Some(target);
    }
}

fn successor(mut key: Key, angular: bool) -> Option<Key> {
    let temporal = Key::MOTION_VECTOR_PREPASS | Key::TEMPORAL_JITTER;
    if !key.contains(Key::DEPTH_PREPASS | Key::NORMAL_PREPASS)
        || key.intersection(temporal) != if angular { temporal } else { Key::empty() }
    {
        return None;
    }
    key.remove(Key::VIEW_PROJECTION_RESERVED_BITS | temporal);
    if !angular {
        key |= Key::VIEW_PROJECTION_PERSPECTIVE | temporal;
    }
    Some(key)
}

struct Request {
    key: ErasedMaterialPipelineKey,
    layout: MeshVertexBufferLayoutRef,
    properties: Arc<MaterialProperties>,
    prepass: bool,
}

fn requests(world: &World, angular: bool) -> Vec<Request> {
    let Some(view) = world
        .resource::<ViewKeyCache>()
        .values()
        .find_map(|&key| successor(key, angular))
    else {
        return vec![];
    };
    let prepass = view.intersection(
        Key::MOTION_VECTOR_PREPASS
            | Key::NORMAL_PREPASS
            | Key::DEPTH_PREPASS
            | Key::MSAA_RESERVED_BITS,
    );
    let instances = world.resource::<RenderMaterialInstances>();
    let geometry = world.resource::<RenderMeshInstances>();
    let materials = world.resource::<ErasedRenderAssets<PreparedMaterial>>();
    let meshes = world.resource::<RenderAssets<RenderMesh>>();
    let mut work = Vec::new();
    let mut seen = HashSet::new();
    for (&id, instance) in &instances.instances {
        let type_id = instance.asset_id.type_id();
        if type_id != TypeId::of::<StandardMaterial>() {
            continue;
        }
        let Some(props) = materials.get(instance.asset_id).map(|m| &m.properties) else {
            continue;
        };
        if props.alpha_mode != AlphaMode::Opaque || props.reads_view_transmission_texture {
            continue;
        }
        let Some(mesh) = geometry.mesh_asset_id(id).and_then(|m| meshes.get(m)) else {
            continue;
        };
        let mut add = |pass, is_prepass| {
            let key = ErasedMaterialPipelineKey {
                type_id,
                mesh_key: ErasedMeshPipelineKey::new(
                    pass | Key::from_bits_retain(mesh.key_bits.bits()),
                ),
                material_key: props.material_key.clone(),
            };
            if work.len() < MAX_REQUESTS
                && seen.insert((key.clone(), mesh.layout.clone(), is_prepass))
            {
                work.push(Request {
                    key,
                    layout: mesh.layout.clone(),
                    properties: props.clone(),
                    prepass: is_prepass,
                });
            }
        };
        let color = view | props.mesh_pipeline_key_bits.downcast::<Key>();
        add(color, false);
        if angular {
            add(color | Key::VIEW_PROJECTION_PERSPECTIVE, false);
        }
        if props.prepass_enabled {
            let mut pass = prepass;
            if props.get_shader(PrepassVertexShader).is_some()
                || props.get_shader(PrepassFragmentShader).is_some()
            {
                pass |= Key::PREPASS_READS_MATERIAL;
            }
            add(pass, true);
        }
        if work.len() == MAX_REQUESTS {
            break;
        }
    }
    work
}

fn prepare(world: &mut World) {
    let Some(angular) = world.resource::<Warmup>().next_angular else {
        return;
    };
    if world
        .resource::<PipelineCache>()
        .waiting_pipelines()
        .next()
        .is_some()
    {
        return;
    }
    let work = requests(world, angular);
    if work.is_empty() {
        return;
    }
    debug!(angular, requests = work.len(), "Preparing next kiosk lens");
    for Request {
        key,
        layout,
        properties,
        prepass,
    } in work
    {
        let result = if prepass {
            properties
                .prepass_specialize
                .map(|f| f(world, &key, &layout, &properties))
        } else {
            properties
                .base_specialize
                .map(|f| f(world, key, &layout, &properties))
        };
        if let Some(Err(error)) = result {
            debug!(?error, "Skipping optional kiosk specialization");
        }
    }
    let mut state = world.resource_mut::<Warmup>();
    state.finished = true;
    state.next_angular = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kiosk_preset_can_warm_the_next_lens_during_playback() {
        let mut config = crate::app::presentation::parse_cli(["viewer", "--kiosk"]).unwrap();
        let mut playback = KioskPlayback {
            full_grid: true,
            ..default()
        };
        assert!(eligible(&config, &playback));
        playback.hidden = true;
        assert!(!eligible(&config, &playback));
        playback.hidden = false;
        playback.warming = true;
        assert!(!eligible(&config, &playback));
        playback.warming = false;
        config.num_cameras = 3;
        assert!(!eligible(&config, &playback));
        config.num_cameras = 1;
        config.preview_aa = PreviewAa::Off;
        assert!(!eligible(&config, &playback));
        config.preview_aa = PreviewAa::Auto;
        assert!(eligible(&config, &playback));
        config.regenerate_ms = 0;
        assert!(!eligible(&config, &playback));
    }

    #[test]
    fn changing_projection_preserves_lighting_and_requires_the_expected_filter() {
        let face = Key::NORMAL_PREPASS
            | Key::DEPTH_PREPASS
            | Key::IRRADIANCE_VOLUME
            | Key::SCREEN_SPACE_AMBIENT_OCCLUSION;
        let pinhole = face
            | Key::TEMPORAL_JITTER
            | Key::MOTION_VECTOR_PREPASS
            | Key::VIEW_PROJECTION_PERSPECTIVE;
        assert_eq!(successor(face, false), Some(pinhole));
        assert_eq!(
            successor(face | Key::VIEW_PROJECTION_PERSPECTIVE, false),
            Some(pinhole)
        );
        assert_eq!(successor(pinhole, true), Some(face));
        assert_eq!(successor(pinhole, false), None);
        assert_eq!(successor(face, true), None);
        assert_eq!(successor(face | Key::TEMPORAL_JITTER, true), None);
        assert_eq!(successor(Key::empty(), false), None);
    }
}
