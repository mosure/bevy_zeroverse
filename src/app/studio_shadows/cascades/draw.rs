//! In Bevy 0.20 the directional depth array is cleared and redrawn by
//! each Core3d camera. Each element in ViewLightEntities corresponds to
//! one consecutive directional layer. Spot and point lights run earlier,
//! as separate auxiliary views. Keep all Bevy preparation and bindings.
use super::Participants;
use bevy::{
    camera::{visibility::RenderLayers, NormalizedRenderTarget},
    core_pipeline::schedule::{camera_driver, Core3d},
    ecs::schedule::ScheduleLabel,
    pbr::{LightEntity, ViewLightEntities, ViewShadowBindings},
    prelude::*,
    render::{
        camera::{ExtractedCamera, SortedCameras},
        occlusion_culling::OcclusionCulling,
        render_resource::TextureId,
        renderer::{RenderGraph, RenderGraphSystems},
        sync_world::MainEntity,
        view::ExtractedView,
    },
};

#[derive(Resource, Default)]
struct Originals(Vec<(Entity, Vec<Entity>)>);

pub(super) fn install(render: &mut SubApp) {
    render.init_resource::<Originals>().add_systems(
        RenderGraph,
        (route.before(camera_driver), restore.after(camera_driver))
            .in_set(RenderGraphSystems::Render),
    );
}

#[derive(PartialEq)]
struct Target {
    owner: Entity,
    texture: TextureId,
    layers: Option<RenderLayers>,
}

#[derive(PartialEq)]
struct Layer {
    light: Entity,
    level: usize,
    clip: Mat4,
}

#[allow(clippy::type_complexity)]
fn route(
    participants: Res<Participants>,
    sorted: Res<SortedCameras>,
    mut cameras: Query<(
        &MainEntity,
        &ExtractedCamera,
        &ViewShadowBindings,
        &mut ViewLightEntities,
        Option<&RenderLayers>,
    )>,
    views: Query<(&LightEntity, &ExtractedView), Without<OcclusionCulling>>,
    mut originals: ResMut<Originals>,
    mut previous: Local<Vec<Layer>>,
    mut current: Local<Vec<Layer>>,
) {
    if participants.0.is_empty() {
        return;
    }
    let mut last = None;
    for camera in &sorted.0 {
        // A skipped camera, a window or an unknown intervening pass ends
        // the chain. Never carry a populated layer over to another frame.
        let prior = last.take();
        let Ok((id, cam, bindings, mut lights, layers)) = cameras.get_mut(camera.entity) else {
            continue;
        };
        let Some(&owner) = participants.0.get(&id.entity()) else {
            continue;
        };
        if cam.schedule != Core3d.intern()
            || !matches!(cam.target, Some(NormalizedRenderTarget::Image(_)))
        {
            continue;
        }
        let target = Target {
            owner,
            texture: bindings.directional_light_depth_texture.id(),
            layers: layers.cloned(),
        };
        current.clear();
        for &entity in &lights.lights {
            let Ok((
                &LightEntity::Directional {
                    light_entity,
                    cascade_index,
                },
                view,
            )) = views.get(entity)
            else {
                break;
            };
            let Some(clip) = view.clip_from_world else {
                break;
            };
            current.push(Layer {
                light: light_entity,
                level: cascade_index,
                clip,
            });
        }
        if current.len() != lights.lights.len() {
            continue;
        }
        if prior.as_ref() == Some(&target) {
            // Only the camera's draw list changes. The shader still reads
            // the full array at the original layer indices.
            replace_duplicate_layers(
                &previous,
                &current,
                &mut lights.lights,
                &mut originals,
                camera.entity,
            );
        }
        last = Some(target);
        std::mem::swap(&mut *current, &mut *previous);
    }
}

fn replace_duplicate_layers(
    previous: &[Layer],
    current: &[Layer],
    lights: &mut Vec<Entity>,
    originals: &mut Originals,
    camera: Entity,
) {
    if !current.iter().zip(previous).any(|(a, b)| a == b) {
        return;
    }
    let keep = lights
        .iter()
        .enumerate()
        .filter_map(|(i, &entity)| (previous.get(i) != Some(&current[i])).then_some(entity))
        .collect();
    originals.0.push((camera, std::mem::replace(lights, keep)));
}

fn restore(mut originals: ResMut<Originals>, mut views: Query<&mut ViewLightEntities>) {
    for (entity, lights) in originals.0.drain(..) {
        if let Ok(mut view) = views.get_mut(entity) {
            view.lights = lights;
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(in crate::app) fn observe_draws(
    render: &mut SubApp,
) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let count = Arc::new(AtomicUsize::default());
    let measured = count.clone();
    render.add_systems(
        RenderGraph,
        (move |lists: Res<Originals>| {
            measured.fetch_add(lists.0.len(), Ordering::Relaxed);
        })
        .after(route)
        .before(camera_driver)
        .in_set(RenderGraphSystems::Render),
    );
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_neighbours_skip_only_the_identical_array_layers_then_restore_them() {
        let mut app = App::new();
        app.init_resource::<Originals>()
            .add_systems(Update, restore);
        let world = app.world_mut();
        let layers: Vec<_> = (0..5).map(|_| world.spawn_empty().id()).collect();
        let layer = |light, level, shift| Layer {
            light,
            level,
            clip: Mat4::from_translation(Vec3::X * shift),
        };
        let previous = [
            layer(layers[0], 0, 0.),
            layer(layers[0], 1, 0.),
            layer(layers[0], 2, 0.),
            layer(layers[0], 3, 0.),
        ];
        let current = [
            layer(layers[1], 0, 0.),
            layer(layers[0], 0, 0.),
            layer(layers[0], 2, 0.),
            layer(layers[0], 3, 1e-8),
            layer(layers[0], 4, 0.),
        ];
        let id = world.spawn_empty().id();
        let mut lights = layers.clone();
        replace_duplicate_layers(
            &previous,
            &current,
            &mut lights,
            &mut world.resource_mut::<Originals>(),
            id,
        );
        assert_eq!(lights, [layers[0], layers[1], layers[3], layers[4]]);
        world.entity_mut(id).insert(ViewLightEntities { lights });
        app.update();
        assert_eq!(
            app.world().get::<ViewLightEntities>(id).unwrap().lights,
            layers
        );
        assert!(app.world().resource::<Originals>().0.is_empty());
    }
}
