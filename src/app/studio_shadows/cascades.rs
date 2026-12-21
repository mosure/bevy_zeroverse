//! Adjacent fisheye faces often cover the same part of a directional
//! shadow map. Fit those receivers to a common grid before caster culling.
//! The render world separately checks whether it can reuse the actual draw.
use crate::{
    app::BevyZeroverseConfig,
    camera::lens::{LensCamera, LensFace},
    render::{lighting::PreviewLighting, RenderMode},
    scene::ZeroverseSceneType,
};
use bevy::{
    camera::{NormalizedRenderTarget, RenderTarget},
    ecs::entity::EntityHashMap,
    light::{
        CascadeShadowConfig, Cascades, DirectionalLightShadowMap, ShadowFilteringMethod,
        SimulationLightSystems,
    },
    prelude::*,
    render::{
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        RenderApp,
    },
};

mod bounds;
mod draw;
#[cfg(all(test, target_os = "linux"))]
pub(in crate::app) use draw::observe_draws;
#[cfg(test)]
mod tests;

/// Directional shadows in the indoor kiosk's raster RGB view. Insert
/// `PerFace` to use Bevy's independent cascades for a visual comparison.
/// Dataset cameras always keep the capture renderer's original projections.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KioskSunShadows {
    PerFace,
    /// Share only groups that fit at the requested resolution.
    #[default]
    Shared,
}

#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(RenderApp)]
struct Participants(EntityHashMap<Entity>);

pub(in crate::app) fn install(app: &mut App) {
    app.init_resource::<KioskSunShadows>()
        .init_resource::<Participants>()
        .add_plugins(ExtractResourcePlugin::<Participants>::default())
        .add_systems(
            PostUpdate,
            fit.after(super::remove_2d_cascades)
                .before(SimulationLightSystems::UpdateLightFrusta),
        );
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        draw::install(render);
    }
}

struct Face {
    id: Entity,
    owner: Entity,
    order: isize,
    target: NormalizedRenderTarget,
    rays: bounds::Rays,
}

#[allow(clippy::type_complexity)]
fn fit(
    config: Res<BevyZeroverseConfig>,
    policy: Res<KioskSunShadows>,
    size: Res<DirectionalLightShadowMap>,
    views: Query<
        (
            Entity,
            &Camera,
            &GlobalTransform,
            &RenderTarget,
            Option<&LensFace>,
            &ShadowFilteringMethod,
        ),
        Or<(With<LensCamera>, With<LensFace>)>,
    >,
    mut lights: Query<(
        &DirectionalLight,
        &GlobalTransform,
        &CascadeShadowConfig,
        &mut Cascades,
    )>,
    mut participants: ResMut<Participants>,
    mut faces: Local<Vec<Face>>,
) {
    participants.0.clear();
    faces.clear();
    if *policy == KioskSunShadows::PerFace
        || !config.kiosk
        || config.image_copiers
        || !config.camera_grid
        || config.scene_type != ZeroverseSceneType::ProceduralIndoor
        || config.render_mode != RenderMode::Color
        || config.preview_lighting != PreviewLighting::Raster
        || !size.size.is_power_of_two()
    {
        return;
    }

    for (id, camera, transform, target, face, filter) in &views {
        if !camera.is_active || *filter != ShadowFilteringMethod::Gaussian {
            continue;
        }
        let Some(target @ NormalizedRenderTarget::Image(_)) = target.normalize(None) else {
            continue;
        };
        let Some(viewport) = camera.physical_viewport_size() else {
            continue;
        };
        let Some(rays) =
            bounds::Rays::new(camera.clip_from_view(), viewport, transform.to_matrix())
        else {
            continue;
        };
        faces.push(Face {
            id,
            owner: face.map_or(id, |f| f.owner),
            order: camera.order,
            target,
            rays,
        });
    }
    if faces.len() < 2 {
        return;
    }
    // Match Bevy's SortedCameras. Intervening cameras and missing target
    // images are checked again in the actual render order before drawing.
    faces.sort_by(|a, b| (a.order, &a.target).cmp(&(b.order, &b.target)));
    for (sun, transform, config, mut cascades) in &mut lights {
        if !sun.shadow_maps_enabled || cascades.cascades.is_empty() {
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if sun.soft_shadow_size.is_some() {
            continue;
        }
        let grid = Grid {
            rotation: Mat4::from_quat(transform.rotation()),
            size: size.size,
            normal_bias: sun.shadow_normal_bias,
        };
        grid.group(&faces, config, &mut cascades, &mut participants);
    }
}

struct Grid {
    rotation: Mat4,
    size: usize,
    normal_bias: f32,
}

impl Grid {
    fn group(
        &self,
        faces: &[Face],
        config: &CascadeShadowConfig,
        cascades: &mut Cascades,
        participants: &mut Participants,
    ) {
        let light = self.rotation.transpose();
        let mut near = config.minimum_distance;
        for (level, &far) in config.bounds.iter().enumerate() {
            let mut remaining = faces;
            while let Some((first, others)) = remaining.split_first() {
                remaining = others;
                let Some(old) = cascades
                    .cascades
                    .get(&first.id)
                    .and_then(|maps| maps.get(level))
                else {
                    continue;
                };
                let texel = old.texel_size;
                let mut bounds = first.rays.bounds(light, near, far, old);
                let mut shared = None;
                for next in others {
                    if next.owner != first.owner {
                        break;
                    }
                    let Some(map) = cascades
                        .cascades
                        .get(&next.id)
                        .and_then(|maps| maps.get(level))
                    else {
                        break;
                    };
                    if map.texel_size != texel {
                        break;
                    }
                    bounds = bounds.union(next.rays.bounds(light, near, far, map));
                    let Some(fit) = bounds.fit(self.rotation, texel, self.size, self.normal_bias)
                    else {
                        break;
                    };
                    shared = Some(fit);
                    remaining = &remaining[1..];
                }
                if let Some(map) = shared {
                    let added = others.len() - remaining.len();
                    for face in std::iter::once(first).chain(&others[..added]) {
                        // Existence of each level was checked while fitting.
                        cascades.cascades.get_mut(&face.id).unwrap()[level] = map.clone();
                        participants.0.insert(face.id, face.owner);
                    }
                }
            }
            near = far * (1. - config.overlap_proportion);
        }
    }
}
