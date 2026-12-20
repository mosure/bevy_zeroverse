//! Limit Studio shadow preparation to the lights its 3D views can use.
use crate::camera::{lens::LensFace, EditorCameraMarker, ZeroverseCamera};
use crate::scene::procedural_indoor::architecture::IndoorSpotlight;
use bevy::{
    camera::{
        primitives::Sphere,
        visibility::{VisibilitySystems, VisibleEntities},
    },
    light::{cluster::ClusterVisibilityClass, Cascades, SimulationLightSystems},
    prelude::*,
};
use std::any::TypeId;

pub(super) mod cascades;

/// Studio owns the compositing and schematic cameras. Both draw through Core2d.
#[derive(Component)]
pub(super) struct Studio2dCamera;

pub(super) fn install(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (
            bound_spotlights
                .after(SimulationLightSystems::UpdateBounds)
                .before(VisibilitySystems::CheckVisibility),
            remove_2d_cascades
                .after(SimulationLightSystems::UpdateDirectionalLightCascades)
                .before(SimulationLightSystems::UpdateLightFrusta),
            clear_inactive_lights
                .after(VisibilitySystems::CheckVisibility)
                .before(SimulationLightSystems::CheckLightVisibility),
        ),
    );
}

// Bevy's default sphere extends the full range behind a spotlight. In a room
// looking past rows of fixtures that can keep invisible shadow maps alive.
#[allow(clippy::type_complexity)]
fn bound_spotlights(
    mut lights: Query<
        (&SpotLight, &GlobalTransform, &mut Sphere),
        (
            With<IndoorSpotlight>,
            Or<(
                Changed<SpotLight>,
                Changed<GlobalTransform>,
                Added<IndoorSpotlight>,
            )>,
        ),
    >,
) {
    for (light, transform, mut sphere) in &mut lights {
        let range = light.range;
        let angle = light.outer_angle;
        if !range.is_finite() || range <= 0. || !(0.0..std::f32::consts::FRAC_PI_2).contains(&angle)
        {
            continue;
        }
        // The cone is clipped by radial distance, so its far rim lies on a
        // sphere. The enclosing ball touches the apex and rim for narrow cones,
        // and lies in the rim's plane for half-angles wider than 45 degrees.
        let (sin, cos) = angle.sin_cos();
        let (offset, radius) = if cos >= std::f32::consts::FRAC_1_SQRT_2 {
            let offset = range * 0.5 / cos;
            (offset, offset)
        } else {
            (range * cos, range * sin)
        };
        let position = transform.translation();
        // The PBR shader reconstructs the direction from two float components.
        // Include its rounding near horizontal axes and world-space arithmetic.
        let margin = 0.001 * range + 8. * f32::EPSILON * (position.abs().max_element() + range);
        if radius + margin < range {
            sphere.center = (position + transform.forward() * offset).into();
            sphere.radius = radius + margin;
        }
    }
}

// Bevy builds cascades for every active projection, including orthographic UI.
// Only 3D render views consume them. Remove these before caster enumeration.
fn remove_2d_cascades(
    views: Query<Entity, With<Studio2dCamera>>,
    mut lights: Query<&mut Cascades>,
) {
    for mut light in &mut lights {
        for view in &views {
            if light.cascades.contains_key(&view) {
                light.cascades.remove(&view);
            }
        }
    }
}

// On deactivation Bevy leaves the last visible list intact, and its local
// shadow visibility system reads that list even for inactive cameras.
#[allow(clippy::type_complexity)]
fn clear_inactive_lights(
    mut views: Query<
        (&Camera, &mut VisibleEntities),
        (
            Changed<Camera>,
            Or<(
                With<EditorCameraMarker>,
                With<ZeroverseCamera>,
                With<LensFace>,
            )>,
        ),
    >,
) {
    let class = TypeId::of::<ClusterVisibilityClass>();
    for (camera, mut visible) in &mut views {
        if !camera.is_active && !visible.is_empty(class) {
            visible.clear(class);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{camera::visibility::RenderLayers, light::cascade::Cascade};

    #[test]
    fn spot_bounds_contain_the_entire_lit_sector_when_fixtures_turn() {
        use bevy::{camera::CameraProjection, ecs::system::RunSystemOnce};
        use std::f32::consts::{FRAC_PI_4, TAU};

        let mut world = World::new();
        let range = 10.;
        let position = Vec3::new(8., 1., -5.);
        let original = Sphere {
            center: position.into(),
            radius: range,
        };
        let fixture = world
            .spawn((IndoorSpotlight, SpotLight { range, ..default() }, original))
            .id();
        let frustum = PerspectiveProjection::default().compute_frustum(&GlobalTransform::IDENTITY);
        assert!(frustum.intersects_sphere(&original, false));
        for axis in [
            Vec3::X,
            -Vec3::X,
            -Vec3::Y,
            Vec3::new(1., -0.0001, 0.05).normalize(),
        ] {
            let rotation = Quat::from_rotation_arc(Vec3::NEG_Z, axis);
            let transform = GlobalTransform::from(
                Transform::from_translation(position).with_rotation(rotation),
            );
            let dir = transform.forward();
            let y = (1. - dir.x * dir.x - dir.z * dir.z)
                .max(0.)
                .sqrt()
                .copysign(dir.y);
            let shader_rotation =
                Quat::from_rotation_arc(Vec3::NEG_Z, Vec3::new(dir.x, y, dir.z).normalize());
            world.entity_mut(fixture).insert(transform);
            for angle in [0.12, FRAC_PI_4, 0.98, 1.30, 1.56] {
                // Bevy updates its full range bound on changed lights before Studio runs.
                world.entity_mut(fixture).insert(original);
                world.get_mut::<SpotLight>(fixture).unwrap().outer_angle = angle;
                world.run_system_once(bound_spotlights).unwrap();
                let bound = world.get::<Sphere>(fixture).unwrap();
                for radial in [0., 0.5, 1.] {
                    for fraction in [0., 0.5, 1.] {
                        let (s, c) = (angle * fraction).sin_cos();
                        for index in 0..32 {
                            let (az, ax) = (TAU * index as f32 / 32.).sin_cos();
                            let point = position
                                + shader_rotation
                                    * Vec3::new(s * ax, s * az, -c)
                                    * (range * radial);
                            let distance = Vec3::from(bound.center).distance(point);
                            let tolerance = 8. * f32::EPSILON * (position.length() + range);
                            assert!(distance <= bound.radius + tolerance,
                                "axis {axis}, angle {angle}, radial {radial}, distance {distance}, bound {bound:?}");
                        }
                    }
                }
                if angle == 0.12 && axis.x.abs() == 1. {
                    assert_eq!(frustum.intersects_sphere(bound, false), axis == -Vec3::X);
                }
            }
        }
    }

    #[test]
    fn studio_views_leave_3d_cascades_and_only_retire_inactive_light_lists() {
        let mut app = App::new();
        install(&mut app);
        let world = app.world_mut();
        let ui = world
            .spawn((Camera2d, Studio2dCamera, RenderLayers::none()))
            .id();
        let plan = world
            .spawn((Camera2d, Studio2dCamera, RenderLayers::layer(3)))
            .id();
        let editor = world
            .spawn((Camera3d::default(), EditorCameraMarker::default()))
            .id();
        let rig = world
            .spawn((Camera3d::default(), ZeroverseCamera::default()))
            .id();
        let face = world
            .spawn((Camera3d::default(), LensFace { owner: rig }))
            .id();
        let external = world.spawn(Camera3d::default()).id();
        let lamp = world.spawn(SpotLight::default()).id();
        let sun = world.spawn(DirectionalLight::default()).id();
        let class = TypeId::of::<ClusterVisibilityClass>();
        for v in [ui, plan, editor, rig, face, external] {
            world
                .get_mut::<Cascades>(sun)
                .unwrap()
                .cascades
                .insert(v, vec![Cascade::default(); 4]);
            world
                .get_mut::<VisibleEntities>(v)
                .unwrap()
                .push(lamp, class);
        }
        for v in [editor, face, external] {
            world.get_mut::<Camera>(v).unwrap().is_active = false;
        }
        app.update();
        let world = app.world_mut();
        let cascades = &world.get::<Cascades>(sun).unwrap().cascades;
        assert!(!cascades.contains_key(&ui) && !cascades.contains_key(&plan));
        for v in [editor, rig, face, external] {
            assert_eq!(cascades[&v].len(), 4);
        }
        for v in [editor, face] {
            assert!(world.get::<VisibleEntities>(v).unwrap().is_empty(class));
        }
        for v in [rig, external] {
            assert_eq!(world.get::<VisibleEntities>(v).unwrap().get(class), &[lamp]);
        }
        // On switching back, Bevy's fresh list must survive on the very first frame.
        world.get_mut::<Camera>(editor).unwrap().is_active = true;
        world
            .get_mut::<VisibleEntities>(editor)
            .unwrap()
            .push(lamp, class);
        world.get_mut::<Camera>(rig).unwrap().is_active = false;
        app.update();
        assert_eq!(
            app.world()
                .get::<VisibleEntities>(editor)
                .unwrap()
                .get(class),
            &[lamp]
        );
        assert!(app
            .world()
            .get::<VisibleEntities>(rig)
            .unwrap()
            .is_empty(class));
    }
}
