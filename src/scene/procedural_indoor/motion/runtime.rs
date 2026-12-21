use super::*;
use bevy::{camera::primitives::Aabb, mesh::VertexAttributeValues};

#[cfg(feature = "viewer")]
mod tangents;
#[cfg(feature = "viewer")]
pub(crate) use tangents::install_kiosk_tangents;

/// Kiosk-only. Coalesce offscreen pose changes until a view needs shading.
#[derive(Resource, Default)]
struct PendingTangents(bevy::ecs::entity::EntityHashSet);

pub struct IndoorMotionPlugin;
impl Plugin for IndoorMotionPlugin {
    fn build(&self, app: &mut App) {
        super::appearance::install(app);
        super::super::humans::activity::runtime::install(app);
        app.init_resource::<crate::sample::CaptureFailure>()
            .add_systems(
                Update,
                (
                    animate.after(crate::camera::update_camera_trajectory),
                    bounds,
                )
                    .chain()
                    .run_if(any_with_component::<AnimatedPart>),
            )
            .add_systems(
                Update,
                animate_carried
                    .after(crate::camera::update_camera_trajectory)
                    .run_if(any_with_component::<CarriedTransform>),
            );
    }
}
#[derive(Component)]
pub(crate) struct AnimatedBounds;
struct PlaybackJoint {
    kind: MotionKind,
    interval: [f32; 2],
    cycle: Option<OperationCycle>,
    stroke: RigidStroke,
}
impl PlaybackJoint {
    fn new(joint: &Joint) -> Self {
        Self {
            kind: joint.kind,
            interval: joint.interval,
            cycle: joint.operation_cycle,
            stroke: joint.rigid_stroke(),
        }
    }
    fn amount(&self, t: f32) -> f32 {
        motion_amount(self.kind, self.interval, self.cycle, t)
    }
}

/// A rider or emitter follows its carrier in scene coordinates, preserving its annotation root.
#[derive(Component)]
pub(crate) struct CarriedTransform {
    joint: PlaybackJoint,
    rest: Transform,
    last: f32,
}
impl CarriedTransform {
    pub(crate) fn for_object(
        scene: &super::super::layout::IndoorManifest,
        id: usize,
        rest: Transform,
    ) -> Option<Self> {
        let m = scene.indoor_motion.as_ref()?.mechanism_for_object(id)?;
        let mut joint =
            construction::rigid(m.kind, 0, m.pivot, m.axis, m.angle_radians, m.translation_m);
        joint.interval = m.interval;
        joint.operation_cycle = m.operation_cycle;
        joint.lift_m = m.lift_m;
        Some(Self {
            joint: PlaybackJoint::new(&joint),
            rest,
            last: 0.,
        })
    }
}
fn animate_carried(
    time: Res<crate::camera::Playback>,
    mut carried: Query<(&mut CarriedTransform, &mut Transform)>,
) {
    let t = time.trajectory_progress();
    for (mut part, mut tf) in &mut carried {
        let amount = part.joint.amount(t);
        if amount != part.last {
            *tf = part.joint.stroke.transform(amount).mul_transform(part.rest);
            part.last = amount;
        }
    }
}

/// Topology and UVs live on the render mesh. Only retain the endpoint
/// attributes that can actually change during playback.
struct MorphVertices {
    positions: [Vec<[f32; 3]>; 2],
    endpoint_bounds: [Option<Aabb>; 2],
    normals: Option<[Vec<[f32; 3]>; 2]>,
    gain: f32,
    law: Option<ClothMotion>,
}
impl MorphVertices {
    fn write_positions(&mut self, output: &mut [[f32; 3]], t: f32) -> Option<Aabb> {
        let [start, end] = &self.positions;
        if output.len() != start.len() || output.len() != end.len() {
            return None;
        }
        let empty = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        if t == 0. || t == 1. {
            let endpoint = usize::from(t == 1.);
            output.copy_from_slice(&self.positions[endpoint]);
            return Some(*self.endpoint_bounds[endpoint].get_or_insert_with(|| {
                let (lo, hi) = output.iter().fold(empty, |(lo, hi), &p| {
                    let p = Vec3::from_array(p);
                    (lo.min(p), hi.max(p))
                });
                Aabb::from_min_max(lo, hi)
            }));
        }
        let law = self.law.map(|law| law.at(t));
        let (mut lo, mut hi) = empty;
        for ((out, &a), &b) in output.iter_mut().zip(start).zip(end) {
            let (a, b) = (Vec3::from_array(a), Vec3::from_array(b));
            let p = law.map_or_else(|| a.lerp(b, t), |sample| sample.interpolate(a, b, t));
            *out = p.to_array();
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some(Aabb::from_min_max(lo, hi))
    }
}

#[derive(Component)]
pub(crate) struct AnimatedPart {
    pub(crate) schematic_leaf: Option<(usize, usize)>,
    joint: PlaybackJoint,
    morph: Option<Box<MorphVertices>>,
    last: Option<f32>,
}
impl AnimatedPart {
    pub(crate) fn new(joint: &Joint, key: &(Surface, String), geometry: &Geometry) -> Self {
        let morph = joint.morph.get(key).map(|end| {
            let law = joint.cloth_motion.filter(|law| law.applies(&key.1));
            Box::new(MorphVertices {
                positions: [geometry.positions.clone(), end.positions.clone()],
                endpoint_bounds: [None; 2],
                normals: (!matches!(law, Some(ClothMotion::ProjectionScreen { .. })))
                    .then(|| [geometry.normals.clone(), end.normals.clone()]),
                gain: joint.adjustment.morph,
                law,
            })
        });
        Self {
            schematic_leaf: joint
                .schematic_leaf
                .filter(|_| joint.parts.first() == Some(key)),
            joint: PlaybackJoint::new(joint),
            morph,
            last: Some(0.),
        }
    }
}
fn animate(
    time: Res<crate::camera::Playback>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut failure: ResMut<crate::sample::CaptureFailure>,
    mut pending: Option<ResMut<PendingTangents>>,
    mut parts: Query<(
        Entity,
        &mut AnimatedPart,
        &Mesh3d,
        &mut Transform,
        &mut Aabb,
    )>,
) {
    let t = time.trajectory_progress();
    for (entity, mut part, mesh, mut transform, mut aabb) in &mut parts {
        let amount = part.joint.amount(t);
        if part.last == Some(amount) {
            continue;
        }
        if let Some(morph) = &mut part.morph {
            let Some(mut mesh) = meshes.get_mut(&mesh.0) else {
                continue;
            };
            let t = amount * morph.gain;
            let Some(VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
            else {
                failure.0 = Some("articulated cloth is missing its position buffer".into());
                return;
            };
            let Some(next_bounds) = morph.write_positions(positions, t) else {
                failure.0 = Some("articulated cloth position buffer changed vertex count".into());
                return;
            };
            *aabb = next_bounds;
            // A flat screen only feeds along a chart axis. Every face retains
            // its analytic normal and tangent, including the narrow stock edges.
            let Some(normals) = &morph.normals else {
                part.last = Some(amount);
                continue;
            };
            update_normals(&mut mesh, &morph.positions, normals, t);
            if mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some() {
                if let Some(pending) = &mut pending {
                    pending.0.insert(entity);
                } else {
                    update_tangents(&mut mesh, &mut failure);
                }
            }
        } else {
            *transform = part.joint.stroke.transform(amount);
        }
        part.last = Some(amount);
    }
}

fn update_tangents(mesh: &mut Mesh, failure: &mut crate::sample::CaptureFailure) {
    if let Err(error) = mesh.generate_tangents() {
        failure.0 = Some(format!(
            "articulated cloth tangent generation failed: {error}"
        ));
        return;
    }
    super::super::geometry::repair_tangent_frames(mesh);
}
/// Authored endpoint normals include smooth bevels and cloth creases that a
/// triangle average cannot recover. Intermediate folds still need a new frame.
fn update_normals(
    mesh: &mut Mesh,
    [start, end]: &[Vec<[f32; 3]>; 2],
    [a, b]: &[Vec<[f32; 3]>; 2],
    t: f32,
) {
    if t == 0. || t == 1. {
        let frame = if t == 0. { a } else { b };
        if let Some(VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
        {
            normals.copy_from_slice(frame);
        } else {
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, frame.clone());
        }
        return;
    }
    mesh.compute_smooth_normals();
    if let Some(VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for (i, n) in normals.iter_mut().enumerate() {
            let normal = Vec3::from_array(*n);
            if start[i] == end[i] && a[i] == b[i] {
                *n = a[i];
            } else if !normal.is_finite() || normal.length_squared() < 1e-8 {
                *n = Vec3::from_array(a[i])
                    .lerp(Vec3::from_array(b[i]), t)
                    .normalize_or(Vec3::from_array(a[i]))
                    .to_array();
            }
        }
    }
}
fn bounds(
    mut roots: Query<(&Children, &mut Aabb), With<AnimatedBounds>>,
    parts: Query<(&Transform, &Aabb), Without<AnimatedBounds>>,
) {
    for (children, mut bb) in &mut roots {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for child in children {
            let Ok((tf, b)) = parts.get(*child) else {
                continue;
            };
            let (center, extent) = if tf.rotation == Quat::IDENTITY && tf.scale == Vec3::ONE {
                // Fixed panels and translating leaves retain their local half extents.
                (
                    Vec3::from(b.center) + tf.translation,
                    Vec3::from(b.half_extents),
                )
            } else {
                let matrix = Mat3::from_quat(tf.rotation) * Mat3::from_diagonal(tf.scale);
                let h = Vec3::from(b.half_extents);
                (
                    tf.transform_point(b.center.into()),
                    matrix.x_axis.abs() * h.x
                        + matrix.y_axis.abs() * h.y
                        + matrix.z_axis.abs() * h.z,
                )
            };
            lo = lo.min(center - extent);
            hi = hi.max(center + extent);
        }
        if lo.is_finite() && hi.is_finite() {
            bb.set_if_neq(Aabb::from_min_max(lo, hi));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_playback_matches_admitted_motion_and_rewinds_deforming_bounds() {
        let mut joint = construction::rigid(
            MotionKind::Prop,
            13,
            Vec3::new(0.03, 0.17, -0.4),
            Vec3::Y,
            -1.2,
            Vec3::new(0.3, 0.1, -0.27),
        );
        joint.adjustment.heading = 0.34;
        joint.adjustment.rotation = 0.83;
        joint.adjustment.translation = 0.6;
        joint.lift_m = 0.12;
        let sampler = PlaybackJoint::new(&joint);
        assert!(std::mem::size_of::<AnimatedPart>() < std::mem::size_of::<Joint>());
        let mut morph = MorphVertices {
            positions: [
                vec![[-0., 1., 0.25], [0.7, 0.7, -0.2]],
                vec![[0.5, 0.1, 0.2], [0.3, 0.6, -0.3]],
            ],
            endpoint_bounds: [None; 2],
            normals: None,
            gain: 1.,
            law: None,
        };
        let mut output = [[0.; 3]; 2];
        for t in [0., 0.5, 1., 0.27, 0., 1.] {
            let amount = joint.amount(t);
            assert_eq!(sampler.amount(t), amount);
            let q = Quat::from_axis_angle(joint.axis, joint.effective_angle() * amount);
            let expected = Transform::from_translation(
                joint.pivot - q * joint.pivot
                    + joint.effective_translation() * amount
                    + lift_offset(joint.effective_lift(), amount),
            )
            .with_rotation(q);
            assert_eq!(sampler.stroke.transform(amount), expected);
            let bb = morph.write_positions(&mut output, t).unwrap();
            let expected: [[f32; 3]; 2] = std::array::from_fn(|i| {
                let [a, b] = morph.positions.each_ref().map(|v| Vec3::from_array(v[i]));
                (if t == 0. {
                    a
                } else if t == 1. {
                    b
                } else {
                    a.lerp(b, t)
                })
                .to_array()
            });
            assert_eq!(bytemuck::bytes_of(&output), bytemuck::bytes_of(&expected));
            let [a, b] = expected.map(Vec3::from_array);
            assert_eq!(bb, Aabb::from_min_max(a.min(b), a.max(b)));
        }
        assert!(morph.endpoint_bounds.iter().all(Option::is_some));
        assert!(morph.write_positions(&mut output[..1], 1.).is_none());
        eprintln!(
            "PLAYBACK_BYTES joint={} animated_part={} carrier={}",
            std::mem::size_of::<Joint>(),
            std::mem::size_of::<AnimatedPart>(),
            std::mem::size_of::<CarriedTransform>()
        );
    }

    #[test]
    fn enclosed_slides_preserve_the_parent_bounds_change_tick() {
        let mut app = App::new();
        app.add_systems(Update, bounds);
        let shell = Aabb::from_min_max(-Vec3::ONE, Vec3::ONE);
        let leaf = Aabb::from_min_max(Vec3::new(-0.2, -0.4, -0.02), Vec3::new(0.2, 0.4, 0.02));
        let root = app
            .world_mut()
            .spawn((AnimatedBounds, Aabb::default()))
            .id();
        app.world_mut()
            .spawn((ChildOf(root), Transform::IDENTITY, shell));
        let panel = app
            .world_mut()
            .spawn((ChildOf(root), Transform::IDENTITY, leaf))
            .id();
        let change = |app: &App| {
            app.world()
                .entity(root)
                .get_ref::<Aabb>()
                .unwrap()
                .last_changed()
        };
        app.update();
        let rest_tick = change(&app);
        for x in [0., 0.3, -0.6, -0.6, 0.] {
            app.world_mut()
                .get_mut::<Transform>(panel)
                .unwrap()
                .translation
                .x = x;
            app.update();
            assert_eq!(*app.world().get::<Aabb>(root).unwrap(), shell);
            assert_eq!(change(&app), rest_tick);
        }
        let outside = Transform::from_xyz(1.4, 0.7, -0.2)
            .with_rotation(Quat::from_rotation_z(0.73))
            .with_scale(Vec3::new(-1.2, 2.7, 0.5));
        *app.world_mut().get_mut::<Transform>(panel).unwrap() = outside;
        app.update();
        let bound = app.world().get::<Aabb>(root).unwrap();
        let mut lo = -Vec3::ONE;
        let mut hi = Vec3::ONE;
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                for z in [-1., 1.] {
                    let p = Vec3::from(leaf.center)
                        + Vec3::from(leaf.half_extents) * Vec3::new(x, y, z);
                    let p = outside.transform_point(p);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        assert!(Vec3::from(bound.min()).abs_diff_eq(lo, 1e-6));
        assert!(Vec3::from(bound.max()).abs_diff_eq(hi, 1e-6));
        assert_ne!(change(&app), rest_tick);
        app.world_mut().despawn(panel);
        app.update();
        assert_eq!(*app.world().get::<Aabb>(root).unwrap(), shell);
    }
    #[test]
    fn playback_changes_real_mesh_transforms_bounds_and_preserves_correspondence() {
        use crate::camera::{Playback, PlaybackMode, TrajectorySampler, ZeroverseCamera};
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Playback>()
            .init_resource::<Time>()
            .init_resource::<crate::app::BevyZeroverseConfig>()
            .add_message::<crate::scene::RegenerateSceneEvent>()
            .add_message::<crate::scene::SceneLoadedEvent>()
            .add_systems(Update, crate::camera::update_camera_trajectory)
            .add_plugins(IndoorMotionPlugin);
        let mut g = Geometry::default();
        g.cuboid(Vec3::ONE, 0., Transform::IDENTITY);
        let key = (Surface::Wood, "door".into());
        let joint = construction::rigid(MotionKind::Door, 1, Vec3::ZERO, Vec3::Y, 0.8, Vec3::X);
        let animated = AnimatedPart::new(&joint, &key, &g);
        let handle = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(g.into_mesh());
        let root = app
            .world_mut()
            .spawn((
                AnimatedBounds,
                Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            ))
            .id();
        let part = app
            .world_mut()
            .spawn((
                animated,
                Mesh3d(handle.clone()),
                Transform::IDENTITY,
                Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
                ChildOf(root),
            ))
            .id();
        for t in [0., 0.3, 1., 0.3, 0.] {
            app.world_mut()
                .resource_mut::<crate::camera::Playback>()
                .progress = t;
            app.update();
            let expected = joint.transform(joint.amount(t));
            assert_eq!(*app.world().get::<Transform>(part).unwrap(), expected);
            assert!(
                Vec3::from(app.world().get::<Aabb>(root).unwrap().center)
                    .distance(expected.translation)
                    < 1e-5
            );
            assert_eq!(app.world().get::<Mesh3d>(part).unwrap().0.id(), handle.id());
        }
        // Drive the actual camera and the moving mesh from the same clock,
        // including the return leg and the start of the next cycle.
        let camera = app
            .world_mut()
            .spawn((
                Transform::IDENTITY,
                ZeroverseCamera {
                    trajectory: TrajectorySampler::WaypointPath {
                        positions: vec![Vec3::ZERO, Vec3::X],
                        rotations: vec![Quat::IDENTITY; 2],
                    },
                    ..default()
                },
            ))
            .id();
        app.world_mut()
            .resource_mut::<Playback>()
            .set_mode(PlaybackMode::EaseInOutCubic);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(250));
        for t in [0.0625, 0.5, 0.9375, 1., 0.9375, 0.5, 0.0625, 0., 0.0625] {
            app.update();
            assert_eq!(
                app.world().get::<Transform>(camera).unwrap().translation,
                t * Vec3::X
            );
            assert_eq!(
                *app.world().get::<Transform>(part).unwrap(),
                joint.transform(joint.amount(t))
            );
        }
    }
}
