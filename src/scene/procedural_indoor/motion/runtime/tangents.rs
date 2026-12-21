//! Kiosk lighting needs up-to-date tangents only on surfaces in a 3D view.
//! Positions, normals, bounds and shadow casters keep following the current
//! pose. Dataset workers and ordinary Studio sessions update eagerly.
use super::{update_tangents, AnimatedPart, PendingTangents};
use bevy::{
    asset::AssetEventSystems,
    camera::{
        primitives::{Aabb, Frustum},
        visibility::{NoCpuCulling, NoFrustumCulling, VisibilitySystems},
    },
    prelude::*,
};

pub(crate) fn install_kiosk_tangents(app: &mut App) {
    app.init_resource::<PendingTangents>().add_systems(
        PostUpdate,
        refresh
            .run_if(|pending: Res<PendingTangents>| !pending.0.is_empty())
            // Use this frame's camera, including lens faces. Waiting for
            // VisibleEntities would miss extraction on the first visible draw.
            .after(VisibilitySystems::UpdateFrusta)
            .before(AssetEventSystems),
    );
}

#[allow(clippy::type_complexity)]
fn refresh(
    mut pending: ResMut<PendingTangents>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut failure: ResMut<crate::sample::CaptureFailure>,
    lighting: Option<Res<crate::render::lighting::SolariPreviewStatus>>,
    parts: Query<
        (
            &Mesh3d,
            &GlobalTransform,
            &Aabb,
            Has<NoFrustumCulling>,
            Has<NoCpuCulling>,
        ),
        With<AnimatedPart>,
    >,
    views: Query<(&Camera, Option<&Frustum>, Has<NoCpuCulling>), With<Camera3d>>,
) {
    let traced = lighting.is_some_and(|lighting| lighting.active);
    pending.0.retain(|&entity| {
        let Ok((handle, pose, bounds, unbounded, gpu)) = parts.get(entity) else {
            // The old room can be retired while the part is still offscreen.
            return false;
        };
        if !(traced
            || unbounded
            || gpu
            || views.iter().any(|(camera, frustum, gpu)| {
                camera.is_active
                    && (gpu
                        || frustum
                            .is_none_or(|f| f.intersects_obb(bounds, &pose.affine(), true, false)))
            }))
        {
            return true;
        }
        let Some(mut mesh) = meshes.get_mut(&handle.0) else {
            return true;
        };
        update_tangents(&mut mesh, &mut failure);
        false
    });
}

#[cfg(test)]
mod tests {
    use super::{super::*, *};
    use crate::camera::Playback;
    use bevy::camera::CameraProjection;

    fn cloth(angle: f32) -> Geometry {
        let mut g = Geometry::default();
        let rotation = Quat::from_rotation_y(angle);
        g.vertex_quad(
            [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y].map(|p| rotation * p),
            [rotation * Vec3::Z; 4],
            [[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
        );
        g
    }

    fn tangents(mesh: &Mesh) -> &[u8] {
        mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap().get_bytes()
    }

    #[test]
    fn first_visible_view_gets_the_last_pose_even_after_motion_stops() {
        let mut app = App::new();
        install_kiosk_tangents(&mut app);
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Playback>()
            .init_resource::<crate::sample::CaptureFailure>()
            .add_systems(Update, animate);

        let (start, end) = (cloth(0.), cloth(0.43));
        let mut joint = Joint::new(MotionKind::Covering, 7);
        let key = (Surface::Fabric, "shade".to_owned());
        joint.morph.insert(key.clone(), end.clone());
        let part = AnimatedPart::new(&joint, &key, &start);
        let mesh = start.into_mesh();
        let rest = tangents(&mesh).to_vec();
        let handle = app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
        let entity = app
            .world_mut()
            .spawn((part, Mesh3d(handle.clone()), Aabb::default()))
            .id();
        let camera = |active, z| {
            (
                Camera3d::default(),
                Camera {
                    is_active: active,
                    ..default()
                },
                PerspectiveProjection::default()
                    .compute_frustum(&GlobalTransform::from_xyz(0., 0., z)),
            )
        };
        app.world_mut().spawn(camera(true, -4.));
        let second = app.world_mut().spawn(camera(false, 4.)).id();
        let actual = |app: &App| {
            tangents(app.world().resource::<Assets<Mesh>>().get(&handle).unwrap()).to_vec()
        };
        for progress in [0.4, 0.6, 1.] {
            app.world_mut().resource_mut::<Playback>().progress = progress;
            app.update();
            assert_eq!(app.world().resource::<PendingTangents>().0.len(), 1);
            assert_eq!(actual(&app), rest);
        }
        // The pose and shadow bounds have already moved.
        assert!(app.world().get::<Aabb>(entity).unwrap().min().z < -0.4);
        app.world_mut().get_mut::<Camera>(second).unwrap().is_active = true;
        app.update();
        assert_ne!(actual(&app), rest);
        assert_eq!(actual(&app), tangents(&end.into_mesh()));
        assert!(app.world().resource::<PendingTangents>().0.is_empty());

        app.world_mut().get_mut::<Camera>(second).unwrap().is_active = false;
        app.world_mut().resource_mut::<Playback>().progress = 0.;
        app.update();
        assert!(app
            .world()
            .resource::<PendingTangents>()
            .0
            .contains(&entity));
        app.world_mut().despawn(entity);
        app.update();
        assert!(app.world().resource::<PendingTangents>().0.is_empty());
    }
}
