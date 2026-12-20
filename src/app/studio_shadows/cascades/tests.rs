use super::*;
use bevy::light::{cascade::Cascade, CascadeShadowConfigBuilder};

fn original(texel: f32) -> Cascade {
    Cascade {
        texel_size: texel,
        clip_from_cascade: Mat4::from_scale(Vec3::new(1., 1., 1. / 30.)),
        world_from_cascade: Mat4::from_translation(Vec3::Z * 10.),
        ..default()
    }
}

fn perspective() -> Mat4 {
    use bevy::camera::CameraProjection;
    PerspectiveProjection {
        fov: std::f32::consts::FRAC_PI_2,
        aspect_ratio: 1.,
        near: 0.05,
        ..default()
    }
    .get_clip_from_view()
}

#[test]
fn cropped_projection_keeps_every_guarded_corner_and_filter_tap() {
    let viewport = UVec2::new(97, 256);
    let rotation = Mat4::from_rotation_y(0.62) * Mat4::from_rotation_x(-0.2);
    let texel = 24. / 1024.;
    let mut projection = perspective();
    projection.x_axis.x = 2.;
    projection.z_axis.x = 0.81;
    let bias = DirectionalLight::DEFAULT_SHADOW_NORMAL_BIAS;
    for yaw in [-1.2, -0.04, 0.25, 1.] {
        let mut world = Mat4::from_rotation_y(yaw);
        world.w_axis = Vec4::new(-6.4, 2.1, -1.8, 1.);
        let rays = bounds::Rays::new(projection, viewport, world).unwrap();
        let bounds = rays.bounds(rotation.transpose(), 0.2, 8., &original(texel));
        let map = bounds.fit(rotation, texel, 1024, bias).unwrap();
        assert_eq!(map.texel_size, texel);
        let center = rotation.transpose() * map.world_from_cascade.w_axis;
        assert!((center.xy() / texel - (center.xy() / texel).round()).length() < 1e-3);
        let margin = 2. * (4. + bias * std::f32::consts::SQRT_2) / 1024.;
        for z in [0.2, 8.] {
            for y in [-1., 1.] {
                for x in [-1., 1.] {
                    // Direct formula for this offset perspective, independently
                    // of Rays' unprojection via the inverse matrix.
                    let x = (x * (1. + 3. / 97.) + 0.81) * 0.5;
                    let y = y * (1. + 3. / 256.);
                    let p = world.transform_point3(Vec3::new(x, y, -1.) * z);
                    let clip = map.clip_from_world.project_point3(p);
                    assert!(clip.xy().abs().max_element() <= 1. - margin);
                    assert!((-1e-6..=1.000001).contains(&clip.z));
                }
            }
        }
        assert!(bounds.fit(rotation, texel, 32, bias).is_none());
        assert!(bounds.fit(rotation, f32::NAN, 1024, bias).is_none());
    }
}

#[test]
fn unavailable_and_non_perspective_views_are_ignored() {
    let rays = |clip, viewport| bounds::Rays::new(clip, viewport, Mat4::IDENTITY);
    assert!(rays(perspective(), UVec2::ZERO).is_none());
    for clip in [Mat4::IDENTITY, Mat4::ZERO, Mat4::NAN] {
        assert!(rays(clip, UVec2::splat(256)).is_none());
    }
}

#[test]
fn a_fit_cannot_cross_rigs_missing_views_or_different_texel_sizes() {
    let id = |i| Entity::from_raw_u32(i).unwrap();
    let grid = Grid {
        rotation: Mat4::IDENTITY,
        size: 1024,
        normal_bias: 1.8,
    };
    let config = CascadeShadowConfigBuilder {
        num_cascades: 1,
        maximum_distance: 8.,
        ..default()
    }
    .build();
    let mut maps = Cascades::default();
    let mut participants = Participants::default();
    let faces: Vec<_> = (0..7)
        .map(|i| {
            if i != 4 {
                let texel = if i == 5 { 0.125 } else { 0.03125 };
                maps.cascades.insert(id(i), vec![original(texel)]);
            }
            let x = match i {
                2 => 36.,
                _ => i as f32,
            };
            Face {
                id: id(i),
                owner: id(if i <= 2 { 0 } else { 3 }),
                order: 0,
                target: RenderTarget::Image(Handle::<Image>::default().into())
                    .normalize(None)
                    .unwrap(),
                rays: bounds::Rays::new(
                    perspective(),
                    UVec2::splat(512),
                    Mat4::from_translation(Vec3::X * x),
                )
                .unwrap(),
            }
        })
        .collect();
    grid.group(&faces, &config, &mut maps, &mut participants);
    assert_eq!(participants.0.len(), 2);
    let clip = |i| maps.cascades[&id(i)][0].clip_from_world;
    assert_ne!(clip(0), Mat4::IDENTITY);
    assert_eq!(clip(0), clip(1));
    for i in [2, 3, 5, 6] {
        assert_eq!(clip(i), Mat4::IDENTITY);
    }
}
