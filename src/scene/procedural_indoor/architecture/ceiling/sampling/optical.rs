use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            envelope::ray_triangle,
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

fn inspect(seed: u64, section: CeilingSystem, gallery: &str) {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        rotation_augmentation: false,
        width: 320.,
        height: 224.,
        ssaa_factor: 1,
        playback_steps: 1,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let plan = scene.ceiling_installation.as_ref().unwrap();
    let trunk = plan
        .modules
        .iter()
        .filter(|m| m.system == section)
        .max_by(|a, b| {
            a.size
                .xz()
                .max_element()
                .total_cmp(&b.size.xz().max_element())
        })
        .unwrap();
    let target = trunk.center;
    let zone = scene
        .program
        .as_ref()
        .unwrap()
        .zones
        .iter()
        .find(|z| target.xz().cmpge(z.min).all() && target.xz().cmple(z.max).all())
        .unwrap();
    let mid = (zone.min + zone.max) * 0.5;
    let along = usize::from(trunk.size.z > trunk.size.x);
    let side = 1 - along;
    let inward = if mid[side] >= target.xz()[side] {
        1.
    } else {
        -1.
    };
    let shots = [-1., 1.].map(|end| {
        let mut at = target.xz();
        at[side] += inward * (target.y * 0.70).clamp(1.6, 3.);
        at[along] += end * (trunk.size.xz().max_element() * 0.28).min(2.5);
        at = at.clamp(zone.min + Vec2::splat(0.36), zone.max - Vec2::splat(0.36));
        (Vec3::new(at.x, scene.floor_height(at) + 1.62, at.y), target)
    });
    aim(&mut app, &shots, 65.);
    let sample = capture(&mut app, Vec::new(), modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], gallery);
    let (lo, hi) = trunk.body_bounds();
    let triangles: Vec<_> = trunk
        .geometry(&scene)
        .parts
        .into_values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| t.map(|i| Vec3::from_array(g.positions[i as usize])))
                .collect::<Vec<_>>()
        })
        .collect();
    let [a, b] = sample.aabb.map(Vec3::from_array);
    let ceiling = SemanticLabel::Ceiling.color().to_linear().to_f32_array();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    for v in &sample.views {
        let world = Mat4::from_cols_array_2d(&v.world_from_view);
        let eye = world.w_axis.truncate();
        let view = world.inverse();
        let k = v.calibration.as_ref().unwrap();
        let [w, h] = k.image_size.map(|v| v as usize);
        let mut mask = vec![false; w * h];
        let mut hits = 0;
        for (idx, p) in rgba(&v.position).iter().enumerate() {
            if p[3] == 0. {
                continue;
            }
            let q = a + (b - a) * Vec3::new(p[0], p[1], p[2]);
            if q.cmpge(lo).all() && q.cmple(hi).all() && rgba(&v.semantic)[idx] == ceiling {
                assert!((view.transform_point3(q).z + rgba(&v.depth)[idx][0]).abs() < 0.003);
                assert!(rgba(&v.color)[idx].iter().all(|x| x.is_finite()));
                mask[idx] = true;
                hits += 1;
            }
        }
        // The roof and its services share a semantic label. Compare interior pixels
        // with triangle intersections at the exported optical pixel centers.
        let interior: Vec<_> = (1..h - 1)
            .flat_map(|row| (1..w - 1).map(move |col| row * w + col))
            .filter(|&i| [i, i - 1, i + 1, i - w, i + w].iter().all(|&j| mask[j]))
            .collect();
        assert!(
            interior.len() >= 80,
            "seed {seed}: {hits} {section:?} pixels, {} interior",
            interior.len()
        );
        for &idx in interior.iter().step_by((interior.len() / 24).max(1)) {
            let pixel = [(idx % w) as f32 + 0.5, (idx / w) as f32 + 0.5];
            let dir = world
                .transform_vector3(Vec3::from_array(k.unproject(pixel, 1.).unwrap()))
                .normalize();
            let hit = triangles
                .iter()
                .filter_map(|&t| ray_triangle(eye, dir, t))
                .min_by(f32::total_cmp);
            let distance =
                Vec3::from_array(k.unproject(pixel, rgba(&v.depth)[idx][0]).unwrap()).length();
            assert!(
                hit.is_some_and(|t| (t - distance).abs() < 0.006),
                "seed {seed}, pixel {pixel:?}: {section:?} {hit:?} m, observed {distance} m"
            );
        }
        eprintln!(
            "seed {seed}, {section:?}, {hits} visible pixels, {} interior",
            interior.len()
        );
    }
}

#[test]
#[ignore = "native optical capture from standing height"]
fn round_trunk_is_visible_from_the_occupied_room() {
    inspect(
        41110,
        CeilingSystem::RoundDuct,
        "ZEROVERSE_ROUND_DUCT_GALLERY",
    );
}

#[test]
#[ignore = "native optical capture from standing height"]
fn rectangular_trunk_is_visible_from_the_occupied_room() {
    inspect(
        41106,
        CeilingSystem::RectangularDuct,
        "ZEROVERSE_RECT_DUCT_GALLERY",
    );
}

#[test]
#[ignore = "native optical capture from standing height"]
fn suspended_utility_pipes_render_at_the_calibrated_depth() {
    inspect(51210, CeilingSystem::UtilityPipe, "ZEROVERSE_PIPE_GALLERY");
}
