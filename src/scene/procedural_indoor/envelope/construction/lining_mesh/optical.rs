//! Compare calibrated RGB/depth/semantic captures to the measured relief of
//! installed brickwork. In particular, a missing header joint must fail even
//! when the surrounding front faces and horizontal mortar still line up.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    sample::View,
    scene::{
        procedural_indoor::{
            envelope::lining::HeaderBond,
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

fn check_depth(view: &View, frame: Transform, center: Vec2, lining: WallLining, bond: HeaderBond) {
    let c = lining.courses.unwrap();
    let k = view.calibration.as_ref().unwrap();
    let [width, height] = k.image_size.map(|v| v as usize);
    let local_from_view =
        frame.to_matrix().inverse() * Mat4::from_cols_array_2d(&view.world_from_view);
    let eye = local_from_view.w_axis.truncate();
    let depth = bytemuck::cast_slice::<_, [f32; 4]>(&view.depth);
    let rgb = bytemuck::cast_slice::<_, [f32; 4]>(&view.color);
    let semantics = bytemuck::cast_slice::<_, [f32; 4]>(&view.semantic);
    let wall = SemanticLabel::Wall.color().to_linear().to_f32_array();
    let pitch = lining.module_width_m;
    let half = lining.joint_width_m * 0.5;
    let mut errors: [Vec<f32>; 2] = Default::default();
    let distance = |x: f32, period: f32| (x - (x / period).round() * period).abs();
    for y in (1..height - 1).step_by(2) {
        for x in (1..width - 1).step_by(2) {
            let i = y * width + x;
            if semantics[i] != wall {
                continue;
            }
            let pixel = [x as f32 + 0.5, y as f32 + 0.5];
            let dir = local_from_view.transform_vector3(k.unproject(pixel, 1.).unwrap().into());
            let front = eye + dir * (-eye.z / dir.z);
            let back = eye + dir * ((-lining.joint_depth_m - eye.z) / dir.z);
            if (front.truncate() - center)
                .abs()
                .cmpgt(Vec2::new(0.43, 0.28))
                .any()
            {
                continue;
            }
            let row = (front.y / c.height_m - c.phase).floor() as i32;
            let odd = row.rem_euclid(2) as f32;
            let head_distance = |p: Vec3| match bond {
                HeaderBond::English if odd == 1. => {
                    distance(p.x - (lining.phase + 0.25) * pitch, 0.5 * pitch)
                }
                HeaderBond::English => distance(p.x - lining.phase * pitch, pitch),
                HeaderBond::Flemish => {
                    let x = p.x - (1.5 * lining.phase + 0.75 * odd) * pitch;
                    distance(x, 1.5 * pitch).min(distance(x - pitch, 1.5 * pitch))
                }
            };
            if [front, back]
                .iter()
                .any(|p| distance(p.y - c.phase * c.height_m, c.height_m) < half + 0.002)
            {
                continue;
            }
            let near = head_distance(front);
            let far = head_distance(back);
            let mortar = near.max(far) < half * 0.30;
            if !mortar && near.min(far) <= half + 0.002 {
                continue;
            }
            let measured =
                local_from_view.transform_point3(k.unproject(pixel, depth[i][0]).unwrap().into());
            assert!(rgb[i].iter().all(|v| v.is_finite()));
            let expected = if mortar { -lining.joint_depth_m } else { 0. };
            errors[usize::from(mortar)].push((measured.z - expected).abs());
        }
    }
    for (kind, mut samples) in ["face", "head joint"].into_iter().zip(errors) {
        assert!(
            samples.len() >= 30,
            "{bond:?} {kind}: {} pixels",
            samples.len()
        );
        samples.sort_unstable_by(f32::total_cmp);
        let p95 = samples[samples.len() * 95 / 100];
        eprintln!("{bond:?} {kind}: {} pixels, p95 {p95:.7} m", samples.len());
        assert!(p95 < 0.0012 && p95 < lining.joint_depth_m * 0.4);
    }
}

fn installed(
    seed: u64,
    layout: IndoorLayout,
    edge: usize,
    center: Vec2,
    bond: HeaderBond,
    gallery: &str,
) {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.15,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 384.,
        height: 288.,
        render_modes: modes.clone(),
        playback_steps: 1,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    });
    let shell = room.envelope.as_ref().unwrap();
    let lining = shell
        .walls
        .iter()
        .find(|w| w.edge == edge)
        .unwrap()
        .lining
        .unwrap();
    assert_eq!(lining.courses.unwrap().header_bond, Some(bond));
    let frame = shell.wall_transform(edge);
    let target = frame.transform_point(center.extend(0.));
    let views = [Vec3::new(0.08, 0.02, 0.88), Vec3::new(-0.46, 0.16, 1.40)]
        .map(|offset| (target + frame.rotation * offset, target));
    aim(&mut app, &views, 45.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], gallery);
    for view in &sample.views {
        check_depth(view, frame, center, lining, bond);
    }
}

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn installed_english_bond() {
    installed(
        447018,
        IndoorLayout::Gallery,
        0,
        Vec2::new(1.58, 2.40),
        HeaderBond::English,
        "ZV_ENGLISH_BOND_VIEWS",
    );
}

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn installed_flemish_bond() {
    installed(
        447088,
        IndoorLayout::Cafe,
        4,
        Vec2::new(-0.52, 2.20),
        HeaderBond::Flemish,
        "ZV_FLEMISH_BOND_VIEWS",
    );
}
