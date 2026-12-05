use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "lossless camera captures across a real partition return and its open circulation bay"]
fn workplace_return_and_open_aisle_agree_with_optical_depth_and_semantics() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Position,
        RenderMode::Depth,
    ];
    let (mut app, s) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Coworking,
        indoor_seed: Some(1003),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        width: 448.,
        height: 336.,
        ssaa_factor: 2,
        playback_steps: 1,
        rotation_augmentation: false,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let plan = s.program.as_ref().unwrap();
    let w = plan
        .partitions
        .iter()
        .find(|p| p.access == PartitionAccess::Solid)
        .unwrap();
    let aisle = plan
        .shared_aisles
        .iter()
        .find(|r| (r.center()[w.axis] - w.coordinate).abs() < 0.001)
        .unwrap();
    let normal = if w.axis == 0 { Vec3::X } else { Vec3::Z };
    let closed = w.position((w.start + w.end) * 0.5, 1.55);
    let open = Vec3::new(aisle.center().x, 1.55, aisle.center().y);
    let toward_aisle = if (open.xz() - closed.xz())[1 - w.axis] > 0. {
        1.
    } else {
        -1.
    };
    let tip = if toward_aisle > 0. { w.end } else { w.start };
    let overview = w.position(tip + 0.65 * toward_aisle, 1.72) - 1.95 * normal;
    aim(
        &mut app,
        &[
            (overview, w.position(tip - 0.25 * toward_aisle, 1.5)),
            (open - 0.72 * normal, open + 2. * normal),
        ],
        72.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_WORKPLACE_GALLERY");
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let wall = SemanticLabel::Wall.color().to_linear().to_f32_array();
    for (i, v) in sample.views.iter().enumerate() {
        let pose = Mat4::from_cols_array_2d(&v.world_from_view);
        let inverse = pose.inverse();
        let eye = pose.w_axis.truncate();
        let pos: &[[f32; 4]] = bytemuck::cast_slice(&v.position);
        let depth: &[[f32; 4]] = bytemuck::cast_slice(&v.depth);
        let label: &[[f32; 4]] = bytemuck::cast_slice(&v.semantic);
        let mut hits = 0;
        let mut checked = 0;
        let (xs, ys) = if i == 0 {
            (0..448, 0..336)
        } else {
            (195..253, 145..191)
        };
        for y in ys {
            for x in xs.clone() {
                let j = y * 448 + x;
                if pos[j][3] != 1. {
                    continue;
                }
                let world = lo + (hi - lo) * Vec3::from_slice(&pos[j]);
                let across = (world - closed).dot(normal);
                let matches = if i == 0 {
                    // A monitor can stand in front of the return. All rays
                    // aimed inside its face must end on or before the wall.
                    let ray = world - eye;
                    let axial = ray.dot(normal);
                    if axial < 1e-5 {
                        continue;
                    }
                    let t = ((closed - eye).dot(normal) - w.thickness * 0.5) / axial;
                    let face = eye + ray * t;
                    if !(w.start + 0.05..w.end - 0.05).contains(&face.xz()[1 - w.axis])
                        || !(0.65..2.55).contains(&face.y)
                    {
                        continue;
                    }
                    assert!(
                        across <= -w.thickness * 0.5 + 0.015,
                        "ray passed through solid return at {face:?}"
                    );
                    label[j] == wall && (across + w.thickness * 0.5).abs() < 0.015
                } else {
                    across > 0.6
                };
                checked += 1;
                if matches {
                    assert!((depth[j][0] + inverse.transform_point3(world).z).abs() < 0.002);
                    hits += 1;
                }
            }
        }
        assert!(
            hits > 1800,
            "view {i}: {hits} of {checked} pixels agree with the planned frontage"
        );
        eprintln!(
            "view {i}: {hits} of {checked} pixels on the planned surface or beyond the open bay"
        );
    }
}
