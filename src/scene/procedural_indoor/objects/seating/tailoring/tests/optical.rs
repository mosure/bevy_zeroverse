use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{segment_hits_box, IndoorLayout, IndoorManifest},
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished lounge RGB, semantic and metric depth capture"]
fn furnished_lounge_exposes_the_fitted_upholstery_on_calibrated_views() {
    let _guard = SAMPLER.lock().unwrap();
    inspect(
        7222,
        |o| {
            o.kind == ObjectKind::Sofa
                && parameters(o).tailoring.unwrap().return_end == Some(ReturnEnd::CornerBack)
        },
        "ZEROVERSE_SECTIONAL_GALLERY",
    );
    inspect(
        7112,
        |o| {
            if o.kind != ObjectKind::Sofa || o.size.x >= 1.86 {
                return false;
            }
            let p = parameters(o);
            p.case_cover() != p.upholstery
        },
        "ZEROVERSE_LOVESEAT_GALLERY",
    );
    inspect(7331, is_recliner, "ZEROVERSE_RECLINER_GALLERY");
}

type Views = [(Vec3, Vec3); 2];

fn detail_views(room: &IndoorManifest, o: &IndoorObject) -> Option<Views> {
    let tf = o.transform();
    let target = tf.transform_point(Vec3::new(0., o.size.y * 0.52, 0.05));
    let scale = o.size.x.max(1.34 * o.size.y);
    let mut poses = Vec::new();
    for distance in [1.3, 1.05, 1.55, 0.87] {
        for angle in [-0.35_f32, 0.47, -0.84, 0.95, -1.23, 1.32, 0.08] {
            let height = if poses.is_empty() { 0.36 } else { 0.62 };
            let eye = target
                + tf.rotation
                    * Vec3::new(angle.sin() * distance, height, -angle.cos() * distance)
                    * scale;
            if !room.camera_clear(eye)
                || !room.camera_view_clear(eye, target)
                || poses
                    .iter()
                    .any(|(e, _): &(Vec3, Vec3)| e.distance(eye) < scale * 0.42)
            {
                continue;
            }
            let blocked = room
                .objects
                .iter()
                .filter(|other| other.id != o.id && other.solid)
                .any(|other| {
                    let (lo, hi) = other.bounds();
                    segment_hits_box(eye, target, lo, hi)
                });
            if !blocked {
                poses.push((eye, target));
                if let [a, b] = poses.as_slice() {
                    return Some([*a, *b]);
                }
            }
        }
    }
    None
}

fn subject(
    s: &IndoorManifest,
    product: fn(&IndoorObject) -> bool,
) -> Option<(&IndoorObject, Views)> {
    s.objects
        .iter()
        .filter(|o| !o.neighbor && product(o))
        .find_map(|o| Some((o, detail_views(s, o)?)))
}

fn inspect(first_seed: u64, product: fn(&IndoorObject) -> bool, output: &str) {
    let seed = (first_seed..first_seed + 64)
        .find(|&seed| {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.70, 0, 0.)
                .is_ok_and(|s| subject(&s, product).is_some())
        })
        .expect("furnished upholstery fixture");
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Lounge,
        indoor_seed: Some(seed),
        indoor_density: 0.70,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 448.,
        height: 288.,
        playback_steps: 1,
        render_modes: modes.clone(),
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
    let (sofa, shots) = subject(&room, product).expect("clear optical views");
    let tf = sofa.transform();
    aim(&mut app, &shots, 48.);
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], output);
    let body = build_object(sofa);
    let triangles =
        body.parts
            .iter()
            .filter(|((_, l), _)| part_label(l) == sofa.kind.class_name())
            .flat_map(|(_, g)| {
                g.indices.as_chunks::<3>().0.iter().map(|t| {
                    t.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
                })
            })
            .collect::<Vec<_>>();
    let label = SemanticLabel::from_label(sofa.kind.class_name())
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    assert_eq!(sample.views.len(), 2);
    for (i, view) in sample.views.iter().enumerate() {
        let errors = labeled_depth_errors(view, &triangles, label);
        assert!(
            errors.len() >= 90,
            "seed {seed}, view {i}, only {} upholstered surface rays",
            errors.len()
        );
        let p99 = errors[errors.len() * 99 / 100];
        assert!(p99 < 0.004, "seed {seed}, view {i}, p99 {p99}");
        eprintln!(
            "Lounge seed {seed}, {output} view {i}, {} body rays, p99 {:.3} mm",
            errors.len(),
            p99 * 1000.
        );
    }
}
