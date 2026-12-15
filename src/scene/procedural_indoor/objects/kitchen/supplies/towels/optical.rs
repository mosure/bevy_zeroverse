use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::{build_manifest_object, part_label},
        },
        ZeroverseSceneType,
    },
};

fn subject<'a>(room: &'a IndoorManifest, form: &str) -> Option<&'a IndoorObject> {
    room.objects
        .iter()
        .filter(|o| !o.neighbor)
        .find(|o| match form {
            "hanging" => {
                o.kind == ObjectKind::KitchenCounter && has_drying_towel(o, &parameters(o))
            }
            "folded" | "rolled" => {
                o.kind == ObjectKind::KitchenTowel
                    && o.support
                        .is_some_and(|id| room.objects[id].kind == ObjectKind::Bench)
                    && (Towel::for_object(o).fold == Fold::Roll) == (form == "rolled")
            }
            _ => panic!("unknown towel form"),
        })
}

#[test]
#[ignore = "native furnished-room RGB, semantic and depth capture"]
fn installed_towels_follow_the_calibrated_surfaces() {
    let _guard = SAMPLER.lock().unwrap();
    let form = std::env::var("TOWEL_FORM").unwrap_or_else(|_| "hanging".into());
    let layout = if form == "hanging" {
        IndoorLayout::Kitchen
    } else {
        IndoorLayout::LockerRoom
    };
    let seed = (2..128)
        .find(|&seed| {
            IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.)
                .is_ok_and(|r| subject(&r, &form).is_some())
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 2,
        width: 448.,
        height: 336.,
        playback_steps: 1,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let o = subject(&room, &form).unwrap();
    let a = build_manifest_object(&room, o);
    let tf = o.transform();
    let triangles: Vec<_> = a
        .parts
        .iter()
        .filter(|((_, l), _)| part_label(l) == "towel")
        .flat_map(|(_, g)| {
            g.indices.as_chunks::<3>().0.iter().map(|ids| {
                ids.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
            })
        })
        .collect();
    let (lo, hi) = triangles.iter().flatten().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(a, b), p| (p.min(a), p.max(b)),
    );
    let target = (lo + hi) * 0.5;
    let (close, wide) = if form == "hanging" {
        (
            tf.rotation * Vec3::new(0.09, 0.057, 0.34),
            tf.rotation * Vec3::new(-0.19, 0.19, 0.68),
        )
    } else {
        let (lo, hi) = room.primary_room_bounds();
        let inside = ((lo + hi) * 0.5 - o.position.xz()).normalize_or_zero();
        let inward = Vec3::new(inside.x, 0., inside.y);
        // Looking from one end shows the winding, both free hems and the support.
        let axis = tf.rotation * Vec3::X;
        let end = if axis.dot(inward) > 0. { axis } else { -axis };
        let dir = (end * 0.9 + inward).normalize();
        (dir * 0.34 + Vec3::Y * 0.24, dir * 0.70 + Vec3::Y * 0.48)
    };
    aim(
        &mut app,
        &[(target + close, target), (target + wide, target)],
        49.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "TOWEL_VIEWS");
    for (i, v) in sample.views.iter().enumerate() {
        let e = labeled_depth_errors(
            v,
            &triangles,
            SemanticLabel::Towel.color().to_linear().to_f32_array(),
        );
        assert!(
            e.len() >= 40,
            "{layout:?} seed {seed} {form} view {i}: {} labeled samples",
            e.len()
        );
        let p95 = e[e.len() * 95 / 100];
        println!(
            "{layout:?} seed {seed}, object {}, {form} view {i}: {} probes, p95 {:.3} mm",
            o.id,
            e.len(),
            1000. * p95
        );
        assert!(p95 < 0.003);
    }
}
