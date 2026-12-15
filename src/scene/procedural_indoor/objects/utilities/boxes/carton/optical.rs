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
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

fn subject<'a>(room: &'a IndoorManifest, form: &str) -> Option<(Carton, &'a IndoorObject)> {
    room.objects
        .iter()
        .filter(|o| o.kind == ObjectKind::StorageBox && !o.neighbor && o.support.is_none())
        .find_map(|o| {
            let p = Carton::sample(o)?;
            match (form, p.closure) {
                ("open", Closure::SlottedOpen { .. })
                | ("file", Closure::FileBox { .. })
                | (
                    "taped",
                    Closure::SlottedClosed {
                        tape_width_m: Some(_),
                        ..
                    },
                ) => {}
                _ => return None,
            }
            let (lo, hi) = o.bounds();
            let free = room.objects.iter().filter(|v| v.id != o.id).all(|v| {
                let (a, b) = v.bounds();
                !(a.xz().cmplt(hi.xz() + 0.13).all()
                    && b.xz().cmpgt(lo.xz() - 0.13).all()
                    && a.y < hi.y + 0.60
                    && b.y > lo.y + 0.03)
            });
            free.then_some((p, o))
        })
}

#[test]
#[ignore = "native lossless furnished-room RGB, semantic and depth capture"]
fn installed_cartons_match_camera_calibration_at_two_distances() {
    let _guard = SAMPLER.lock().unwrap();
    let form = std::env::var("CARTON_FORM").unwrap_or_else(|_| "open".into());
    let layout = IndoorLayout::Workshop;
    let seed = (2..200)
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
    let (p, o) = subject(&room, &form).unwrap();
    let (lo, hi) = room.primary_room_bounds();
    let inward = (lo + hi) * 0.5 - o.position.xz();
    let tf = o.transform();
    let face_inward = |v: Vec3| if v.xz().dot(inward) >= 0. { v } else { -v };
    let long = face_inward(tf.rotation * p.long_axis);
    let short = face_inward(tf.rotation * p.long_axis.cross(Vec3::Y));
    let facing = (0.88 * long + 0.55 * short).normalize();
    let target = o.position + Vec3::Y * (0.46 * o.size.y);
    let span = o.size.max_element();
    let close = target + facing * (1.31 * span) + Vec3::Y * (0.30 + 0.42 * span);
    let wide = target + facing * (2.5 * span) + Vec3::Y * (0.56 + 0.86 * span);
    aim(
        &mut app,
        &[(close, target), (wide, target + Vec3::Y * (0.14 * span))],
        49.,
    );
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], "CARTON_VIEWS");
    let a = build_manifest_object(&room, o);
    let triangles: Vec<_> = a
        .parts
        .values()
        .flat_map(|g| {
            g.indices.as_chunks::<3>().0.iter().map(|ids| {
                ids.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
            })
        })
        .collect();
    let label = SemanticLabel::Box.color().to_linear().to_f32_array();
    assert_eq!(sample.views.len(), 2);
    for (index, view) in sample.views.iter().enumerate() {
        let errors = labeled_depth_errors(view, &triangles, label);
        assert!(
            errors.len() > 70,
            "{seed} {index} only {} carton samples",
            errors.len()
        );
        let p95 = errors[errors.len() * 95 / 100];
        println!(
            "Workshop {seed}, object {}, {form} view {index}: {} interior label/depth probes, p95 {:.3} mm",
            o.id,
            errors.len(),
            p95 * 1000.
        );
        assert!(p95 < 0.003, "{seed} {index} {p95}");
    }
}
