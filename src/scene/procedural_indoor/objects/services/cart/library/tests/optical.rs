use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

fn shots(room: &IndoorManifest, o: &IndoorObject) -> Option<[(Vec3, Vec3); 2]> {
    let p = parameters(o);
    let mut facing = [0u32; 2];
    let mut center = [Vec3::ZERO; 2];
    for level in 0..p.shelf_tops.len() - 1 {
        BookShelf::new(o, &p, level).books(room.generator_version, |book| {
            let index = usize::from((book.tf.rotation * Vec3::Z).z > 0.);
            facing[index] += 1;
            center[index] += book.tf.translation;
        });
    }
    let mut faces = [0, 1];
    faces.sort_by_key(|i| std::cmp::Reverse(facing[*i]));
    for face in faces {
        if facing[face] < 3 {
            continue;
        }
        let z = if face == 0 { -1. } else { 1. };
        let at = center[face] / facing[face] as f32;
        for x in [1., -1.] {
            let tf = o.transform();
            let shots = [
                (
                    Vec3::new(x * 0.78, 0.98, z * 1.50),
                    Vec3::Y * o.size.y * 0.53,
                ),
                (at + Vec3::new(-x * 0.20, 0.11, z * 0.82), at),
            ]
            .map(|(eye, target)| (tf.transform_point(eye), tf.transform_point(target)));
            if shots
                .iter()
                .all(|(p, t)| room.camera_clear(*p) && room.camera_clear(p.lerp(*t, 0.28)))
            {
                return Some(shots);
            }
        }
    }
    None
}

#[test]
#[ignore = "native optical capture of a furnished library"]
fn library_return_cart_color_semantics_and_metric_depth_agree() {
    let _guard = SAMPLER.lock().unwrap();
    let start = std::env::var("LIBRARY_CART_START")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8000);
    let seed = (start..start + 384)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, IndoorLayout::Library, 0.65, 0, 0.).is_ok_and(
                |room| {
                    room.objects
                        .iter()
                        .find(|o| returns(o))
                        .and_then(|o| shots(&room, o))
                        .is_some()
                },
            )
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Library,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        playback_steps: 1,
        width: 512.,
        height: 320.,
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
    let o = room.objects.iter().find(|o| returns(o)).unwrap();
    let local = o.transform().compute_affine().inverse();
    aim(&mut app, &shots(&room, o).unwrap(), 57.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "LIBRARY_CART_CAPTURE");
    let labels = [SemanticLabel::MobileCart, SemanticLabel::Books]
        .map(|s| s.color().to_linear().to_f32_array());
    let mesh = build_object(o);
    let (lo, hi) = mesh.bounds();
    for (camera, view) in sample.views.iter().enumerate() {
        let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let eye = local.transform_point3(world.w_axis.truncate());
        let width = k.image_size[0] as usize;
        let mut count = [0; 2];
        let mut tested = [0; 2];
        let mut matched = [0; 2];
        for (i, p) in semantic.iter().enumerate() {
            let Some(class) = labels.iter().position(|label| p == label) else {
                continue;
            };
            let uv = [(i % width) as f32 + 0.5, (i / width) as f32 + 0.5];
            let hit = Vec3::from_array(k.unproject(uv, depth[i][0]).unwrap());
            let hit = local.transform_point3(world.transform_point3(hit));
            if hit.cmplt(lo - Vec3::splat(0.003)).any() || hit.cmpgt(hi + Vec3::splat(0.003)).any()
            {
                continue;
            }
            count[class] += 1;
            assert!(rgb[i].iter().all(|c| c.is_finite()) && depth[i][0] > 0.);
            if count[class] % 137 != 1 {
                continue;
            }
            let dir = (hit - eye).normalize();
            let mut nearest = None;
            for ((_, label), g) in &mesh.parts {
                for tri in g.indices.as_chunks::<3>().0 {
                    let v = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    if let Some(d) =
                        crate::scene::procedural_indoor::envelope::ray_triangle(eye, dir, v)
                    {
                        if nearest.is_none_or(|(min, _)| d < min) {
                            nearest = Some((d, usize::from(part_label(label) == "books")));
                        }
                    }
                }
            }
            tested[class] += 1;
            matched[class] += usize::from(nearest.is_some_and(|(d, expected)| {
                expected == class && (d - eye.distance(hit)).abs() < 0.012
            }));
        }
        eprintln!("library seed={seed} camera={camera} pixels={count:?} ray_checks={tested:?} matched={matched:?}");
        for c in 0..2 {
            assert!(count[c] > 400 && matched[c] * 100 >= 90 * tested[c]);
        }
    }
}
