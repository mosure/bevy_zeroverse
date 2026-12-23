use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery_to, SAMPLER,
        },
        ZeroverseSceneType,
    },
};
use sha2::{Digest, Sha256};

fn pixels(data: &[u8]) -> &[[f32; 4]] {
    bytemuck::cast_slice(data)
}

#[test]
#[ignore = "native RGB, depth and sky semantics through a window and at a translated camera pair"]
fn cloud_field_is_distant_while_sky_depth_follows_the_finite_shell() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let dir = std::env::var_os("ZEROVERSE_SKY_VIEWS").map(std::path::PathBuf::from);
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    for seed in [33, 35, 83] {
        let (mut app, room) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor, indoor_layout: IndoorLayout::Mixed,
            indoor_seed: Some(seed), indoor_density: 0.65, indoor_human_density: 0.,
            indoor_camera: Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 3, width: 384., height: 288., playback_steps: 1,
            render_modes: modes.clone(), annotation_glass: AnnotationGlass::Through,
            z_depth: true, depth_format: DepthFormat::Linear, initialize_scene: false,
            rotation_augmentation: false, headless: true, editor: false, gizmos: false,
            keybinds: false, image_copiers: true, ..default()
        });
        let opening = window_openings(&room)
            .into_iter()
            .max_by(|a, b| (a.width * (a.head - a.sill)).total_cmp(&(b.width * (b.head - b.sill))))
            .unwrap();
        let normal = opening.normal.extend(0.).xzy();
        let center = opening
            .center
            .extend(opening.sill + 0.55 * (opening.head - opening.sill))
            .xzy();
        let inside = center - 0.85 * normal;
        let outside = opening.center.extend(room.room_size.y + 1.1).xzy() + 1.8 * normal;
        let far = outside + 1.5 * normal;
        let shots = [
            (inside, inside + normal + 0.18 * Vec3::Y),
            (outside, outside + normal + 0.47 * Vec3::Y),
            (far, far + normal + 0.47 * Vec3::Y),
        ];
        aim(&mut app, &shots, 65.);
        let sample = capture(&mut app, vec![], modes.clone());
        assert_eq!(sample.views.len(), 3);
        let sky = SemanticLabel::Sky.color().to_linear().to_f32_array();
        let a = &sample.views[1];
        let b = &sample.views[2];
        assert_eq!(a.calibration, b.calibration);
        for axis in 0..3 {
            assert!(Vec4::from_array(a.world_from_view[axis])
                .abs_diff_eq(Vec4::from_array(b.world_from_view[axis]), 2e-6));
        }
        let baseline = Vec3::from_slice(&a.world_from_view[3])
            .distance(Vec3::from_slice(&b.world_from_view[3]));
        assert!((baseline - 1.5).abs() < 1e-5);
        let [w, h] = a
            .calibration
            .as_ref()
            .unwrap()
            .image_size
            .map(|x| x as usize);
        let [sa, sb] = [pixels(&a.semantic), pixels(&b.semantic)];
        let [da, db] = [pixels(&a.depth), pixels(&b.depth)];
        let [ca, cb] = [pixels(&a.color), pixels(&b.color)];
        let mut errors = Vec::new();
        let mut depth_changed = 0;
        // Stay inside sky regions to exclude coverage edges and optical bloom from silhouettes.
        for y in (8..h - 8).step_by(4) {
            for x in (8..w - 8).step_by(4) {
                let i = y * w + x;
                if ![-8, 0, 8].iter().all(|&dy| {
                    [-8, 0, 8].iter().all(|&dx| {
                        let j = (y as isize + dy) as usize * w + (x as isize + dx) as usize;
                        sa[j] == sky && sb[j] == sky
                    })
                }) {
                    continue;
                }
                assert!(da[i][0] > 0. && db[i][0] > 0.);
                depth_changed += usize::from((da[i][0] - db[i][0]).abs() > 0.2);
                errors.push(
                    (Vec3::from_slice(&ca[i]) - Vec3::from_slice(&cb[i]))
                        .abs()
                        .max_element(),
                );
            }
        }
        errors.sort_unstable_by(f32::total_cmp);
        assert!(
            errors.len() > 500 && depth_changed > errors.len() / 2,
            "room {seed}: {depth_changed}/{}",
            errors.len()
        );
        let median = errors[errors.len() / 2];
        assert!(
            median < 0.015,
            "room {seed} translated sky RGB error {median}"
        );
        if let Some(dir) = &dir {
            save_color_gallery_to(&sample, 3, &[0], &dir.join(format!("room-{seed}.png")));
            let digest = |data: &[u8]| format!("{:x}", Sha256::digest(data));
            let hashes: Vec<_> = sample.views.iter().map(|v| serde_json::json!({
                "pose":v.world_from_view, "calibration":v.calibration,
                "sky_pixels": pixels(&v.semantic).iter().filter(|v| **v==sky).count(),
                "depth":digest(&v.depth),"semantic":digest(&v.semantic),"rgb":digest(&v.color),
            })).collect();
            let weather = crate::scene::procedural_indoor::sky::clouds::Weather::for_scene(
                room.domain().unwrap().photometry.sky_distribution.unwrap(),
                &room,
            );
            let record = serde_json::json!({"seed":seed, "views":hashes, "shared":errors.len(),
                "generator_version":room.generator_version,"lower":format!("{:?}",weather.lower.form),
                "high_cirrus":weather.upper.is_some(),"map_side":weather.size,
                "finite_depth_changed":depth_changed, "median_sky_rgb_error":median});
            std::fs::write(dir.join(format!("room-{seed}.json")), record.to_string()).unwrap();
        }
    }
}

#[test]
#[ignore = "native lossless RGB, depth and semantic regression at a snapped far window jamb"]
fn through_glass_returns_the_near_jamb_instead_of_the_street_behind_it() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Lounge,
        indoor_seed: Some(7652369),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 1,
        width: 864.,
        height: 540.,
        playback_steps: 1,
        render_modes: modes.clone(),
        annotation_glass: AnnotationGlass::Through,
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
    let eye = Vec3::new(-2.3565, 1.64, -2.319);
    let target = Vec3::new(-4.4465, 1.278, -2.439);
    aim(&mut app, &[(eye, target)], 63.);
    let sample = capture(&mut app, vec![], modes);
    let view = &sample.views[0];
    let k = view.calibration.as_ref().unwrap();
    let pose = Mat4::from_cols_array_2d(&view.world_from_view);
    let mut outdoors = Assembly::default();
    build(&mut outdoors, &room);
    for (x, y) in [(423, 213), (422, 213), (424, 213)] {
        let i = y * 864 + x;
        let pixel = [x as f32 + 0.5, y as f32 + 0.5];
        let point = |depth| Vec3::from_array(k.unproject(pixel, depth).unwrap());
        let ray = pose.transform_vector3(point(1.)).normalize();
        let mut first = (f32::INFINITY, "");
        for ((_, label), g) in &outdoors.parts {
            for indices in g.indices.as_chunks::<3>().0 {
                let tri = indices.map(|i| Vec3::from(g.positions[i as usize]));
                if let Some(d) = ray_triangle(eye, ray, tri) {
                    if d < first.0 {
                        first = (d, label.as_str());
                    }
                }
            }
        }
        // The erroneous centre hit was 18.06 m away, versus 8.44 m for
        // the wall. Its semantic label alone could not reveal the hole.
        let meters = point(pixels(&view.depth)[i][0]).length();
        assert!(
            first.0 < 10. && (first.0 - meters).abs() < 0.001,
            "({x},{y}) {meters} vs {first:?}"
        );
        let class = SemanticLabel::from_label(first.1.split('#').next().unwrap()).unwrap();
        assert_eq!(
            pixels(&view.semantic)[i],
            class.color().to_linear().to_f32_array()
        );
        assert!(pixels(&view.color)[i].iter().all(|v| v.is_finite()));
    }
}
