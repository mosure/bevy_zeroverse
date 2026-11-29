use super::*;
use crate::scene::procedural_indoor::{
    geometry::housing_outline, materials::handset, objects::build_object_at_version,
};
use std::collections::BTreeSet;

fn phone(seed: u64) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::Phone, seed);
    o.size = sizing::loose(o.kind, &mut stream(seed, 9891)).unwrap();
    o
}

fn centroid(c: &RearCamera) -> Vec2 {
    c.lens_centers[..c.lens_count].iter().copied().sum::<Vec2>() / c.lens_count as f32
}

#[test]
fn rear_optics_have_lateral_and_central_placements_and_continuous_insets() {
    let mut counts = [0usize; 6];
    let mut positions = [[0usize; 3]; 2];
    let mut bins = [BTreeSet::new(), BTreeSet::new()];
    let mut windows = 0;
    let mut lenses = [0; 4];
    for seed in 0..8192 {
        let o = phone(seed);
        let p = parameters(&o);
        let Some(c) = &p.rear else { continue };
        let old = parameters_at(&o, REAR_MODULE_VERSION - 1);
        for (versions, camera) in positions.iter_mut().zip([old.rear.as_ref().unwrap(), c]) {
            let x = centroid(camera).x / p.span.x;
            versions[if x < -0.12 {
                0
            } else if x > 0.12 {
                2
            } else {
                1
            }] += 1;
        }
        let at = centroid(c) / p.span;
        assert!(at.y < -0.025 && at.y > -0.47);
        bins[0].insert((at.x * 100.).round() as i32);
        bins[1].insert((at.y * 100.).round() as i32);
        counts[c.camera_layout as usize] += 1;
        windows += usize::from(c.folded_window.is_some());
        lenses[c.lens_count - 1] += 1;
    }
    let total: usize = counts.iter().sum();
    assert!(total > 1600 && counts.iter().all(|&n| n > 90));
    let [left, middle, right] = positions[1].map(|n| n as f32 / total as f32);
    assert!(
        left > 0.48 && (0.08..0.35).contains(&middle) && (0.06..0.26).contains(&right),
        "{positions:?}"
    );
    assert!(bins[0].len() > 50 && bins[1].len() > 19);
    assert!(windows > 160 && lenses.iter().all(|&v| v > 75));
    eprintln!("8192 handsets, {total} exposed backs: mounts={counts:?}, optics left/middle/right at 12% width old/new={positions:?}, folded windows={windows}, lens counts={lenses:?}, 1% position bins X/Z={:?}", bins.each_ref().map(BTreeSet::len));
}

#[test]
fn optical_hardware_fits_the_tessellated_mount_and_contacts_its_support() {
    let mut checked = 0;
    let mut windows = 0;
    let mut direct = 0;
    for seed in 0..2048 {
        let mut o = phone(seed);
        // Include compact and long/narrow reserves as well as normal sized stock.
        o.size = match seed % 4 {
            0 => Vec3::new(0.062, 0.0075, 0.121),
            1 => Vec3::new(0.090, 0.0165, 0.196),
            _ => o.size,
        };
        let p = parameters(&o);
        let Some(c) = &p.rear else { continue };
        let mut hardware = Assembly::default();
        optics::rear(&mut hardware, &p, c, o.kind.class_name());
        let face_y = p.body_height + p.face_height;
        let optic_base = face_y + c.island_height;
        let (low, high) = hardware.bounds();
        assert!(high.y <= o.size.y && low.y < face_y);
        let inside = |at: Vec2, poly: &[Vec2; 32]| {
            (0..32).all(|j| (poly[(j + 1) % 32] - poly[j]).perp_dot(at - poly[j]) >= -1e-10)
        };
        let cover = housing_outline(p.roundness).map(|v| v * p.span * 0.47);
        let top =
            housing_outline(c.island_roundness).map(|v| c.island_center + v * c.island_span * 0.48);
        for mesh in hardware.parts.values() {
            assert!(
                mesh.positions
                    .iter()
                    .all(|v| inside(Vec3::from(*v).xz(), &cover)),
                "cover {seed}"
            );
        }
        let glass = &hardware.parts[&(Surface::Ink, handset::LENS.into())];
        let mut glass_spans = [(Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)); 4];
        for v in &glass.positions {
            let at = Vec3::from(*v).xz();
            let mut found = 0;
            for (i, (min, max)) in glass_spans[..c.lens_count].iter_mut().enumerate() {
                let d = at - c.lens_centers[i];
                if d.length() <= c.lens_radii[i] + 1e-6 {
                    found += 1;
                    *min = min.min(d);
                    *max = max.max(d);
                }
            }
            assert_eq!(found, 1, "unseated or ambiguous optic {seed}");
            assert!(v[1] > optic_base);
            if c.has_island() {
                assert!(inside(at, &top));
            }
        }
        let collar = &hardware.parts[&(Surface::Metal, o.kind.class_name().into())];
        for (i, &(lo, hi)) in glass_spans[..c.lens_count].iter().enumerate() {
            let expected = if let Some(w) = c.folded_window.filter(|w| w.lens == i) {
                windows += 1;
                w.half_span
            } else {
                Vec2::splat(c.lens_radii[i])
            } * c.optical_fraction;
            assert!(
                (hi - expected).abs().max_element() < 2e-6
                    && (lo + expected).abs().max_element() < 2e-6,
                "unmatched aperture {seed}/{i}"
            );
            assert!(
                collar.positions.iter().any(|v| v[1] < optic_base
                    && Vec3::from(*v).xz().distance(c.lens_centers[i]) <= c.lens_radii[i] + 1e-6),
                "floating collar {seed}/{i}"
            );
            for j in 0..i {
                assert!(
                    c.lens_centers[i].distance(c.lens_centers[j])
                        > c.lens_radii[i] + c.lens_radii[j]
                );
            }
        }
        if !c.has_island() {
            direct += 1;
            assert_eq!(optic_base, face_y);
            assert!(!c.glazed_island && c.rear_flash.is_none_or(|f| !f.on_island));
            assert!(!hardware
                .parts
                .contains_key(&(Surface::Ink, handset::COVER.into())));
        }
        if let Some(f) = c.rear_flash {
            assert!(c.lens_centers[..c.lens_count]
                .iter()
                .zip(c.lens_radii)
                .all(|(at, r)| at.distance(f.center) > r + f.radius));
        }
        checked += 1;
    }
    assert!(checked > 400 && windows > 25 && direct > 60);
    eprintln!("Verified {checked} actual rear meshes at metric extremes and sampled sizes, {windows} rectangular windows, {direct} independent-ring installations.");
}

#[test]
fn archived_handset_meshes_and_current_screen_up_phones_replay() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut digest = DefaultHasher::new();
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::Phone, seed);
        let old = build_object_at_version(&o, None, REAR_MODULE_VERSION - 1);
        if parameters(&o).face_up {
            let current = build_object(&o);
            assert_eq!(current.parts.len(), old.parts.len());
            for (key, g) in &old.parts {
                let new = &current.parts[key];
                assert_eq!(g.positions, new.positions);
                assert_eq!(g.normals, new.normals);
                assert_eq!(g.uvs, new.uvs);
                assert_eq!(g.indices, new.indices);
            }
        }
        for ((surface, label), mesh) in old.parts {
            (surface as usize, label).hash(&mut digest);
            for v in mesh.positions.iter().chain(&mesh.normals) {
                v.map(f32::to_bits).hash(&mut digest);
            }
            for uv in mesh.uvs {
                uv.map(f32::to_bits).hash(&mut digest);
            }
            mesh.indices.hash(&mut digest);
        }
    }
    // The full float representation includes libm results. A matched reference
    // can be supplied from an independently built old library on the same host.
    let actual = format!("{:016x}", digest.finish());
    if let Ok(reference) = std::env::var("PHONE_ARCHIVE_DIGEST") {
        assert_eq!(actual, reference);
    }
    eprintln!("Archived 512 complete handset meshes: {actual}");
}

#[test]
#[ignore = "save matched handset mesh views and measure CPU construction"]
fn matched_rear_camera_review() {
    use crate::scene::procedural_indoor::geometry::preview;
    use std::{hint::black_box, path::PathBuf, time::Instant};
    let dir = PathBuf::from(
        std::env::var_os("PHONE_REVIEW_DIR").expect("set PHONE_REVIEW_DIR for output"),
    );
    std::fs::create_dir_all(&dir).unwrap();
    let devices: Vec<_> = (0..1024).map(phone).collect();
    let mut selected = Vec::new();
    for i in 0..6 {
        let (o, c) = devices
            .iter()
            .find_map(|o| {
                let p = parameters(o);
                let c = p.rear?;
                let x = centroid(&c).x / p.span.x;
                let illustrative = match i {
                    0 => c.lens_count == 3 && x < -0.12 && c.folded_window.is_some(),
                    1 => {
                        c.lens_count >= 2
                            && c.lens_count <= 3
                            && (centroid(&c).x - c.island_center.x).abs() > p.span.x * 0.10
                    }
                    2 => c.lens_count >= 3 && x.abs() < 0.11,
                    3 => c.lens_count >= 2 && x > 0.12,
                    4 => c.lens_count >= 3,
                    _ => x.abs() > 0.12,
                };
                (c.camera_layout as usize == i && illustrative).then_some((o, c))
            })
            .unwrap();
        selected.push(
            serde_json::json!({"family":format!("{:?}",c.camera_layout),"seed":o.seed,"object":o,"rear":c}),
        );
        for (name, v) in [
            ("previous", REAR_MODULE_VERSION - 1),
            ("current", REAR_MODULE_VERSION),
        ] {
            let mesh = build_object_at_version(o, None, v);
            let view = preview::orthographic(
                &mesh,
                Vec3::Y * o.size.y * 0.5,
                o.size.z * 1.04,
                430,
                Vec3::new(0.0, 1., 0.17),
            );
            view.save(dir.join(format!("{i}-{name}.png"))).unwrap();
        }
    }
    let mut times = [Vec::new(), Vec::new()];
    let mut stats = [(0, 0); 2];
    for run in 0..13 {
        for arm in [run % 2, 1 - run % 2] {
            let started = Instant::now();
            let mut triangles = 0;
            let mut batches = 0;
            for o in &devices {
                let a = black_box(build_object_at_version(
                    o,
                    None,
                    REAR_MODULE_VERSION - 1 + arm as u32,
                ));
                batches += a.parts.len();
                triangles += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
            }
            if run > 0 {
                times[arm].push(started.elapsed().as_secs_f64() * 1000.);
            }
            stats[arm] = (triangles, batches);
        }
    }
    let report = serde_json::json!({"versions":[REAR_MODULE_VERSION-1,REAR_MODULE_VERSION],"phones":devices.len(),"selected":selected,"warm_build_ms":times,"triangles_and_batches":stats});
    std::fs::write(
        dir.join("sample.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "capture rear optics on a conference table through the native dataset renderer"]
fn rendered_rear_cameras_keep_phone_semantics_depth_and_normals() {
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
        scene::{
            procedural_indoor::{
                layout::IndoorLayout,
                motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            },
            ZeroverseSceneType,
        },
    };
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Normal,
        RenderMode::Depth,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Conference,
        indoor_seed: Some(0),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        width: 384.,
        height: 384.,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let phones: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| !o.neighbor && o.kind == ObjectKind::Phone && parameters(o).rear.is_some())
        .take(2)
        .collect();
    assert_eq!(phones.len(), 2);
    let shots: Vec<_> = phones
        .iter()
        .map(|o| {
            let target = o.position + Vec3::Y * (o.size.y * 0.75);
            (
                target + Quat::from_rotation_y(o.yaw) * Vec3::new(0.016, 0.24, 0.085),
                target,
            )
        })
        .collect();
    aim(&mut app, &shots, 42.);
    let sample = capture(&mut app, vec![], modes);
    let phone_color = SemanticLabel::Phone.color().to_linear().to_f32_array();
    assert_eq!(sample.views.len(), 2);
    for (i, view) in sample.views.iter().enumerate() {
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let norms = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        assert_eq!(sem.len(), 384 * 384);
        assert_eq!(
            (rgb.len(), depth.len(), norms.len()),
            (sem.len(), sem.len(), sem.len())
        );
        let mut count = 0;
        for (j, color) in sem.iter().enumerate() {
            if *color != phone_color {
                continue;
            }
            count += 1;
            assert!(rgb[j][..3].iter().all(|v| v.is_finite()));
            assert!(norms[j][..3].iter().all(|v| v.is_finite()));
            assert!(
                depth[j][0] > 0.12 && depth[j][0] < 0.42,
                "phone depth in view {i}: {:?}",
                depth[j]
            );
        }
        assert!(
            count > 8000,
            "phone only occupies {count} pixels in view {i}"
        );
        eprintln!(
            "room {} object {} seed {}: {} phone pixels, RGB, normals and metric depth",
            scene.seed, phones[i].id, phones[i].seed, count
        );
    }
    save_color_gallery(&sample, 2, &[0], "PHONE_ROOM_VIEWS");
}
