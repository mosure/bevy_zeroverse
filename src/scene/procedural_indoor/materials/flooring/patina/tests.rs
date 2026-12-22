use super::*;
use crate::scene::procedural_indoor::{
    architecture::architecture,
    layout::IndoorLayout,
    materials::{IndoorMaterials, MaterialSelection},
    IndoorQuality,
};
use bevy::render::render_resource::TextureFormat;

fn room(seed: u64) -> IndoorManifest {
    IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap()
}

#[test]
fn optical_finish_keeps_one_stock_bake_and_is_specific_to_the_fitted_slab() {
    let mut scene = room(7651980);
    scene.generator_version = VERSION;
    let mut selection = MaterialSelection {
        surfaces: Default::default(),
        direct_surfaces: Default::default(),
        finishes: Default::default(),
    };
    selection.select_part(Surface::Floor, "stairs");
    selection.select_part(Surface::Floor, "floor#refit");
    assert!(!selection.finishes.contains(&FINISH));
    selection.select_part(Surface::Floor, "floor");
    assert!(selection.finishes.contains(&FINISH));
    assert!(selection.direct_surfaces.contains(&Surface::Floor));
    let mut reference = None;
    for gpu in [false, true] {
        let mut images = Assets::<Image>::default();
        let mut mats = Assets::<StandardMaterial>::default();
        let set = IndoorMaterials::build_with_selection(
            &scene,
            IndoorQuality::Auto,
            &mut images,
            &mut mats,
            Some(&selection),
            gpu,
        );
        let base = set.get(Surface::Floor);
        let laid = set.for_part(Surface::Floor, "floor");
        assert_ne!(base, laid);
        assert_eq!(set.for_part(Surface::Floor, "floor#refit"), base);
        assert_eq!(set.for_part(Surface::Floor, "stairs"), base);
        assert_eq!(set.shading_tag(false, false, &base), None);
        let tag = set.shading_tag(false, false, &laid).unwrap().value;
        assert_eq!(tag, TAG | Chart::new(&scene).unwrap().span);
        let plain = mats.get(&base).unwrap();
        let fitted = mats.get(&laid).unwrap();
        assert_eq!(plain.metallic_roughness_texture, plain.occlusion_texture);
        assert!(plain.metallic_roughness_texture.is_some());
        assert_eq!(plain.base_color_texture, fitted.base_color_texture);
        assert_eq!(plain.normal_map_texture, fitted.normal_map_texture);
        assert_eq!(plain.uv_transform, fitted.uv_transform);
        assert_eq!(
            plain.metallic_roughness_texture,
            fitted.metallic_roughness_texture
        );
        assert_ne!(plain.occlusion_texture, fitted.occlusion_texture);
        assert!(matches!(fitted.occlusion_channel, UvChannel::Uv1));
        let image = images
            .get(fitted.occlusion_texture.as_ref().unwrap())
            .unwrap();
        let bytes = image.data.as_ref().unwrap();
        assert_eq!(bytes, reference.get_or_insert_with(|| bytes.clone()));
        assert!(set.gpu_bakes.materials().len() <= 1);
    }
    scene.generator_version -= 1;
    assert!(Chart::new(&scene).is_none());
    scene.generator_version += 1;
    scene.program.as_mut().unwrap().materials[Surface::Floor as usize].detail_scale = Some(0.);
    assert!(Chart::new(&scene).is_none());
    scene.program.as_mut().unwrap().materials[Surface::Floor as usize].detail_scale = None;
    scene.program.as_mut().unwrap().materials[Surface::Floor as usize]
        .flooring
        .as_mut()
        .unwrap()
        .laying = None;
    assert!(Chart::new(&scene).is_none());
}

#[test]
fn complete_room_chart_covers_real_walkable_vertices_and_has_neutral_red_mips() {
    let mut styles = [false; 3];
    for seed in [
        7800009, 7800012, 7800015, 7800033, 7800059, 7800102, 7651980,
    ] {
        let mut scene = room(seed);
        styles[scene.floor_style as usize] = true;
        let chart = Chart::new(&scene).unwrap();
        let geometry = architecture(&scene)
            .parts
            .remove(&(Surface::Floor, "floor".into()))
            .unwrap();
        let mut samples = 0;
        for (uv, normal) in geometry.uvs.iter().zip(&geometry.normals) {
            if normal[1] > 0.9999 {
                assert!(Vec2::from(*uv).abs().max_element() + 0.49 < chart.span as f32 * 0.5);
                samples += 1;
            }
        }
        assert!(samples >= 3);
        let image = chart.bake(&scene);
        assert_eq!(image.texture_descriptor.format, TextureFormat::Rgba8Unorm);
        assert_eq!(
            image.texture_descriptor.mip_level_count,
            image.width().ilog2() + 1
        );
        let bytes = image.data.as_ref().unwrap();
        assert!(bytes.len() <= 349_524);
        assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[0] == 255));
        for ch in 1..4 {
            let v = bytes[ch..].iter().step_by(4);
            assert!(v.clone().max().unwrap() - v.min().unwrap() >= 6);
            // A whole-room average should not introduce a strong color cast.
            assert!(bytes[bytes.len() - 4 + ch].abs_diff(128) < 24);
        }
        // A camera change or transient occupant cannot leave a clue in a floor map.
        scene.world_yaw += 1.5;
        scene.objects.clear();
        scene.humans.clear();
        scene.camera_aspect_ratio = 2.;
        assert_eq!(image.data, Chart::new(&scene).unwrap().bake(&scene).data);
    }
    assert!(styles.into_iter().all(|x| x));
}

#[test]
fn finish_is_continuous_at_the_room_origin_without_mirroring() {
    for seed in [0, 1, 87, u64::MAX] {
        for x in [-1., 0., 1.] {
            let p = Vec2::new(x, 0.347);
            let delta = Vec2::X * 1e-4;
            assert!((cloud(p - delta, seed) - cloud(p + delta, seed)).abs() < 1e-5);
        }
        let x = Vec2::new(3., 5.);
        assert_ne!(cloud(x, seed), cloud(-x, seed));
    }
}

#[test]
fn door_wear_crosses_the_correct_rotated_threshold_and_ignores_solid_walls() {
    use crate::scene::procedural_indoor::program::PartitionAccess;
    let mut scene = (0..32)
        .map(room)
        .find(|r| !r.program.as_ref().unwrap().partitions.is_empty())
        .unwrap();
    for p in &mut scene.program.as_mut().unwrap().partitions {
        p.access = PartitionAccess::Solid;
    }
    let chart = Chart::new(&scene).unwrap();
    let chart_position = |p: Vec2| {
        (chart.frame.transform_point2(Vec2::new(p.x, -p.y)) / chart.span as f32 + Vec2::splat(0.5))
            * chart.side as f32
    };
    let entry = Vec2::new(scene.door_x, scene.room_size.z * 0.5);
    let (seed, wear) = (0..32)
        .find_map(|k| {
            let field = traffic::field(&scene, &chart, k);
            field.iter().any(|&v| v > 0.2).then_some((k, field))
        })
        .unwrap();
    scene.program.as_mut().unwrap().partitions.clear();
    assert_eq!(wear, traffic::field(&scene, &chart, seed));
    let at = |p| {
        let cell = chart_position(p).as_uvec2();
        wear[cell.x as usize + cell.y as usize * chart.side]
    };
    assert!(at(entry) > 0.08);
    assert!(at(entry - Vec2::Y * 0.25) > 0.);
    assert!(at(entry + Vec2::Y * 0.25) > 0.);
    assert_eq!(at(entry - Vec2::Y * 4.), 0.);
}

#[test]
fn identical_stock_coordinates_can_receive_different_finishes() {
    // Across one wrapped stock period the base UVs match by construction.
    // Sample many offsets to cover both fresh and worn installations.
    let mut probes = 0;
    let mut distinct = 0;
    for seed in 40..56 {
        let scene = room(seed);
        let chart = Chart::new(&scene).unwrap();
        let recipe = &scene.program.as_ref().unwrap().materials[Surface::Floor as usize];
        let finish = Finish::sample(
            recipe,
            scene.floor_style,
            chart.span as f32 / chart.side as f32,
        );
        let period = recipe.period_uv();
        for k in 0..128 {
            let p = period * Vec2::new(k as f32 / 128. - 0.5, (k * 13 % 113) as f32 / 113. - 0.5);
            let a = finish.sample_at(p, 0.);
            for stride in [Vec2::X * period.x, Vec2::Y * period.y] {
                let b = finish.sample_at(p + stride, 0.);
                distinct += usize::from(a[1].abs_diff(b[1]) > 3 || a[3].abs_diff(b[3]) > 5);
                probes += 1;
            }
        }
    }
    assert!(distinct * 10 > probes * 8, "{distinct}/{probes}");
}

#[test]
#[ignore = "CPU floor finish time and spatial response over 1,280 rooms"]
fn installed_floor_population() {
    use std::time::Instant;
    let export = std::env::var_os("ZEROVERSE_FLOOR_FIXTURES").map(std::path::PathBuf::from);
    if let Some(dir) = &export {
        std::fs::create_dir_all(dir).unwrap();
    }
    let mut costs = [Vec::new(), Vec::new()];
    let mut bytes = 0;
    let mut clips = 0;
    for seed in 7_800_001..=7_801_280 {
        let scene = room(seed);
        let start = Instant::now();
        let chart = Chart::new(&scene).unwrap();
        let image = chart.bake(&scene);
        costs[usize::from(chart.side > 128)].push(start.elapsed().as_micros());
        let data = image.data.unwrap();
        bytes += data.len();
        clips += data
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|v| v[1..].iter().any(|&u| u == 0 || u == 255))
            .count();
        if let Some(dir) = &export {
            std::fs::write(
                dir.join(format!("{seed}-{}.rgba", chart.span)),
                &data[..chart.side.pow(2) * 4],
            )
            .unwrap();
        }
    }
    for (px, times) in [128, 256].into_iter().zip(costs.iter_mut()) {
        times.sort_unstable();
        let n = times.len();
        assert!(n > 0);
        eprintln!(
            "finish {px}px: {n} rooms, p50/p95 {} / {} us",
            times[n / 2],
            times[n * 95 / 100]
        );
    }
    eprintln!("finish with mips: {bytes} bytes, saturated texels {clips}");
    assert!(clips * 4 * 1000 < bytes);
}
