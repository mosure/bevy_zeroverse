use super::*;

#[test]
fn sunken_bays_fit_both_landings_and_keep_service_work_areas_level() {
    use crate::scene::procedural_indoor::{footprint::Footprint, validation::validate_layout};
    let mut widths = [0; 2];
    let mut occupied = 0;
    for seed in 30000..30096 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap();
        let e = room.envelope.as_ref().unwrap();
        let Some(bay) = e.floor_patches.first().filter(|p| p.height < 0.) else {
            continue;
        };
        validate_layout(&room).unwrap();
        let s = e.step_installation.as_ref().unwrap();
        let k = s.run_axis.index();
        let across = 1 - k;
        let first = s.walk_edges.first().unwrap();
        let last = s.walk_edges.last().unwrap();
        let passage = s.passage.unwrap();
        let passage_footprint = Footprint::oriented(passage.center(), passage.size(), 0.);
        let below = (bay.max[k].min(passage.max[k]) - bay.min[k].max(passage.min[k])).max(0.);
        let above = passage.size()[k] - below - (last.coordinate_m - first.coordinate_m).abs();
        assert!((0.979..=1.321).contains(&above) && (0.959..=1.231).contains(&below));
        let extent = bay.max - bay.min;
        assert!(
            extent[k] >= below + 0.699 && extent[across] >= 1.85 && extent.element_product() >= 3.6
        );
        assert!(first.span_m.x <= passage.min[across] && first.span_m.y >= passage.max[across]);
        let inset = extent[across] - (first.span_m.y - first.span_m.x) > 0.4;
        widths[usize::from(inset)] += 1;
        assert!(!inset || s.walk_edges.len() >= 2);
        for o in room
            .objects
            .iter()
            .filter(|o| o.solid && !o.neighbor && o.position.y < 0.7)
        {
            assert!(!Footprint::object(o).overlaps(passage_footprint, 0.));
            if bay.contains(o.position.xz())
                && matches!(
                    o.kind,
                    crate::scene::procedural_indoor::layout::ObjectKind::Sofa
                        | crate::scene::procedural_indoor::layout::ObjectKind::Bench
                )
            {
                assert!((o.position.y - bay.height).abs() < 0.025);
                occupied += 1;
            }
        }
    }
    assert!(
        widths.into_iter().all(|n| n >= 2) && occupied > 0,
        "widths {widths:?}, seats {occupied}"
    );
    for kind in [IndoorLayout::Kitchen, IndoorLayout::Kitchenette] {
        for seed in 30000..30048 {
            let room = IndoorManifest::generate_with_humans(seed, kind, 0.65, 0, 0.).unwrap();
            assert!(room
                .envelope
                .as_ref()
                .unwrap()
                .floor_patches
                .iter()
                .all(|p| p.height >= 0.));
        }
    }
}

#[test]
#[ignore = "furnished floor-section population and timing"]
fn measure_sunken_floor_sections() {
    for layout in [
        IndoorLayout::Lounge,
        IndoorLayout::Reception,
        IndoorLayout::Studio,
        IndoorLayout::OpenOffice,
        IndoorLayout::Workshop,
        IndoorLayout::Kitchen,
        IndoorLayout::Kitchenette,
        IndoorLayout::Mixed,
    ] {
        let mut elapsed = Vec::new();
        let mut count = 0;
        let seeds = if layout == IndoorLayout::Mixed {
            0..768
        } else {
            30000..30128
        };
        let total = (seeds.end - seeds.start) as usize;
        for seed in seeds {
            let start = std::time::Instant::now();
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.35).unwrap();
            elapsed.push(start.elapsed().as_secs_f64() * 1000.);
            let e = room.envelope.as_ref().unwrap();
            let Some(bay) = e.floor_patches.first().filter(|p| p.height < 0.) else {
                continue;
            };
            let s = e.step_installation.as_ref().unwrap();
            assert!(s.valid(e));
            let k = s.run_axis.index();
            let edge = s.walk_edges.last().unwrap();
            let passage = s.passage.unwrap();
            let landing = (bay.max[k].min(passage.max[k]) - bay.min[k].max(passage.min[k])).max(0.);
            let extent = bay.max - bay.min;
            let occupied = room.objects.iter().any(|o| {
                o.solid
                    && !o.neighbor
                    && bay.contains(o.position.xz())
                    && (o.position.y - bay.height).abs() < 0.04
            });
            println!(
                "cutout {layout:?} {seed} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {occupied}",
                bay.height,
                extent[k],
                extent[1 - k],
                edge.span_m.y - edge.span_m.x,
                landing,
                extent.x * extent.y
            );
            count += 1;
        }
        elapsed.sort_by(f64::total_cmp);
        println!(
            "population {layout:?} {total} {count} median_ms {:.3} p95_ms {:.3}",
            elapsed[total / 2],
            elapsed[(total - 1) * 95 / 100]
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "native headless RGB and metric floor annotation capture"]
fn sunken_floor_capture_agrees_with_the_installed_bay() {
    use crate::{
        app::BevyZeroverseConfig,
        render::{semantic::SemanticLabel, RenderMode},
        scene::{
            procedural_indoor::motion::capture_tests::{
                aim, capture, load, save_color_gallery, SAMPLER,
            },
            ZeroverseSceneType,
        },
    };
    let _guard = SAMPLER.lock().unwrap();
    // These optical poses look into the same bay from the same place on both
    // generator revisions. Keep the camera independent of stair width and trim.
    let (seed, eye, target) = match std::env::var("ZEROVERSE_CUTOUT_SEED").as_deref() {
        Ok("30089") => (
            30089,
            Vec3::new(1.34954, 1.55, 3.3685567),
            Vec3::new(2.77454, -0.22245133, 1.9435568),
        ),
        Ok("30066") | Err(_) => (
            30066,
            Vec3::new(1.6981618, 1.55, -1.5659099),
            Vec3::new(0.6481619, -0.32819352, -0.5159099),
        ),
        Ok(seed) => panic!("no measured cutout review pose for seed {seed}"),
    };
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Lounge,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 1,
        playback_steps: 1,
        width: 480.,
        height: 360.,
        z_depth: true,
        depth_format: crate::render::depth::DepthFormat::Linear,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        render_modes: modes.clone(),
        ..default()
    });
    let e = scene.envelope.as_ref().unwrap();
    let bay = &e.floor_patches[0];
    assert!(bay.height < 0.);
    assert!(scene.camera_clear(eye) && scene.camera_view_clear(eye, target));
    aim(&mut app, &[(eye, target)], 62.);
    let sample = capture(&mut app, vec![], modes);
    let view = &sample.views[0];
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let floor = SemanticLabel::Floor.color().to_linear().to_f32_array();
    let positions: &[[f32; 4]] = bytemuck::cast_slice(&view.position);
    let labels: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
    let depth: &[[f32; 4]] = bytemuck::cast_slice(&view.depth);
    let inverse = Quat::from_rotation_y(-scene.world_yaw);
    let view_from_world = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
    let mut lower_pixels = 0;
    for ((pos, label), depth) in positions.iter().zip(labels).zip(depth) {
        if *label != floor {
            continue;
        }
        let world = lo + Vec4::from_array(*pos).truncate() * (hi - lo);
        let point = inverse * world;
        if point.xz().cmpgt(bay.min + Vec2::splat(0.025)).all()
            && point.xz().cmplt(bay.max - Vec2::splat(0.025)).all()
        {
            assert!(
                (point.y - bay.height).abs() < 0.015,
                "floor annotation {point:?}, bay {bay:?}"
            );
            assert!(depth[0].is_finite() && depth[0] > 0.);
            assert!((depth[0] + view_from_world.transform_point3(world).z).abs() < 0.005);
            lower_pixels += 1;
        }
    }
    assert!(
        lower_pixels > 300,
        "only {lower_pixels} pixels on lower floor"
    );
    println!("seed {seed}, lower floor pixels {lower_pixels}, eye {eye:?}, target {target:?}");
    save_color_gallery(&sample, 1, &[0], "ZEROVERSE_CUTOUT_PNG");
}
