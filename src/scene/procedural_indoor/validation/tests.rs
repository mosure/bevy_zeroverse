use super::*;
mod ceiling;
use crate::scene::procedural_indoor::{
    layout::{IndoorObject, ObjectKind},
    objects,
};

#[test]
fn reported_66120987_geometry_and_camera_configurations() {
    let seed = 66_120_987;
    let started = std::time::Instant::now();
    for density in [0.15, 0.65, 1.] {
        for people in [0., 0.35] {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, density, 0, people)
                    .unwrap();
            validate_layout(&scene)
                .unwrap_or_else(|e| panic!("density={density}, people={people}: {e}"));
            let report = validate_geometry(&scene)
                .unwrap_or_else(|e| panic!("density={density}, people={people}: {e}"));
            eprintln!("seed={seed} density={density} people={people}: layout/geometry pass; triangles={}, objects={}",report.triangles,report.object_envelopes_checked);
        }
    }
    let base =
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    for cameras in [1, 3, 8, 12] {
        let mut scene = base.clone();
        scene
            .resample_cameras(cameras, Default::default(), 1.)
            .unwrap();
        validate_layout(&scene).unwrap();
        assert_eq!(scene.cameras.len(), cameras);
        eprintln!("seed={seed}: {cameras} default cameras pass");
    }
    let policy = super::super::cameras::CameraSettings::parse(include_str!(
        "../cameras/ceiling/tests/mixed_training_camera_settings.json"
    ))
    .unwrap();
    let mut scene = base;
    scene.resample_cameras(8, policy, 1.).unwrap();
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
    let mut replay = scene.clone();
    replay
        .resample_cameras(8, scene.camera_settings.clone(), 1.)
        .unwrap();
    assert_eq!(scene, replay);
    eprintln!(
        "seed={seed}: mixed eight-camera training fixture and replay pass; total {:.3}s; {}",
        started.elapsed().as_secs_f64(),
        crate::CAPTURE_ENGINE_IDENTITY
    );
}

#[test]
fn reported_ceiling_seeds_neighbors_and_density_variants_keep_clearance() {
    for seed in (65_904_928..65_904_944).chain(65_991_952..65_991_968) {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        validate_layout(&scene).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        validate_geometry(&scene).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
    }
    for seed in [65_904_936, 65_991_960] {
        for density in [0.15, 0.65, 1.] {
            for people in [0., 0.35] {
                let scene = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Mixed,
                    density,
                    4,
                    people,
                )
                .unwrap();
                validate_layout(&scene)
                    .unwrap_or_else(|e| panic!("density {density}, people {people}: {e}"));
                validate_geometry(&scene).unwrap();
            }
        }
    }
}

#[test]
fn reported_65824532_furniture_clearance() {
    let mut scene =
        IndoorManifest::generate_with_humans(65_824_532, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
    let policy = super::super::cameras::CameraSettings::parse(include_str!(
        "../cameras/ceiling/tests/mixed_training_camera_settings.json"
    ))
    .unwrap();
    let started = std::time::Instant::now();
    scene.resample_cameras(8, policy, 1.).unwrap();
    eprintln!(
        "seed {}: eight-view placement in {:.4}s",
        scene.seed,
        started.elapsed().as_secs_f64()
    );
    validate_layout(&scene).unwrap();
    let mut replay = scene.clone();
    replay
        .resample_cameras(8, scene.camera_settings.clone(), 1.)
        .unwrap();
    assert_eq!(replay, scene);
}

#[test]
fn reported_65824532_neighbors_and_density_variants_keep_clearance() {
    let started = std::time::Instant::now();
    for seed in 65_824_524..65_824_540 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap();
    }
    for density in [0.15, 0.65, 1.] {
        for people in [0., 0.35] {
            let scene = IndoorManifest::generate_with_humans(
                65_824_532,
                IndoorLayout::Mixed,
                density,
                0,
                people,
            )
            .unwrap();
            validate_layout(&scene).unwrap();
            validate_geometry(&scene).unwrap();
        }
    }
    eprintln!(
        "22 layout/mesh configurations in {:.4}s (camera placement excluded)",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn small_valid_captures_reject_insufficient_pixels_without_panicking() {
    use crate::sample::{AnnotationPrecision, View};
    for [width, height] in [[1, 1], [1, 8], [8, 1], [4, 256], [256, 4]] {
        let mut view = View {
            world_from_view: Mat4::IDENTITY.to_cols_array_2d(),
            fovy: 1.1,
            calibration: Some(
                crate::calibration::CameraCalibration::centered_pinhole(
                    width,
                    height,
                    1.1,
                    width as f32 / height as f32,
                )
                .unwrap(),
            ),
            depth: vec![0; (width * height * 16) as usize],
            position: vec![0; (width * height * 16) as usize],
            normal: vec![0; (width * height * 16) as usize],
            ..Default::default()
        };
        let check = |view: &View, precision| {
            validate_annotations_with_precision(view, [[-5.; 3], [5.; 3]], width, height, precision)
                .unwrap_err()
        };
        for precision in [
            AnnotationPrecision::Float16Hdr,
            AnnotationPrecision::Float32Geometry,
        ] {
            assert_eq!(
                check(&view, precision),
                "insufficient visible annotation pixels"
            );
        }
        view.normal[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
        assert_eq!(
            check(&view, AnnotationPrecision::Float16Hdr),
            "non-finite annotation"
        );
        view.normal.clear();
        assert_eq!(
            check(&view, AnnotationPrecision::Float16Hdr),
            "wrong annotation buffer length"
        );
    }
}

#[test]
fn annotation_value_borrowing_preserves_bits_and_unaligned_inputs() {
    let values = [0.0_f32, -0.0, 1.25, -17.5, f32::MIN_POSITIVE, f32::MAX];
    let bytes = bytemuck::cast_slice(&values);
    let borrowed = annotation_values(bytes, bytes.len()).unwrap();
    assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)));
    assert_eq!(borrowed.as_ptr(), values.as_ptr());
    let mut storage = vec![0; bytes.len() + 4];
    let offset = (0..4)
        .find(|&offset| {
            !(storage.as_ptr() as usize + offset).is_multiple_of(std::mem::align_of::<f32>())
        })
        .unwrap();
    storage[offset..offset + bytes.len()].copy_from_slice(bytes);
    let owned = annotation_values(&storage[offset..offset + bytes.len()], bytes.len()).unwrap();
    assert!(matches!(owned, std::borrow::Cow::Owned(_)));
    for decoded in [&*borrowed, &*owned] {
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert!(annotation_values(bytes, bytes.len() - 1).is_err());
    assert!(annotation_values(&bytes[..bytes.len() - 1], bytes.len() - 1).is_err());
    // Finite scans include trailing channels, even when the pixel's validity is zero.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let corrupt = [0.0_f32, 0., 0., 0., 0., 0., bad, 0.];
        let bytes = bytemuck::cast_slice(&corrupt);
        assert_eq!(
            annotation_values(bytes, bytes.len()).unwrap_err(),
            "non-finite annotation"
        );
    }
}

#[test]
fn percentile_selection_matches_sorted_total_order_exactly() {
    for count in [100, 101, 137, 4096, 28672] {
        let mut values: Vec<_> = (0..count)
            .map(|i| {
                if i % 17 == 0 {
                    -0.0_f32
                } else if i % 13 == 0 {
                    0.0
                } else {
                    ((i * 7919) % 8093) as f32 / 31.0 - 130.0
                }
            })
            .collect();
        let mut sorted = values.clone();
        sorted.sort_by(f32::total_cmp);
        let expected = sorted[(count as f32 * 0.99) as usize];
        assert_eq!(percentile99(&mut values).to_bits(), expected.to_bits());
    }
}

#[test]
fn float32_annotation_qualification_rejects_single_pixel_outliers() {
    use crate::sample::{AnnotationPrecision, View};
    let size = 64;
    let calibration =
        crate::calibration::CameraCalibration::centered_pinhole(size, size, 1.1, 1.).unwrap();
    let aabb = [[-5.; 3], [5.; 3]];
    let mut view = View {
        world_from_view: Mat4::IDENTITY.to_cols_array_2d(),
        fovy: 1.1,
        near: 0.1,
        far: 50.,
        calibration: Some(calibration.clone()),
        ..Default::default()
    };
    for y in 0..size {
        for x in 0..size {
            let p = Vec3::from_array(
                calibration
                    .unproject([x as f32 + 0.5, y as f32 + 0.5], 2.)
                    .unwrap(),
            );
            let p = (p + Vec3::splat(5.)) / 10.;
            view.position
                .extend_from_slice(bytemuck::cast_slice(&[p.x, p.y, p.z, 1.]));
            view.depth
                .extend_from_slice(bytemuck::cast_slice(&[2.0_f32, 2., 2., 1.]));
            view.normal
                .extend_from_slice(bytemuck::cast_slice(&[0.5_f32, 0.5, 1., 1.]));
        }
    }
    let check = |view: &View| {
        validate_annotations_with_precision(
            view,
            aabb,
            size,
            size,
            AnnotationPrecision::Float32Geometry,
        )
    };
    let report = check(&view).unwrap();
    assert_eq!(report.checked_pixels, (size * size) as usize);
    assert!(report.reprojection_max_pixels < 0.001);
    let mut clipped = view.clone();
    clipped.far = 1.5;
    assert_eq!(
        check(&clipped).unwrap_err(),
        "position outside calibrated clipping domain"
    );
    // Both an unsampled border pixel and a sampled pixel hidden below p99
    // must fail; neither a sampling gap nor a percentile may conceal a defect.
    for pixel in [0, (2 * size + 2) as usize] {
        let mut corrupt = view.clone();
        let offset = pixel * 16;
        let value = f32::from_ne_bytes(corrupt.position[offset..offset + 4].try_into().unwrap());
        corrupt.position[offset..offset + 4].copy_from_slice(&(value + 0.001).to_ne_bytes());
        assert!(check(&corrupt)
            .unwrap_err()
            .contains("annotation alignment failed"));
        let mut corrupt = view.clone();
        corrupt.depth[offset..offset + 4].copy_from_slice(&2.001_f32.to_ne_bytes());
        assert!(check(&corrupt)
            .unwrap_err()
            .contains("annotation alignment failed"));
    }
}

#[test]
fn wall_mounts_touch_real_back_faces_on_oblique_and_axis_aligned_walls() {
    let mut kinds = std::collections::BTreeSet::new();
    let mut oblique = 0;
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.8, 0, 0.).unwrap();
        validate_layout(&scene).unwrap();
        for o in &scene.objects {
            if o.kind == ObjectKind::StringLights
                && objects::equipment::signals::strings::suspended(o)
            {
                // This variant is supported from the ceiling, not a wall.
                continue;
            }
            let Some(offset) = objects::wall::mount_offset(o) else {
                continue;
            };
            assert!(
                match o.kind {
                    ObjectKind::ExitSign | ObjectKind::FirePullStation =>
                        super::super::layout::equipment::services::mounted_clear(&scene, o),
                    _ => scene.wall_attachment_clear(o),
                },
                "seed={seed}, unmounted {:?}",
                o.kind
            );
            let (lo, hi) = objects::build_object(o).bounds();
            // Independent mesh measurement: closest rear face is 1 mm off the
            // analytic wall, and all foreground relief fits the declared box.
            assert!(
                (lo.z + offset - 0.001).abs() < 1e-5,
                "seed={seed} {:?}: rear {lo:?}, mount={offset}",
                o.kind
            );
            assert!(hi.z <= o.size.z * 0.5 + 0.003);
            assert!(hi.y <= o.size.y + 0.003);
            kinds.insert(format!("{:?}", o.kind));
            oblique += usize::from(o.yaw.sin().abs().min(o.yaw.cos().abs()) > 0.01);
        }
        if let Some(o) = scene
            .objects
            .iter()
            .find(|o| objects::wall::mount_offset(o).is_some())
        {
            let mut detached = scene.clone();
            detached.objects[o.id].position += Quat::from_rotation_y(o.yaw) * Vec3::Z * 0.18;
            // A displaced wall fixture can also intersect a ceiling sign.
            // Validate rejection independently of which mounting reports first.
            validate_layout(&detached).expect_err("detached wall fixture accepted");
            detached.objects[o.id] = o.clone();
            detached.objects[o.id].yaw += std::f32::consts::PI;
            validate_layout(&detached).expect_err("backwards wall fixture accepted");
        }
    }
    for kind in [
        "Display",
        "Whiteboard",
        "WallArt",
        "Clock",
        "WallOutlet",
        "LightSwitch",
        "ProjectionScreen",
        "WallShelf",
        "NoticeBoard",
        "WallSconce",
        "ExitSign",
        "FireAlarm",
        "FirePullStation",
        "Speaker",
        "StringLights",
    ] {
        assert!(kinds.contains(kind), "wall mount was not exercised: {kind}");
    }
    assert!(oblique > 50, "only rectangular mounting was exercised");
}

#[test]
fn saucers_and_clock_relief_fit_narrow_and_shallow_reservations() {
    let mut saucers = 0;
    let mut digital = 0;
    let mut analog = 0;
    for seed in 0..128 {
        for (kind, size) in [
            (ObjectKind::Mug, Vec3::new(0.101, 0.073, 0.109)),
            (ObjectKind::Mug, Vec3::new(0.138, 0.129, 0.076)),
            (ObjectKind::Clock, Vec3::new(0.22, 0.22, 0.045)),
            (ObjectKind::Clock, Vec3::new(0.43, 0.43, 0.045)),
            (ObjectKind::Whiteboard, Vec3::new(0.7, 0.65, 0.12)),
            (ObjectKind::Whiteboard, Vec3::new(2.3, 1.35, 0.18)),
            (ObjectKind::WallArt, Vec3::new(0.35, 1.25, 0.045)),
            (ObjectKind::Display, Vec3::new(0.85, 0.55, 0.07)),
        ] {
            let o = IndoorObject {
                finish_seed: None,
                id: 0,
                kind,
                position: Vec3::ZERO,
                size,
                yaw: 0.,
                variant: 0,
                seed,
                solid: false,
                support: None,
                neighbor: false,
                interaction_target: None,
                cable_path: None,
                cable_target: None,
                cable_target_socket: None,
            };
            if kind == ObjectKind::Mug {
                saucers += usize::from(
                    crate::scene::procedural_indoor::clutter::beverages::parameters(&o).style >= 3,
                );
            }
            if kind == ObjectKind::Clock {
                digital += usize::from(objects::clocks::parameters(&o).digital);
                analog += usize::from(!objects::clocks::parameters(&o).digital);
            }
            let a = objects::build_object(&o);
            let (lo, hi) = a.bounds();
            assert!(
                lo.cmpge(Vec3::new(-size.x * 0.5, 0., -size.z * 0.5) - Vec3::splat(1e-5))
                    .all()
                    && hi
                        .cmple(Vec3::new(size.x * 0.5, size.y, size.z * 0.5) + Vec3::splat(1e-5))
                        .all(),
                "{kind:?}, seed={seed}, size={size:?}: {lo:?}..{hi:?}"
            );
        }
    }
    assert!(saucers > 64 && digital > 32 && analog > 128);
}

#[test]
fn tall_supported_props_must_fit_beneath_the_entire_sloped_roof() {
    let mut scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.6, 0, 0.).unwrap();
    // This fixture isolates the roof; the installation-clearance test below
    // separately covers fixtures suspended below that roof.
    scene.ceiling_installation = None;
    let mut support = scene.objects[0].clone();
    scene.objects.clear();
    let roof = scene.ceiling_height(Vec2::ZERO);
    support.id = 0;
    support.kind = ObjectKind::Cabinet;
    support.size = Vec3::new(1., roof - 0.4, 1.);
    support.position = Vec3::ZERO;
    support.yaw = 0.;
    scene.objects.push(support.clone());
    let mut prop = support.clone();
    prop.id = 1;
    prop.kind = ObjectKind::Plant;
    prop.support = Some(0);
    prop.solid = false;
    prop.position = Vec3::Y * support.size.y;
    prop.size = Vec3::new(0.24, 0.7, 0.24);
    for yaw in [0., 0.3, 1.4, 2.7] {
        prop.yaw = yaw;
        assert!(!scene.prop_clear(&prop, &support, 0.012));
        prop.size.y = 0.1;
        assert!(scene.prop_clear(&prop, &support, 0.012));
        prop.size.y = 0.7;
    }
}

#[test]
fn supported_props_respect_soffits_between_corners_and_centre() {
    use crate::scene::procedural_indoor::envelope::FloorPatch;
    let mut scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.6, 0, 0.).unwrap();
    scene.ceiling_installation = None;
    scene.room_size.y = 4.;
    let envelope = scene.envelope.as_mut().unwrap();
    envelope.ceiling_drop = Vec2::ZERO;
    envelope.soffits = vec![FloorPatch {
        min: Vec2::new(0.1, -1.),
        max: Vec2::new(0.15, 1.),
        height: 2.6,
    }];
    let mut support = scene.objects[0].clone();
    support.id = 0;
    support.kind = ObjectKind::Cabinet;
    support.size = Vec3::new(1., 1.8, 1.);
    support.position = Vec3::ZERO;
    support.yaw = 0.;
    support.neighbor = false;
    support.support = None;
    scene.objects = vec![support.clone()];
    let mut prop = support.clone();
    prop.id = 1;
    prop.kind = ObjectKind::Plant;
    prop.support = Some(0);
    prop.solid = false;
    prop.position = Vec3::Y * support.size.y;
    prop.size = Vec3::new(0.6, 0.75, 0.6);
    assert_eq!(scene.ceiling_height(prop.position.xz()), 4.);
    for x in [-0.3, 0.3] {
        for z in [-0.3, 0.3] {
            assert_eq!(scene.ceiling_height(Vec2::new(x, z)), 4.);
        }
    }
    assert!(!scene.prop_clear(&prop, &support, 0.012));
    prop.size.y = 0.6;
    assert!(scene.prop_clear(&prop, &support, 0.012));
}

#[test]
fn invalid_base_scene_scalars_fail_before_dependent_program_queries() {
    let scene = IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.6, 0, 0.).unwrap();
    let mut bright = scene.clone();
    bright.daylight_lux = 150_000.;
    bright
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .photometry
        .sun_lux = 150_000.;
    validate_layout(&bright).unwrap();
    for field in 0..8 {
        let mut invalid = scene.clone();
        match field {
            0 => invalid.room_size.x = 0.,
            1 => invalid.room_size.y = f32::NAN,
            2 => invalid.world_yaw = f32::INFINITY,
            3 => invalid.density = f32::NAN,
            4 => invalid.human_density = -1.,
            5 => invalid.daylight_lux = f32::NAN,
            6 => invalid.target_lux = -1.,
            _ => invalid.light_kelvin = f32::INFINITY,
        }
        assert!(validate_layout(&invalid)
            .unwrap_err()
            .contains("invalid scene dimensions"));
    }
}

#[test]
fn geometry_qualification_catches_hidden_mesh_overruns_and_records_coverage() {
    for seed in [202, 1_013_005] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.8, 0, 0.).unwrap();
        let stats = validate_geometry(&scene).unwrap();
        assert_eq!(stats.object_envelopes_checked, scene.objects.len());
        assert_eq!(
            stats.object_envelopes_by_kind.values().sum::<usize>(),
            scene.objects.len()
        );
        assert!(stats.object_envelope_max_overrun_metres <= 0.003);
        // A bad reservation must fail even if the mesh is finite and its
        // topology/normals are valid. Do not resize geometry to conceal it.
        // An archived cable has an explicit metric centreline independent of
        // its reservation. A 40 cm run cannot fit an 8 cm envelope.
        let cable = &mut scene.objects[0];
        cable.kind = ObjectKind::Cable;
        cable.size = Vec3::new(0.08, 0.04, 0.04);
        cable.cable_target_socket = None;
        cable.cable_path = Some(vec![Vec3::new(-0.20, 0.02, 0.), Vec3::new(0.20, 0.02, 0.)]);
        let error = validate_geometry(&scene).unwrap_err();
        assert!(
            error.contains("Cable instance 0 mesh escapes its reserved envelope"),
            "{error}"
        );
        scene.objects[0].size.y = f32::NAN;
        assert!(validate_geometry(&scene)
            .unwrap_err()
            .contains("invalid object geometry dimensions"));
    }
}

#[test]
fn reported_seed_46839170_validates_across_view_and_population_settings() {
    for cameras in [0, 3, 4] {
        for density in [0.0, 0.65, 1.0] {
            for humans in [0.0, 0.25, 1.0] {
                let scene = IndoorManifest::generate_with_humans(
                    46_839_170,
                    IndoorLayout::Mixed,
                    density,
                    cameras,
                    humans,
                )
                .unwrap();
                validate_layout(&scene).unwrap_or_else(|e| {
                    panic!("cameras={cameras}, density={density}, people={humans}: {e}")
                });
                if cameras == 4 && density == 0.65 && humans == 0.25 {
                    validate_geometry(&scene).unwrap();
                }
            }
        }
    }
}

#[test]
fn reported_capture_rejections_have_typed_sources_and_integrity_stays_fatal() {
    use crate::sample::failure::{CaptureError, SceneRejectionKind};
    let mut scene =
        IndoorManifest::generate_with_humans(62_762_988, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    // Placement now recovers this seed. Explicitly remove the kitchen receipt
    // so the rejection contract does not depend on an obsolete sampler failure.
    super::validate_prepared_layout(&scene).unwrap();
    scene.assembly_diagnostics.kitchens.clear();
    assert!(scene.missing_kitchen_program());
    assert!(
        matches!(super::validate_prepared_layout(&scene), Err(CaptureError::Rejected { rejection, retired: false }) if rejection.kind == SceneRejectionKind::MissingProgramAnchor)
    );
    let mut corrupt =
        IndoorManifest::generate_with_humans(62_231_318, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    super::validate_prepared_layout(&corrupt).unwrap();
    corrupt.assembly_diagnostics.programs[0]
        .members
        .push(usize::MAX);
    assert!(matches!(
        corrupt.validate_public_programs_typed(),
        Err(CaptureError::Failed(_))
    ));
    scene.room_size.x = f32::NAN;
    assert!(matches!(
        super::validate_prepared_layout(&scene),
        Err(CaptureError::Failed(_))
    ));
    let mut scene =
        IndoorManifest::generate_with_humans(62_236_796, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    // A 99 m baseline cannot fit this room. Keep the error contract independent
    // of whether improvements recover a historically rejected camera seed.
    let settings = super::super::cameras::CameraSettings::parse(
        r#"{"multiview":{"min_baseline":99.0,"max_baseline":100.0}}"#,
    )
    .unwrap();
    assert!(
        matches!(scene.resample_cameras_typed(8,settings,1.), Err(CaptureError::Rejected { rejection, retired:false }) if rejection.kind == SceneRejectionKind::CameraPlacement)
    );
    assert!(scene.cameras.is_empty());
    assert!(matches!(
        scene.resample_cameras_typed(8, Default::default(), f32::NAN),
        Err(CaptureError::Failed(_))
    ));
}

#[test]
fn rejected_kitchen_is_typed_only_after_all_integrity_checks() {
    use crate::sample::failure::{CaptureError, SceneRejectionKind};
    let mut scene =
        IndoorManifest::generate_with_humans(62_762_988, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    // This seed now admits its kitchen. Deliberately remove the receipt to
    // exercise typed rejection without depending on an obsolete sampler failure.
    super::validate_prepared_layout(&scene).unwrap();
    scene.assembly_diagnostics.kitchens.clear();
    assert!(scene.missing_kitchen_program());
    assert!(matches!(super::validate_prepared_layout(&scene),
        Err(CaptureError::Rejected { rejection, retired: false })
        if rejection.seed == 62_762_988 && rejection.kind == SceneRejectionKind::MissingProgramAnchor));
    let mut corrupt = scene.clone();
    corrupt.room_size.x = f32::NAN;
    assert!(matches!(
        super::validate_prepared_layout(&corrupt),
        Err(CaptureError::Failed(_))
    ));
    let mut corrupt = scene.clone();
    corrupt.objects[0].id = usize::MAX;
    assert!(matches!(
        super::validate_prepared_layout(&corrupt),
        Err(CaptureError::Failed(_))
    ));
    let mut corrupt = scene;
    let public =
        IndoorManifest::generate_with_humans(62_231_318, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    corrupt.assembly_diagnostics.programs = public.assembly_diagnostics.programs;
    assert!(!corrupt.assembly_diagnostics.programs.is_empty());
    assert!(
        matches!(
            super::validate_prepared_layout(&corrupt),
            Err(CaptureError::Failed(_))
        ),
        "a recoverable missing kitchen must never mask a corrupt unrelated program receipt"
    );
}

#[test]
fn generated_floor_placement_rejects_without_reclassifying_integrity_failure() {
    use crate::sample::failure::{CaptureError, SceneRejectionKind};
    let mut scene = (0..16)
        .find_map(|seed| {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.)
                    .ok()?;
            (super::validate_prepared_layout(&scene).is_ok()
                && scene
                    .objects
                    .iter()
                    .any(|o| o.neighbor && o.solid && o.kind == ObjectKind::Chair))
            .then_some(scene)
        })
        .expect("valid fixture with neighboring furniture");
    let object = scene
        .objects
        .iter_mut()
        .find(|o| o.neighbor && o.solid && o.kind == ObjectKind::Chair)
        .unwrap();
    object.position.y += 0.1;
    let error = super::validate_prepared_layout(&scene).unwrap_err();
    assert!(
        matches!(&error, CaptureError::Rejected { rejection, retired: false }
        if rejection.kind == SceneRejectionKind::PlacementClearance && rejection.seed == scene.seed
            && rejection.reason.contains("floor furniture floats")),
        "{error:?}"
    );
    scene.room_size.x = f32::NAN;
    assert!(matches!(
        super::validate_prepared_layout(&scene),
        Err(CaptureError::Failed(_))
    ));
}

#[test]
fn generated_fan_clearance_rejects_only_after_integrity_validation() {
    use crate::sample::failure::{CaptureError, SceneRejectionKind};
    let mut scene =
        IndoorManifest::generate_with_humans(65_158_972, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    super::validate_prepared_layout(&scene).unwrap();
    // Construction now reserves late rug headroom. Keep a deterministic failed
    // mount to exercise recovery even after the reported placement is repaired.
    let index = scene
        .objects
        .iter()
        .position(|o| o.kind == ObjectKind::CeilingFan)
        .unwrap();
    scene.objects[index].position.x += scene.room_size.x * 2.;
    assert!(matches!(super::validate_prepared_layout(&scene),
        Err(CaptureError::Rejected { rejection, retired: false })
        if rejection.seed == scene.seed
            && rejection.kind == SceneRejectionKind::PlacementClearance
            && rejection.reason.ends_with("ceiling fan is unmounted or its rotor intersects occupied space")));
    for fault in 0..8 {
        let mut corrupt = scene.clone();
        match fault {
            0 => corrupt.room_size.x = f32::NAN,
            1 => corrupt.objects.last_mut().unwrap().id = usize::MAX,
            2 => corrupt.objects[index].solid = true,
            3 => corrupt.objects[index].neighbor = true,
            4 => corrupt.objects[index].support = Some(usize::MAX),
            5 => corrupt.objects[index].size.y = f32::NAN,
            6 => corrupt.objects[index].size.x = -1.,
            _ => corrupt.objects.last_mut().unwrap().yaw = f32::INFINITY,
        }
        assert!(
            matches!(
                super::validate_prepared_layout(&corrupt),
                Err(CaptureError::Failed(_))
            ),
            "placement rejection must not mask integrity fault {fault}"
        );
    }
}

#[test]
fn one_pass_furniture_pairs_match_independent_placement_with_early_and_late_floor_details() {
    use super::super::layout::{furniture_overlap, RoomObstacles};
    let mut checked = 0;
    let mut blocked = 0;
    let mut saw_floor = [false; 2];
    for (i, layout) in IndoorLayout::PROFILES.into_iter().enumerate() {
        let original =
            IndoorManifest::generate_with_humans(480000 + i as u64, layout, 0.9, 0, 0.2).unwrap();
        let solids = original
            .objects
            .iter()
            .filter(|o| o.solid && !o.neighbor)
            .map(|o| o.id)
            .collect::<Vec<_>>();
        let Some(&first) = solids.first() else {
            continue;
        };
        for perturbation in 0..4 {
            let mut scene = original.clone();
            if perturbation > 0 && solids.len() > 1 {
                let target = solids[solids.len() - 1];
                let offset = match perturbation {
                    1 => Vec3::ZERO,
                    2 => Vec3::X * 0.16,
                    _ => Vec3::Z * 1.2,
                };
                scene.objects[target].position = scene.objects[first].position + offset;
            }
            let obstacles = RoomObstacles::default();
            let candidates = scene
                .objects
                .iter()
                .filter(|o| o.blocks_placement(false))
                .collect::<Vec<_>>();
            let mut full = true;
            let mut reduced = true;
            for &k in &solids {
                let obj = &scene.objects[k];
                for detail in &candidates {
                    if !detail.solid {
                        saw_floor[usize::from(detail.id > k)] = true;
                    }
                }
                full &= scene.placement_clear(obj, 0.)
                    && scene.objects[k + 1..]
                        .iter()
                        .filter(|o| o.solid && !o.neighbor)
                        .all(|o| !furniture_overlap(obj, o, 0.));
                reduced &= scene.placement_clear_among(
                    obj,
                    0.,
                    &obstacles.structure,
                    candidates.iter().copied().filter(|o| !o.solid || o.id > k),
                );
                checked += 1;
            }
            assert_eq!(
                full, reduced,
                "seed {} perturbation {perturbation}",
                scene.seed
            );
            if !full {
                blocked += 1;
                assert!(validate_layout(&scene).is_err());
            }
        }
    }
    assert!(
        checked > 128 && blocked > 20 && saw_floor == [true; 2],
        "{checked} {blocked} {saw_floor:?}"
    );
}
