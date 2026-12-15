//! Measure admitted dimensions in metres. Object-local mesh spans and placement
//! envelopes are separate: yaw, padding and a seated pose are not product scale.
use super::*;
use crate::scene::procedural_indoor::{humans, objects};
use std::collections::BTreeMap;

#[test]
fn installed_products_keep_their_stock_dimensions_and_legacy_can_envelope() {
    use crate::scene::procedural_indoor::{clutter::beverages::can, items::sizing};
    let mut compact = 0;
    let mut can_ends = [false; 2];
    for seed in 0..256 {
        let width = objects::kitchen::dimensions(ObjectKind::Dishwasher, seed).x;
        if (0.44..0.45).contains(&width) {
            compact += 1;
        } else {
            assert!((0.585..0.606).contains(&width), "{seed}: {width}");
        }
        let mut can = objects::audit::fixture(ObjectKind::SodaCan, seed);
        can.size = sizing::loose(can.kind, &mut stream(seed, 123)).unwrap();
        let (lo, hi) = objects::build_object(&can).bounds();
        let span = hi - lo;
        assert!((0.050..0.070).contains(&span.x) && (0.084..0.176).contains(&span.y));
        assert!((span / can.size).min_element() > 0.98);
        can_ends[0] |= span.y < 0.097;
        can_ends[1] |= span.y > 0.160;
        can.variant &= !can::FITTED_STOCK;
        let old = can::parameters(&can);
        assert!((0.39..0.49).contains(&old.radius_fraction));
        assert!((0.92..1.).contains(&old.height_fraction));
    }
    assert!((40..90).contains(&compact) && can_ends == [true, true]);
}

#[test]
fn metric_priors_preserve_continuous_tails_and_admit_scaled_rooms() {
    use crate::scene::procedural_indoor::domain;
    let mut rng = stream(11, 40);
    let mut sample: Vec<_> = (0..4096)
        .map(|_| domain::metric_quantiles(&mut rng, [1.50, 1.55, 1.70, 1.86, 1.95]))
        .collect();
    sample.sort_unstable_by(f32::total_cmp);
    for (i, expected) in [
        (0, 1.50),
        (205, 1.55),
        (2048, 1.70),
        (3891, 1.86),
        (4095, 1.95),
    ] {
        assert!((sample[i] - expected).abs() < 0.012, "{i}: {}", sample[i]);
    }
    assert!(sample.windows(2).filter(|s| s[0] != s[1]).count() > 4050);
    for (index, layout) in [
        IndoorLayout::OpenOffice,
        IndoorLayout::Kitchenette,
        IndoorLayout::Kitchen,
        IndoorLayout::Classroom,
        IndoorLayout::Cafe,
        IndoorLayout::Restaurant,
        IndoorLayout::Lounge,
        IndoorLayout::Gymnasium,
    ]
    .into_iter()
    .enumerate()
    {
        let scene = IndoorManifest::generate_with_humans(7170 + index as u64, layout, 0.65, 3, 0.5)
            .unwrap();
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap();
        assert_eq!(scene.cameras.len(), 3);
    }
}

#[test]
fn smaller_kitchens_keep_headroom_and_a_working_service_run() {
    let mut low = 0;
    let mut cooktops = 0;
    let mut failures = Vec::new();
    for layout in [IndoorLayout::Kitchenette, IndoorLayout::Kitchen] {
        for seed in 0..96 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            if let Err(e) = validate_layout(&scene) {
                let envelope = scene.envelope.as_ref().unwrap();
                failures.push((
                    layout,
                    seed,
                    scene.room_size,
                    e,
                    envelope.floor_patches.len(),
                    envelope.pillars.len(),
                    scene
                        .objects
                        .iter()
                        .filter(|o| o.solid && !o.neighbor)
                        .map(|o| o.kind)
                        .collect::<Vec<_>>(),
                ));
            }
            cooktops += scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Cooktop)
                .count();
            low += usize::from(scene.room_size.y < 2.67);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    assert!(
        low > 0 && cooktops > 0,
        "{low} low rooms, {cooktops} cooktops"
    );
}

#[test]
fn narrow_yoga_banks_keep_an_instructor_and_a_participant() {
    let scene =
        IndoorManifest::generate_with_humans(43781, IndoorLayout::YogaStudio, 0.65, 3, 0.65)
            .unwrap();
    let program = &scene.functional_programs()[0];
    assert!(program.accepted_capacity >= 2);
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
}

#[derive(Default)]
struct Measurements(BTreeMap<String, Vec<Vec3>>);

impl Measurements {
    fn push(&mut self, name: &str, value: Vec3) {
        assert!(value.is_finite(), "{name}: {value:?}");
        self.0.entry(name.to_owned()).or_default().push(value);
    }

    fn summary(self) -> BTreeMap<String, serde_json::Value> {
        self.0
            .into_iter()
            .map(|(name, values)| {
                let mut quantiles = [Vec3::ZERO; 5];
                let count = values.len();
                for axis in 0..3 {
                    let mut sorted: Vec<_> = values.iter().map(|v| v[axis]).collect();
                    sorted.sort_unstable_by(f32::total_cmp);
                    for (q, percentile) in quantiles.iter_mut().zip([0, 5, 50, 95, 100]) {
                        q[axis] = sorted[((count - 1) * percentile + 50) / 100];
                    }
                }
                (
                    name,
                    serde_json::json!({"n":count, "min_p05_p50_p95_max":quantiles}),
                )
            })
            .collect()
    }
}

#[test]
#[ignore = "CPU population audit across every furnished room program"]
fn measure_furnished_room_metric_scales() {
    const FIRST_SEED: usize = 43_200;
    const ROOMS_PER_PROGRAM: usize = 20;
    const FURNISHING_DENSITIES: [f32; 3] = [0.35, 0.65, 0.90];
    const HUMAN_DENSITY: f32 = 0.65;
    let mut rooms = Measurements::default();
    let mut envelopes = Measurements::default();
    let mut meshes = Measurements::default();
    let mut people = Measurements::default();
    let mut installations = Measurements::default();
    let mut seats = Measurements::default();
    let mut leaves = Measurements::default();
    let mut table_outliers = Vec::new();
    let mut doors = Measurements::default();
    let mut stairs = Measurements::default();
    let mut failures = Vec::new();
    let mut build_ms = Vec::new();
    for (profile, layout) in IndoorLayout::PROFILES.into_iter().enumerate() {
        for index in 0..ROOMS_PER_PROGRAM {
            let seed = (FIRST_SEED + profile * ROOMS_PER_PROGRAM + index) as u64;
            let started = std::time::Instant::now();
            let result = IndoorManifest::generate_with_humans(
                seed,
                layout,
                FURNISHING_DENSITIES[index % FURNISHING_DENSITIES.len()],
                0,
                HUMAN_DENSITY,
            );
            build_ms.push(started.elapsed().as_secs_f64() * 1000.);
            let scene = match result {
                Ok(scene) => scene,
                Err(error) => {
                    failures.push((seed, error));
                    continue;
                }
            };
            if let Err(error) = validate_layout(&scene) {
                failures.push((seed, error));
            }
            rooms.push(&format!("{layout:?}"), scene.room_size);
            if let Some(m) = scene.envelope.as_ref().and_then(|e| e.mezzanine.as_ref()) {
                if let Some((c, g)) = m
                    .construction
                    .as_ref()
                    .and_then(|c| c.stair_grip.map(|g| (c, g)))
                {
                    stairs.push(
                        "grip_height_diameter_clear_flight_width_m",
                        Vec3::new(
                            g.height_m,
                            g.diameter_m,
                            m.stair_width() - 2. * g.projection(&c.guard),
                        ),
                    );
                }
                stairs.push(
                    "riser_tread_width",
                    Vec3::new(m.riser_height(), m.tread_depth(), m.stair_width()),
                );
            }
            for d in scene.door_installations() {
                for leaf in d.leaves() {
                    leaves.push(&format!("{:?}", d.program.mechanism), leaf.size);
                }
                doors.push(
                    &format!("{:?}", d.program.mechanism),
                    Vec3::new(d.width, d.height, d.program.handle_height),
                );
            }
            for h in &scene.humans {
                let arm = h.joints[5].distance(h.joints[6]) + h.joints[6].distance(h.joints[7]);
                let leg = h.joints[13].distance(h.joints[14]) + h.joints[14].distance(h.joints[15]);
                if let Some((setback, pan)) = h
                    .pose_program
                    .as_ref()
                    .and_then(|pose| pose.seated_ankle_setback_m.zip(pose.chair_seat_height_m))
                {
                    people.push(
                        "ankle_setback_m_pan_height_m_stature_m",
                        Vec3::new(setback, pan, h.stature),
                    );
                }
                people.push(
                    "hip_to_ankle_m_leg_at_175_m_pelvis_to_neck_at_175_m",
                    Vec3::new(
                        leg,
                        leg * 1.75 / h.stature,
                        h.joints[0].distance(h.joints[3]) * 1.75 / h.stature,
                    ),
                );
                installations.push(
                    "adult_arm_m_stature_m_arm_at_175_m",
                    Vec3::new(arm, h.stature, arm * 1.75 / h.stature),
                );
                people.push(
                    "stature_shoulder_span_build",
                    Vec3::new(h.stature, h.shoulder_width, h.build),
                );
                if index == 0 {
                    let body = humans::build_human(h);
                    if let Some(optics) = h.eye_optics() {
                        people.push("stature_m_iris_diameter_m_pupil_diameter_at_200_lux_m", {
                            let diameter = humans::eyes::tests::mesh_iris_diameter(
                                &body.parts[&humans::HumanSurface::Eye],
                            );
                            Vec3::new(h.stature, diameter, diameter * optics.adapted_pupil(200.))
                        });
                    }
                    let (lo, hi) = body.bounds();
                    assert!((body.body_measurements.rest_stature_metres - h.stature).abs() < 1e-5);
                    people.push(
                        "nominal_rest_posed_height",
                        Vec3::new(
                            h.stature,
                            body.body_measurements.rest_stature_metres,
                            hi.y - lo.y,
                        ),
                    );
                }
            }
            for o in &scene.objects {
                if o.kind == ObjectKind::Monitor {
                    let p = objects::computers::display_parameters(o);
                    let d = objects::computers::displays::geometry_parameters(o, &p);
                    let Vec2 { x: w, y: h } = d.active_size_m(&p);
                    let group = if w < h { "portrait" } else { "landscape" };
                    installations.push(
                        &format!("monitor_{group}_width_height_diagonal_m"),
                        Vec3::new(w, h, w.hypot(h)),
                    );
                    installations.push(
                        &format!("monitor_{group}_aspect_bezel_lift"),
                        Vec3::new(w / h, d.bezel_m, o.size.y * p.lift_fraction),
                    );
                }
                if o.kind == ObjectKind::Elevator {
                    use objects::public::elevator;
                    let p = elevator::parameters(o);
                    let (_, sill) = elevator::installation(o);
                    let height = elevator::car_height(o);
                    installations.push(
                        "lift_full_open_width_headroom_rail_axis_above_sill_m",
                        Vec3::new(
                            sill.right_m - sill.left_m,
                            (p.portal_top - p.threshold) * height,
                            p.rail_height * height - sill.height_m,
                        ),
                    );
                }
                if o.kind == ObjectKind::FirePullStation {
                    let p = objects::equipment::signals::fire::program(o);
                    let floor = scene.floor_height(o.position.xz());
                    let key = if p.style < 2 {
                        "fire_lever"
                    } else {
                        "fire_call_point"
                    };
                    installations.push(
                        &format!("{key}_case_width_height_actuator_above_floor_m"),
                        Vec3::new(
                            o.size.x * p.body_fraction.x,
                            o.size.y * p.body_fraction.y,
                            o.position.y - floor + p.actuator_y(o.size.y),
                        ),
                    );
                }
                if matches!(o.kind, ObjectKind::WallOutlet | ObjectKind::LightSwitch) {
                    let spec = objects::wall::parameters(o);
                    let face = o.size.xy() * spec.case_fraction;
                    let standard = o.variant % 3;
                    let plate = format!("{:?}_{standard}", o.kind);
                    installations.push(
                        &format!("{plate}_width_height_slots"),
                        Vec3::new(
                            face.x,
                            face.y,
                            spec.bank.as_ref().map_or(spec.gangs, |b| b.plate_slots()) as f32,
                        ),
                    );
                    let floor = scene.floor_height(o.position.xz());
                    let actuator_y = spec
                        .bank
                        .as_ref()
                        .and_then(|b| b.socket_local(0))
                        .map_or(face.y * 0.5, |v| v.y);
                    installations.push(
                        &format!("{plate}_root_center_actuator_above_floor_m"),
                        Vec3::new(
                            o.position.y - floor,
                            o.position.y + face.y * 0.5 - floor,
                            o.position.y + actuator_y - floor,
                        ),
                    );
                }
                if o.kind == ObjectKind::Laptop {
                    let p = objects::computers::parameters(o);
                    let depth = p.chassis_depth_m(o);
                    installations.push(
                        "laptop_width_depth_depth_over_width",
                        Vec3::new(o.size.x, depth, depth / o.size.x),
                    );
                    if let Some(face) = p.lid_face(o, scene.generator_version) {
                        let panel = face.active_size_m;
                        installations.push(
                            "laptop_active_panel_width_height_diagonal_m",
                            Vec3::new(panel.x, panel.y, panel.length()),
                        );
                    }
                }
                if o.kind == ObjectKind::Chair {
                    let family = match o.variant {
                        0 | 1 | 5 | 9 => "task_conference",
                        10..=12 => "teaching",
                        6 | 7 => "stool",
                        2..=4 => "fixed_frame",
                        _ => "lounge",
                    };
                    let height = objects::chairs::seat_surface_height(o, scene.generator_version);
                    let top = o.interaction_target.and_then(|id| scene.objects.get(id));
                    if let Some(table) =
                        top.filter(|t| matches!(t.kind, ObjectKind::Table | ObjectKind::Desk))
                    {
                        let gap = table.position.y + table.size.y - o.position.y - height;
                        if !(0.13..0.48).contains(&gap) {
                            table_outliers.push(serde_json::json!([
                                seed,
                                layout,
                                o.id,
                                table.id,
                                o.variant,
                                table.kind,
                                o.position.y,
                                table.position.y,
                                height,
                                table.size.y,
                                gap,
                                scene.humans.iter().any(|h| h.chair == Some(o.id))
                            ]));
                        }
                        seats.push(
                            &format!("{family}_at_table"),
                            Vec3::new(
                                height,
                                table.size.y,
                                table.position.y + table.size.y - o.position.y - height,
                            ),
                        );
                    }
                    seats.push(family, Vec3::new(height, o.size.x, o.size.y));
                }
                let name = format!("{:?}", o.kind);
                envelopes.push(&name, o.size);
                if o.kind == ObjectKind::Phone || meshes.0.get(&name).is_none_or(|v| v.len() < 12) {
                    let (lo, hi) = objects::build_object(o).bounds();
                    meshes.push(&name, hi - lo);
                }
            }
        }
    }
    build_ms.sort_unstable_by(f64::total_cmp);
    let report = serde_json::json!({
        "generator_version": bevy_zeroverse_capture::GENERATOR_VERSION,
        "capture_engine": crate::CAPTURE_ENGINE_IDENTITY,
        "sampling": {
            "first_seed": FIRST_SEED, "rooms_per_program": ROOMS_PER_PROGRAM,
            "furnishing_densities": FURNISHING_DENSITIES, "human_density": HUMAN_DENSITY,
            "cameras": 0
        },
        "rooms": rooms.summary(), "envelopes": envelopes.summary(), "meshes": meshes.summary(),
        "people": people.summary(), "doors": doors.summary(), "door_leaves": leaves.summary(),
        "stairs": stairs.summary(), "seats": seats.summary(), "installations": installations.summary(), "chair_table_outliers": table_outliers,
        "failures": failures, "median_generation_ms": build_ms[build_ms.len() / 2]
    });
    let data = serde_json::to_string_pretty(&report).unwrap();
    if let Ok(file) = std::env::var("ZEROVERSE_METRIC_SCALE_REPORT") {
        std::fs::write(file, data).unwrap();
    } else {
        println!("{data}");
    }
    assert!(failures.is_empty(), "{failures:?}");
    assert!(
        table_outliers.is_empty(),
        "seat-to-worktop gaps: {table_outliers:?}"
    );
}

#[test]
fn metric_door_openings_fit_the_installed_leaves_and_handsets_keep_physical_proportions() {
    use crate::scene::procedural_indoor::{architecture::doors::DoorMechanism, items::sizing};
    let mut swings = Vec::new();
    let mut paired = 0;
    let mut sliding = 0;
    for seed in 8100..8132 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.).unwrap();
        scene.validate_doors().unwrap();
        for door in scene.door_installations() {
            let leaves = door.leaves();
            match door.program.mechanism {
                DoorMechanism::Hinged => {
                    assert_eq!(leaves.len(), 1);
                    assert!((0.86..1.29).contains(&leaves[0].size.x));
                    assert!((2.0..2.37).contains(&leaves[0].size.y));
                    swings.push(leaves[0].size.x);
                }
                DoorMechanism::Paired => {
                    assert!(door.width >= 1.30 && leaves.len() == 2);
                    paired += 1;
                }
                DoorMechanism::Sliding | DoorMechanism::Telescoping => sliding += 1,
                _ => {}
            }
            assert!((0.90..1.10).contains(&door.program.handle_height));
        }
    }
    assert!(swings.len() > 25 && paired > 3 && sliding > 8);
    swings.sort_unstable_by(f32::total_cmp);
    assert!((0.90..1.08).contains(&swings[swings.len() / 2]));
    let mut phones = Vec::new();
    for seed in 0..192 {
        let mut phone = objects::audit::fixture(ObjectKind::Phone, seed);
        phone.size = sizing::loose(phone.kind, &mut stream(seed, 321)).unwrap();
        let mesh = objects::build_object(&phone);
        objects::audit::check(&phone, &mesh).unwrap();
        let (lo, hi) = mesh.bounds();
        let span = hi - lo;
        assert!(span.cmple(phone.size + Vec3::splat(0.0001)).all());
        assert!(
            (0.052..0.090).contains(&span.x)
                && (0.005..0.017).contains(&span.y)
                && (1.72..2.43).contains(&(span.z / span.x)),
            "{seed}: {span}"
        );
        phones.push(span);
    }
    for (axis, range) in [(0, 0.067..0.077), (1, 0.007..0.0105), (2, 0.14..0.163)] {
        phones.sort_unstable_by(|a, b| a[axis].total_cmp(&b[axis]));
        assert!(
            range.contains(&phones[phones.len() / 2][axis]),
            "{axis}: {:?}",
            phones[phones.len() / 2]
        );
        assert!(phones[10][axis] < phones[180][axis] * 0.91);
    }
}

#[test]
fn metric_workstations_share_a_floor_across_split_level_layouts() {
    use crate::scene::procedural_indoor::objects::chairs::working_floor_fits;
    let mut groups = 0;
    for seed in [43241_u64, 43271, 43275, 43302, 43356, 43366, 43385] {
        let index = (seed - 43200) as usize;
        let scene = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::PROFILES[index / 20],
            [0.35, 0.65, 0.90][index % 20 % 3],
            0,
            0.65,
        )
        .unwrap();
        validate_layout(&scene).unwrap();
        for chair in scene.objects.iter().filter(|o| o.kind == ObjectKind::Chair) {
            let Some(table) = chair
                .interaction_target
                .map(|i| &scene.objects[i])
                .filter(|o| matches!(o.kind, ObjectKind::Table | ObjectKind::Desk))
            else {
                continue;
            };
            assert!((chair.position.y - table.position.y).abs() <= 0.05);
            let mut across_step = chair.clone();
            across_step.position.y = table.position.y - 0.25;
            assert!(!working_floor_fits(
                &across_step,
                table,
                scene.generator_version
            ));
            groups += 1;
        }
    }
    assert!(groups >= 12, "{groups} workstation chairs");
}

#[test]
fn metric_seated_poses_name_the_actual_pan_and_legacy_records_remain_readable() {
    let mut occupied = [0; 3];
    for seed in 8100..8124 {
        let layout = [
            IndoorLayout::OpenOffice,
            IndoorLayout::Classroom,
            IndoorLayout::Cafe,
        ][seed as usize % 3];
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
        humans::validate(&scene).unwrap();
        let mut supported = None;
        for (index, human) in scene.humans.iter().enumerate() {
            let Some(chair) = human.chair.and_then(|id| scene.objects.get(id)) else {
                continue;
            };
            let Some(pan) = objects::chairs::installed_seat_height(chair, scene.generator_version)
            else {
                continue;
            };
            let pose = human.pose_program.as_ref().unwrap();
            assert_eq!(pose.chair_seat_height_m, Some(pan));
            assert!((human.joints[0].y - pan - 0.10 * human.stature / 1.75).abs() < 0.00001);
            assert!(objects::chairs::supports_upright_occupant(chair));
            occupied[match chair.variant {
                2..=4 => 1,
                10..=12 => 2,
                _ => 0,
            }] += 1;
            if supported.is_none() {
                let mut archived = serde_json::to_value(pose).unwrap();
                archived
                    .as_object_mut()
                    .unwrap()
                    .remove("chair_seat_height_m");
                let old: humans::poses::PoseProgram = serde_json::from_value(archived).unwrap();
                assert!(
                    (old.solve(human.stature, human.build, human.shoulder_width, true)[0].y
                        - 0.585)
                        .abs()
                        < 1e-6
                );
                supported = Some(index);
            }
        }
        if let Some(i) = supported {
            scene.humans[i]
                .pose_program
                .as_mut()
                .unwrap()
                .chair_seat_height_m = Some(0.8);
            assert!(humans::validate(&scene).is_err());
        }
    }
    assert!(occupied.iter().all(|&n| n >= 4), "{occupied:?}");
}
