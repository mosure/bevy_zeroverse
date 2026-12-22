mod sofa;
use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, humans, objects};

#[test]
fn waiting_passengers_preserve_the_population_and_replay_the_selected_place() {
    let mut occupied = [0; 2];
    let mut stand = 0;
    for seed in 70800..70848 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::ElevatorLanding, 0.65, 0, 0.)
                .unwrap();
        scene.human_density = 1.;
        let mut reference = scene.clone();
        let first_standing = super::super::place_occupants(&mut reference, 1.);
        populate(&mut scene, 1.);
        assert_eq!(reference.humans.len(), scene.humans.len());
        let mut repeat = reference.clone();
        stage(&mut repeat, first_standing);
        assert_eq!(scene.humans, repeat.humans);
        for (h, previous) in scene.humans.iter().zip(&reference.humans) {
            assert_eq!(
                (h.id, h.seed, &h.appearance),
                (previous.id, previous.seed, &previous.appearance)
            );
            let Some(place) = h.waiting_seat() else {
                assert_eq!(h, previous);
                stand += usize::from(!h.pose.seated());
                continue;
            };
            let bank = &scene.objects[h.chair.unwrap()];
            assert!(!previous.pose.seated());
            assert!(valid(&scene, bank, h, place));
            occupied[usize::from(bank.kind == ObjectKind::BeamSeating)] += 1;
            let mut wrong = h.clone();
            wrong.yaw += PI;
            assert!(!valid(&scene, bank, &wrong, place));
            assert!(!valid(
                &scene,
                bank,
                h,
                poses::WaitingSeat {
                    seat_height_m: place.seat_height_m + 0.01,
                    ..place
                }
            ));
            assert!(!valid(
                &scene,
                bank,
                h,
                poses::WaitingSeat {
                    bay: usize::MAX,
                    ..place
                }
            ));
            if bank.kind == ObjectKind::BeamSeating {
                if let Some(bay) = BeamSeating::for_object(bank).table_bay {
                    assert!(!valid(&scene, bank, h, poses::WaitingSeat { bay, ..place }));
                }
            }
            let standing = humans::standing_at(h, Vec3::ZERO, 0., false);
            assert!(standing.chair.is_none() && standing.waiting_seat().is_none());
            let archived: IndoorHuman =
                serde_json::from_value(serde_json::to_value(h).unwrap()).unwrap();
            assert_eq!(archived.waiting_seat(), Some(place));
        }
        humans::validate(&scene).unwrap();
    }
    assert!(
        occupied.into_iter().all(|n| n >= 3) && stand >= 12,
        "{occupied:?}, {stand}"
    );
}

// Intersect the rendered trousers and both seat types independently of the
// pose solver, including skinning, shoe grounding, cushion shape and yaw.
fn vertical_hits(g: &Geometry, xz: Vec2) -> impl Iterator<Item = f32> + '_ {
    g.indices.as_chunks::<3>().0.iter().filter_map(move |tri| {
        let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]));
        let ab = b.xz() - a.xz();
        let ac = c.xz() - a.xz();
        let q = xz - a.xz();
        let det = ab.perp_dot(ac);
        let u = q.perp_dot(ac) / det;
        let v = ab.perp_dot(q) / det;
        (u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001)
            .then_some(a.y + u * (b.y - a.y) + v * (c.y - a.y))
    })
}

#[test]
fn courtyard_visitors_rest_on_real_park_benches_without_blocking_the_path() {
    let mut occupied = [0; 4];
    let mut club = [0; 2];
    let mut shared = 0;
    let mut visitors = 0;
    let mut contacts = 0;
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.68, 0, 0.93)
                .unwrap();
        let program = &scene.functional_programs()[0];
        let mut guests = std::collections::BTreeSet::new();
        for h in &scene.humans {
            let Some(support) = h.waiting_seat() else {
                continue;
            };
            let bank = &scene.objects[h.chair.unwrap()];
            if bank.kind != ObjectKind::Bench
                || !matches!(bank.variant, bench::OUTDOOR | bench::CLUB)
            {
                continue;
            }
            let p = bench::parameters(bank);
            let count = if club_seat(bank) {
                let table = bank.interaction_target.unwrap();
                assert!(bench::terrace::paired(bank, &scene.objects[table]));
                shared += usize::from(!guests.insert(table));
                &mut club[usize::from(p.arms)]
            } else {
                visitors += 1;
                &mut occupied[2 * usize::from(p.backed) + usize::from(p.arms)]
            };
            *count += 1;
            assert!(!matches!(h.pose, HumanPoseKind::SeatedWorking));
            assert!(
                valid(&scene, bank, h, support),
                "seed {seed} invalid waiting place"
            );
            assert!(bench_access_clear(bank, program, h));
            assert!(places(
                bank,
                crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION - 1
            )
            .is_empty());
            assert_eq!(p.seat_height, support.seat_height_m);
            if *count > 4 {
                continue;
            }
            let person = humans::build_human(h);
            let seat = objects::build_manifest_object(&scene, bank);
            let local =
                bank.transform().compute_affine().inverse() * h.transform().compute_affine();
            let mut nearest = f32::INFINITY;
            for x in [-0.1, -0.05, 0., 0.05, 0.10] {
                for z in [-0.11, -0.05, 0., 0.05, 0.09] {
                    let pt = h.joints[0].xz() + Vec2::new(x, z);
                    let target = local.transform_point3(Vec3::new(pt.x, 0., pt.y)).xz();
                    let below = seat
                        .parts
                        .values()
                        .flat_map(|g| vertical_hits(g, target))
                        .filter(|&y| (y - p.seat_height).abs() < 0.035)
                        .max_by(f32::total_cmp);
                    let above = vertical_hits(&person.parts[&HumanSurface::Trousers], pt)
                        .filter(|&y| y > p.seat_height - 0.20)
                        .min_by(f32::total_cmp);
                    if let Some((top, hips)) = below.zip(above) {
                        nearest = nearest.min(hips - top);
                    }
                }
            }
            assert!(
                nearest.abs() <= 0.025,
                "seed {seed} bench {} contact {nearest}",
                bank.id
            );
            let sole = person.parts[&HumanSurface::Sole]
                .positions
                .iter()
                .map(|v| v[1])
                .fold(f32::INFINITY, f32::min);
            assert!(sole.abs() < 0.003);
            contacts += 1;
        }
        humans::validate(&scene).unwrap_or_else(|why| panic!("seed {seed}: {why}"));
    }
    eprintln!("128 courtyards, {visitors} visitors on standalone benches [plain, arms, backed, both] {occupied:?}, club guests [plain, arms] {club:?}, {shared} sharing a table, {contacts} mesh fits");
    assert!(club.iter().all(|n| *n >= 4) && shared > 6);
    assert!(visitors >= 16 && contacts >= 8 && occupied[2] > 0 && occupied[1] + occupied[3] > 0);
}

fn check_seat_contact(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    mesh: &humans::HumanAssembly,
    bank: &IndoorObject,
    place: poses::WaitingSeat,
) -> f32 {
    let seed = scene.seed;
    let seat = objects::build_manifest_object(scene, bank);
    let local = bank.transform().compute_affine().inverse() * h.transform().compute_affine();
    let mut closest = f32::INFINITY;
    for x in [-0.10, -0.05, 0., 0.05, 0.10] {
        for z in [-0.11, -0.05, 0., 0.05, 0.09] {
            let q = h.joints[0].xz() + Vec2::new(x, z);
            let bank_xz = local.transform_point3(Vec3::new(q.x, 0., q.y)).xz();
            let top = seat
                .parts
                .values()
                .flat_map(|g| vertical_hits(g, bank_xz))
                .filter(|y| (y - place.seat_height_m).abs() < 0.045)
                .max_by(f32::total_cmp);
            let pants = vertical_hits(&mesh.parts[&HumanSurface::Trousers], q)
                .filter(|y| *y > place.seat_height_m - 0.20)
                .min_by(f32::total_cmp);
            if let Some((pants, top)) = pants.zip(top) {
                closest = closest.min(pants - top);
            }
        }
    }
    let sole = mesh.parts[&HumanSurface::Sole]
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min);
    assert!(sole.abs() < 0.003, "{seed} sole {sole}");
    for (hip, knee, ankle) in [(13, 14, 15), (17, 18, 19)] {
        let j = &mesh.local_joints;
        let original = &h.joints;
        for (a, b) in [(hip, knee), (knee, ankle)] {
            assert!((j[a].distance(j[b]) - original[a].distance(original[b])).abs() < 0.001);
        }
        assert!(j[ankle].xz().distance(original[ankle].xz()) < 0.001);
    }
    closest
}

#[test]
fn booth_diners_sit_on_the_cushion_with_room_for_shoes_and_sleeves() {
    use crate::{
        human_motion::{HumanMotionConfig, HumanMotionEngine},
        scene::procedural_indoor::{
            humans::activity::{fast, Clip},
            objects::chairs::DINING_FRAMES_VERSION,
        },
    };
    let policy = HumanMotionConfig {
        engine: HumanMotionEngine::Procedural,
        fraction: 1.,
        max_actors: 16,
        locomotion_fraction: 0.,
        ..default()
    };
    let (mut resting, mut gestured, mut animated) = (0, 0, 0);
    let mut total = 0;
    for layout in [IndoorLayout::Cafe, IndoorLayout::Restaurant] {
        let mut fitted = 0;
        for seed in 8_330_000..8_330_064 {
            let mut room =
                IndoorManifest::furnished_fixture(DINING_FRAMES_VERSION, seed, layout, 0.65, 1.)
                    .unwrap();
            fast::select(&mut room, &policy);
            humans::validate(&room).unwrap();
            for h in &room.humans {
                let Some(place) = h.waiting_seat() else {
                    continue;
                };
                let bank = &room.objects[h.chair.unwrap()];
                if bank.kind != ObjectKind::Banquette {
                    continue;
                }
                // A waiting bench by the entrance can also be a banquette.
                let Some(id) = bank.interaction_target else {
                    continue;
                };
                let table = &room.objects[id];
                assert_eq!(table.kind, ObjectKind::Table);
                assert!(valid(&room, bank, h, place));
                resting += (0..2)
                    .filter(|&arm| poses::lap::palm_down(h, &h.joints, arm))
                    .count();
                let mesh = humans::build_human(h);
                let contact = check_seat_contact(&room, h, &mesh, bank, place);
                assert!(contact.abs() < 0.025, "{layout:?} {seed} contact {contact}");
                let local =
                    table.transform().compute_affine().inverse() * h.transform().compute_affine();
                let geometry =
                    objects::tables::Clearance::at_version(table, room.generator_version);
                for (surface, geometry_part) in &mesh.parts {
                    for v in &geometry_part.positions {
                        let p = local.transform_point3(Vec3::from(*v));
                        if p.y <= table.size.y {
                            assert!(
                                !geometry.hits_capsule(p, p, 0.),
                                "{layout:?} {seed} diner {} {surface:?} into table {} at {p:?}",
                                h.id,
                                table.id
                            );
                        }
                    }
                }
                if let Some(activity) = room
                    .supported_activities
                    .iter()
                    .find(|a| a.actor_id == h.id)
                {
                    let clip = Clip::new(activity, h, &mesh);
                    let start = clip.at(activity.phase(0.));
                    let mut travel = 0_f32;
                    for step in 0..=24 {
                        let frame = clip.at(activity.phase(step as f32 / 24.));
                        for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                            assert!(
                                mesh.local_joints[k].distance(frame.joints[k]) < 1e-5,
                                "{layout:?} {seed} lost seat support at joint {k}"
                            );
                        }
                        for i in [7, 11] {
                            let [elbow, wrist, palm] =
                                [i - 1, i, i + 1].map(|k| local.transform_point3(frame.joints[k]));
                            assert!(
                                !geometry.hits_capsule(elbow, wrist, 0.018)
                                    && !geometry.hits_capsule(wrist, palm, 0.016),
                                "{layout:?} {seed} diner {} arm {i} meets table {id} at {step}",
                                h.id
                            );
                            travel = travel.max(frame.joints[i].distance(start.joints[i]));
                        }
                    }
                    animated += 1;
                    gestured += usize::from(travel > 0.05);
                }
                fitted += 1;
            }
            if fitted >= 12 {
                break;
            }
        }
        assert!(fitted >= 10, "only {fitted} diners in {layout:?}");
        total += fitted;
    }
    eprintln!(
        "checked {total} booth diners, {resting} resting palms, {gestured}/{animated} gestured"
    );
    assert!(resting > total / 2 && resting < 2 * total && animated >= 12 && gestured >= 4);
}

#[test]
fn waiting_passengers_bear_on_the_rendered_seat_with_grounded_shoes() {
    let mut count = 0;
    let mut materials = std::collections::BTreeSet::new();
    let mut contacts = Vec::new();
    for seed in 70800..70960 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::ElevatorLanding, 0.65, 0, 1.)
                .unwrap();
        for h in &scene.humans {
            let Some(place) = h.waiting_seat() else {
                continue;
            };
            let bank = &scene.objects[h.chair.unwrap()];
            let material = if bank.kind == ObjectKind::BeamSeating {
                BeamSeating::for_object(bank).facing
            } else {
                banquette::parameters(bank).upholstery
            };
            if count >= 32 && materials.contains(&(bank.kind == ObjectKind::BeamSeating, material))
            {
                continue;
            }
            let mesh = humans::build_human(h);
            let closest = check_seat_contact(&scene, h, &mesh, bank, place);
            let local =
                bank.transform().compute_affine().inverse() * h.transform().compute_affine();
            if bank.kind == ObjectKind::BeamSeating {
                let stock = BeamSeating::for_object(bank);
                let arms = [place.bay, place.bay + 1].map(|index| stock.arm_x(bank, index));
                let y = place.seat_height_m + 0.193;
                for point in mesh.parts.values().flat_map(|g| &g.positions) {
                    let p = local.transform_point3(Vec3::from(*point));
                    if (-0.058..bank.size.z * 0.24).contains(&p.z) {
                        assert!(
                            arms.iter()
                                .flatten()
                                .all(|x| (p.x - x).hypot(p.y - y) > 0.010),
                            "seed {seed} body penetrates an occupied armrest"
                        );
                    }
                }
            }
            contacts.push((seed, bank.kind, material, h.stature, h.build, closest));
            materials.insert((bank.kind == ObjectKind::BeamSeating, material));
            count += 1;
        }
        if count >= 32 && materials.len() >= 5 {
            break;
        }
    }
    eprintln!(
        "waiting mesh contact: {} passengers, range {:.2} to {:.2} mm",
        contacts.len(),
        contacts.iter().map(|c| c.5).fold(f32::INFINITY, f32::min) * 1000.,
        contacts
            .iter()
            .map(|c| c.5)
            .fold(f32::NEG_INFINITY, f32::max)
            * 1000.
    );
    assert!(
        contacts.iter().all(|c| (-0.025..=0.025).contains(&c.5)),
        "{contacts:#?}"
    );
    assert!(count >= 32 && materials.len() >= 5, "{count} {materials:?}");
}

#[cfg(feature = "human_motion")]
#[test]
fn waiting_passengers_use_their_own_bay_for_motion_waypoints() {
    use crate::human_motion::{planning, HumanMotionConfig, HumanTrajectory};
    let mut motions = 0;
    for seed in 70800..70832 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::ElevatorLanding, 0.65, 0, 1.)
                .unwrap();
        crate::scene::procedural_indoor::validation::validate_layout(&scene).unwrap();
        let mut config = HumanMotionConfig {
            fraction: 1.,
            // Exercise seated waypoints without reserving these actors for a walk.
            locomotion_fraction: 0.,
            ..Default::default()
        };
        for plan in planning::plan(&scene, &config).unwrap().0 {
            let h = scene.humans.iter().find(|h| h.id == plan.actor_id).unwrap();
            if h.waiting_seat().is_none() {
                continue;
            }
            assert_eq!(plan.support_chair, h.chair);
            assert!(plan.request.waypoints.iter().any(|w| w
                .position
                .xz()
                .distance(h.position.xz())
                < 0.001));
            config.trajectories = vec![HumanTrajectory {
                actor_id: h.id,
                prompt: plan.request.prompt,
                waypoints: plan.request.waypoints,
                support_chair: plan.support_chair,
            }];
            config.fraction = 0.;
            let (explicit, _) = planning::plan(&scene, &config).unwrap();
            assert_eq!(explicit[0].support_chair, h.chair);
            motions += 1;
        }
        if motions >= 3 {
            break;
        }
    }
    assert!(motions >= 3);
}
