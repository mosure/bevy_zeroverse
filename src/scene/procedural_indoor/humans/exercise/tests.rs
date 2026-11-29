use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    validation::{validate_geometry, validate_layout},
};
#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn dressed_riders_meet_both_pedals_grips_and_the_saddle() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let mut count = 0;
    let mut extremes = [f32::INFINITY, f32::NEG_INFINITY, 0_f32, 0_f32];
    let mut forms = std::collections::BTreeSet::new();
    for seed in 93000..93048 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::CyclingStudio, 0.65, 0, 1.)
                .unwrap();
        for h in room
            .humans
            .iter()
            .filter(|h| h.pose == HumanPoseKind::Cycling)
            .take(2)
        {
            let support = h.exercise_support().unwrap();
            forms.insert(room.objects[support.station()].variant);
            let mount = support.cycle().unwrap();
            let mesh = build_human(h);
            for hip in [13, 17] {
                let joints = &mesh.local_joints;
                assert!(
                    h.joints[hip + 1].distance(joints[hip + 1])
                        <= poses::SADDLE_JOINT_SWEEP_M + 0.0001
                );
                for i in hip..hip + 2 {
                    assert!(
                        (joints[i].distance(joints[i + 1]) - h.joints[i].distance(h.joints[i + 1]))
                            .abs()
                            < 0.0002
                    );
                }
            }
            // Probe a central patch on each physical support, independently of
            // the joint solver and of the mesh's full-foot bounding box.
            let gap = |surface, at: Vec3, width: f32, depth: f32| {
                let g = &mesh.parts[&surface];
                let mut best = f32::INFINITY;
                for x in [-width, 0., width] {
                    for z in [-depth, 0., depth] {
                        let origin = at + Vec3::new(x, -0.16, z);
                        for tri in g.indices.as_chunks::<3>().0 {
                            let vertices = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                            if let Some(d) = ray_triangle(origin, Vec3::Y, vertices) {
                                best = best.min(d - 0.16);
                            }
                        }
                    }
                }
                best
            };
            let o = &room.objects[support.station()];
            let bike = crate::scene::procedural_indoor::objects::build_object(o);
            let leather = bike
                .parts
                .iter()
                .find(|((s, _), _)| {
                    *s == crate::scene::procedural_indoor::materials::Surface::Leather
                })
                .unwrap()
                .1;
            let patches: Vec<_> = leather
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    t.map(|i| {
                        let [x, y, z] = leather.positions[i as usize];
                        Vec3::new(-x, y, -z)
                    })
                })
                .collect();
            let cloth = &mesh.parts[&HumanSurface::Trousers];
            let cloth: Vec<_> = cloth
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|t| {
                    let p = t.map(|i| Vec3::from_array(cloth.positions[i as usize]));
                    p.iter()
                        .any(|v| {
                            (*v - mount.saddle)
                                .abs()
                                .cmplt(Vec3::new(0.20, 0.32, 0.25))
                                .all()
                        })
                        .then_some(p)
                })
                .collect();
            let mut seat = f32::INFINITY;
            for (z, half_width) in [
                (-0.11, 0.016),
                (-0.075, 0.027),
                (-0.048, 0.035),
                (0., 0.045),
                (0.05, 0.06),
                (0.08, 0.064),
                (0.10, 0.056),
            ] {
                for lateral in [-1., -0.5, 0., 0.5, 1.] {
                    let above = mount.saddle + Vec3::new(lateral * half_width, 0.32, z);
                    let d = patches
                        .iter()
                        .filter_map(|t| ray_triangle(above, Vec3::NEG_Y, *t))
                        .fold(f32::INFINITY, f32::min);
                    assert!(d.is_finite(), "saddle probe missed the installed pad");
                    let below = above - Vec3::Y * (d + 0.27);
                    for t in &cloth {
                        if let Some(h) = ray_triangle(below, Vec3::Y, *t) {
                            seat = seat.min(h - 0.27);
                        }
                    }
                }
            }
            extremes[0] = extremes[0].min(seat);
            extremes[1] = extremes[1].max(seat);
            for i in 0..2 {
                let pedal = gap(HumanSurface::Sole, mount.pedals[i], 0.026, 0.036);
                extremes[2] = extremes[2].max(pedal.abs());
                let hand = mesh.parts[&HumanSurface::Skin]
                    .positions
                    .iter()
                    .map(|&p| Vec3::from_array(p).distance(mount.grips[i]))
                    .fold(f32::INFINITY, f32::min);
                extremes[3] = extremes[3].max(hand);
            }
            count += 1;
        }
    }
    println!(
        "{count} fitted riders, seat gap min/max, max pedal and hand gap in metres {extremes:?}"
    );
    assert!(count >= 72 && forms.len() == 3);
    assert!(
        extremes[0] > -0.012 && extremes[1] < 0.016,
        "saddle {extremes:?}"
    );
    assert!(
        extremes[2] < 0.015 && extremes[3] < 0.005,
        "pedals/grips {extremes:?}"
    );
}

#[test]
fn recreation_visits_fit_installed_stations_and_respond_to_density() {
    for layout in [
        IndoorLayout::CyclingStudio,
        IndoorLayout::YogaStudio,
        IndoorLayout::FitnessRoom,
    ] {
        let mut occupied = [0; 3];
        let mut riders = [0; 3];
        let mut mat_users = [0; 3];
        let mut walkers = [0; 3];
        let mut first_mesh = false;
        let mut corrupt_checked = false;
        for seed in 93000..93048 {
            for (i, density) in [0., 0.25, 1.].into_iter().enumerate() {
                let s =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, density).unwrap();
                validate_layout(&s).unwrap_or_else(|e| panic!("{layout:?}/{seed}/{density}: {e}"));
                if density == 0. {
                    assert!(s.humans.is_empty());
                }
                let visits: Vec<_> = s
                    .humans
                    .iter()
                    .filter(|h| h.exercise_support().is_some())
                    .collect();
                occupied[i] += usize::from(!visits.is_empty());
                assert!(visits.len() <= 8);
                for h in visits {
                    let support = *h.exercise_support().unwrap();
                    assert!(valid(&s, h));
                    match support {
                        ExerciseSupport::Cycle { .. } => riders[i] += 1,
                        ExerciseSupport::Mat { .. } => mat_users[i] += 1,
                        ExerciseSupport::Treadmill { .. } => walkers[i] += 1,
                    }
                    if !corrupt_checked {
                        let replay: IndoorHuman =
                            serde_json::from_value(serde_json::to_value(h).unwrap()).unwrap();
                        assert!(valid(&s, &replay));
                        let mut bad = replay;
                        bad.position.x += 1.;
                        assert!(!valid(&s, &bad));
                        bad = h.clone();
                        bad.pose_program.as_mut().unwrap().exercise = None;
                        assert!(!valid(&s, &bad));
                        corrupt_checked = true;
                    }
                    if !first_mesh {
                        validate_geometry(&s).unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
                        let mesh = build_human(h);
                        let sole = &mesh.parts[&HumanSurface::Sole];
                        let heights = support.sole_heights();
                        for (k, x_sign) in [-1., 1.].into_iter().enumerate() {
                            let lowest = sole
                                .positions
                                .iter()
                                .filter(|p| x_sign * p[0] > 0.)
                                .map(|p| p[1])
                                .fold(f32::INFINITY, f32::min);
                            assert!(
                                (lowest - heights[k]).abs() < 0.003,
                                "sole {k}: {lowest}, {:?}",
                                heights
                            );
                        }
                        first_mesh = true;
                    }
                }
            }
        }
        println!("{layout:?} 48 rooms x density [0, .25, 1]; occupied {occupied:?}, cyclists {riders:?}, mat users {mat_users:?}, treadmill walkers {walkers:?}");
        if layout == IndoorLayout::FitnessRoom {
            assert!(walkers[2] > 0);
        }
        assert!(first_mesh && corrupt_checked && occupied[2] >= occupied[1] && occupied[1] > 0);
        if layout != IndoorLayout::FitnessRoom {
            assert!(occupied[1] >= 22 && occupied[2] >= 39);
        }
        assert!(riders[2] + mat_users[2] > riders[1] + mat_users[1]);
    }
}

#[cfg(feature = "human_motion")]
#[test]
fn stationary_exercise_contacts_survive_automatic_travel_staging() {
    use crate::human_motion::{planning, HumanMotionConfig};
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::CyclingStudio, 0.65, 0, 1.)
            .unwrap();
    let operators: Vec<_> = room
        .humans
        .iter()
        .filter(|h| h.exercise_support().is_some())
        .cloned()
        .collect();
    assert!(!operators.is_empty() && operators.len() < room.humans.len());
    let config = HumanMotionConfig {
        fraction: 1.,
        locomotion_fraction: 1.,
        max_actors: 16,
        ..Default::default()
    };
    planning::prepare_scene(&mut room, &config).unwrap();
    for h in operators {
        assert_eq!(room.humans.iter().find(|p| p.id == h.id), Some(&h));
    }
}

#[test]
fn open_and_equipped_courts_retain_the_marked_playing_area() {
    let mut nets = 0;
    let mut sessions = 0;
    for seed in 93000..93100 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Gymnasium, 0.65, 0, 0.25)
            .unwrap();
        validate_layout(&s).unwrap();
        let court = s.program.as_ref().unwrap().volleyball.unwrap();
        let players: Vec<_> = s
            .humans
            .iter()
            .filter(|h| h.pose == HumanPoseKind::CourtPractice)
            .collect();
        if !players.is_empty() {
            for h in &players {
                let delta = h.position.xz() - court.center;
                let court_pos = if court.long_x {
                    Vec2::new(delta.y, delta.x)
                } else {
                    delta
                };
                assert!(
                    court_pos.x.abs() < court.width * 0.5 && court_pos.y.abs() < court.length * 0.5
                );
                assert!(court_pos.y.abs() > court.length * 0.09);
            }
            if sessions == 0 {
                validate_geometry(&s).unwrap();
            }
            sessions += 1;
        }
        nets += usize::from(court.net_deployed);
        assert_eq!(
            s.objects
                .iter()
                .filter(|o| o.kind == ObjectKind::VolleyballNet)
                .count(),
            usize::from(court.net_deployed)
        );
        assert_eq!(s.functional_programs()[0].accepted_capacity, 1);
        if seed == 93000 {
            let mut legacy = serde_json::to_value(court).unwrap();
            legacy.as_object_mut().unwrap().remove("net_deployed");
            let old: crate::scene::procedural_indoor::program::court::VolleyballCourt =
                serde_json::from_value(legacy).unwrap();
            assert!(old.net_deployed);
        }
    }
    println!("100 gyms, {nets} deployed volleyball nets, {sessions} on-court practice groups at density .25");
    assert!((19..=52).contains(&nets));
    assert!((28..=66).contains(&sessions));
}
