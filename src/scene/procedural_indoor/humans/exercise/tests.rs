use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    validation::{validate_geometry, validate_layout},
};
#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn a_high_close_bar_leaves_room_for_the_riders_chest_and_wrists() {
    for (layout, seed, id) in [
        (IndoorLayout::Mixed, 7_200_316, 7_473_491_640_802_101_393),
        (
            IndoorLayout::CyclingStudio,
            7_202_936,
            4_387_527_414_806_834_827,
        ),
        (
            IndoorLayout::FitnessRoom,
            7_202_736,
            5_710_058_285_063_884_470,
        ),
    ] {
        let make = |v| IndoorManifest::furnished_fixture(v, seed, layout, 0.65, 0.45).unwrap();
        let earlier = make(RIDER_FIT_VERSION - 1);
        let room = make(RIDER_FIT_VERSION);
        let before = earlier.wearer(id);
        let h = room.wearer(id);
        assert!(valid(&room, h));
        assert_eq!(before.exercise_support(), h.exercise_support());
        assert_eq!(make(RIDER_FIT_VERSION).wearer(id).joints, h.joints);
        let mount = h.exercise_support().unwrap().cycle().unwrap();
        let scale = h.stature / 1.75;
        let mut behind = false;
        for (side, arm) in [5, 9].into_iter().enumerate() {
            let j = &h.joints;
            let wrist = j[arm + 2];
            behind |= before.joints[arm + 2].z > before.joints[arm].z;
            assert!(wrist.z < j[arm].z - 0.06 * scale);
            assert!(wrist.distance(mount.wrist(side, scale)) < 0.001);
            assert!(j[15 + 4 * side].distance(mount.ankle(side, scale)) < 0.009);
            assert!((wrist - j[arm + 1]).angle_between(j[arm + 3] - wrist) < 65_f32.to_radians());
        }
        assert!(behind, "fixture should exercise a previously folded arm");
    }
}

/// Probe the installed rubber and the posed surface independently.
/// A vertex at the handle *centre* means the bar cuts through the palm.
fn grip_offset(
    center: Vec3,
    arm: usize,
    station: &IndoorObject,
    bike: &crate::scene::procedural_indoor::objects::Assembly,
    rider: &HumanAssembly,
) -> f32 {
    use crate::scene::procedural_indoor::{
        envelope::ray_triangle, materials::Surface, tests::point_triangle_distance_squared,
    };
    let side = [-1., 1.][arm];
    let (sn, cs) = cardio::handle_rise(station).sin_cos();
    let axis = Vec3::new(side * cs, sn, 0.);
    let up = Vec3::new(-side * sn, cs, 0.);
    let r = cardio::HANDLE_RADIUS_M;
    let rubber = bike
        .parts
        .iter()
        .filter(|((surface, _), _)| *surface == Surface::Rubber);
    // The rider faces opposite the machine's local forward direction.
    let to_rider = Vec3::new(-1., 1., -1.);
    for along in [-0.050, 0., 0.050] {
        for ray in [up, Vec3::Z, -up, -Vec3::Z] {
            let origin = center + axis * along + ray * (r + 0.010);
            let dist = rubber
                .clone()
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(|t| {
                        ray_triangle(
                            origin,
                            -ray,
                            t.map(|k| Vec3::from(g.positions[k as usize]) * to_rider),
                        )
                    })
                })
                .fold(f32::INFINITY, f32::min);
            // The apothem differs from the radius on a 14-sided grip.
            assert!(
                (dist - 0.010).abs() < 0.00045,
                "rubber at {center:?} dist={dist}"
            );
        }
    }
    let g = &rider.parts[&HumanSurface::Skin];
    let mut nearest = f32::INFINITY;
    let mut palm = f32::INFINITY;
    let mut wrap = f32::INFINITY;
    let mut thumb = f32::INFINITY;
    for tri in g.indices.as_chunks::<3>().0 {
        let ps = tri.map(|k| Vec3::from(g.positions[k as usize]) - center);
        if ps.iter().any(|p| p.length_squared() > 0.105_f32.powi(2))
            || ps.iter().all(|p| p.dot(axis).abs() > 0.058)
        {
            continue;
        }
        let [a, b, c] = ps.map(|p| p.reject_from_normalized(axis));
        let near = point_triangle_distance_squared(Vec3::ZERO, a, b, c).sqrt();
        nearest = nearest.min(near);
        // Check both sides of the actual sleeve. Looking only at the
        // leading index of a triangle makes the result depend on winding
        // and can count a remote fingertip as a nearby one.
        for p in [a, b, c, a.midpoint(b), b.midpoint(c), c.midpoint(a)] {
            let y = p.dot(up);
            if y > 0.005 {
                palm = palm.min(near);
            }
            if p.length_squared() < (r + 0.007).powi(2) {
                if p.z < -0.003 {
                    wrap = wrap.min(y);
                }
                if p.z > 0.003 {
                    thumb = thumb.min(y);
                }
            }
        }
    }
    assert!(
        palm < r + 0.002 && wrap < -0.003 && thumb < -0.003,
        "palm {palm}, wrap {wrap}, thumb {thumb}"
    );
    // Allow a few mm of contact at the fleshy heel of the palm.
    assert!(
        (r - 0.004..=r + 0.0015).contains(&nearest),
        "gap {}",
        nearest - r
    );
    nearest - r
}

#[test]
fn grip_roll_replays_with_the_room_and_must_match_the_installed_station() {
    let id = 4_387_527_414_806_834_827;
    let make = |v| {
        IndoorManifest::furnished_fixture(v, 7_202_936, IndoorLayout::CyclingStudio, 0.65, 0.45)
            .unwrap()
    };
    let old = make(cardio::HANDLE_VERSION - 1);
    let before = old.wearer(id);
    assert!(valid(&old, before));
    assert!(before.pose_program.as_ref().unwrap().palm_pose.is_none());

    let room = make(cardio::HANDLE_VERSION);
    let h = room.wearer(id);
    let assembly = h.exercise_support().unwrap();
    let contacts = assembly.cycle().unwrap();
    assert!(valid(&room, h));
    assert_eq!(h.joints, make(cardio::HANDLE_VERSION).wearer(id).joints);
    let pose = h.pose_program.as_ref().unwrap();
    let palm = pose.palm_pose.unwrap();
    let bike = &room.objects[assembly.station()];
    assert_eq!(palm, grasp::palms(bike, h.seed));
    let scale = h.stature / 1.75;
    for (arm, k) in [5, 9].into_iter().enumerate() {
        let grip = pose.handle(arm).unwrap();
        let wrist = h.joints[k + 2];
        assert!(wrist.distance(grip.wrist(scale)) < 0.001);
        assert!((wrist - contacts.grips[arm]).dot(grip.up) > cardio::HANDLE_RADIUS_M);
        assert!(wrist.z < h.joints[k].z - 0.055 * scale);
        let bend = (wrist - h.joints[k + 1]).angle_between(h.joints[k + 3] - wrist);
        assert!(bend < 65_f32.to_radians());
    }
    let mut changed = h.clone();
    changed
        .pose_program
        .as_mut()
        .unwrap()
        .palm_pose
        .as_mut()
        .unwrap()[0]
        .pronation_rad += 0.12;
    assert!(!valid(&room, &changed));
    changed.pose_program.as_mut().unwrap().palm_pose = None;
    assert!(!valid(&room, &changed));
}

#[test]
fn fingers_still_wrap_the_sleeve_on_a_high_bar_with_a_short_reach() {
    let room = IndoorManifest::furnished_fixture(
        cardio::HANDLE_VERSION,
        94_016,
        IndoorLayout::CyclingStudio,
        0.65,
        1.,
    )
    .unwrap();
    let rider = room.wearer(327_181_103_452_172_329);
    let support = rider.exercise_support().unwrap();
    let station = &room.objects[support.station()];
    let bike = crate::scene::procedural_indoor::objects::build_object(station);
    let body = build_human(rider);
    for (arm, center) in support.cycle().unwrap().grips.into_iter().enumerate() {
        grip_offset(center, arm, station, &bike, &body);
    }
}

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
                let offset = grip_offset(mount.grips[i], i, o, &bike, &mesh);
                extremes[3] = extremes[3].max(offset.abs());
            }
            count += 1;
        }
    }
    println!(
        "{count} fitted riders, seat gap min/max, max pedal and grip surface offset in metres {extremes:?}"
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
