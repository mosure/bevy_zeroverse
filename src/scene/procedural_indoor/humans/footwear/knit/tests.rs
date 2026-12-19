use super::super::{append, FootFrame, HumanAssembly, HumanSurface};
use super::*;
use crate::scene::procedural_indoor::{
    humans::exercise::ExerciseSupport,
    layout::{IndoorLayout, IndoorManifest},
};

#[test]
fn fitted_knits_are_seamless_at_the_dye_boundaries_and_grounded_on_the_mat() {
    let mut soft = 0;
    let mut patches = [0; 2];
    let mut collars = [0; 2];
    for seed in 0..144 {
        let mut program = FootwearProgram::sample(seed);
        let trainer = program.clone();
        program.for_mat(seed / 6, seed);
        let mut replay = trainer.clone();
        replay.for_mat(seed / 6, seed);
        assert_eq!(program, replay);
        program.validate().unwrap();
        if !program.is_grip_sock() {
            assert_eq!(trainer, program);
            continue;
        }
        soft += 1;
        patches[usize::from(program.construction.as_ref().unwrap().apron)] += 1;
        collars[usize::from(program.collar_raise > 0.017)] += 1;
        let mut mesh = HumanAssembly::default();
        let height = 0.009;
        append(
            &program,
            &[
                Vec3::new(-0.044, 0., -0.193),
                Vec3::new(0.045, 0.021, 0.049),
                Vec3::new(-0.027, 0.095, -0.039),
                Vec3::new(0.027, 0.114, 0.038),
            ],
            FootFrame {
                heel_pitch: 0.,
                ankle: Vec3::new(0., 0.091, 0.),
                toe: Vec3::new(0., 0.014, -0.148),
                posed_from_rest: Mat4::from_rotation_x((seed as f32 / 143. - 0.5) * 0.08),
                contact_height: height,
                shoe_top: 0.106,
            },
            &mut mesh,
            None,
        );
        let mut yarn_edges = 0;
        let mut total = 0;
        let mut edges = std::collections::HashMap::new();
        for channel in [
            HumanSurface::Sole,
            HumanSurface::Shoes,
            HumanSurface::ShoeDetail,
        ] {
            let part = &mesh.parts[&channel];
            assert!(part
                .normals
                .iter()
                .all(|n| Vec3::from_array(*n).is_normalized()));
            let low = part
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min);
            if channel == HumanSurface::Sole {
                assert!((low - height).abs() < 1e-6);
            } else {
                assert!(low > height);
            }
            for ids in part.indices.as_chunks::<3>().0 {
                let [a, b, c] = ids.map(|i| Vec3::from_array(part.positions[i as usize]));
                assert!((b - a).cross(c - a).length_squared() > 1e-16);
                if channel != HumanSurface::Sole {
                    let [u, v, w] = ids.map(|i| Vec2::from_array(part.uvs[i as usize]));
                    let area = (b - a).cross(c - a).length();
                    let ratio = (v - u).perp_dot(w - u).abs() / area;
                    assert!((0.575..=1.001).contains(&ratio), "knit area ratio {ratio}");
                }
                total += 1;
                for (v, w) in [(a, b), (b, c), (c, a)] {
                    let [a, b] = [v, w].map(|p| p.to_array().map(f32::to_bits));
                    assert!(edges.insert((a, b), channel).is_none());
                }
            }
        }
        for (&(a, b), &surface) in &edges {
            if let Some(&opposite) = edges.get(&(b, a)) {
                if surface == HumanSurface::Shoes && opposite == HumanSurface::ShoeDetail {
                    yarn_edges += 1;
                }
            } else {
                // Only the intentional turn-in at the leg is open.
                assert_eq!(surface, HumanSurface::ShoeDetail);
                assert!(f32::from_bits(a[1]) > 0.080);
            }
        }
        assert!(yarn_edges >= SIDES);
        assert!(total <= 1100);
    }
    assert!((54..130).contains(&soft));
    assert!(collars.into_iter().chain(patches).all(|n| n > 15));
}

#[test]
fn thin_soles_need_a_compatible_textile_last() {
    let mut invalid = FootwearProgram::sample(77);
    invalid.sole_height = 0.003;
    assert!(invalid.validate().is_err());
    invalid.leather = 0.;
    invalid.laces = 0;
    invalid.validate().unwrap();
    invalid.construction = None;
    assert!(invalid.validate().is_err());
}

#[test]
fn only_mat_work_switches_away_from_trainers_and_classes_can_mix() {
    let mut mixed = 0;
    let mut active = 0;
    for layout in [IndoorLayout::YogaStudio, IndoorLayout::CyclingStudio] {
        for seed in 5116635..5116667 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            let mut worn = [false; 2];
            for human in room.humans.iter() {
                let shoe = &human.appearance.as_ref().unwrap().footwear;
                if matches!(human.exercise_support(), Some(ExerciseSupport::Mat { .. })) {
                    worn[usize::from(shoe.is_grip_sock())] = true;
                } else {
                    assert!(!shoe.is_grip_sock());
                    if human.exercise_support().is_some() {
                        assert!((3..=6).contains(&shoe.laces));
                        active += 1;
                    }
                }
            }
            mixed += usize::from(worn == [true, true]);
        }
    }
    assert!(
        mixed >= 4 && active > 8,
        "{mixed} mixed classes, {active} active"
    );
}

/// Match the actual boundary edges, including the dynamic binding at each
/// endpoint. Coincident positions alone can come apart as the ankle bends.
#[test]
fn planted_cuffs_share_the_animated_shin_cut() {
    use crate::scene::procedural_indoor::humans::{
        activity::{Clip, MatFlow, SupportedActivity},
        body,
    };
    use std::collections::BTreeSet;
    use HumanSurface::{ShoeDetail, Shoes, Skin, Socks, Sole, Trousers};
    let mut checked = 0;
    let mut travel = 0_f32;
    for seed in 5116640..5116658 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::YogaStudio, 0.65, 0, 1.)
                .unwrap();
        for h in &room.humans {
            if !h.appearance.as_ref().unwrap().footwear.is_grip_sock() {
                continue;
            }
            let body = body::build_gesturing(h);
            let skin = body.activity_skin.as_ref().unwrap();
            let mut edges = BTreeSet::new();
            let mut points = BTreeSet::new();
            for surface in [Shoes, Sole, ShoeDetail, Skin, Socks, Trousers] {
                let Some(g) = body.parts.get(&surface) else {
                    continue;
                };
                let ids = &skin.parts[&surface];
                let leg = matches!(surface, Socks | Skin | Trousers);
                for tri in g.indices.as_chunks::<3>().0 {
                    if leg && tri.iter().all(|&v| g.positions[v as usize][1] > 0.30) {
                        continue;
                    }
                    let keys =
                        tri.map(|v| (g.positions[v as usize].map(f32::to_bits), ids[v as usize]));
                    for i in 0..3 {
                        let (a, b) = (keys[i], keys[(i + 1) % 3]);
                        if edges.remove(&(b, a)) {
                            if leg {
                                points.insert(a);
                                points.insert(b);
                            }
                        } else if !leg {
                            assert!(edges.insert((a, b)));
                        }
                    }
                }
            }
            assert!(
                edges.is_empty(),
                "{seed}/{} has {} open edges",
                h.id,
                edges.len()
            );
            assert!(points.len() >= 24);
            // A toe alone on the mat would also pass a minimum-height
            // check. Require the ball and the heel of each foot to bear
            // weight, with some spring still allowed in the tips.
            let ExerciseSupport::Mat { top_m, .. } = *h.exercise_support().unwrap() else {
                panic!("grip sock outside a mat class");
            };
            let mid = (body.local_joints[15].x + body.local_joints[19].x) * 0.5;
            for joint in [15, 19] {
                let ankle = body.local_joints[joint];
                let forward = (body.local_joints[joint + 1] - ankle)
                    .with_y(0.)
                    .normalize();
                let mut heel = f32::INFINITY;
                let mut ball = f32::INFINITY;
                for &vertex in &body.parts[&Sole].positions {
                    let point = Vec3::from_array(vertex);
                    assert!(point.y >= top_m - 1e-6);
                    if (point.x > mid) != (ankle.x > mid) {
                        continue;
                    }
                    let along = (point - ankle).dot(forward);
                    if along < 0. {
                        heel = heel.min(point.y);
                    }
                    if along > 0.096 * h.stature / 1.75 {
                        ball = ball.min(point.y);
                    }
                }
                assert!(
                    (heel - top_m).abs() < 0.0001 && (ball - top_m).abs() < 0.0005,
                    "{seed} {joint} {heel} {ball} {top_m}"
                );
            }
            let mut activity = SupportedActivity::sample(h, 1.).unwrap();
            activity.mat_flow = Some(MatFlow::ChairPose);
            let clip = Clip::new(&activity, h, &body);
            for t in [0., 0.27, 0.55, 0.86, 1.] {
                let pose = clip.normalized(t);
                let skinned =
                    |p: Vec3, id: u16| skin.palette[id as usize].matrix(&pose).transform_point3(p);
                for &(xyz, id) in &points {
                    let p = Vec3::from_array(xyz.map(f32::from_bits));
                    travel = travel.max(skinned(p, id).distance(p));
                }
                for (&xyz, &id) in body.parts[&Sole].positions.iter().zip(&skin.parts[&Sole]) {
                    let p = Vec3::from_array(xyz);
                    assert!(skinned(p, id).distance(p) < 1e-6);
                }
            }
            checked += 1;
            if checked >= 4 {
                break;
            }
        }
        if checked >= 4 {
            break;
        }
    }
    assert!(
        checked == 4 && travel > 0.0001,
        "{checked} wearers, max cuff movement {travel} m"
    );
}
