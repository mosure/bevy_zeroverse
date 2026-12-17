use super::*;
use crate::scene::procedural_indoor::{
    humans::{
        activity::{Clip, SupportedActivity},
        poses::HandPosture,
    },
    layout::IndoorLayout,
    IndoorManifest,
};
use std::collections::BTreeMap;

mod rest;

/// Actual clothed or exposed thigh in the vertical line through a hand vertex.
/// Spatial bins only select candidates. Heights use barycentric coordinates.
struct LapSurface(BTreeMap<(i32, i32), Vec<[Vec3; 3]>>);

impl LapSurface {
    fn cell(v: f32) -> i32 {
        (v / 0.035).floor() as i32
    }

    fn new(body: &HumanAssembly) -> Self {
        let mut cells = BTreeMap::<_, Vec<_>>::new();
        let bindings = body.activity_skin.as_ref().unwrap();
        for surface in [HumanSurface::Trousers, HumanSurface::Skin] {
            let part = &body.parts[&surface];
            for triangle in part.indices.as_chunks::<3>().0 {
                if surface == HumanSurface::Skin
                    && !triangle.iter().all(|&v| {
                        let b = bindings.parts[&surface][v as usize];
                        matches!(bindings.palette[b as usize].bones[0], 13 | 14 | 17 | 18)
                    })
                {
                    continue;
                }
                let p = triangle.map(|i| Vec3::from_array(part.positions[i as usize]));
                let lo = p[0].min(p[1]).min(p[2]);
                let hi = p[0].max(p[1]).max(p[2]);
                if hi.y < body.local_joints[0].y - 0.10 {
                    continue;
                }
                for x in Self::cell(lo.x)..=Self::cell(hi.x) {
                    for z in Self::cell(lo.z)..=Self::cell(hi.z) {
                        cells.entry((x, z)).or_default().push(p);
                    }
                }
            }
        }
        Self(cells)
    }

    fn gap(&self, p: Vec3) -> Option<f32> {
        self.0
            .get(&(Self::cell(p.x), Self::cell(p.z)))?
            .iter()
            .filter_map(|&[a, b, c]| {
                let ab = b - a;
                let ac = c - a;
                let q = (p - a).xz();
                let det = ab.xz().perp_dot(ac.xz());
                if det.abs() < 1e-10 {
                    return None;
                }
                let u = q.perp_dot(ac.xz()) / det;
                let v = ab.xz().perp_dot(q) / det;
                (u >= 0. && v >= 0. && u + v <= 1.).then_some(p.y - (a.y + u * ab.y + v * ac.y))
            })
            .min_by(f32::total_cmp)
    }
}

fn minimum_gap(h: &IndoorHuman, moving: bool) -> (f32, usize) {
    let body = build_impl(h, reference(), false, Some(ActivityRig::Body)).0;
    let binding = body.activity_skin.as_ref().unwrap();
    let skin = &body.parts[&HumanSurface::Skin];
    let mut points: Vec<_> = skin
        .positions
        .iter()
        .zip(&binding.parts[&HumanSurface::Skin])
        .filter_map(|(&p, &b)| {
            let binding = binding.palette[b as usize];
            matches!(binding.bones[0], 7 | 11).then_some((Vec3::from_array(p), binding))
        })
        .collect();
    points.sort_by_key(|(p, _)| p.to_array().map(f32::to_bits));
    points.dedup_by_key(|(p, _)| p.to_array().map(f32::to_bits));
    let lap = LapSurface::new(&body);
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    use crate::scene::procedural_indoor::humans::activity::{SeatedHandMotion, SupportedAction};
    a.action = SupportedAction::Seated {
        hands: [SeatedHandMotion::Arm; 2],
    };
    use crate::scene::procedural_indoor::humans::activity::SeatedGesture;
    let gestures: &[Option<SeatedGesture>] = if moving {
        &[
            Some(SeatedGesture::Nod),
            Some(SeatedGesture::DeskGlance),
            Some(SeatedGesture::Explain),
            Some(SeatedGesture::Indicate),
        ]
    } else {
        &[None]
    };
    let mut low = f32::INFINITY;
    let mut overlaps = 0;
    let mut travel = 0.0_f32;
    let count = if moving { 16 } else { 1 };
    for &gesture in gestures {
        a.seated_gesture = gesture;
        let clip = Clip::new(&a, h, &body);
        for i in 0..count {
            let f = clip.normalized(i as f32 / count as f32);
            assert_eq!(&f.joints[13..], &body.local_joints[13..]);
            for k in [8, 12] {
                travel = travel.max(f.joints[k].distance(body.local_joints[k]));
            }
            for &(p, b) in &points {
                let q = b.matrix(&f).transform_point3(p);
                if let Some(d) = lap.gap(q) {
                    low = low.min(d);
                    overlaps += 1;
                }
            }
        }
    }
    assert!(
        !moving || travel > 0.015,
        "immobile gesture fixture {travel}"
    );
    (low, overlaps)
}

#[test]
fn seated_hands_clear_actual_trousers_at_rest_and_through_gestures() {
    let room =
        IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    let mut people: Vec<_> = room
        .humans
        .into_iter()
        .filter(|h| h.pose == HumanPoseKind::SeatedListening)
        .take(2)
        .collect();
    assert_eq!(people.len(), 2);
    for seed in (13..23).chain((113..500).step_by(33)) {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedListening,
            None,
            false,
        );
        h.chair = Some(0);
        people.push(h);
    }
    let mut repaired = 0;
    let mut worst = f32::INFINITY;
    let mut old_worst = f32::INFINITY;
    let mut total = 0;
    for h in &people {
        let mut old = h.clone();
        let p = old.pose_program.as_mut().unwrap();
        p.free_hands = None;
        old.joints = p.solve(h.stature, h.build, h.shoulder_width, true);
        let (before, _) = minimum_gap(&old, false);
        let (rest, _) = minimum_gap(h, false);
        let (after, n) = minimum_gap(h, true);
        repaired += usize::from(before < -0.003 && after > before + 0.003);
        old_worst = old_worst.min(before);
        worst = worst.min(after);
        total += n;
        println!(
            "lap actor {} seed {} control {before:.4} rest {rest:.4} moving {after:.4} over {n}",
            h.id, h.seed
        );
    }
    println!("{} seated people, {total} vertical hand/thigh overlaps tested over four gestures at 16 phases each, deepest old gap {old_worst:.4} m, new minimum {worst:.4} m, {repaired} repaired",people.len());
    assert!(
        repaired >= 2 && total > 1000 && worst >= -0.001,
        "minimum {worst}, corrected {repaired}"
    );
}

#[test]
fn sampled_hand_shapes_oppose_the_thumb_continuously_on_both_shaped_hands() {
    let body = reference();
    let (names, parents) = body.bone_hierarchy();
    let index = |s: &str| names.iter().position(|v| v == s).unwrap();
    let mut nearest = f32::INFINITY;
    let mut approach = f32::INFINITY;
    for seed in [11, 82, 171, 292, 394, 591] {
        let mut h = actor(seed);
        let shape = super::super::super::morphology::phenotype(&h);
        let phenotype: Vec<_> = body
            .metadata()
            .metadata
            .phenotype_labels
            .iter()
            .map(|v| shape.value(v))
            .collect();
        let out = body
            .forward(AnnyInput {
                phenotype_inputs: Some(&phenotype),
                ..default()
            })
            .unwrap();
        let heads: Vec<_> = out
            .rest_bone_poses
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .map(|m| Vec3::new(-m[3] as f32, m[11] as f32, m[7] as f32))
            .collect();
        for (arm, side) in ["L", "R"].into_iter().enumerate() {
            let bones = super::super::hands::HandBones::new(index, side);
            let root = index(&format!("finger1-1.{side}"));
            let pad = |m: &[Mat4], f| {
                let a = index(&format!("finger{f}-3.{side}"));
                let b = index(&format!("finger{f}-2.{side}"));
                m[a].transform_point3(heads[a] + (heads[a] - heads[b]) * 0.65)
            };
            let mut initial = 0.;
            let mut last = f32::INFINITY;
            for step in 0..=10 {
                let p = h.pose_program.as_mut().unwrap();
                p.index_extension = [0.; 2];
                p.finger_curl = [0.20; 2];
                p.free_hands = Some(
                    [HandPosture {
                        opposition: step as f32 * 0.1,
                        spread_rad: 0.,
                    }; 2],
                );
                let mut m = vec![Mat4::IDENTITY; names.len()];
                bones.pose(arm, &h, &h.joints, &heads, parents, &mut m);
                let gap = pad(&m, 1).distance(pad(&m, 2));
                if step == 0 {
                    initial = gap;
                }
                assert!(
                    gap <= last + 0.0001 && gap > 0.013,
                    "{seed} {side} {step}: {last} -> {gap}"
                );
                last = gap;
                nearest = nearest.min(gap);
                assert!(m[root].transform_point3(heads[root]).distance(heads[root]) < 1e-6);
                for f in 1..=5 {
                    for j in 1..=3 {
                        let i = index(&format!("finger{f}-{j}.{side}"));
                        let parent = parents[i] as usize;
                        assert!(
                            m[i].transform_point3(heads[i])
                                .distance(m[parent].transform_point3(heads[i]))
                                < 1e-6
                        );
                        assert!((m[i].determinant() - 1.).abs() < 1e-5);
                    }
                }
            }
            let tips = |h: &mut IndoorHuman, spread, extension| {
                let p = h.pose_program.as_mut().unwrap();
                p.free_hands = Some(
                    [HandPosture {
                        opposition: 0.42,
                        spread_rad: spread,
                    }; 2],
                );
                p.index_extension = [extension; 2];
                let mut m = vec![Mat4::IDENTITY; names.len()];
                bones.pose(arm, h, &h.joints, &heads, parents, &mut m);
                [pad(&m, 2), pad(&m, 3), pad(&m, 4), pad(&m, 5)]
            };
            let narrow = tips(&mut h, -0.19, 0.);
            let wide = tips(&mut h, 0.13, 0.);
            assert!(wide[0].distance(wide[3]) > narrow[0].distance(narrow[3]) + 0.015);
            let across = (heads[index(&format!("finger5-1.{side}"))]
                - heads[index(&format!("finger2-1.{side}"))])
            .normalize();
            assert!(narrow
                .windows(2)
                .all(|pair| (pair[1] - pair[0]).dot(across) > 0.004));
            let rest = tips(&mut h, 0., 0.);
            let beginning = tips(&mut h, 0., 0.0001);
            assert!(rest[0].distance(beginning[0]) < 0.0001);
            approach = approach.min(initial - last);
        }
    }
    println!("12 fitted hands, minimum thumb/index pad-centre clearance {nearest:.4} m, minimum open-to-opposed approach {approach:.4} m");
    assert!(approach > 0.010);
}

#[test]
fn parted_gathers_and_both_crown_banks_follow_the_moving_head() {
    use crate::scene::procedural_indoor::humans::hair::HairStyle;
    for (seed, style) in [
        (43, HairStyle::TwinBraids),
        (73, HairStyle::HighPonytail),
        (252, HairStyle::Braid),
    ] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            None,
            false,
        );
        h.chair = Some(0);
        h.hairstyle = style as u8;
        h.appearance
            .as_mut()
            .unwrap()
            .hair_program
            .fit_style(seed, style);
        let body = build_impl(&h, reference(), false, Some(ActivityRig::Body)).0;
        let mut old = h.clone();
        old.appearance
            .as_mut()
            .unwrap()
            .hair_program
            .tie
            .as_mut()
            .unwrap()
            .combing = None;
        let control = build_uncached(&old, reference());
        assert_eq!(body.local_joints, control.local_joints);
        for s in [
            HumanSurface::Eye,
            HumanSurface::Skin,
            HumanSurface::Top,
            HumanSurface::Trousers,
        ] {
            assert_eq!(body.parts[&s].positions, control.parts[&s].positions);
        }
        let g = &body.parts[&HumanSurface::Hair];
        let crown = body.groom_binding.rear_locks.start;
        assert!(crown > 100 && crown < g.positions.len());
        assert_ne!(g.uvs, control.parts[&HumanSurface::Hair].uvs);
        let binding = body.activity_skin.as_ref().unwrap();
        let look = SupportedActivity::sample(&h, 1.).unwrap();
        let clip = Clip::new(&look, &h, &body);
        assert!(clip
            .0
            .iter()
            .any(|f| f.head.angle_between(body.local_head_rotation) > 0.03));
        for f in clip.0.iter().step_by(6) {
            for (i, &p) in g.positions[..crown].iter().enumerate().step_by(5) {
                let p = Vec3::from_array(p);
                let b = binding.palette[binding.parts[&HumanSurface::Hair][i] as usize];
                let world = b.matrix(f).transform_point3(p);
                assert!(world.distance(f.bones[4].transform_point3(p)) < 1e-5);
            }
        }
    }
}

#[test]
#[ignore = "paired uncached mesh construction with seated listeners and gathered hair"]
fn paired_lap_and_gather_mesh_cost() {
    use std::time::Instant;
    let mut people = Vec::new();
    for tied in [true, false] {
        people.extend(
            (21..500)
                .map(|seed| {
                    sample_person(
                        seed,
                        0,
                        Vec3::ZERO,
                        0.,
                        HumanPoseKind::SeatedListening,
                        None,
                        false,
                    )
                })
                .filter(|h| h.appearance.as_ref().unwrap().hair_program.tie.is_some() == tied)
                .take(4),
        );
    }
    assert_eq!(people.len(), 8);
    let before_profiles = prior_profiles(&people);
    let before_legwear = prior_legwear(&before_profiles);
    let mut controls = before_legwear.clone();
    for h in &mut controls {
        let p = h.pose_program.as_mut().unwrap();
        p.free_hands = None;
        h.joints = p.solve(h.stature, h.build, h.shoulder_width, true);
        if let Some(tie) = &mut h.appearance.as_mut().unwrap().hair_program.tie {
            tie.combing = None;
        }
    }
    let panels = [&controls, &before_legwear, &before_profiles, &people];
    let mut durations: [Vec<f64>; 4] = Default::default();
    let mut triangles = [0; 4];
    for round in 0..9 {
        for k in (0..panels.len()).map(|i| (round + i) % panels.len()) {
            let subjects = panels[k];
            let start = Instant::now();
            triangles[k] = subjects
                .iter()
                .map(|h| {
                    build_uncached(h, reference())
                        .parts
                        .values()
                        .map(|g| g.indices.len() / 3)
                        .sum::<usize>()
                })
                .sum::<usize>();
            let ms = start.elapsed().as_secs_f64() * 1000. / subjects.len() as f64;
            if round > 0 {
                durations[k].push(ms);
            }
        }
    }
    for (i, t) in durations.iter_mut().enumerate() {
        t.sort_by(f64::total_cmp);
        println!("generator {}: 8 seated listeners, 4 gathered cuts, 8 timed batches, median {:.2} ms/person, {} triangles",391+i,(t[3]+t[4])*0.5,triangles[i]);
    }
}

#[test]
fn side_specific_turns_move_free_knuckles_without_reaching_through_the_lap_or_worktop() {
    use crate::scene::procedural_indoor::humans::poses::PalmPose;
    let scene =
        IndoorManifest::generate_with_humans(549, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    let mut moved = 0;
    let mut fixed = 0;
    let mut planted = 0;
    for person in scene.humans.iter().filter(|h| h.pose.seated()).take(14) {
        let mut control = person.clone();
        control.pose_program.as_mut().unwrap().palm_pose = None;
        let a = build_gesturing(&control);
        let b = build_gesturing(person);
        assert_eq!(a.local_joints, b.local_joints);
        for side in 0..2 {
            let [old, new] = [&a, &b].map(|v| v.hand_rig.as_ref().unwrap()[side].anchors());
            if PalmPose::free(person, &b.local_joints, side).is_none() {
                assert_eq!(old, new);
                planted += usize::from(
                    person
                        .worktop_contact
                        .as_ref()
                        .is_some_and(|s| s.palms[side]),
                );
                fixed += 1;
                continue;
            }
            let axis = (b.local_joints[8 + side * 4] - b.local_joints[7 + side * 4]).normalize();
            let dorsal = |k: [[Vec3; 2]; 5]| axis.cross(k[4][0] - k[1][0]).normalize();
            let turn = dorsal(new).angle_between(dorsal(old));
            assert!(turn <= 0.941);
            for ([o, m], [n, p]) in old.into_iter().zip(new) {
                assert!((o.distance(m) - n.distance(p)).abs() < 1e-5);
            }
            assert!(new[0][1].distance(new[1][1]) > 0.012);
            moved += usize::from(turn > 0.16);
        }
    }
    assert!(
        planted > 0 && fixed > planted && moved >= 3,
        "fixed={fixed}, moved={moved}"
    );
}
