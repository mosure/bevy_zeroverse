use super::*;
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    humans::activity::{Clip, SupportedActivity},
    layout::IndoorLayout,
    IndoorManifest,
};
use std::collections::BTreeMap;

fn area(g: &Geometry) -> f64 {
    g.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
            (b - a).cross(c - a).length() * 0.5
        })
        .sum()
}

/// Only triangles that actually touch at the same rest positions participate.
/// Reconstruct their animated positions from each output part's own binding.
pub(super) fn shared_ring(
    body: &HumanAssembly,
    a: HumanSurface,
    b: HumanSurface,
    clip: &Clip,
) -> (usize, f32) {
    let binding = body.activity_skin.as_ref().unwrap();
    let indexed = |surface| {
        body.parts[&surface]
            .positions
            .iter()
            .zip(&binding.parts[&surface])
            .map(|(&p, &id)| (p.map(f32::to_bits), id))
            .collect::<BTreeMap<_, _>>()
    };
    let a = indexed(a);
    let b = indexed(b);
    let pairs: Vec<_> = a
        .iter()
        .filter_map(|(&xyz, &id)| {
            b.get(&xyz)
                .map(|&other| (Vec3::from_array(xyz.map(f32::from_bits)), id, other))
        })
        .collect();
    let mut travel = 0_f32;
    for progress in [0., 0.07, 0.25, 0.43, 0.60, 0.79, 0.94, 0., 1.] {
        let frame = clip.normalized(progress);
        for &(p, i, j) in &pairs {
            let map = |i: u16| {
                binding.palette[i as usize]
                    .matrix(&frame)
                    .transform_point3(p)
            };
            let q = map(i);
            assert!(q.distance(map(j)) < 0.00001, "open animated garment edge");
            travel = travel.max(q.distance(p));
        }
    }
    (pairs.len(), travel)
}

#[test]
fn worn_shorts_and_socks_share_skin_and_motion_across_their_actual_cuts() {
    let mut people = [0; 4];
    let mut rings = [0; 2];
    let mut max_travel = 0.0_f32;
    let mut max_area_error = 0.0_f64;
    for (idx, (layout, first)) in [
        (IndoorLayout::CyclingStudio, 93006),
        (IndoorLayout::YogaStudio, 93000),
        (IndoorLayout::FitnessRoom, 93000),
        (IndoorLayout::Coworking, 543),
    ]
    .into_iter()
    .enumerate()
    {
        for seed in first..first + 16 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            for h in &room.humans {
                let want = match idx {
                    0 => h.pose == HumanPoseKind::Cycling,
                    1 => h.pose == HumanPoseKind::StandingStretching,
                    2 => h.pose == HumanPoseKind::TreadmillWalking,
                    _ => h.pose.seated(),
                };
                if !want {
                    continue;
                }
                let a = h.appearance.as_ref().unwrap();
                let w = a.garment.legwear.unwrap();
                if w.socks.is_none() || a.garment.trouser_coverage > 0.32 {
                    continue;
                }
                let Some(activity) = SupportedActivity::sample(h, 1.) else {
                    continue;
                };
                let body = build_impl(h, reference(), false, Some(ActivityRig::Body)).0;
                let mut bare = h.clone();
                bare.appearance
                    .as_mut()
                    .unwrap()
                    .garment
                    .legwear
                    .as_mut()
                    .unwrap()
                    .socks = None;
                let bare = build_impl(&bare, reference(), false, Some(ActivityRig::Body)).0;
                assert!(!bare.parts.contains_key(&HumanSurface::Socks));
                assert_eq!(bare.local_joints, body.local_joints);
                for s in [HumanSurface::Shoes, HumanSurface::Sole, HumanSurface::Eye] {
                    assert_eq!(bare.parts[&s].positions, body.parts[&s].positions);
                }
                let old_area = area(&bare.parts[&HumanSurface::Skin]);
                let new_area = area(&body.parts[&HumanSurface::Skin])
                    + area(&body.parts[&HumanSurface::Socks]);
                let relative = (old_area - new_area).abs() / old_area;
                assert!(
                    relative < 0.00005,
                    "overlapping or missing skin, relative area {relative}"
                );
                max_area_error = max_area_error.max(relative);
                let clip = Clip::new(&activity, h, &body);
                let (sock, movement) =
                    shared_ring(&body, HumanSurface::Socks, HumanSurface::Skin, &clip);
                let (hem, _) =
                    shared_ring(&body, HumanSurface::Trousers, HumanSurface::Skin, &clip);
                assert!(
                    sock >= 12 && hem >= 12,
                    "{:?}, sock={sock}, hem={hem}",
                    h.pose
                );
                max_travel = max_travel.max(movement);
                rings[0] += sock;
                rings[1] += hem;
                people[idx] += 1;
                println!(
                    "room {seed}, {} {:?} {}, signed hem {:.3}, sock {:.3}, edges {sock}/{hem}",
                    h.id,
                    h.pose,
                    w.cut.label(),
                    a.garment.trouser_coverage,
                    w.socks.unwrap().shin_fraction
                );
                if people[idx] >= 2 {
                    break;
                }
            }
            if people[idx] >= 2 {
                break;
            }
        }
    }
    assert!(
        people.iter().all(|&n| n >= 1) && max_travel > 0.04,
        "{people:?} {max_travel}"
    );
    println!("worn sock/hem counts {people:?}, shared vertices {rings:?}, largest sock travel {max_travel:.4} m, largest relative area change {max_area_error:.8}");
}

#[test]
fn tucked_waistbands_follow_the_shirt_through_seated_and_walking_motion() {
    use crate::scene::procedural_indoor::humans::activity::fast;
    use HumanSurface::{Top, Trousers};
    for pose in [
        HumanPoseKind::SeatedListening,
        HumanPoseKind::StandingWalking,
    ] {
        let people = (0..256)
            .map(|seed| {
                sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    pose,
                    pose.seated().then_some(1),
                    false,
                )
            })
            .filter(|h| {
                h.appearance
                    .as_ref()
                    .unwrap()
                    .garment
                    .legwear
                    .unwrap()
                    .waistband_m
                    .is_some()
            })
            .take(3);
        let mut travel = 0.0f32;
        let mut count = 0;
        for h in people {
            let mut plain = h.clone();
            plain
                .appearance
                .as_mut()
                .unwrap()
                .garment
                .legwear
                .as_mut()
                .unwrap()
                .waistband_m = None;
            let old = build_impl(&plain, reference(), false, Some(ActivityRig::Body)).0;
            let dressed = build_impl(&h, reference(), false, Some(ActivityRig::Body)).0;
            assert_eq!(old.parts.len(), dressed.parts.len());
            assert_eq!(old.local_joints, dressed.local_joints);
            assert_eq!(old.parts[&Top].positions, dressed.parts[&Top].positions);
            let from = &old.parts[&Trousers];
            let to = &dressed.parts[&Trousers];
            let extra = (to.indices.len() - from.indices.len()) / 3;
            assert!((20..900).contains(&extra), "{}: {extra}", h.seed);
            assert!((area(to) / area(from) - 1.).abs() < 0.025);
            let clip = if pose.seated() {
                Clip::new(&SupportedActivity::sample(&h, 1.).unwrap(), &h, &dressed)
            } else {
                fast::walking_fixture(&h, &dressed)
            };
            let (shared, distance) = shared_ring(&dressed, Top, Trousers, &clip);
            assert!(shared > 12, "lost seam on {}: {shared}", h.seed);
            assert_eq!(shared, shared_ring(&old, Top, Trousers, &clip).0);
            travel = travel.max(distance);
            count += 1;
            println!("Tucked waist {} {pose:?}, {extra} extra faces, {shared} shared positions, {distance:.4} m",h.seed);
        }
        assert_eq!(count, 3);
        if !pose.seated() {
            assert!(travel > 0.002, "{pose:?} {travel}");
        }
    }
}
