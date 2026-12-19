use super::*;
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    layout::ObjectKind,
    objects::{audit, chairs::stool},
};

#[test]
fn elevated_stools_ground_both_constructed_shoes_on_the_front_footrest() {
    let mut checked = [0; 3];
    for seed in 0..96 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6;
        let gap = 0.022 * (seed % 7) as f32;
        chair.size = Vec3::new(0.49 + gap, 0.76, 0.62 - gap);
        let params = stool::parameters(&chair);
        if checked[params.base as usize] >= 4 {
            continue;
        }
        let support = params.support(&chair);
        let mut h = super::super::sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            super::super::HumanPoseKind::SeatedListening,
            Some(0),
            false,
        );
        let pose = h.pose_program.as_mut().unwrap();
        pose.stool_support = Some(support);
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        super::super::update_bounds(&mut h);
        let mesh = build(&h);
        assert!((h.bounds_min.y - mesh.bounds().0.y).abs() < 0.003);
        let sole = &mesh.parts[&HumanSurface::Sole];
        let rail_mesh = crate::scene::procedural_indoor::objects::build_object(&chair);
        assert!(
            !super::super::poses::contact_tests::lower_contact(
                params.seat_height_m,
                &rail_mesh,
                &mesh,
                None
            ),
            "boot through a support on stool {seed}"
        );
        for i in [15, 19] {
            let ankle = h.joints[i];
            assert!((ankle.y - 0.105 - support.rail_top_m).abs() < 0.002);
            let xz = Vec2::new(ankle.x, -support.rail_at(ankle.x));
            let offset = (ankle.z - xz.y) * 1.75 / h.stature;
            assert!((-0.019..=0.066).contains(&offset));
            let rail = rail_mesh
                .parts
                .values()
                .flat_map(|g| vertical_hits(g, xz))
                .filter(|&y| y < support.rail_top_m + 0.02)
                .max_by(f32::total_cmp)
                .expect("rail below foot");
            let sole = vertical_hits(sole, xz)
                .min_by(f32::total_cmp)
                .expect("foot above rail");
            assert!(
                (rail - support.rail_top_m).abs() < 0.003,
                "{seed} {i} {rail} {support:?}"
            );
            assert!(
                (-0.002..0.002).contains(&(sole - rail)),
                "{seed} {i}: sole {sole}, rail {rail}"
            );
        }
        checked[params.base as usize] += 1;
        if checked == [4; 3] {
            break;
        }
    }
    assert_eq!(checked, [4; 3]);
}

// Intersect the exported triangles directly; this also exercises registration
// of the skinned shoe mesh with the local joint annotation.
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
fn metric_chair_occupants_meet_mesh_cushions_with_grounded_shoes_and_measured_bones() {
    use crate::scene::procedural_indoor::objects::{build_object, chairs};
    let mut contacts = Vec::new();
    let mut statures = Vec::new();
    let mut pans = Vec::new();
    for seed in 0..46 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = [0, 1, 2, 3, 4, 5, 9, 10, 11, 12][seed as usize % 10];
        if seed >= 40 {
            chair.variant = 8;
            chair.size = Vec3::new(0.78, 0.90, 0.84);
        } else if seed >= 36 {
            // Exercise both tails of the adjustment range with independent
            // bodies, even in this small constructed-mesh sample.
            chair.variant = 0;
            let range = if seed % 2 == 0 {
                0.395..0.410
            } else {
                0.507..0.522
            };
            chair.seed = (seed * 128..seed * 128 + 512)
                .find(|&s| {
                    let mut candidate = chair.clone();
                    candidate.seed = s;
                    range.contains(
                        &chairs::installed_seat_height(&candidate, chairs::METRIC_SEAT_VERSION)
                            .unwrap(),
                    )
                })
                .unwrap();
        }
        if chairs::is_folded(&chair) {
            continue;
        }
        let pan = chairs::installed_seat_height(
            &chair,
            crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
        )
        .unwrap();
        let mut h = super::super::sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            super::super::HumanPoseKind::SeatedListening,
            Some(0),
            false,
        );
        let pose = h.pose_program.as_mut().unwrap();
        pose.chair_seat_height_m = Some(pan);
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        super::super::update_bounds(&mut h);
        let person = build(&h);
        let seat = build_object(&chair);
        let fabrics: Vec<_> = [
            HumanSurface::Trousers,
            HumanSurface::Top,
            HumanSurface::Shirt,
        ]
        .iter()
        .filter_map(|surface| person.parts.get(surface))
        .collect();
        let mut contact = f32::INFINITY;
        for dx in [-0.09, -0.04, 0., 0.04, 0.09] {
            for dz in [-0.10, -0.04, 0., 0.04, 0.08] {
                let q = h.joints[0].xz() + Vec2::new(dx, dz);
                let top = seat
                    .parts
                    .values()
                    .flat_map(|g| vertical_hits(g, q))
                    .filter(|y| (pan - 0.045..pan + 0.025).contains(y))
                    .max_by(f32::total_cmp);
                let hip = fabrics
                    .iter()
                    .flat_map(|g| vertical_hits(g, q))
                    .filter(|y| *y > pan - 0.15)
                    .min_by(f32::total_cmp);
                if let Some((y, surface)) = hip.zip(top) {
                    contact = contact.min(y - surface);
                }
            }
        }
        // A regular grid can miss both ischial contact patches. Include the
        // actual lowest clothing vertices over the middle of the pan as well.
        // Some garments extend around the hips below the trouser waistband.
        let mut posterior: Vec<_> = fabrics
            .iter()
            .flat_map(|g| &g.positions)
            .copied()
            .map(Vec3::from)
            .filter(|p| {
                let local = (*p - h.joints[0]) / (h.stature / 1.75);
                local.x.abs() < 0.15 && (-0.16..0.13).contains(&local.z) && p.y > pan - 0.15
            })
            .collect();
        posterior.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));
        for p in posterior.into_iter().take(40) {
            let top = seat
                .parts
                .values()
                .flat_map(|g| vertical_hits(g, p.xz()))
                .filter(|y| (pan - 0.045..pan + 0.025).contains(y))
                .max_by(f32::total_cmp);
            if let Some(top) = top {
                contact = contact.min(p.y - top);
            }
        }
        if !(-0.025..0.025).contains(&contact) {
            eprintln!(
                "chair {seed}/{} pan {pan}, stature {}, signed separation {contact}",
                chair.variant, h.stature
            );
        }
        for side in [-1., 1.] {
            let floor = person.parts[&HumanSurface::Sole]
                .positions
                .iter()
                .filter(|p| side * p[0] > 0.)
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min);
            assert!(
                floor.abs() < 0.003,
                "chair {seed}, foot {side} at {floor} m"
            );
        }
        assert!(person.bounds().0.y.abs() < 0.003);
        for i in [13, 14, 17, 18] {
            assert!(
                (person.local_joints[i].distance(person.local_joints[i + 1])
                    - h.joints[i].distance(h.joints[i + 1]))
                .abs()
                    < 0.001
            );
        }
        contacts.push(contact);
        statures.push(h.stature);
        pans.push(pan);
    }
    for v in [&mut contacts, &mut statures, &mut pans] {
        v.sort_unstable_by(f32::total_cmp);
    }
    eprintln!("{} assembled pairs; signed seat gaps {:.2}/{:.2} mm; stature {:.3}/{:.3} m; pan {:.3}/{:.3} m", contacts.len(),contacts[0]*1000.,contacts[contacts.len()-1]*1000.,statures[0],statures[statures.len()-1],pans[0],pans[pans.len()-1]);
    assert!(
        pans[0] < 0.435
            && pans[pans.len() - 1] > 0.49
            && statures[0] < 1.60
            && statures[statures.len() - 1] > 1.80
    );
    assert!(contacts.iter().all(|c| (-0.025..0.025).contains(c)));
}
