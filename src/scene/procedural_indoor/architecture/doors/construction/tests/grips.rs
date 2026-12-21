use super::*;
#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn sliding_cups_clear_the_frame_and_follow_the_leading_leaf() {
    let mut checked = 0;
    let mut covered_before = 0;
    for mechanism in [DoorMechanism::Sliding, DoorMechanism::Telescoping] {
        for seed in 0..96 {
            let mut d = door(seed, mechanism);
            d.width = [0.9, 1.05, 1.36, 1.57][seed as usize % 4];
            d.program.opening = 0.;
            let j = Joinery::sample(&d.program);
            let leaves = d.leaves();
            let lead = if d.program.handedness < 0. {
                leaves.len() - 1
            } else {
                0
            };
            let installed = d.program.clone().installed();
            assert_eq!(
                Fit::handle(&d.program, lead, d.program.swing_side),
                Some(installed.handle)
            );
            let side = -d.program.swing_side;
            let leaf = leaves[lead];
            let fit = Fit::new(&d, leaf, lead, &j);
            let center = leaf
                .transform
                .transform_point(fit.mount.extend(0.))
                .truncate();
            let reveal =
                (d.width - FRAME_WIDTH_M) * 0.5 - center.x.abs() - fit.pocket.width() * 0.5;
            let nominal = d.program.sliding_grip_clearance_m.unwrap();
            assert!((reveal - nominal).abs() < 1e-6);
            if let Some(hole) = fit.opening {
                let separation = (hole.min.x - fit.pocket.max.x).max(fit.pocket.min.x - hole.max.x);
                assert!(separation >= 0.0119);
                if matches!(d.program.panel, DoorPanel::Glazed | DoorPanel::Recessed) {
                    assert!(hole.width() > 0.20, "{seed}/{mechanism:?}: {hole:?}");
                }
            }
            let mut a = Assembly::default();
            d.build(&mut a, true);
            // Use the first triangle on the *whole* doorway, including both
            // leaves and the jamb. Both corners and the bottom must be visible.
            for rel in [Vec2::splat(-0.46), Vec2::splat(0.001), Vec2::splat(0.46)] {
                let (_, _, label) =
                    hit(&a, center + rel * fit.pocket.size(), side, |_, _| true).unwrap();
                assert!(
                    label.starts_with("door_hardware#"),
                    "{seed}/{mechanism:?}: {label}"
                );
            }
            for (index, _) in leaves.iter().enumerate() {
                for face in [-1., 1.] {
                    assert_eq!(
                        Fit::handle(&d.program, index, face).is_some(),
                        index == lead
                    );
                }
            }
            let mut old = d.clone();
            old.program.sliding_grip_clearance_m = None;
            let previous = Fit::new(&old, leaf, lead, &Joinery::sample(&old.program));
            let mut a = Assembly::default();
            old.build(&mut a, true);
            let xy = leaf
                .transform
                .transform_point(previous.mount.extend(0.))
                .truncate();
            let (_, _, label) = hit(&a, xy, side, |_, _| true).unwrap();
            covered_before += usize::from(label.starts_with("door_frame#"));
            checked += 1;
            assert_eq!(old.obstacles(), d.obstacles());
            for opening in [0.1, 0.5, 0.95, 1.] {
                d.program.opening = opening;
                let moving = Fit::new(&d, d.leaves()[lead], lead, &j);
                assert_eq!(fit.pocket, moving.pocket);
                assert_eq!(fit.opening, moving.opening);
            }
        }
    }
    eprintln!("jamb over leading cup centre before={covered_before}/{checked} after=0/{checked}");
    assert!(covered_before > checked / 2);
}

#[test]
fn archived_sliders_keep_their_original_grip_policy() {
    for mechanism in [DoorMechanism::Sliding, DoorMechanism::Telescoping] {
        let mut p = DoorProgram::sample_at(35, mechanism, 522);
        let previous = DoorProgram::sample_at(35, mechanism, 521);
        assert!(p.validate());
        p.sliding_grip_clearance_m = Some(f32::NAN);
        assert!(!p.validate());
        p.sliding_grip_clearance_m = None;
        assert_eq!(p, previous);
        let json = serde_json::to_string(&p).unwrap();
        assert!(!json.contains("sliding_grip_clearance_m"));
        assert_eq!(
            serde_json::from_str::<DoorProgram>(&json).unwrap(),
            previous
        );
        for i in 0..if mechanism == DoorMechanism::Sliding {
            1
        } else {
            2
        } {
            assert_eq!(
                Fit::handle(&previous, i, -p.swing_side),
                Some(DoorHandle::Recessed)
            );
        }
    }
}

#[test]
fn fitted_finger_cups_have_a_clear_floor_and_one_closed_skin() {
    let mut shapes = [0; 3];
    for seed in 0..192 {
        let d = door(seed, DoorMechanism::Sliding);
        let j = Joinery::sample(&d.program);
        shapes[if j.cup_roundness == 0. {
            0
        } else if j.cup_roundness == 1. {
            2
        } else {
            1
        }] += 1;
        let mut leaf = d.leaves()[0];
        leaf.transform = Transform::IDENTITY;
        let fit = Fit::new(&d, leaf, 0, &j);
        for side in [-1., 1.] {
            let mut a = Assembly::default();
            let g = a.part(d.program.hardware_finish, "cup");
            panel::finger_cup(g, leaf, &fit, side, j.cup_roundness);
            let mut area = 0.;
            for t in g.indices.as_chunks::<3>().0 {
                let [p, q, r] = t.map(|k| Vec3::from_array(g.positions[k as usize]));
                let n = (q - p).cross(r - p);
                assert!(n.z * side > 0.);
                assert!(t
                    .iter()
                    .all(|&k| n.dot(Vec3::from_array(g.normals[k as usize])) > 0.));
                area += n.z * side * 0.5;
            }
            assert!((area - fit.pocket.area()).abs() < 1e-7);
            let bottom = leaf.size.z * 0.5 - (leaf.size.z * 0.32).min(0.014);
            // A 21 x 52 mm strip fits even inside the smallest capsule.
            for dx in [-0.0105, 0., 0.0105] {
                for dy in [-0.026, 0., 0.026] {
                    let (z, _, _) =
                        hit(&a, fit.mount + Vec2::new(dx, dy), side, |_, _| true).unwrap();
                    assert!((z * side - bottom).abs() < 1e-6);
                }
            }
        }
    }
    eprintln!("straight, radiused, round-ended cups = {shapes:?}");
    assert!(shapes.into_iter().all(|n| n > 25));
}
