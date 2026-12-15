use super::*;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn fitted_stock_tracks_the_section_and_round_trips_without_migrating_old_guards() {
    let mut profiles = [[0; 2]; 4];
    let mut directions = [0; 2];
    for seed in 0..2048 {
        let section = GuardSection::sample(seed);
        section.validate().unwrap();
        let mut record = serde_json::to_value(&section).unwrap();
        assert_eq!(section, serde_json::from_value(record.clone()).unwrap());
        let old = GuardSection::for_version(seed, 448);
        assert_eq!(section.padding(), old.padding());
        record.as_object_mut().unwrap().remove("balusters");
        assert_eq!(old, serde_json::from_value(record).unwrap());
        let Some(b) = section.balusters else {
            assert!(section.panel_mount.is_some());
            continue;
        };
        let kind = match b.profile {
            BalusterProfile::Square => 0,
            BalusterProfile::Round => 1,
            BalusterProfile::Blade { yaw_radians: 0. } => 2,
            BalusterProfile::Blade { yaw_radians } => {
                directions[usize::from(yaw_radians > 0.)] += 1;
                3
            }
        };
        profiles[kind][usize::from(b.pair_gap_m.is_some())] += 1;
        let mut bad = section.clone();
        bad.balusters.as_mut().unwrap().shoe_width_m = b.footprint().y;
        assert!(bad.validate().is_err());
        bad.balusters = Some(Balusters {
            pair_gap_m: Some(f32::NAN),
            ..b
        });
        assert!(bad.validate().is_err());
        bad.balusters = Some(b);
        bad.infill = Infill::Glass;
        assert!(bad.validate().is_err());
    }
    assert!(profiles.iter().flatten().all(|n| *n > 20), "{profiles:?}");
    assert!(directions.iter().all(|n| *n > 40));
}

#[test]
fn every_open_end_is_inside_its_rail_and_bays_leave_real_gaps() {
    let mut paired = 0;
    for seed in 0..160 {
        let s = GuardSection::sample(seed);
        let Some(b) = s.balusters else { continue };
        for slope in [-0.66, 0., 0.61] {
            let axis = Quat::from_rotation_y(seed as f32 * 0.73) * Vec3::X;
            let side = axis.cross(Vec3::Y);
            let start = Vec3::new(-4., 1.3, 2.);
            let rise = if slope == 0. { 0. } else { 0.18 };
            let normal = (Vec3::Y - slope * axis).normalize();
            for length in [0.08, 0.16, 0.31, 1.15] {
                let end = start + length * (axis + Vec3::Y * slope);
                let run = GuardRun {
                    start,
                    end,
                    height: 1.11,
                    stair_rise: rise,
                };
                let mut rails = Assembly::default();
                let mut parts = Run::new(&mut rails, &s, b, &run);
                let mut infill = Assembly::default();
                parts.bay(&mut infill, start, end);
                let Some(g) = infill.parts.values().next() else {
                    assert!(length - parts.post < parts.width + 0.008);
                    continue;
                };
                let mut edge = parts.post * 0.5;
                for (i, bar) in g.positions.chunks(parts.blank.positions.len()).enumerate() {
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for &p in bar {
                        let offset = Vec3::from(p) - start;
                        let across = offset.dot(side);
                        let along = offset.dot(axis);
                        hi = hi.max(along);
                        lo = lo.min(along);
                        // Test the actual 12-sided cap's inscribed radius and the
                        // shoe's normal section, independently of the saw angle.
                        let from_top = (offset - Vec3::Y * run.height).dot(normal);
                        if from_top > -0.1 {
                            if s.round_handrail {
                                assert!(from_top.hypot(across) < 0.48 * s.handrail_width);
                            } else {
                                assert!(from_top.abs() < 0.5 * s.handrail_depth);
                                assert!(across.abs() < 0.5 * s.handrail_width);
                            }
                        } else {
                            let from_shoe = (offset - Vec3::Y * (rise + s.bottom_gap)).dot(normal);
                            assert!(from_shoe.abs() < 0.5 * b.shoe_depth_m);
                            assert!(across.abs() < 0.5 * b.shoe_width_m);
                        }
                    }
                    let gap = lo - edge;
                    assert!(
                        gap > 0.003 && gap <= s.infill_gap + 1e-5,
                        "seed {seed} span {length} slope {slope} gap {gap}, target {}",
                        s.infill_gap
                    );
                    if i > 0 && b.pair_gap_m.is_some_and(|d| (lo - edge - d).abs() < 1e-5) {
                        paired += 1;
                    }
                    edge = hi;
                }
                let last = length - parts.post * 0.5 - edge;
                assert!(last > 0.003 && last <= s.infill_gap + 1e-5);
                assert!(!g.indices.is_empty());
                let n = parts.blank.positions.len();
                if g.uvs.len() > n {
                    assert_ne!(g.uvs[0], g.uvs[n]);
                }
            }
        }
    }
    assert!(paired > 50);
}
