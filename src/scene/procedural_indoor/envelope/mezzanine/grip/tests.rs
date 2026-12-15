use super::*;
use crate::scene::procedural_indoor::envelope::ray_triangle;
use std::collections::BTreeSet;

#[test]
fn installed_grips_follow_real_nosings_and_landings_on_both_sides() {
    let mut forms = BTreeSet::new();
    for seed in 0..36 {
        let m = stair_hall::Section::sample(seed)
            .flight(seed, bevy_zeroverse_capture::GENERATOR_VERSION);
        let c = m.construction.as_ref().unwrap();
        let grip = c.stair_grip.unwrap();
        assert!(grip.valid(&m, c));
        let cross = 1 - m.stair_axis;
        let inset = grip.projection(&c.guard) - 0.5 * grip.diameter_m;
        let mut mesh = Assembly::default();
        geometry::build(&mut mesh, &m);
        let g = &mesh.parts[&(c.guard.handrail, "other_structure".into())];
        let nearest = |from, dir| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|t| {
                    ray_triangle(
                        from,
                        dir,
                        t.map(|j| Vec3::from_array(g.positions[j as usize])),
                    )
                })
                .min_by(f32::total_cmp)
        };
        forms.insert((m.ascending_positive(), m.stair_axis, c.landing.is_some()));
        for (i, (lo, hi)) in m.treads().enumerate() {
            for (edge, sign) in [(m.stair_min[cross], 1.), (m.stair_max[cross], -1.)] {
                let axis = m.stair_axis * 2;
                let nose = if m.ascending_positive() {
                    lo[axis]
                } else {
                    hi[axis]
                };
                let probe = |along| {
                    let mut eye = hi.with_y(hi.y + grip.height_m + 0.06);
                    eye[axis] = along;
                    eye[cross * 2] = edge + sign * inset;
                    let distance = nearest(eye, Vec3::NEG_Y)
                        .unwrap_or_else(|| panic!("missing stair grip {seed}/{i}"));
                    let height = eye.y - distance - hi.y;
                    assert!(
                        (height - grip.height_m).abs() < 0.008,
                        "{seed}/{i}: {height}, stock {}",
                        grip.height_m
                    );
                    assert!((0.865..=0.965).contains(&height));
                };
                if i == m.steps as usize / 2 {
                    let axis_cross = [Vec3::X, Vec3::Z][cross];
                    let mut from = (lo + hi) * 0.5;
                    from.y = hi.y + grip.height_m - grip.diameter_m * 0.5;
                    from[axis] = nose;
                    let half_passage = nearest(from, -sign * axis_cross).unwrap();
                    let expected = 0.5 * m.stair_width() - grip.projection(&c.guard);
                    assert!(
                        (half_passage - expected).abs() < 0.003,
                        "{seed}/{i}: clear width"
                    );
                }
                probe(nose);
                if hi[axis] - lo[axis] > 0.8 {
                    probe((hi[axis] + lo[axis]) * 0.5);
                }
            }
        }
    }
    assert_eq!(forms.len(), 8);
    let mut old = serde_json::to_value(
        stair_hall::Section::sample(2).flight(2, bevy_zeroverse_capture::GENERATOR_VERSION),
    )
    .unwrap();
    old["construction"]
        .as_object_mut()
        .unwrap()
        .remove("stair_grip");
    let old: Mezzanine = serde_json::from_value(old).unwrap();
    assert!(old.construction.as_ref().unwrap().stair_grip.is_none());
}
