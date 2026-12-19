use super::*;
use crate::scene::procedural_indoor::{
    materials::{finish_slot, registered_finish},
    objects::{audit, build_object, part_label},
};
use std::collections::BTreeSet;

#[test]
fn tools_lie_on_the_tin_floor_without_entering_the_wall_or_the_next_lane() {
    let mut counts = BTreeSet::new();
    let mut tools = BTreeSet::new();
    let mut checked = 0;
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::PenHolder, seed);
        o.variant = Style::Tin as u32;
        let mut r = stream(seed, 11);
        o.size = Style::Tin.size(&mut r);
        if seed % 16 == 0 {
            o.size = Vec3::new(0.175, 0.024, 0.054);
        }
        let case = Case::sample(&o, VERSION).unwrap();
        let floor = case.split * o.size.y;
        let half = o.size.xz() * 0.5 - Vec2::splat(0.0039);
        let outline = housing_outline_at::<32>(case.shape);
        let mut near = f32::NEG_INFINITY;
        counts.insert(case.tools.len());
        for tool in case.tools {
            let mut a = Assembly::default();
            tool.build(&mut a, "stationery");
            let (lo, hi) = a.bounds();
            assert!(
                (lo.y - floor).abs() < 1e-6 && hi.y < o.size.y,
                "{seed}: {lo} {hi}"
            );
            assert!(lo.z > near);
            near = hi.z;
            for g in a.parts.values() {
                for &[x, _, z] in &g.positions {
                    let p = Vec2::new(x, z) / half;
                    for i in 0..outline.len() {
                        let side = outline[(i + 1) % outline.len()] - outline[i];
                        assert!(side.perp_dot(p - outline[i]) > 0., "{seed}: {p}");
                    }
                }
            }
            tools.insert(tool.pen.mechanism);
            checked += 1;
        }
    }
    assert!(checked > 980 && tools.len() == 3);
    assert_eq!(counts, BTreeSet::from([1, 2, 3, 4, 5]));
}

#[test]
fn cases_replay_on_the_desk_datum_and_dont_reinterpret_desk_cups() {
    for seed in 0..160 {
        let mut o = audit::fixture(ObjectKind::PenHolder, seed);
        let mut r = stream(seed, 12);
        for style in [Style::Box, Style::Tin, Style::Pouch] {
            o.size = style.size(&mut r);
            o.variant = style as u32;
            assert!(Case::sample(&o, VERSION - 1).is_none());
            let assembly = build_object(&o);
            let check = audit::check(&o, &assembly).unwrap();
            let (lo, hi) = assembly.bounds();
            assert!(lo.y.abs() < 1e-6 && hi.y <= o.size.y + 1e-6);
            assert!((lo.xz().abs().max(hi.xz()) - o.size.xz() * 0.5).max_element() < 1e-5);
            assert!(check.triangles <= 5_000 && check.batches <= 12);
            let replay = build_object(&o);
            for ((surface, label), g) in &assembly.parts {
                let same = &replay.parts[&(*surface, label.clone())];
                assert_eq!(same.positions, g.positions);
                assert_eq!(same.normals, g.normals);
                assert_eq!(same.indices, g.indices);
                assert_eq!(part_label(label), "stationery");
                if let Some(slot) = finish_slot(*surface, label) {
                    assert!(registered_finish(*surface, slot), "{surface:?} {slot}");
                }
            }
            o.variant = (seed % 3) as u32;
            assert!(Case::sample(&o, VERSION).is_none());
        }
    }
}
