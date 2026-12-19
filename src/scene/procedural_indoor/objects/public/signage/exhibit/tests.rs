use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::BTreeSet;

#[test]
fn supports_stop_inside_the_board_and_leave_both_faces_clear() {
    let mut backs = BTreeSet::new();
    let mut shared_backs = BTreeSet::new();
    let mut foundations = BTreeSet::new();
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::ExhibitionPanel, seed);
        // The catalogue fixture pins finish 0. Free-standing panels use
        // their own stock unless a shared finish was explicitly supplied.
        o.finish_seed = None;
        match seed % 4 {
            0 => o.size = Vec3::new(0.90, 1.42, 0.70),
            1 => o.size = Vec3::new(2.35, 2.40, 0.38),
            _ => {}
        }
        let p = parameters(&o);
        let panel = Panel::fit(&o, &p);
        let mut a = Assembly::default();
        panel.support(&mut a, &o, &p, VERSION);
        backs.insert(Panel::backing(&o, VERSION));
        o.finish_seed = Some(103);
        shared_backs.insert(Panel::backing(&o, VERSION));
        assert_eq!(Panel::backing(&o, VERSION - 1), Surface::Plastic);
        foundations.insert(p.support);
        let (min, max) = a.bounds();
        assert!((min.y).abs() < 1e-5);
        assert!(max.y >= panel.bottom - 1e-5);
        for g in a.parts.values() {
            for &[x, y, z] in &g.positions {
                if y > panel.bottom + 1e-5 {
                    assert!(z.abs() < panel.thickness * 0.5, "{seed}: {p:?}");
                    assert!((x - panel.offset).abs() < panel.width * 0.5);
                }
            }
            if p.support == 4 {
                for triangle in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = triangle.map(|i| g.positions[i as usize][0] - panel.offset);
                    assert!(a * b > 0. && b * c > 0., "feet overlap at {seed}");
                }
            }
        }
    }
    assert_eq!(backs.len(), 5);
    assert_eq!(shared_backs.len(), 1);
    assert_eq!(foundations.len(), 5);
}

#[test]
fn pinups_and_larger_hangings_fit_either_side_with_separate_margins() {
    let mut single = 0;
    let mut mixed = 0;
    let mut grouped = 0;
    let mut open = 0;
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::ExhibitionPanel, seed);
        let p = parameters(&o);
        let panel = Panel::fit(&o, &p);
        let mut sizes = [0; 2];
        for (side, n) in sizes.iter_mut().enumerate() {
            let cut = o.seed.wrapping_add(side as u64 * 9103);
            let [l, r, b, t] = p.margins;
            let archived =
                Composition::scattered(cut, p.artwork_count, [l, b, 1. - l - r, 1. - b - t]);
            assert_eq!(archived, panel.layout(cut, &p, VERSION - 1));
            let plan = panel.layout(cut, &p, VERSION);
            assert_eq!(plan, panel.layout(cut, &p, VERSION));
            *n = plan.regions.len();
            assert!((1..=p.artwork_count).contains(n));
            let mut total = 0.;
            for (i, item) in plan.regions.iter().enumerate() {
                let [x, y, w, h] = item.bounds;
                assert!(
                    x >= l - 1e-6
                        && x + w <= 1. - r + 1e-6
                        && y >= b - 1e-6
                        && y + h <= 1. - t + 1e-6
                );
                assert!(w * panel.width > 0.08 && h * panel.height > 0.08);
                for other in &plan.regions[..i] {
                    let [u, v, c, d] = other.bounds;
                    assert!(
                        x + w < u || u + c < x || y + h < v || v + d < y,
                        "overlap on {seed} {side}"
                    );
                }
                total += w * h;
            }
            single += usize::from(*n == 1 && total > 0.45);
            grouped += usize::from(*n >= 2 && total > 0.40);
            open += usize::from(total < 0.28);
        }
        mixed += usize::from(sizes[0] != sizes[1]);
    }
    eprintln!("single {single}, grouped {grouped}, open {open}, differing faces {mixed}");
    assert!(single > 100 && grouped > 100 && open > 100 && mixed > 120);
}
