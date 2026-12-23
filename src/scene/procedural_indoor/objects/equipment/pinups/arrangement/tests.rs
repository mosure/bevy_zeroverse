use super::*;
use crate::scene::procedural_indoor::{
    materials::paper::notices::Posting as Form,
    objects::{audit, build_object_at_version},
};

#[test]
fn mixed_formats_keep_clear_of_the_frame_across_board_sizes_and_dividers() {
    let mut selected = [0; 4];
    let mut ordered = [0; 2];
    let mut sheets = [0; 2];
    let mut coverage = [0; 2];
    for seed in 0..640 {
        let mut o = audit::fixture(ObjectKind::NoticeBoard, seed);
        let mut r = stream(seed, 83003);
        o.size = Vec3::new(
            r.random_range(0.46..2.16),
            r.random_range(0.47..1.24),
            0.052,
        );
        let mut p = parameters(&o);
        if seed % 3 == 0 {
            p.board_divider_fraction = Some(r.random_range(0.34..0.66));
        }
        let style = Arrangement::for_board(&o, p.note_count, ARRANGEMENT_VERSION);
        let old = placements_at(&o, &p, ARRANGEMENT_VERSION - 1);
        let now = placements_at(&o, &p, ARRANGEMENT_VERSION);
        selected[style as usize] += 1;
        let frame = o.size.x.min(o.size.y) * p.board_frame_fraction;
        let lo = Vec2::new(-o.size.x * 0.5, 0.) + frame * 1.8;
        let hi = Vec2::new(o.size.x * 0.5, o.size.y) - frame * 1.8;
        assert_eq!(now.is_empty(), p.note_count == 0);
        assert!(now.len() <= p.note_count && now.len() <= MAX_POSTINGS);
        assert_eq!(
            serde_json::json!(&now),
            serde_json::json!(placements_at(&o, &p, ARRANGEMENT_VERSION))
        );
        if matches!(style, Arrangement::Empty | Arrangement::Loose) {
            assert_eq!(serde_json::json!(&old), serde_json::json!(&now));
        }
        for (i, notes) in [&old, &now].into_iter().enumerate() {
            let area: f32 = notes.iter().map(|s| s.size.element_product()).sum();
            assert!(area <= (hi - lo).element_product() * 0.68 + 1e-6);
            coverage[i] += usize::from(area > o.size.xy().element_product() * 0.25);
            sheets[i] += notes.len();
            let mut placed: Vec<Footprint> = Vec::new();
            let mut aligned = 0;
            for n in notes {
                let f = Footprint {
                    center: n.center,
                    half: rotated_half(n.size, n.yaw),
                    yaw: n.yaw,
                };
                assert!(f.inside(lo, hi, frame * 0.15 - 1e-6));
                assert!(placed.iter().all(|old| !old.overlaps(f, frame * 0.15)));
                assert!((0.58..1.71).contains(&(n.size.x / n.size.y)));
                assert!(n.size.min_element() >= 0.035 && n.size.max_element() <= 0.455);
                if let Some(u) = p.board_divider_fraction {
                    let x = (u - 0.5) * (o.size.x - frame * 2.);
                    assert!((f.center.x - x).abs() >= f.half.x + frame * 0.32);
                }
                if n.yaw.abs() < 0.05
                    && placed.iter().any(|b| {
                        b.yaw.abs() < 0.05
                            && ((b.center + b.half) - (f.center + f.half))
                                .abs()
                                .min_element()
                                < 0.010
                    })
                {
                    aligned += 1;
                }
                placed.push(f);
            }
            ordered[i] += usize::from(aligned >= 2);
        }
        let print = Form::for_board(&now, ARRANGEMENT_VERSION);
        assert_eq!(print.len(), now.len());
        assert!(print.iter().filter(|&&f| f == Form::MonthPlanner).count() <= 1);
        if seed < 96 {
            audit::check(&o, &build_object_at_version(&o, None, ARRANGEMENT_VERSION)).unwrap();
        }
    }
    eprintln!(
        "pinboard styles {selected:?} sheets {sheets:?} ordered {ordered:?} coverage {coverage:?}"
    );
    assert!(selected.into_iter().all(|n| n > 16));
    assert!(ordered[1] >= ordered[0] + 32);
    assert!(coverage[1] > coverage[0] + 24);
    assert!(sheets[1] * 10 <= sheets[0] * 13 && sheets[1] * 10 >= sheets[0] * 9);
}
