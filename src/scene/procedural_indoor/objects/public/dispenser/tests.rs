use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object};
#[test]
fn dispenser_taps_trays_and_head_proportions_are_bounded_and_replayable() {
    let mut taps = std::collections::BTreeSet::new();
    let mut grilles = std::collections::BTreeSet::new();
    let mut heads = std::collections::BTreeSet::new();
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::DrinkDispenser, seed);
        o.size = super::super::dimensions(o.kind, seed);
        let p = parameters(&o);
        grilles.insert((p.grille_count, p.grille_crosswise));
        if p.construction == 3 {
            taps.insert(p.tap_count);
            heads.insert((
                (p.front * 100.) as u32,
                (p.bay_top * 100.) as u32,
                (p.body_width * 100.) as u32,
            ));
            assert!(p.label_center - p.label_height * 0.5 > 0.);
            assert!(p.label_center + p.label_height * 0.5 < 1.);
            assert!(p.bay_top < p.top_fraction + 0.04);
        }
        let a = build_object(&o);
        audit::check(&o, &a).unwrap_or_else(|e| panic!("{seed}: {e}"));
        let (lo, hi) = a.bounds();
        assert!(lo.y.abs() < 1e-6);
        assert!(hi.y <= o.size.y + 1e-6);
        assert!(a.parts.keys().all(|(_, l)| matches!(
            crate::scene::procedural_indoor::objects::part_label(l),
            "appliance" | "faucet"
        )));
        // Check the complete routed object. An old generic appliance
        // socket was added here even when the tank was not powered.
        let rear = -0.48 * o.size.z;
        for ((surface, key), mesh) in &a.parts {
            if *surface == Surface::Rubber && key.starts_with("appliance") {
                assert!(mesh.positions.iter().all(|v| v[2] >= rear - 1e-5));
            }
        }
        let inlet = a.parts.get(&(Surface::Ink, "appliance".into()));
        assert_eq!(inlet.is_some(), power_port(&o).is_some());
        if let Some(mesh) = inlet {
            assert!(mesh.positions.iter().any(|v| v[2] > rear));
            assert!(mesh.positions.iter().any(|v| v[2] < rear));
            assert!(mesh
                .positions
                .iter()
                .all(|v| v[1] <= o.size.y * p.base_fraction));
        }
        let replay = build_object(&o);
        for (key, g) in &a.parts {
            assert_eq!(g.positions, replay.parts[key].positions);
            assert_eq!(g.indices, replay.parts[key].indices);
        }
        o.finish_seed = Some(913);
        let alt = parameters(&o);
        let menu = service::menu(&o, &alt);
        o.finish_seed = Some(912);
        assert_eq!(menu, service::menu(&o, &parameters(&o)));
        assert_eq!(p.construction, alt.construction);
        assert_eq!(p.tap_count, alt.tap_count);
        assert_eq!(p.body_bottom, alt.body_bottom);
        assert_eq!(p.fill, alt.fill);
    }
    assert_eq!(taps.len(), 4);
    assert_eq!(grilles.len(), 16);
    assert!(heads.len() > 45);
}

#[test]
fn spouts_fit_a_cup_on_the_grille_and_keep_a_consistent_selection() {
    use crate::scene::procedural_indoor::materials::package_print::drinks;
    let mut arms = [0; 4];
    let mut minimum = f32::MAX;
    let mut legacy_short = 0;
    let mut selectors = std::collections::BTreeSet::new();
    for seed in 0..384 {
        let mut o = audit::fixture(ObjectKind::DrinkDispenser, seed);
        o.size = match seed % 4 {
            0 => Vec3::new(0.25, 0.37, 0.28),
            1 => Vec3::new(0.6, 0.37, 0.28),
            2 => Vec3::new(0.6, 0.73, 0.46),
            _ => super::super::dimensions(o.kind, seed),
        };
        let p = parameters(&o);
        let s = o.size;
        let clearance = |a: &Assembly| {
            a.parts
                .iter()
                .filter(|((_, k), _)| k == "faucet")
                .flat_map(|(_, g)| g.positions.iter().map(|v| v[1]))
                .fold(f32::MAX, f32::min)
                - p.base_fraction * s.y
                - service::GRILLE_TOP
        };
        let measure = |version| {
            let mut a = Assembly::default();
            build(&mut a, &o, version);
            a
        };
        let legacy = measure(VERSION - 1);
        assert!(!legacy.parts.keys().any(|(_, label)| label == drinks::LABEL));
        legacy_short += usize::from(clearance(&legacy) < 0.095);
        let a = measure(VERSION);
        audit::check(&o, &a).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let (lo, hi) = a.bounds();
        let limit = Vec3::new(0.5, 1., 0.5) * s;
        assert!(
            lo.abs().max(hi.abs()).cmple(limit + 0.0001).all(),
            "{seed} {s:?} {lo:?} {hi:?}"
        );
        let gap = clearance(&a);
        assert!(gap >= 0.10 && gap < s.y, "{seed}: {gap} m");
        minimum = minimum.min(gap);
        let deck_half = Vec2::new(s.x * p.tray_width, s.z * p.tray_depth) * 0.5;
        let z = p.spout() * s.z;
        assert!(
            (z - p.tray_center() * s.z).abs() + 0.029 <= deck_half.y,
            "{seed}"
        );
        let depth = if p.construction == 3 {
            s.z * (p.body_depth - 0.47)
        } else {
            0.72 * p.tank_radius * (s.x / p.tanks as f32).min(s.z) - 0.096 * s.z
        };
        assert!(
            z - depth > 0.04 && p.tray_center() * s.z - deck_half.y > depth,
            "{seed}: deck contacts the stand"
        );
        let choices = service::menu(&o, &p);
        let n = if p.construction == 3 {
            p.tap_count
        } else {
            p.tanks
        };
        arms[p.construction as usize] += 1;
        if p.tanks > 1 {
            let fill = p.fill_at(&o, 0, VERSION);
            assert!((0.10..p.shoulder).contains(&fill));
            assert!((1..p.tanks).any(|i| p.fill_at(&o, i, VERSION) != fill));
        }
        let signs = &a.parts[&(Surface::Plastic, drinks::LABEL.to_string())];
        let stride = signs.positions.len() / n;
        assert_eq!(stride * n, signs.positions.len());
        for (i, &drink) in choices.iter().take(n).enumerate() {
            assert!(!choices[..i].contains(&drink));
            let x = if p.construction == 3 {
                s.x * p.body_width * p.tap_span
            } else {
                s.x
            } * ((i as f32 + 0.5) / n as f32 - 0.5);
            assert!(x.abs() + 0.032 <= deck_half.x, "{seed}: outside the grate");
            let at = i * stride;
            let uv = drink.chart();
            assert_eq!(signs.uvs[at], uv[0]);
            assert_eq!(signs.uvs[at + stride - 2], uv[2]);
            let x0 = signs.positions[at][0];
            let x1 = signs.positions[at + stride - 2][0];
            assert!(x0 < x && x < x1 && ((x0 + x1) * 0.5 - x).abs() < 0.0001);
            assert!(signs.positions[at][1] < signs.positions[at + stride - 2][1]);
            selectors.insert(drink as u8);
            if p.construction < 2 {
                let (surface, key) = drink
                    .juice()
                    .map_or((Surface::Liquid, o.kind.class_name().to_string()), |slot| {
                        (Surface::Drink, format!("appliance#finish{slot}"))
                    });
                let liquid = &a.parts[&(surface, key)];
                let r = p.tank_radius * (s.x / n as f32).min(s.z);
                let h = s.y * (p.top_fraction - p.body_bottom);
                for pos in &liquid.positions {
                    let rel = Vec3::from(*pos) - Vec3::new(x, s.y * p.body_bottom, -s.z * 0.096);
                    assert!(rel.xz().length() <= r - 0.0029);
                    let inner = 0.004 + (h * 0.08 - 0.004) * rel.xz().length() / (r - 0.0015);
                    assert!(rel.y > inner && rel.y < h * p.shoulder);
                }
            }
        }
    }
    assert!(arms.into_iter().all(|n| n >= 60));
    assert_eq!(selectors.len(), 12);
    assert!(legacy_short > 40);
    eprintln!("dispenser families {arms:?}, former gaps below 95 mm {legacy_short}, minimum now {minimum} m");
}
