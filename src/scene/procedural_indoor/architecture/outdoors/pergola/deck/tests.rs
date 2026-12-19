use super::*;
use crate::scene::procedural_indoor::{
    architecture::outdoors::qualification::check, layout::IndoorLayout,
};

#[test]
fn courtyard_pergolas_fit_shaded_meals_seating_and_planted_retreats() {
    let mut scene =
        IndoorManifest::generate_with_humans(803, IndoorLayout::Courtyard, 0.65, 0, 0.).unwrap();
    let mut types = [[0; 4]; 2];
    let mut pots = [0; 5];
    let mut peak = 0;
    for seed in 0..384 {
        let parcel = super::super::tests::site(seed);
        let roof = Program::sample(&parcel);
        let frame = ground::Frame::new(parcel.center, parcel.yaw);
        let free = roof.free_bay(&parcel).size * 0.5;
        scene.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(roof.deck(&parcel, &scene).is_none());
        scene.generator_version = OPEN_EDGE_VERSION;
        let deck = roof.deck(&parcel, &scene).unwrap();
        assert_eq!(deck.plants, roof.deck(&parcel, &scene).unwrap().plants);
        pots[deck.plants.len()] += 1;
        let mut mesh = Assembly::default();
        deck.build(&mut mesh, &parcel, &scene);
        peak = peak.max(check(&mesh));
        let has = |name| {
            mesh.parts
                .keys()
                .any(|(_, k)| k.split('#').next() == Some(name))
        };
        let kind = if deck.dining.is_some() {
            assert!(has("table") && !has("plant") && !has("other_structure"));
            assert_ne!(has("bench"), has("chair"));
            if has("bench") {
                2
            } else {
                3
            }
        } else {
            assert!(has("plant") && !has("table") && !has("chair"));
            usize::from(has("bench"))
        };
        types[usize::from(roof.screen.is_some())][kind] += 1;
        let mut bottom = f32::INFINITY;
        for p in mesh.parts.values().flat_map(|g| &g.positions) {
            let v = Vec3::from(*p);
            let xz = frame.local(v.xz());
            assert!(
                xz.abs().cmple(free).all() && v.y <= roof.headroom(),
                "seed {seed} use {kind}, {v:?}, {xz:?} outside {free:?}"
            );
            bottom = bottom.min(v.y);
        }
        assert!(
            (bottom - ground::PATIO).abs() <= 0.002,
            "seed {seed} {kind} floor {bottom}"
        );
        for (i, a) in deck.plants.iter().enumerate() {
            let local_bounds = |o: &IndoorObject| {
                let (s, c) = (o.yaw - parcel.yaw).sin_cos();
                Rect::from_center_size(
                    frame.local(o.position.xz()),
                    o.size.xz() * c.abs() + o.size.zx() * s.abs(),
                )
            };
            let reserve = local_bounds(a);
            for b in &deck.plants[..i] {
                assert!(reserve.intersect(local_bounds(b)).is_empty());
            }
        }
    }
    eprintln!("384 courtyard pergolas [garden, bench, picnic, café] bare and screened {types:?}, pot counts {pots:?}, max furnishing triangles {peak}");
    assert!(types.iter().flatten().all(|n| *n >= 6));
    assert!(pots.iter().all(|n| *n >= 6));
}
