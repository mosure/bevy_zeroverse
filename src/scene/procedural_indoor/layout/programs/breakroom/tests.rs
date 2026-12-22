use super::*;
use crate::scene::procedural_indoor::{
    humans,
    objects::kitchen,
    validation::{validate_geometry, validate_layout},
};
use std::collections::BTreeSet;

fn refreshment(o: &IndoorObject) -> bool {
    matches!(
        o.kind,
        ObjectKind::CoffeeMaker
            | ObjectKind::Kettle
            | ObjectKind::DrinkDispenser
            | ObjectKind::Microwave
    )
}

#[test]
fn staff_rooms_mix_refreshment_and_seating_without_requiring_either() {
    let mut counts = BTreeSet::new();
    let mut stock = BTreeSet::new();
    let (mut combined, mut units, mut standing, mut seated, mut high, mut paired) =
        (0, 0, 0, 0, 0, 0);
    for seed in 7_531_961..7_532_041 {
        let generate = || {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Breakroom, 0.65, 0, 0.45)
                .unwrap()
        };
        let s = generate();
        validate_layout(&s).unwrap_or_else(|e| panic!("room {seed}: {e}"));
        let furniture = || s.objects.iter().filter(|o| !o.neighbor);
        let tables = || furniture().filter(|o| o.kind == ObjectKind::Table && s.is_dining_table(o));
        for t in tables() {
            let seats = || {
                furniture()
                    .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(t.id))
            };
            counts.insert(seats().count());
            high += usize::from(t.size.y >= 0.9 && seats().any(|c| matches!(c.variant, 6 | 7)));
            seated += seats()
                .filter(|c| s.humans.iter().any(|h| h.chair == Some(c.id)))
                .count();
        }
        combined += usize::from(tables().next().is_some() && furniture().any(refreshment));
        let mut counters =
            furniture().filter(|o| o.kind == ObjectKind::KitchenCounter && kitchen::staff_unit(o));
        let Some(counter) = counters.next() else {
            continue;
        };
        assert!(counters.next().is_none());
        units += 1;
        for device in furniture().filter(|o| o.support == Some(counter.id) && refreshment(o)) {
            stock.insert(device.kind as usize);
            assert!((device.position.y - counter.position.y - counter.size.y).abs() < 0.001);
        }
        let prep = s
            .humans
            .iter()
            .filter(|h| h.workstation == Some(counter.id))
            .count();
        assert!(prep <= 1);
        if prep > 0 {
            humans::validate(&s).unwrap();
            if standing == 0 {
                validate_geometry(&s).unwrap();
                assert_eq!(s, generate());
            }
            standing += prep;
        }
        for unit in furniture().filter(|o| kitchen::staff_unit(o)) {
            assert_eq!(counter.position.y, unit.position.y);
            let access = access::envelope(unit).unwrap();
            assert!(access.size.z >= unit.size.z + 0.75);
            for other in furniture().filter(|o| o.id != unit.id && o.solid && o.support.is_none()) {
                assert!(
                    !access::blocks(unit, other),
                    "blocked approach in {seed}: {unit:?}, {other:?}"
                );
            }
            if unit.kind == ObjectKind::KitchenSink {
                let (a, b) = kitchen::counter_top_bounds(unit);
                let (c, d) = kitchen::counter_top_bounds(counter);
                assert!(((b.y - a.y) - (d.y - c.y)).abs() < 1e-5);
                assert!((unit.size.y * 0.69 - counter.size.y).abs() < 1e-5);
                let gap = unit.position.distance(counter.position);
                // Door depth can displace the envelope centre on Z, so measure
                // the joint between the worktops along the wall itself.
                let dx = (unit.position - counter.position)
                    .dot(unit.transform().rotation * Vec3::X)
                    .abs();
                assert!(
                    (0.01..0.03).contains(&(dx - (unit.size.x + counter.size.x) * 0.5)),
                    "bad joint {seed}, {gap}"
                );
                paired += 1;
            }
        }
    }
    assert!((36..80).contains(&units) && (30..80).contains(&combined));
    assert_eq!(stock.len(), 4);
    assert!(counts.contains(&2) && counts.contains(&3) && counts.iter().any(|&c| c >= 5));
    assert!(paired > 5 && seated > 25 && high > 3 && standing > 1);
}

#[test]
fn a_tiny_bay_cannot_retrofit_a_previous_world() {
    let mut s = IndoorManifest::furnished_fixture(
        SOCIAL_SPACE_VERSION - 1,
        7_531_961,
        IndoorLayout::Breakroom,
        0.65,
        0.45,
    )
    .unwrap();
    assert!(!s.objects.iter().any(kitchen::staff_unit));
    let before = s.objects.clone();
    let mut zone = s.program.as_ref().unwrap().zones[0].clone();
    zone.min = Vec2::splat(-0.25);
    zone.max = Vec2::splat(0.25);
    zone.activity = IndoorLayout::Breakroom;
    s.fit_staff_pantry(&[zone]);
    assert_eq!(s.objects, before);
}
