use super::*;
use crate::scene::procedural_indoor::{
    materials, objects,
    validation::{validate_geometry, validate_layout},
};
use std::collections::BTreeSet;

#[test]
fn courtyard_lounge_sets_keep_a_free_end_real_foot_room_and_an_independent_capacity() {
    let mut fabrics = BTreeSet::new();
    let (mut groups, mut end_seats, mut three, mut shared) = (0, 0, 0, 0);
    let mut histogram = [0; 3];
    let mut peak = 0;
    for seed in 0..256 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        validate_layout(&scene).unwrap_or_else(|e| panic!("courtyard {seed}: {e}"));
        let p = &scene.functional_programs()[0];
        assert_eq!(p.realized_capacity(&scene.objects), p.accepted_capacity);
        assert!(p.accepted_capacity <= p.requested_capacity);
        histogram[match p.accepted_capacity {
            0..=3 => 0,
            4..=5 => 1,
            _ => 2,
        }] += 1;
        let mut tables = 0;
        for table in scene.objects.iter().filter(|o| garden::low_table(o)) {
            if groups < 4 {
                validate_geometry(&scene).unwrap();
                let mut invalid = scene.clone();
                invalid.assembly_diagnostics.programs[0].reservations.pop();
                assert!(validate_layout(&invalid).is_err());
                let mut invalid = scene.clone();
                let bank = invalid
                    .objects
                    .iter_mut()
                    .find(|b| b.interaction_target == Some(table.id) && b.variant == bench::CLUB)
                    .unwrap();
                bank.interaction_target = None;
                assert!(validate_layout(&invalid).is_err());
            }
            groups += 1;
            tables += 1;
            let mut count = 0;
            let mut end = false;
            for bank in scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Bench && o.interaction_target == Some(table.id))
            {
                count += 1;
                assert!(bench::terrace::paired(bank, table));
                let towards =
                    bank.transform().rotation.inverse() * (table.position - bank.position);
                assert!(towards.z > bank.size.z * 0.5 + 0.38);
                end |= (bank.yaw - table.yaw).cos().abs() < 0.5;
                let seat = objects::build_manifest_object(&scene, bank);
                let mut low = f32::INFINITY;
                let mut triangles = 0;
                for ((surface, name), g) in seat.parts {
                    triangles += g.indices.len() / 3;
                    if surface == crate::scene::procedural_indoor::materials::Surface::FabricAlt {
                        let slot = materials::finish_slot(surface, &name).unwrap();
                        assert!(materials::registered_finish(surface, slot));
                        fabrics.insert(slot);
                    }
                    for v in g.positions {
                        let v = Vec3::from(v);
                        assert!(
                            v.xz().abs().cmple(bank.size.xz() * 0.5 + 0.001).all()
                                && v.y < bank.size.y + 0.001,
                            "seed {seed}, bank {} {:?} point {v:?}",
                            bank.id,
                            bank.size
                        );
                        low = low.min(v.y);
                    }
                }
                assert!(low.abs() < 0.001);
                peak = peak.max(triangles);
            }
            assert!((2..=3).contains(&count));
            end_seats += usize::from(end);
            three += usize::from(count == 3);
        }
        shared += usize::from(
            tables > 0
                && scene
                    .objects
                    .iter()
                    .any(|o| o.kind == ObjectKind::Table && !o.neighbor),
        );
    }
    eprintln!("256 courtyard seat counts [<=3,4–5,6+] {histogram:?}, {groups} lounges, {three} triples, {end_seats} end seats, {shared} with dining, {} fabrics, {peak} peak triangles per bank",fabrics.len());
    assert!(histogram.into_iter().all(|n| n >= 25));
    assert!(groups > 40 && three > 3 && end_seats > 10 && groups - end_seats > 8 && shared > 8);
    assert!(fabrics.len() >= 6 && peak < 6000);
}
