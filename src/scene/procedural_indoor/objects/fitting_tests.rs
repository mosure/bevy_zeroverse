//! Hold size, finish and placement fixed when comparing construction. A
//! different material, mesh density or triangle order cannot earn diversity.
use super::*;
use std::collections::BTreeSet;
use ObjectKind::{Headphones, Stapler, WeightBench};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn fitted_products_replay_and_change_visible_surfaces_inside_fixed_reservations() {
    for (kind, size, previous) in [
        (Headphones, [0.20, 0.21, 0.12], 1800),
        (Headphones, [0.20, 0.08, 0.22], 1800),
        (Stapler, [0.045, 0.05, 0.14], 852),
        (WeightBench, [0.57, 0.44, 1.4], 1456),
        (WeightBench, [0.57, 1.05, 1.4], 1456),
    ] {
        let mut shapes = Vec::new();
        let mut counts = BTreeSet::new();
        for seed in 0..48 {
            let mut o = audit::fixture(kind, seed);
            o.size = Vec3::from_array(size);
            o.finish_seed = Some(17);
            let mesh = build_object(&o);
            let report = audit::check(&o, &mesh).unwrap();
            assert!(report.min_y_m.abs() < 1e-5 && report.max_envelope_overrun_m < 1e-5);
            assert!(report.triangles <= 2400 && report.batches <= 5);
            counts.insert(report.triangles);
            shapes.push(audit::descriptor(&o, &mesh));
            if seed < 4 {
                let old = build_object_at_version(&o, None, 464);
                assert_eq!(audit::check(&o, &old).unwrap().triangles, previous);
                assert!(
                    audit::distance(&audit::descriptor(&o, &old), shapes.last().unwrap()) > 0.005
                );
                let repeat = build_object_at_version(&o, None, 465);
                for (key, g) in mesh.parts {
                    let again = &repeat.parts[&key];
                    assert_eq!(g.positions, again.positions);
                    assert_eq!(g.normals, again.normals);
                    assert_eq!(g.uvs, again.uvs);
                    assert_eq!(g.indices, again.indices);
                }
            }
        }
        let distinct = audit::representatives(&shapes, 0.015).len();
        eprintln!(
            "{kind:?} {size:?} {} distinct of 48, triangles {counts:?}",
            distinct
        );
        assert!(distinct >= 40, "{kind:?} {size:?} {distinct}");
    }
}

mod electronics;
