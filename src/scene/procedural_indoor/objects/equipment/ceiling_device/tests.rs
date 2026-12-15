use super::*;
use crate::{render::semantic::SemanticLabel, scene::procedural_indoor::objects::audit};
use std::collections::BTreeSet;

#[test]
fn equipment_stock_has_bounded_geometry_one_label_and_bearing_contact() {
    let mut forms = BTreeSet::new();
    for kind in [ObjectKind::SecurityCamera, ObjectKind::WirelessAccessPoint] {
        for seed in 0..128 {
            let o = audit::fixture(kind, seed);
            let stock = Stock::sample(kind, seed);
            let mut a = Assembly::default();
            build(
                &mut a,
                &o,
                crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
            );
            audit::check(&o, &a).unwrap();
            forms.insert(stock.form as u32);
            let (_, hi) = o.bounds();
            let label = SemanticLabel::from_label(kind.class_name()).unwrap();
            let mut top = f32::NEG_INFINITY;
            let mut triangles = 0;
            for ((_, key), g) in a.parts {
                assert_eq!(
                    SemanticLabel::from_label(key.split('#').next().unwrap()),
                    Some(label.clone())
                );
                for p in g.positions.iter().copied().map(Vec3::from_array) {
                    assert!(
                        p.is_finite()
                            && p.y >= -0.0001
                            && p.y <= hi.y + 0.0001
                            && p.x.abs() <= o.size.x * 0.5 + 0.0001
                            && p.z.abs() <= o.size.z * 0.5 + 0.0001,
                        "{seed} {:?} {p} outside {}",
                        stock.form,
                        o.size
                    );
                    top = top.max(p.y);
                }
                assert!(g
                    .normals
                    .iter()
                    .all(|n| Vec3::from_array(*n).is_normalized()));
                triangles += g.indices.len() / 3;
            }
            assert!(
                (top - o.size.y).abs() < 0.00001 && (64..1300).contains(&triangles),
                "{seed} {:?}: {triangles}",
                stock.form
            );
        }
    }
    assert_eq!(forms.len(), 6);
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
