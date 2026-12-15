use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object, part_label};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn extinguisher_meshes_keep_the_wall_contact_and_have_one_printed_outer_skin() {
    let mut combinations = std::collections::BTreeSet::new();
    let mut height = [f32::INFINITY, 0_f32];
    let mut triangle_range = [usize::MAX, 0];
    for seed in 0..192 {
        let o = audit::fixture(ObjectKind::FireExtinguisher, seed);
        let stock = Stock::of(&o);
        combinations.insert((
            stock.has_hose,
            stock.has_gauge,
            stock.hose_side > 0.,
            stock.brushed_shell,
        ));
        let assembly = build_object(&o);
        let checked = audit::check(&o, &assembly).unwrap();
        let (lo, hi) = assembly.bounds();
        assert!((lo.z + o.size.z * 0.5).abs() < 1e-5 && lo.y.abs() < 1e-5);
        assert!(hi.y > o.size.y * 0.97 && hi.y <= o.size.y);
        assert!(o.size.y > 0.27 && o.size.y < 0.69 && assembly.parts.len() <= 6);
        let label = &assembly.parts[&(Surface::PrintedPaper, PRINT.into())];
        assert_eq!(
            label.indices.len() / 3,
            stock.label_half_panels as usize * 4
        );
        assert!(label.uvs.iter().flatten().all(|v| (0.0..=1.).contains(v)));
        assert!(assembly
            .parts
            .keys()
            .all(|(_, key)| SemanticLabel::from_label(part_label(key))
                == Some(SemanticLabel::FireExtinguisher)));
        // A front ray through a printed facet must hit just that facet before
        // the back wall of the cylinder, even at an oblique angle.
        for chunk in label.indices.as_chunks::<6>().0 {
            let tri = [chunk[0], chunk[1], chunk[2]]
                .map(|i| Vec3::from_array(label.positions[i as usize]));
            let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
            let origin = (tri[0] + tri[1] + tri[2]) / 3. + normal * 0.010;
            let hits = assembly
                .parts
                .iter()
                .flat_map(|((_, key), g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(move |tri| {
                        let t = crate::scene::procedural_indoor::envelope::ray_triangle(
                            origin,
                            -normal,
                            tri.map(|i| Vec3::from_array(g.positions[i as usize])),
                        )?;
                        (t < 0.013).then_some(key.as_str())
                    })
                })
                .collect::<Vec<_>>();
            assert_eq!(
                hits,
                [PRINT],
                "duplicate or hidden front surface for seed {seed}"
            );
        }
        height = [height[0].min(o.size.y), height[1].max(o.size.y)];
        triangle_range = [
            triangle_range[0].min(checked.triangles),
            triangle_range[1].max(checked.triangles),
        ];
    }
    assert!(combinations.len() >= 12 && height[1] - height[0] > 0.32);
    eprintln!("extinguisher mesh samples=192 height_m={height:?} triangles={triangle_range:?} hardware_combinations={}",combinations.len());
}
