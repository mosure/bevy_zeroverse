use super::*;

pub(super) fn centre(mesh: &HumanAssembly, h: &IndoorHuman) -> Option<Vec3> {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for (part, range) in &mesh.collar_wings {
        let g = &mesh.parts[part];
        for &i in &g.indices[range.clone()] {
            let p = Vec3::from_array(g.positions[i as usize]);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    lo.is_finite()
        .then(|| h.transform().transform_point((lo + hi) * 0.5))
}

pub(super) fn verify(sample: &crate::sample::Sample, people: [&IndoorHuman; 4]) {
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    for (h, view) in people.into_iter().zip(&sample.views) {
        let mesh = super::super::super::build(h);
        let colors = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let cut = h.appearance.as_ref().unwrap().garment.collar.unwrap();
        println!("COLLAR {} {cut:?}, {} wings", h.id, mesh.collar_wings.len());
        assert_eq!(
            mesh.collar_wings.len(),
            if cut.name() == "band" { 0 } else { 2 }
        );
        {
            let g = &mesh.parts[&HumanSurface::Detail];
            let projected = super::raster::surface_depth(g, h, view, 1);
            let mut expected = 0;
            let mut visible = 0;
            let mut blocked = 0;
            for (i, &d) in projected.iter().enumerate().filter(|(_, d)| d.is_finite()) {
                expected += 1;
                visible += usize::from(colors[i] == label && (depth[i][0] - d).abs() < 0.00012);
                blocked += usize::from(depth[i][0] < d - 0.005);
            }
            assert!(
                expected > 10
                    && visible * 10 >= expected * 9
                    && (visible + blocked) * 100 >= expected * 95,
                "buttons {} visible {visible}/{expected}, occluded {blocked}",
                h.id
            );
            println!(
                "BUTTON {} visible={visible}/{expected} occluded={blocked}",
                h.id
            );
        }
        for (part, range) in &mesh.collar_wings {
            let g = &mesh.parts[part];
            let projected = super::raster::indexed_depth(g, &g.indices[range.clone()], h, view, 1);
            let mut visible = 0;
            let mut expected = 0;
            let mut blocked = 0;
            for (i, &d) in projected.iter().enumerate() {
                if !d.is_finite() {
                    continue;
                }
                expected += 1;
                visible += usize::from(colors[i] == label && (depth[i][0] - d).abs() < 0.0005);
                blocked += usize::from(depth[i][0] < d - 0.005);
            }
            assert!(
                expected > 50
                    && visible * 4 > expected * 3
                    && (visible + blocked) * 100 >= 95 * expected,
                "wing {} visible {visible}/{expected}, occluded {blocked}",
                h.id
            );
            println!(
                "WING {} {part:?} tris={} visible={visible}/{expected} occluded={blocked}",
                h.id,
                range.len() / 3
            );
        }
    }
}
