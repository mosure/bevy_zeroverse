use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn fixture() -> (IndoorManifest, CeilingModule) {
    let (mut scene, mut m) =
        crate::scene::procedural_indoor::architecture::ceiling::tests::installed_module_fixture();
    scene.generator_version = crate::scene::procedural_indoor::layout::GENERATOR_VERSION;
    m.detail = Some(CeilingDetail {
        finish: 3,
        shape: CeilingShape::Panel {
            camber: 0.54,
            taper: 0.72,
            phase: 2.1,
        },
    });
    (scene, m)
}

#[test]
fn cuts_replay_by_room_product_and_preserve_archived_installations() {
    let (mut scene, mut module) = fixture();
    for system in [
        CeilingSystem::AcousticCloud,
        CeilingSystem::Baffles,
        CeilingSystem::TimberSlats,
    ] {
        module.system = system;
        let mut families = BTreeSet::new();
        let mut spacing = BTreeSet::new();
        let mut ends = BTreeSet::new();
        let mut straight = 0;
        for seed in 0..512 {
            scene.seed = seed;
            let cut = module.panel_cut(&scene).unwrap();
            module.seed = seed ^ 0x263020;
            module.center.x = seed as f32 * 0.013;
            assert_eq!(Some(cut), module.panel_cut(&scene));
            match cut {
                PanelCut::Cloud { outline, .. } => {
                    families.insert(outline as u8);
                }
                PanelCut::Blades {
                    edge,
                    pair_offset,
                    end_setback,
                    ..
                } => {
                    families.insert(edge as u8);
                    spacing.insert(pair_offset > 0.);
                    ends.insert(end_setback > 0.);
                    straight += usize::from(edge == BladeEdge::Straight);
                }
            }
        }
        assert_eq!(families.len(), 4);
        if system != CeilingSystem::AcousticCloud {
            assert_eq!((spacing.len(), ends.len()), (2, 2));
            // Both materials include curved stock, with straight cuts more usual in timber.
            assert!(if system == CeilingSystem::TimberSlats {
                straight > 256
            } else {
                straight < 240
            });
        }
    }
    scene.generator_version = 444;
    assert_eq!(module.panel_cut(&scene), None);
    let frame = Frame::new(&module, 3);
    let mut archive = Assembly::default();
    let mut expected = Assembly::default();
    let anchors = build(Some(&mut archive), &scene, &frame, 0.54, 0.72, 2.1);
    legacy::draw(&mut expected, &frame, 0.54, 0.72, 2.1);
    let fabric = (Surface::Wood, frame.label.clone());
    assert_eq!(
        archive.parts[&fabric].positions,
        expected.parts[&fabric].positions
    );
    assert_eq!(
        archive.parts[&fabric].indices,
        expected.parts[&fabric].indices
    );
    assert_eq!(archive.parts[&fabric].uvs, expected.parts[&fabric].uvs);
    scene.generator_version = 445;
    assert_eq!(anchors, build(None, &scene, &frame, 0.54, 0.72, 2.1));
}

// Weld only in this audit. Render vertices have intentional normal and UV seams.
fn check_solid(g: &Geometry, f: &Frame) {
    let mut edges = BTreeMap::new();
    for tri in g.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]));
        let normal = (b - a).cross(c - a);
        for &i in tri {
            let p = Vec3::from(g.positions[i as usize]);
            let n = Vec3::from(g.normals[i as usize]);
            assert!(
                p.x.abs() <= f.length * 0.5
                    && p.z.abs() <= f.width * 0.5
                    && (0. ..=f.height).contains(&p.y)
            );
            assert!(normal.dot(n) > 1e-11 && (n.length_squared() - 1.).abs() < 1e-5);
        }
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let position = |k: usize| Vec3::from(g.positions[tri[k] as usize]);
            let uv = |k: usize| Vec2::from(g.uvs[tri[k] as usize]);
            assert!((uv(i).distance(uv(j)) - position(i).distance(position(j))).abs() < 1e-5);
            let p = position(i).to_array().map(f32::to_bits);
            let q = position(j).to_array().map(f32::to_bits);
            let e = edges.entry((p.min(q), p.max(q))).or_insert((0, 0));
            e.0 += 1;
            e.1 += if p < q { 1 } else { -1 };
        }
    }
    assert!(!edges.is_empty() && edges.values().all(|&v| v == (2, 0)));
}

#[test]
fn panels_are_closed_metric_solids_and_every_blade_bears_on_both_carriers() {
    let (room, mut m) = fixture();
    m.system = CeilingSystem::Baffles;
    for size in [
        Vec3::new(0.40, 0.10, 0.08),
        Vec3::new(0.79, 0.17, 3.4),
        Vec3::new(6., 0.90, 4.8),
    ] {
        m.size = size;
        m.pitch_m = 0.14;
        let f = Frame::new(&m, 3);
        let top = f.height * 0.77;
        for outline in [
            CloudOutline::Rectangle,
            CloudOutline::ClippedCorners,
            CloudOutline::RoundedCorners,
            CloudOutline::Oval,
        ] {
            let mut g = Geometry::default();
            let rail = clouds::draw(&mut g, &f, top, outline, 0.429);
            assert!(rail * 0.5 >= HANGER_Z * f.width + 0.0025 && rail <= f.width);
            check_solid(&g, &f);
        }
        let mut assembly = Assembly::default();
        let anchors = build(Some(&mut assembly), &room, &f, 0.99, 0.51, 2.23);
        assert_eq!(anchors, build(None, &room, &f, 0.99, 0.51, 2.23));
        let carriers = &assembly.parts[&(Surface::Metal, f.label.clone())];
        for edge in [
            BladeEdge::Straight,
            BladeEdge::Raked,
            BladeEdge::Faceted,
            BladeEdge::Undulating,
        ] {
            let mut g = Geometry::default();
            blades::Bank::new(&f, edge, 0.209, 0.129, 0.69).draw(&mut g, top, 0.99, 0.51, 2.23);
            check_solid(&g, &f);
            // At each carrier, intersect the actual top-surface triangles. Each
            // disjoint interval is a solid blade top with nonzero bearing width.
            for x in [-0.32 * f.length, 0.32 * f.length] {
                let mut rail_lo = Vec3::splat(f32::INFINITY);
                let mut rail_hi = Vec3::splat(f32::NEG_INFINITY);
                for p in carriers.positions.iter().copied().map(Vec3::from) {
                    if (p.x - x).abs() <= CARRIER_WIDTH_M {
                        rail_lo = rail_lo.min(p);
                        rail_hi = rail_hi.max(p);
                    }
                }
                assert!(rail_lo.y <= top && rail_hi.y > top);
                for p in anchors.iter().filter(|p| p.x == x) {
                    assert!(p.cmpge(rail_lo).all() && p.cmple(rail_hi).all());
                }
                let mut intervals = BTreeSet::new();
                for t in g.indices.as_chunks::<3>().0 {
                    let pts = t.map(|i| Vec3::from(g.positions[i as usize]));
                    if pts.iter().all(|p| p.y == top)
                        && pts.iter().any(|p| p.x <= x)
                        && pts.iter().any(|p| p.x >= x)
                    {
                        let uv = t.map(|i| Vec2::from(g.uvs[i as usize]));
                        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                            if pts[i].z == pts[j].z {
                                assert_eq!(uv[i].x, uv[j].x);
                                assert!(((uv[i].y - uv[j].y) - (pts[i].x - pts[j].x)).abs() < 5e-6);
                            }
                        }
                        let lo = pts.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
                        let hi = pts.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
                        assert!(lo.max(rail_lo.z) < hi.min(rail_hi.z));
                        intervals.insert((lo.to_bits(), hi.to_bits()));
                    }
                }
                let mut spans = intervals
                    .iter()
                    .map(|&(lo, hi)| (f32::from_bits(lo), f32::from_bits(hi)))
                    .collect::<Vec<_>>();
                spans.sort_by(|a, b| a.0.total_cmp(&b.0));
                assert!(spans.windows(2).all(|pair| pair[0].1 < pair[1].0));
                assert_eq!(
                    intervals.len(),
                    (f.width / m.pitch_m).round().clamp(2., 28.) as usize
                );
            }
        }
    }
}
