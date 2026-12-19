use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    materials::{art, finish_slot, variants},
    objects::part_label,
};
use std::collections::BTreeSet;

#[test]
fn murals_rechart_only_the_inner_plaster_and_preserve_every_surface_triangle() {
    let mut layouts = BTreeSet::new();
    let mut charts = 0;
    let mut apertures = 0;
    let mut dados = 0;
    let mut slopes = 0;
    for seed in 317160..317352 {
        let mut s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
        let Some(m) = Mural::sample(&s) else { continue };
        assert_eq!(Mural::sample(&s), Some(m));
        layouts.insert(format!("{:?}", s.layout));
        let e = s.envelope.as_ref().unwrap();
        let w = e.walls.iter().find(|w| w.edge == m.edge).unwrap();
        let holes = w.facade.as_ref().map_or(&[][..], |f| f.openings.as_slice());
        assert!(w.open_frontage.is_none());
        let tf = e.wall_transform(m.edge);
        let inward = tf.rotation * Vec3::Z;
        let mut before = Assembly::default();
        let mut after = Assembly::default();
        wall(&mut before, &s, m.edge, holes, None, Surface::Paint);
        finish_wall(&mut after, &s, m.edge, holes, None, Surface::Paint, Some(m));
        let triangles = |assembly: &Assembly| {
            let mut faces = Vec::new();
            for g in assembly.parts.values() {
                for t in g.indices.as_chunks::<3>().0 {
                    faces.push(t.map(|i| {
                        (
                            g.positions[i as usize].map(f32::to_bits),
                            g.normals[i as usize].map(f32::to_bits),
                        )
                    }));
                }
            }
            faces.sort_unstable();
            faces
        };
        assert_eq!(triangles(&before), triangles(&after));
        let ((surface, label), g) = after
            .parts
            .iter()
            .find(|((surface, _), _)| *surface == Surface::Art)
            .unwrap();
        assert_eq!(part_label(label), "wall");
        assert_eq!(finish_slot(*surface, label), Some(m.slot));
        assert!(!g.positions.is_empty());
        for ((p, n), uv) in g.positions.iter().zip(&g.normals).zip(&g.uvs) {
            let local = tf.rotation.inverse() * (Vec3::from_array(*p) - tf.translation);
            assert!(local.z.abs() < 0.00003 && inward.dot(Vec3::from_array(*n)) > 0.9999);
            assert!((uv[0] - 0.5 - local.x / m.width).abs() < 1e-5);
            assert!((uv[1] - (m.top - local.y) / (m.top - m.bottom)).abs() < 1e-5);
            assert!(
                uv.iter().all(|v| (-0.0001..1.0001).contains(v)),
                "{seed} {uv:?} {m:?}"
            );
        }
        assert_eq!(
            art::sheets::formats(&s)[m.slot],
            art::sheets::Format::Plaster(m.aspect())
        );
        assert!(s
            .objects
            .iter()
            .filter(|o| o.kind == crate::scene::procedural_indoor::objects::ObjectKind::WallArt)
            .all(|o| {
                let mesh = crate::scene::procedural_indoor::objects::build_manifest_object(&s, o);
                !mesh
                    .parts
                    .keys()
                    .any(|(k, name)| *k == Surface::Art && finish_slot(*k, name) == Some(m.slot))
            }));
        let ink = variants::content_seed(s.material_seed(), *surface, m.slot);
        assert_eq!(art::parameters(ink).finish.varnish, 0.);
        apertures += usize::from(!holes.is_empty());
        dados += usize::from(m.bottom > 0.);
        slopes += usize::from(e.ceiling_drop.length() > 0.01);
        charts += 1;
        s.generator_version = 497;
        assert_eq!(Mural::sample(&s), None);
    }
    eprintln!("{charts} murals in {} room profiles, {apertures} with openings, {slopes} slopes, {dados} linings",layouts.len());
    assert!((14..66).contains(&charts) && layouts.len() > 8);
    assert!(apertures > 0 && slopes > 0 && dados > 0);
}
