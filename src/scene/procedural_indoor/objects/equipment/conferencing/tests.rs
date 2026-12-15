use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{audit, build_object, part_label},
};
use std::collections::BTreeSet;

#[test]
fn meeting_products_have_supported_meshes_visible_optics_and_grilles() {
    let mut heads = BTreeSet::new();
    let mut arrays = BTreeSet::new();
    let mut peak = 0;
    for seed in 0..96 {
        for kind in [
            ObjectKind::ConferenceCamera,
            ObjectKind::TableMicrophoneArray,
            ObjectKind::CeilingMicrophoneArray,
        ] {
            let o = audit::fixture(kind, seed);
            let a = build_object(&o);
            let check = audit::check(&o, &a).unwrap();
            peak = peak.max(check.triangles);
            assert!(check.triangles < 1600 && a.parts.len() <= 4);
            assert!(a
                .parts
                .keys()
                .all(|(_, name)| part_label(name) == kind.class_name()));
            let (lo, hi) = a.bounds();
            let mut gaze = Vec3::Y;
            let (point, finish) = if kind == ObjectKind::ConferenceCamera {
                let head = Head::fit(&o);
                heads.insert((head.form as u8, o.variant));
                gaze = head.forward();
                assert!(lo.y.abs() < 0.0002);
                if o.variant == WALL {
                    assert!((lo.z + o.size.z * 0.5).abs() < 0.0001);
                }
                (
                    head.lens(&o),
                    format!("conference_camera#finish{}", LidStock::Lens.slot()),
                )
            } else {
                let p = Array::fit(&o);
                arrays.insert((kind as usize, p.form as u8, p.facing, p.grille_slot));
                assert!(lo.y.abs() < 0.0002 && (hi.y - o.size.y).abs() < 0.0002);
                let face = if kind == ObjectKind::CeilingMicrophoneArray {
                    gaze = -gaze;
                    0.
                } else {
                    o.size.y - (o.size.y * 0.075).min(0.0028)
                };
                (
                    Vec3::new(o.size.x * 0.08, face, o.size.z * 0.031),
                    format!("microphone_array#finish{}#uv_local", p.grille_slot),
                )
            };
            let delta = 0.05;
            let eye = point + gaze * delta;
            let (distance, label) = a
                .parts
                .iter()
                .flat_map(|((_, label), g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                        let xyz = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                        ray_triangle(eye, -gaze, xyz).map(|d| (d, label))
                    })
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            assert_eq!(label, &finish, "{kind:?} seed {seed}");
            assert!((distance - delta).abs() < 0.0003);
        }
    }
    assert_eq!(heads.len(), 6);
    assert!(arrays.len() >= 42, "realized array lots {}", arrays.len());
    eprintln!("288 meeting product meshes, {} array form/mount/facing/finish combinations, {} head/mount combinations, peak {peak} triangles",arrays.len(),heads.len());
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
