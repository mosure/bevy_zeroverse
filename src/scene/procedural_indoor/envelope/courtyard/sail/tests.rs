use super::*;
use crate::scene::procedural_indoor::{
    materials,
    validation::{validate_geometry, validate_layout},
};

#[test]
fn courtyard_sails_land_on_slabs_avoid_trees_and_meter_the_cut_cloth() {
    let mut sites = 0;
    let mut area = 0.;
    let mut sides = [0; 4];
    let mut example = vec![];
    let mut peak = 0;
    let mut together = 0;
    for seed in 0..384 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let Some(sail) = Sail::for_scene(&s) else {
            continue;
        };
        let size = s.room_size;
        let roof = s.envelope.as_ref().unwrap().courtyard.unwrap();
        let open = roof.open_edges(size).into_iter().filter(|&v| v).count();
        sides[open] += 1;
        let mut a = Assembly::default();
        sail.build(&mut a);
        let mut count = 0;
        for ((surface, key), g) in &a.parts {
            let slot = materials::finish_slot(*surface, key).unwrap();
            assert!(materials::registered_finish(*surface, slot));
            for (&v, &n) in g.positions.iter().zip(&g.normals) {
                let p = Vec3::from(v);
                assert!(p.y > size.y && p.xz().abs().cmplt(size.xz() * 0.5).all());
                if *surface == Surface::FabricAlt {
                    assert!(roof.contains(p.xz()) && p.y >= size.y + TOP_CLEARANCE - 1e-5);
                }
                assert!((Vec3::from(n).length() - 1.).abs() < 0.0001);
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let n = (b - a).cross(c - a);
                assert!(n.length_squared() > 1e-15, "seed {seed} degenerate {tri:?}");
                let smooth: Vec3 = tri.iter().map(|&i| Vec3::from(g.normals[i as usize])).sum();
                assert!(n.dot(smooth) > 0.);
                count += 1;
            }
        }
        peak = peak.max(count);
        for post in sail.masts {
            for corner in corners(post.xz() - FOOT, post.xz() + FOOT) {
                assert!(!roof.contains(corner));
            }
        }
        let footprint = sail.masts.map(|p| p.xz());
        for o in s.objects.iter().filter(|o| !o.neighbor) {
            let (lo, hi) = o.bounds();
            if hi.y >= size.y {
                together += 1;
                assert!(polygon::clip_box(&footprint, lo.xz() - 0.08, hi.xz() + 0.08).is_empty());
            }
        }
        let net = roof.daylight_factors(size, Vec3::Y, Some(&Overhead::Sail(sail)));
        let vacant = roof.daylight_factors(size, Vec3::Y, None);
        let projected = (vacant.y - net.y) * size.x * size.z;
        let underside = a
            .parts
            .iter()
            .filter(|((s, _), _)| *s == Surface::FabricAlt)
            .flat_map(|(_, g)| {
                g.indices.as_chunks::<3>().0.iter().map(move |t| {
                    let [a, b, c] = t.map(|i| Vec3::from(g.positions[i as usize]));
                    ((c - a).cross(b - a).y * 0.5).max(0.)
                })
            })
            .sum::<f32>();
        assert!(
            net.x < vacant.x && net.y > 0. && (projected - underside).abs() < 0.0001,
            "seed {seed}, daylight {vacant:?} -> {net:?}, projected {projected} vs cloth {underside}"
        );
        assert!((sail.plan_area() - underside).abs() < 0.0001);
        if example.len() < 5 {
            let rig =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 3, 0.)
                    .unwrap();
            validate_layout(&rig).unwrap();
            validate_geometry(&rig).unwrap();
            let repeat = Sail::for_scene(&rig).unwrap();
            assert_eq!(repeat.tips, sail.tips);
            assert_eq!(repeat.masts, sail.masts);
            example.push(seed);
        }
        let mut old = s;
        old.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(Sail::for_scene(&old).is_none());
        sites += 1;
        area += projected;
    }
    eprintln!("courtyard sail sites {sites}/384 open sides {sides:?}, with tall trees {together}, average plan {:.1} m², peak {peak} triangles, examples {example:?}",area/sites as f32);
    assert!(
        (35..145).contains(&sites) && sides[0] > 10 && sides[1] + sides[2] > 10 && together > 0
    );
    assert!(peak < 1200);
}
