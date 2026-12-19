use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::ObjectKind, objects::audit};

// The shoot base is inside a parent if the emitted skin encloses it in
// each horizontal direction. Also account for a very small parent pad.
fn encloses(mesh: &Geometry, p: Vec3) -> bool {
    [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z].into_iter().all(|d| {
        mesh.indices.as_chunks::<3>().0.iter().any(|&t| {
            let v = t.map(|j| Vec3::from_array(mesh.positions[j as usize]));
            ray_triangle(p, d, v).is_some()
        })
    })
}

#[test]
fn courtyard_cactus_joints_attach_to_flesh_and_clear_the_nursery_rim() {
    let mut record = [0; 2];
    let mut forked = [0; 2];
    let mut shapes = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];
    let mut max_tris = 0;
    for i in 0..2 {
        for seed in 0..192 {
            let mut o = audit::fixture(ObjectKind::Plant, seed);
            o.variant = 8 + i as u32;
            o.size = sample_size(o.variant, seed % 3 == 0, &mut stream(seed, 8129));
            let g = Growth::sample(o.seed);
            let pot = PotProfile::sample(o.seed);
            let (radius, rim) = pot.dimensions(&o, &g);
            let fill = pots::Fill::new(radius, rim, &pot);
            let s = Canopy {
                base: Vec3::Y * fill.level,
                height: o.size.y - fill.level,
                radius: 0.48 * o.size.xz().min_element(),
                roots: fill.roots,
                spread: 0.,
                rim,
            };
            let mut generation = vec![];
            if i == 0 {
                ribbed(&o, &g, s, |n| generation.push(n));
            } else {
                pads(&o, &g, s, |n| generation.push(n));
            }
            let mut skin = Geometry::default();
            for n in &generation {
                if n.root.y > fill.level {
                    assert!(
                        encloses(&skin, n.root),
                        "detached: seed {seed}, kind {i}, root {}",
                        n.root
                    );
                    forked[i] += 1;
                }
                n.build(&mut skin);
            }
            let a = skin.positions.iter().map(|&p| Vec3::from_array(p));
            for p in a {
                assert!(p.xz().length() <= s.radius + 1e-6 && p.y <= o.size.y && p.y >= 0.);
                if p.y <= rim {
                    assert!(
                        p.xz().length() <= s.roots + 1e-5,
                        "{seed}: {p}, width {}",
                        s.roots
                    );
                }
            }
            let mut plant = Assembly::default();
            build_at_version(&mut plant, &o, VERSION);
            audit::check(&o, &plant).unwrap();
            let installed = &plant.parts[&(Surface::Succulent, "other_prop".into())];
            assert_eq!(skin.positions, installed.positions);
            assert_eq!(skin.normals, installed.normals);
            shapes[i].insert(skin.indices.len());
            max_tris = max_tris.max(skin.indices.len() / 3);
            record[i] += generation.len();
        }
    }
    eprintln!("courtyard cacti: 384 plants, {record:?} shoots, {forked:?} joints, {} and {} face counts, max {max_tris} triangles",shapes[0].len(),shapes[1].len());
    assert!(forked[0] > 50 && forked[1] > 280 && max_tris < 4200);
    assert!(shapes[0].len() > 18 && shapes[1].len() >= 4);
}
