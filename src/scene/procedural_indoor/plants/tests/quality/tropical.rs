use super::*;
use crate::scene::procedural_indoor::objects::build_object_at_version;
use std::collections::BTreeSet;

fn canopy(surface: Surface) -> bool {
    is_foliage(surface) || matches!(surface, Surface::Bark | Surface::Succulent)
}

#[test]
fn tropical_crowns_use_reserved_space_in_two_elevations_and_plan() {
    for species in [3, 14, 15] {
        let mut mean = [[0.; 3]; 2];
        for seed in 0..48 {
            let mut o = fixture(species, seed);
            o.size = sample_size(species, seed % 2 == 0, &mut stream(seed, 6470));
            for (result, version) in mean.iter_mut().zip([502, fitted::VERSION]) {
                let tris = triangles(&build_object_at_version(&o, None, version));
                for (area, axes) in result.iter_mut().zip([[0, 1], [2, 1], [0, 2]]) {
                    *area += coverage(&tris, &o, axes) / 48.;
                }
            }
        }
        eprintln!("{} front, side and plan {mean:?}", species_name(species));
        for axis in 0..3 {
            assert!(mean[1][axis] > 1.10 * mean[0][axis], "{species} {mean:?}");
        }
        assert!(mean[1][0].min(mean[1][1]) > 0.13, "{species} {mean:?}");
    }
}

#[test]
fn tropical_leaves_keep_stalk_contact_and_clear_the_vessel_in_tall_and_low_reserves() {
    for (species, low, high) in [(3, 0.7, 3.), (14, 1.2, 5.), (15, 0.95, 4.)] {
        for seed in 0..96 {
            let growth = Growth::sample(seed);
            let mut o = fixture(species, seed);
            let width = if seed % 2 == 0 { 0.14 } else { 0.69 };
            let aspect = [low, high, (low + high) * 0.5][seed as usize % 3];
            o.size = Vec3::new(width, width * aspect, width * 1.08);
            let (_, rim) = pot_dimensions(&o, &growth);
            let old = build_object_at_version(&o, None, 502);
            let mesh = build_object_at_version(&o, None, fitted::VERSION);
            let checked = audit::check(&o, &mesh).unwrap();
            assert!(checked.triangles < 5000 && checked.max_envelope_overrun_m < 1e-5);
            for (key, g) in old.parts.iter().filter(|((s, _), _)| !canopy(*s)) {
                let now = &mesh.parts[key];
                assert_eq!(now.positions, g.positions);
                assert_eq!(now.normals, g.normals);
                assert_eq!(now.uvs, g.uvs);
                assert_eq!(now.indices, g.indices);
            }
            let stalks = if species == 15 {
                Surface::Bark
            } else {
                Surface::Succulent
            };
            // Finished assemblies remap the builder's temporary label to
            // the plant's semantic class and can split it into finish lots.
            let joints = mesh
                .parts
                .iter()
                .filter(|((surface, _), _)| *surface == stalks)
                .flat_map(|(_, part)| &part.positions)
                .map(|p| p.map(f32::to_bits))
                .collect::<BTreeSet<_>>();
            assert!(!joints.is_empty(), "{species}/{seed} missing stalk");
            let mut attached = BTreeSet::new();
            for (_, g) in mesh.parts.iter().filter(|((s, _), _)| is_foliage(*s)) {
                for p in &g.positions {
                    assert!(
                        p[1] >= rim
                            && p[1] <= o.size.y
                            && Vec3::from(*p).xz().length() <= width * 0.481,
                        "{species}/{seed} {p:?}"
                    );
                    let key = p.map(f32::to_bits);
                    if joints.contains(&key) {
                        attached.insert(key);
                    }
                }
                for t in g.indices.as_chunks::<3>().0 {
                    let [p, q, r] = t.map(|i| Vec3::from(g.positions[i as usize]));
                    let n: Vec3 = t.iter().map(|&i| Vec3::from(g.normals[i as usize])).sum();
                    assert!((q - p).cross(r - p).dot(n) > 0., "{species}/{seed} {t:?}");
                }
            }
            let expected = match species {
                3 => split_leaf_stats(o.seed, &growth).leaves as usize,
                14 => PaddleFan::sample(o.seed, &growth).blades,
                _ => FanPalm::sample(o.seed, &growth, fitted::VERSION).fronds,
            };
            assert_eq!(attached.len(), expected, "{species}/{seed}");
        }
    }
}

#[test]
fn bird_of_paradise_uses_one_or_two_ranks_with_both_young_and_torn_blades() {
    let mut counts = BTreeSet::new();
    let mut paired = 0;
    let mut folded = 0;
    let mut tears = 0;
    for seed in 0..80 {
        let o = fixture(14, seed);
        let habit = PaddleFan::sample(seed, &Growth::sample(seed));
        let a = build_object_at_version(&o, None, fitted::VERSION);
        let mut blades = 0;
        for (_, g) in a.parts.iter().filter(|((s, _), _)| is_foliage(*s)) {
            let (leaves, rest) = g.uvs.as_chunks::<29>();
            assert!(rest.is_empty());
            for leaf in leaves {
                assert_eq!(leaf[0], [0.5, 0.]);
                assert_eq!(leaf[28], [0.5, 1.]);
                for row in leaf[1..28].as_chunks::<3>().0 {
                    assert!(row[0][0] < 0.5 && row[1][0] == 0.5 && row[2][0] > 0.5);
                    tears += usize::from((row[0][0] + row[2][0] - 1.).abs() > 0.04);
                }
            }
            blades += leaves.len();
        }
        assert_eq!(blades, habit.blades);
        counts.insert(blades);
        paired += usize::from(habit.main_blades < blades);
        folded += usize::from(habit.unfurling);
    }
    assert!(counts.len() >= 6 && (20..72).contains(&paired) && (16..64).contains(&folded));
    assert!(tears > 45);
}
