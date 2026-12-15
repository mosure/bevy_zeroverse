use super::*;
use crate::scene::procedural_indoor::{layout::ObjectKind, objects::audit};

#[test]
fn split_web_petioles_and_age_gradient_survive_metric_scaling() {
    let mut shallowest = Vec::new();
    let mut steepest = Vec::new();
    let mut edge_ratios = Vec::new();
    let mut split_depths = Vec::new();
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::Plant, seed);
        o.variant = 15;
        o.size = if seed % 2 == 0 {
            Vec3::new(0.18, 0.21, 0.20)
        } else {
            Vec3::new(0.88, 1.42, 0.93)
        };
        let growth = Growth::sample(o.seed);
        let mut mesh = Assembly::default();
        build_at_version(&mut mesh, &o, bevy_zeroverse_capture::GENERATOR_VERSION);
        audit::check(&o, &mesh).unwrap();
        let rim = pot_dimensions(&o, &growth).1;
        let bark = &mesh
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Bark)
            .unwrap()
            .1
            .positions;
        let mut pitches = Vec::new();
        for ((s, _), g) in &mesh.parts {
            if !matches!(s, Surface::Leaf | Surface::LeafLight) {
                continue;
            }
            let (blades, tail) = g.positions.as_chunks::<14>();
            assert!(tail.is_empty());
            for fan in blades.chunk_by(|a, b| a[0] == b[0]) {
                let root = Vec3::from_array(fan[0][0]);
                assert!(bark.contains(&fan[0][0]), "detached frond {seed}");
                assert!((7..=17).contains(&fan.len()));
                let central = Vec3::from_array(fan[fan.len() / 2][13]) - root;
                pitches.push(central.y.atan2(central.xz().length()).to_degrees());
                let lengths = fan
                    .iter()
                    .map(|f| root.distance(Vec3::from_array(f[13])))
                    .collect::<Vec<_>>();
                edge_ratios.push((lengths[0] + lengths[fan.len() - 1]) / (2. * central.length()));
                let mut cut = Vec::new();
                for (i, pair) in fan.windows(2).enumerate() {
                    // Both folds meet exactly from the petiole to their own notch;
                    // beyond it a slit opens between two distinct curved margins.
                    assert_eq!(pair[0][3], pair[1][1]);
                    assert_eq!(pair[0][6], pair[1][4]);
                    assert_ne!(pair[0][9], pair[1][7]);
                    let end = Vec3::from_array(pair[0][13]);
                    assert!(end.distance(Vec3::from_array(pair[1][13])) > central.length() * 0.035);
                    cut.push(
                        root.distance(Vec3::from_array(pair[0][6]))
                            / ((lengths[i] + lengths[i + 1]) * 0.5),
                    );
                }
                let (min, max) = cut.iter().fold((f32::INFINITY, 0_f32), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
                assert!(max - min > 0.035);
                split_depths.extend(cut);
                assert!(fan.iter().flatten().all(|p| p[1] >= rim));
            }
        }
        assert_eq!(
            pitches.len(),
            crown::FanPalm::sample(o.seed, &growth, bevy_zeroverse_capture::GENERATOR_VERSION)
                .fronds
        );
        pitches.sort_by(f32::total_cmp);
        assert!(pitches.last().unwrap() - pitches[0] > 24.);
        shallowest.push(pitches[0]);
        steepest.push(*pitches.last().unwrap());
    }
    fn median(v: &mut [f32]) -> f32 {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    }
    let min = median(&mut shallowest);
    let max = median(&mut steepest);
    let edge = median(&mut edge_ratios);
    let cut = median(&mut split_depths);
    eprintln!("64 crowns: median shallow/steep central tip elevations {min:.2}/{max:.2} degrees, edge/center reach {edge:.3}, split distance/tip reach {cut:.3}");
    assert!(min < 27. && max > 53.);
    assert!((0.60..0.90).contains(&edge));
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn folded_fingers_remain_front_facing_from_the_web_to_the_tip() {
    for seed in 0..256 {
        let crown = FanPalm::sample(
            seed,
            &Growth::sample(seed),
            bevy_zeroverse_capture::GENERATOR_VERSION,
        );
        for (youth, pitch) in [(0., 14_f32), (0.5, 43.), (1., 74.)] {
            let frond = frond::Frond::sample(&crown, youth, &mut stream(seed, 83922));
            let mut mesh = Assembly::default();
            frond.build(
                &mut mesh,
                Vec3::Y,
                radial(seed as f32),
                pitch.to_radians(),
                0.30,
            );
            for g in mesh.parts.values() {
                for ids in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = ids.map(|i| Vec3::from(g.positions[i as usize]));
                    let normals: Vec3 =
                        ids.iter().map(|&i| Vec3::from(g.normals[i as usize])).sum();
                    assert!(
                        (b - a).cross(c - a).dot(normals) > 0.,
                        "seed {seed}, pitch {pitch}, {ids:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_growth_flush_lightens_young_leaves_independently_of_geometry() {
    for seed in 0..12 {
        let mut crown = crown::FanPalm::sample(
            seed,
            &Growth::sample(seed),
            bevy_zeroverse_capture::GENERATOR_VERSION,
        );
        for youth in [0.15, 0.45, 0.85, 1.] {
            let mut render = |pale_from| {
                crown.pale_from_youth = pale_from;
                let leaf = frond::Frond::sample(&crown, youth, &mut stream(seed, 83922));
                let mut mesh = Assembly::default();
                leaf.build(&mut mesh, Vec3::Y, Vec3::Z, 0.7, 0.24);
                mesh.parts.pop_first().unwrap()
            };
            let ((green, _), a) = render(None);
            let ((tint, _), b) = render(Some(0.64));
            assert_eq!(green, Surface::Leaf);
            assert_eq!(tint == Surface::LeafLight, youth > 0.64);
            assert_eq!(a.positions, b.positions);
            assert_eq!(a.normals, b.normals);
            assert_eq!(a.uvs, b.uvs);
            assert_eq!(a.indices, b.indices);
        }
    }
}

#[test]
fn archived_palm_keeps_its_fan_mesh_and_both_versions_share_the_same_planter() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;

    let mut counts = [0, 0];
    for seed in 0..24 {
        let mut o = audit::fixture(ObjectKind::Plant, seed);
        o.variant = 15;
        let old = build_object_at_version(&o, None, crown::VERSION - 1);
        let new = build_object_at_version(&o, None, crown::VERSION);
        for (i, (assembly, stride)) in [(&old, 23), (&new, 14)].into_iter().enumerate() {
            for ((s, _), g) in &assembly.parts {
                if matches!(s, Surface::Leaf | Surface::LeafLight) {
                    counts[i] += g.indices.len() / 3;
                    // Distinct blades restart the midrib UV at their common petiole.
                    assert!(g.uvs.chunks_exact(stride).remainder().is_empty());
                    for blade in g.uvs.chunks_exact(stride) {
                        assert_eq!(blade[0], [0.5, 0.]);
                        assert_eq!(blade[stride - 1], [0.5, 1.]);
                    }
                }
            }
        }
        for (key, g) in &old.parts {
            if !matches!(key.0, Surface::Bark | Surface::Leaf | Surface::LeafLight) {
                let other = &new.parts[key];
                assert_eq!(g.positions, other.positions);
                assert_eq!(g.normals, other.normals);
                assert_eq!(g.uvs, other.uvs);
                assert_eq!(g.indices, other.indices);
            }
        }
    }
    assert!(counts[1] > 0 && counts[1] < counts[0]);
}
