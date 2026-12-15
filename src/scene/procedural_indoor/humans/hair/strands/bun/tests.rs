use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    humans::{
        hair::{HairProgram, HairStyle, HairTie},
        sample_person, HumanPoseKind,
    },
};

#[test]
fn bun_dressings_replay_and_are_only_sampled_on_worn_buns() {
    let mut counts = [[0; 2]; 2];
    let mut sizes = [f32::INFINITY, 0.0_f32];
    for seed in 0..512 {
        let tie = HairTie::sample(seed, HairStyle::Bun).unwrap();
        let cut = tie.bun.unwrap();
        counts[usize::from(matches!(cut.shape, BunShape::Folded { .. }))]
            [usize::from(cut.reverse)] += 1;
        sizes = [sizes[0].min(cut.fullness), sizes[1].max(cut.fullness)];
        assert_eq!(Some(tie), HairTie::sample(seed, HairStyle::Bun));
        let saved = serde_json::to_value(tie).unwrap();
        assert_eq!(serde_json::from_value::<HairTie>(saved).unwrap(), tie);
        for style in HairStyle::ALL.into_iter().filter(|s| *s != HairStyle::Bun) {
            assert!(HairTie::sample(seed, style).and_then(|t| t.bun).is_none());
        }
    }
    assert!(counts.iter().flatten().all(|&n| n >= 80));
    assert!(sizes[0] < 0.77 && sizes[1] > 1.05);
    let mut program = HairProgram::sample(12);
    program.fit_style(12, HairStyle::Bun);
    assert!(program.validate().is_ok());
    program.tie.as_mut().unwrap().bun.as_mut().unwrap().shape = BunShape::Wound { turns: f32::NAN };
    assert!(program.validate().is_err());
    eprintln!("512 bun dressings, wound/folded by handedness {counts:?}, fullness {sizes:?}");
}

#[test]
fn winding_is_fitted_with_a_buried_root_and_a_concealed_end() {
    const SIDES: usize = 12;
    const CORE_VERTICES: usize = 11 * (SIDES + 1) + 2;
    const CORE_INDICES: usize = 11 * SIDES * 6;
    let mut h = sample_person(
        18,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    h.set_hairstyle(HairStyle::Bun);
    let ext = Vec3::new(0.078, 0.117, 0.096);
    let groom = Groom::new(&h, -ext, ext);
    for seed in 0..96 {
        let cut = HairTie::sample(seed, HairStyle::Bun).unwrap().bun.unwrap();
        let root = Root {
            point: Vec3::new(0.018, 0.046, 0.075),
            normal: Vec3::new(-0.34, 0.79, 0.63).normalize(),
        };
        let axis = root.normal.lerp(Vec3::Z, 0.25).normalize();
        for width in [0.018, 0.037] {
            let mut g = Geometry::default();
            append(&mut g, &groom, &root, width, cut);
            assert_eq!(g.indices.len() / 3, 1152);
            assert!(g.positions.len() < 650);
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                assert!((b - a).cross(c - a).length_squared() > 1e-19);
            }
            let point = |i: usize| Vec3::from_array(g.positions[i]);
            assert!((0..=SIDES)
                .all(|j| (point(CORE_VERTICES + j) - root.point).dot(root.normal) < -0.001));
            let mantle_indices = &g.indices[CORE_INDICES..CORE_INDICES + 36 * SIDES * 6];
            for tri in mantle_indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| point(i as usize));
                let outward: Vec3 = tri
                    .iter()
                    .map(|&i| Vec3::from_array(g.normals[i as usize]))
                    .sum();
                assert!(
                    (b - a).cross(c - a).dot(outward) > 0.,
                    "inside-out winding on {seed}, {:?}, {tri:?}",
                    cut.shape
                );
            }
            let core = &g.indices[..CORE_INDICES];
            let tip = CORE_VERTICES + 36 * (SIDES + 1);
            for j in 0..SIDES {
                let inside = point(tip + j);
                for direction in [axis, -axis] {
                    let mut hits = core.as_chunks::<3>().0.iter().filter_map(|tri| {
                        ray_triangle(inside, direction, tri.map(|i| point(i as usize)))
                    });
                    let d = hits
                        .next()
                        .expect("the tucked tip must sit inside the gathered hair");
                    assert!(d > 0.002 && hits.next().is_none());
                }
            }
            // The material's V coordinate measures the length of the actual lock.
            let ring = |i| {
                (0..SIDES)
                    .map(|j| point(CORE_VERTICES + i * (SIDES + 1) + j))
                    .sum::<Vec3>()
                    / SIDES as f32
            };
            for i in 0..=36 {
                let inside = ring(i);
                for direction in [axis, -axis] {
                    assert!(
                        core.as_chunks::<3>().0.iter().any(|tri| {
                            ray_triangle(inside, direction, tri.map(|j| point(j as usize)))
                                .is_some()
                        }),
                        "unsupported winding at row {i}, seed {seed}"
                    );
                }
            }
            let arc: f32 = (0..36).map(|i| ring(i).distance(ring(i + 1))).sum();
            let uv_length = g.uvs[tip][1] - g.uvs[CORE_VERTICES][1];
            assert!((uv_length - arc).abs() < 2e-6);
            assert!((1..=36).all(|i| g.uvs[CORE_VERTICES + i * (SIDES + 1)][1]
                > g.uvs[CORE_VERTICES + (i - 1) * (SIDES + 1)][1]));
        }
    }
}

#[test]
fn archived_buns_keep_the_original_single_wound_shell() {
    let mut h = sample_person(
        38,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    h.set_hairstyle(HairStyle::Bun);
    let mut saved = serde_json::to_value(&h).unwrap();
    saved["appearance"]["hair_program"]["tie"]
        .as_object_mut()
        .unwrap()
        .remove("bun");
    let old = serde_json::from_value(saved).unwrap();
    let ext = Vec3::new(0.078, 0.117, 0.096);
    let groom = Groom::new(&old, -ext, ext);
    let root = Root {
        point: Vec3::new(0.01, 0.043, 0.082),
        normal: Vec3::Z,
    };
    let mut g = Geometry::default();
    super::super::gather::bun(&mut g, &groom, &root, 0.026);
    assert_eq!(g.positions.len(), 23 * 27 + 2);
    assert_eq!(g.indices.len() / 3, 1196);
    let span = 0.026 * (1.28 + groom.program.drop_m * 1.15);
    let depth = span * (0.95 + 0.45 * groom.program.tie_height);
    let tip = root.point.z + depth * (0.46 - 0.53 * (0.98 * PI).cos());
    assert!((g.positions.last().unwrap()[2] - tip).abs() < 1e-6);
}
