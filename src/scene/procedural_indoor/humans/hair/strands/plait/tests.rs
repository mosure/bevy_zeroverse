use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    humans::{
        hair::{HairProgram, HairStyle, HairTie},
        sample_person, HumanPoseKind,
    },
};

#[test]
fn split_grooms_conserve_area_and_vary_tension_and_finish_reproducibly() {
    let mut hands = [0; 2];
    let mut shares = (1.0_f32, 0.0_f32);
    let mut lengths = (1.0_f32, 0.0_f32);
    let mut gradients = (1.0_f32, -1.0_f32);
    for seed in 0..256 {
        let tie = HairTie::sample(seed, HairStyle::TwinBraids).unwrap();
        let p = tie.braid.unwrap();
        assert_eq!(Some(tie), HairTie::sample(seed, HairStyle::TwinBraids));
        assert_eq!(
            serde_json::from_value::<HairTie>(serde_json::to_value(tie).unwrap()).unwrap(),
            tie
        );
        let side = |s| Plait::new(p, s, 0.026, 0.42, tie.braid_pitch_m);
        let (left, right, single) = (side(-1.), side(1.), side(0.));
        let pair_area = left.width.powi(2) + right.width.powi(2);
        assert!((pair_area / single.width.powi(2) - 1.).abs() < 1e-5);
        assert!(left.hand == -right.hand && left.phase != right.phase);
        assert!(((left.length + right.length) / 2. - single.length).abs() < 1e-6);
        for cut in [&left, &right, &single] {
            let tail = cut.length - cut.woven;
            assert!((0.020..0.081).contains(&tail));
            for i in 0..32 {
                let step = cut.angle((i + 1) as f32 / 32.) - cut.angle(i as f32 / 32.);
                assert!((step * cut.hand) > 0.);
            }
            lengths = (lengths.0.min(tail), lengths.1.max(tail));
        }
        let share = left.width.powi(2) / pair_area;
        shares = (shares.0.min(share), shares.1.max(share));
        gradients = (
            gradients.0.min(p.pitch_gradient),
            gradients.1.max(p.pitch_gradient),
        );
        hands[usize::from(p.reverse)] += 1;
    }
    assert!(shares.0 < 0.44 && shares.1 > 0.56);
    assert!(lengths.0 < 0.027 && lengths.1 > 0.069);
    assert!(gradients.0 < -0.10 && gradients.1 > 0.30);
    assert!(hands.into_iter().all(|n| n > 80));
    for style in [HairStyle::Bun, HairStyle::Ponytail, HairStyle::HighPonytail] {
        let tie = HairTie::sample(1, style).unwrap();
        assert!(serde_json::to_value(tie).unwrap().get("braid").is_none());
    }
    let mut program = HairProgram::sample(39);
    let mut tie = HairTie::sample(39, HairStyle::Braid).unwrap();
    let mut old = serde_json::to_value(tie).unwrap();
    old.as_object_mut().unwrap().remove("braid");
    program.tie = Some(serde_json::from_value(old).unwrap());
    assert!(program.tie.unwrap().braid.is_none() && program.validate().is_ok());
    tie.braid.as_mut().unwrap().left_share = 1.4;
    program.tie = Some(tie);
    assert!(program.validate().is_err());
}

#[test]
fn loading_a_tie_without_the_new_field_replays_its_original_root_geometry() {
    let mut h = sample_person(
        38,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    h.set_hairstyle(HairStyle::Braid);
    let mut saved = serde_json::to_value(&h).unwrap();
    saved["appearance"]["hair_program"]["tie"]
        .as_object_mut()
        .unwrap()
        .remove("braid");
    let archived = serde_json::from_value(saved).unwrap();
    let ext = Vec3::new(0.078, 0.117, 0.096);
    let groom = Groom::new(&archived, -ext, ext);
    let root = Root {
        point: Vec3::new(0.015, 0.026, 0.083),
        normal: Vec3::Z,
    };
    let width = (groom.size.x * 0.14 * groom.volume.sqrt()).clamp(0.018, 0.037);
    let mut mesh = Geometry::default();
    let point = root.point;
    super::super::tied(&archived, &groom, &[root], &mut mesh);
    // The recorded six-row gather starts at the fitted point and ends 12 mm
    // outward and 10 mm below it. The new plait starts beneath the scalp.
    for (row, centre, radius) in [
        (0, point, width * 0.85 * 0.80),
        (6, point + Vec3::new(0., -0.010, 0.012), width * 0.85),
    ] {
        for &p in &mesh.positions[row * 13..row * 13 + 12] {
            assert!((Vec3::from_array(p).distance(centre) - radius).abs() < 1e-6);
        }
    }
}

#[test]
fn woven_mesh_leaves_the_scalp_and_keeps_three_continuous_feathered_ends() {
    for seed in [4, 38, 74, 227] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        for (style, side) in [
            (HairStyle::Braid, 0.),
            (HairStyle::TwinBraids, -1.),
            (HairStyle::TwinBraids, 1.),
        ] {
            h.set_hairstyle(style);
            let ext = Vec3::new(0.078, 0.117, 0.096);
            let groom = Groom::new(&h, -ext, ext);
            let root = Root {
                point: Vec3::new(side * 0.049, 0.023, 0.081),
                normal: Vec3::new(side * 0.52, 0.18, 0.82).normalize(),
            };
            let tie = groom.program.tie.unwrap();
            let pattern = tie.braid.unwrap();
            let width = 0.026;
            let cut = Plait::new(
                pattern,
                side,
                width,
                groom.program.drop_m + groom.size.y * 0.38,
                tie.braid_pitch_m,
            );
            let mut g = Geometry::default();
            build(
                &mut g,
                &groom,
                &root,
                side,
                width,
                tie.braid_pitch_m,
                pattern,
            );
            assert!(g.positions.len() <= 3400);
            assert!(g
                .normals
                .iter()
                .all(|n| (Vec3::from_array(*n).length() - 1.).abs() < 0.00001));
            assert!(g.uvs.iter().flatten().all(|n| n.is_finite()));
            let pos = |i: usize| Vec3::from_array(g.positions[i]);
            let tris: Vec<_> = g
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|i| pos(i as usize)))
                .collect();
            assert!(tris
                .iter()
                .all(|&[a, b, c]| (b - a).cross(c - a).length_squared() > 1e-18));
            // Each closed eight-sided lock continues past the tie without a seam.
            let per_lock = g.positions.len() / 3;
            let rings = (per_lock - 2) / 9;
            let lock_centre = |k: usize, i: usize| {
                let base = k * per_lock + i * 9;
                (pos(base) + pos(base + 4)) * 0.5
            };
            let centre = |i: usize| (0..3).map(|k| lock_centre(k, i)).sum::<Vec3>() / 3.;
            let pinch = rings - 10;
            assert!((centre(0) - root.point).dot(root.normal) < -0.004);
            assert!((centre(2) - centre(0)).normalize().dot(root.normal) > 0.68);
            // Sample real triangles across the carrier, including oblique views
            // of the over/under crossings and the cloth-facing side.
            for row in (rings / 4..pinch + 3).step_by(3) {
                for angle in [-0.64_f32, 0., 0.57] {
                    let dir = Vec3::new(angle.sin(), 0., angle.cos());
                    let origin = centre(row) + dir * 0.12;
                    assert!(
                        tris.iter()
                            .any(|tri| ray_triangle(origin, -dir, *tri).is_some()),
                        "open weave {seed}/{side}/{row}"
                    );
                }
            }
            let span = |i: usize| pos(i * 9).distance(pos(i * 9 + 4));
            assert!(
                span(pinch + 4) > span(pinch) * 1.35 && span(rings - 1) < 0.16 * span(pinch + 4)
            );
            let tips = [0, 1, 2].map(|k| lock_centre(k, rings - 1));
            let low = tips.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let high = tips.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
            assert!(high - low > (cut.length - cut.woven) * 0.12);
            assert!((centre(pinch).y - low - (cut.length - cut.woven)).abs() < 0.003);
            assert!(tips.iter().all(|p| p.z > root.point.z + 0.020));
            for k in 0..3 {
                let base = k * per_lock;
                assert!((1..rings).all(|i| g.uvs[base + 9 * i][1] > g.uvs[base + 9 * (i - 1)][1]));
            }
        }
    }
}
