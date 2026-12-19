//! Check the skinned mesh the renderer receives, including the shared lip
//! corners. A small first-surface gap can hide a flipped or crossed face.
use super::*;

fn folds(a: [Vec3; 3], b: [Vec3; 3]) -> bool {
    let bounds = |[p, q, r]: [Vec3; 3]| (p.min(q).min(r), p.max(q).max(r));
    let (al, ah) = bounds(a);
    let (bl, bh) = bounds(b);
    if al.cmpgt(bh).any() || bl.cmpgt(ah).any() || a.iter().any(|p| b.contains(p)) {
        return false;
    }
    for (triangle, [p, q, r]) in [(a, b), (b, a)] {
        let (u, v) = (q - p, r - p);
        let n = u.cross(v);
        let d = triangle.map(|x| n.dot(x - p));
        for i in 0..3 {
            let j = (i + 1) % 3;
            if d[i] * d[j] >= 0. {
                continue;
            }
            let x = triangle[i].lerp(triangle[j], d[i] / (d[i] - d[j])) - p;
            let (s, t) = (n.dot(x.cross(v)), n.dot(u.cross(x)));
            if s > 0. && t > 0. && s + t < n.length_squared() {
                return true;
            }
        }
    }
    false
}

fn check(seed: u64) {
    let h = sample_person(
        seed,
        1,
        Vec3::ZERO,
        0.,
        HumanPoseKind::SeatedTalking,
        Some(0),
        false,
    );
    let b = body::build_expressive(&h);
    let skin = b.activity_skin.as_ref().unwrap();
    let rig = b.facial_rig.as_ref().unwrap();
    let g = &b.parts[&HumanSurface::Lip];
    let faces: Vec<_> = g
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| tri.map(|i| i as usize))
        .filter(|tri| {
            tri.iter()
                .all(|&i| Tissue::chart(g.uvs[i].into()).is_none())
        })
        .collect();
    assert!(faces.len() > 60);
    let normal = |[p, q, r]: [Vec3; 3]| (q - p).cross(r - p);
    let mut frame = Frame {
        joints: b.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        fingers: Default::default(),
        face: None,
        head: rig.head,
    };
    for (jaw, rounding, smile, upper_lip_lift) in [
        (0., 0., 0., 0.),
        (0., 0., -0.32, 0.),
        (0., 0., 0.225, 0.),
        (0., 0., 0.85, 0.),
        (0.01, 0.02, -0.25, 0.01),
        (0., 0.80, 0.85, 0.),
        (0., 1., -0.32, 0.),
        (0.21, 0.84, -0.08, 0.04),
        (0.45, 0.05, 0.71, 0.82),
        (1., 0., 0.45, 0.65),
    ] {
        for smile_skew in [-0.31, 0., 0.31] {
            let action = Action {
                smile_skew,
                jaw,
                rounding,
                smile,
                upper_lip_lift,
                ..default()
            };
            frame.face = Some(Box::new(rig.matrices(action, Mat4::IDENTITY)));
            let vertices: Vec<_> = skin.parts[&HumanSurface::Lip]
                .iter()
                .zip(&g.positions)
                .map(|(&i, &p)| {
                    skin.palette[i as usize]
                        .matrix(&frame)
                        .transform_point3(p.into())
                })
                .collect();
            let mut past = Vec::with_capacity(faces.len());
            for &face in &faces {
                let source = normal(face.map(|i| Vec3::from(g.positions[i])));
                let moved = face.map(|i| vertices[i]);
                assert!(
                    source.length_squared() <= 1e-17 || source.dot(normal(moved)) > 0.,
                    "inverted lip triangle {seed} {face:?} {action:?}"
                );
                assert!(
                    !past.iter().any(|&other| folds(moved, other)),
                    "intersecting lips {seed} {face:?} {action:?}"
                );
                past.push(moved);
            }
        }
    }
}

#[test]
fn lip_edges_clear_frowns_rounding_and_speech() {
    for seed in [0, 3, 8, 21, 31, 83, 94, 368] {
        check(seed);
    }
}

#[test]
#[ignore = "skinned lip winding and self-contact across sampled faces"]
fn fitted_lip_population() {
    for seed in 0..128 {
        check(seed);
    }
}
