use super::super::{
    activity::{facial::Action, Frame},
    body, sample_person, HumanPoseKind, HumanSurface,
};
use super::*;

// An independent first-surface check in an orthographic mouth close-up. Real
// fitted lips/skin/beard occlude the internal triangles in both directions.
fn visible(body: &HumanAssembly, frame: &Frame, yaw: f32) -> [usize; 4] {
    let skin = body.activity_skin.as_ref().unwrap();
    let lip = &body.parts[&HumanSurface::Lip];
    let centers: Vec<_> = lip
        .positions
        .iter()
        .zip(&lip.uvs)
        .filter(|(_, uv)| matches!(Tissue::chart(Vec2::from(**uv)), Some((Tissue::Enamel, _))))
        .map(|(p, _)| Vec3::from(*p))
        .collect();
    let origin = centers.iter().sum::<Vec3>() / centers.len() as f32;
    let inverse = (body.local_head_rotation * Quat::from_rotation_y(yaw)).inverse();
    let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(frame)).collect();
    const W: usize = 112;
    const H: usize = 62;
    let mut hits = vec![(f32::INFINITY, None); W * H];
    for surface in [
        HumanSurface::Skin,
        HumanSurface::Lip,
        HumanSurface::FacialHair,
    ] {
        let Some(g) = body.parts.get(&surface) else {
            continue;
        };
        let points: Vec<_> = g
            .positions
            .iter()
            .zip(&skin.parts[&surface])
            .map(|(p, &i)| {
                let q =
                    inverse * (matrices[usize::from(i)].transform_point3(Vec3::from(*p)) - origin);
                Vec3::new(
                    q.x * 1500. + W as f32 * 0.5,
                    q.y * 1500. + H as f32 * 0.5,
                    q.z,
                )
            })
            .collect();
        for t in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| points[i as usize]);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            if hi.x < 0. || hi.y < 0. || lo.x >= W as f32 || lo.y >= H as f32 {
                continue;
            }
            let ab = b - a;
            let ac = c - a;
            let det = ab.truncate().perp_dot(ac.truncate());
            if det >= -1e-6 {
                continue;
            }
            let tissue = (surface == HumanSurface::Lip)
                .then(|| Tissue::chart(Vec2::from(g.uvs[t[0] as usize])))
                .flatten()
                .map(|(t, _)| t);
            for y in lo.y.ceil().max(0.) as usize..=hi.y.floor().min(H as f32 - 1.) as usize {
                for x in lo.x.ceil().max(0.) as usize..=hi.x.floor().min(W as f32 - 1.) as usize {
                    let q = Vec2::new(x as f32 - a.x, y as f32 - a.y);
                    let u = q.perp_dot(ac.truncate()) / det;
                    let v = ab.truncate().perp_dot(q) / det;
                    if u.min(v) < 0. || u + v > 1. {
                        continue;
                    }
                    let z = a.z + u * ab.z + v * ac.z;
                    let hit = &mut hits[x + y * W];
                    if z < hit.0 {
                        *hit = (z, tissue);
                    }
                }
            }
        }
    }
    let mut counts = [0; 4];
    for (_, t) in hits {
        if let Some(t) = t {
            counts[t as usize] += 1
        }
    }
    counts
}

#[test]
fn fitted_teeth_are_occluded_at_rest_and_follow_the_correct_arch() {
    let mut views = 0;
    let mut opened = 0;
    for seed in [3, 8, 14, 31, 77, 118, 241, 418] {
        let h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        let body = body::build_expressive(&h);
        let rig = body.facial_rig.as_ref().unwrap();
        let skin = body.activity_skin.as_ref().unwrap();
        let g = &body.parts[&HumanSurface::Lip];
        let frame = |a| Frame {
            joints: body.local_joints.clone().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            fingers: Default::default(),
            face: Some(Box::new(rig.matrices(a, Mat4::IDENTITY))),
            head: rig.head,
        };
        let closed = frame(Action::default());
        let open = frame(Action {
            jaw: 1.,
            upper_lip_lift: 0.65,
            ..default()
        });
        let tip = frame(Action {
            jaw: 1.,
            tongue: 1.,
            ..default()
        });
        let jaw_only = frame(Action {
            jaw: 1.,
            ..default()
        });
        let mut teeth = [0, 0];
        let mut tongue_mm = 0.0_f32;
        for ((p, uv), &id) in g
            .positions
            .iter()
            .zip(&g.uvs)
            .zip(&skin.parts[&HumanSurface::Lip])
        {
            let Some((t, _)) = Tissue::chart(Vec2::from(*uv)) else {
                continue;
            };
            let p = Vec3::from(*p);
            let binding = skin.palette[usize::from(id)];
            let moved = binding.matrix(&open).transform_point3(p);
            if t == Tissue::Enamel {
                if binding.bones[0] == 4 {
                    assert!(moved.distance(p) < 1e-6);
                    teeth[0] += 1;
                } else {
                    assert_eq!(binding.bones[0], facial::MANDIBLE);
                    assert!(moved.distance(p) > 0.004 * rig.scale);
                    teeth[1] += 1;
                }
            } else if t == Tissue::Tongue {
                let a = binding.matrix(&jaw_only).transform_point3(p);
                tongue_mm =
                    tongue_mm.max(a.distance(binding.matrix(&tip).transform_point3(p)) * 1000.);
            }
        }
        assert!(teeth.iter().all(|n| *n >= 8 * 41) && tongue_mm > 1.5);
        for yaw in [0., 0.43] {
            let a = visible(&body, &closed, yaw);
            let b = visible(&body, &open, yaw);
            let enamel = Tissue::Enamel as usize;
            eprintln!("ORAL_FIT seed={seed} yaw={yaw:.2} rest={a:?} open={b:?} tongue_tip_mm={tongue_mm:.2}");
            assert!(
                a[enamel] < 20,
                "teeth through closed lips {seed} {yaw} {a:?}"
            );
            opened += usize::from(b[enamel] > a[enamel] + 15);
            views += 1;
        }
    }
    assert!(
        opened >= views - 1,
        "visible crown increase in {opened}/{views} views"
    );
}

#[test]
fn oral_appearance_replays_and_older_lip_programs_have_no_dentition() {
    let mut shades = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let p = OralAppearance::sample(seed);
        assert!(p.valid());
        assert_eq!(p, OralAppearance::sample(seed));
        shades.insert((p.enamel * 200.).round() as u32);
    }
    assert!(shades.len() > 24);
    let mut h = sample_person(
        3,
        1,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingConversation,
        None,
        false,
    );
    let mut saved = serde_json::to_value(h.face_pigment().unwrap().lips.unwrap()).unwrap();
    saved.as_object_mut().unwrap().remove("oral");
    let old: super::super::complexion::LipPigment = serde_json::from_value(saved).unwrap();
    assert!(old.oral.is_none());
    let drawn = body::build_expressive(&h);
    h.appearance
        .as_mut()
        .unwrap()
        .face
        .complexion
        .as_mut()
        .unwrap()
        .pigment
        .as_mut()
        .unwrap()
        .lips = Some(old);
    let archived = body::build_expressive(&h);
    assert_eq!(
        drawn.parts.keys().collect::<Vec<_>>(),
        archived.parts.keys().collect::<Vec<_>>()
    );
    assert_eq!(drawn.local_joints, archived.local_joints);
    assert_eq!(drawn.bounds(), archived.bounds());
    let triangles =
        |b: &HumanAssembly| b.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
    let extra = triangles(&drawn) - triangles(&archived);
    assert!((1000..1600).contains(&extra));
    eprintln!(
        "ORAL_COST old_triangles={} added={} material_parts={}",
        triangles(&archived),
        extra,
        drawn.parts.len()
    );
}

#[test]
#[ignore = "mouth coverage on a population of talkers"]
fn measure_resting_mouth() {
    let count = std::env::var("ZV_EYE_COUNT").map_or(64, |s| s.parse().unwrap());
    for seed in 0..count {
        let mut h = sample_person(
            seed,
            seed as usize,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        if std::env::var_os("ZV_PORTRAIT_LEGACY").is_some() {
            h.appearance.as_mut().unwrap().face.portrait = None;
        }
        let body = body::build_expressive(&h);
        let rig = body.facial_rig.as_ref().unwrap();
        let frame = |a| Frame {
            joints: body.local_joints.clone().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            fingers: Default::default(),
            face: Some(Box::new(rig.matrices(a, Mat4::IDENTITY))),
            head: body.local_head_rotation,
        };
        for yaw in [0., 0.43] {
            let rest = visible(&body, &frame(Action::default()), yaw);
            let wide = visible(
                &body,
                &frame(Action {
                    jaw: 1.,
                    upper_lip_lift: 0.65,
                    ..default()
                }),
                yaw,
            );
            let smile = visible(
                &body,
                &frame(Action {
                    smile: 0.7,
                    ..default()
                }),
                yaw,
            );
            println!(
                "MOUTH {}",
                serde_json::json!({"seed":seed,"yaw":yaw,"rest":rest,"wide":wide,"smile":smile})
            );
        }
    }
}
mod animation;
