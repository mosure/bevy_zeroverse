//! Test the posed skin and clothes. Cast a line through the actual garment
//! triangles at each candidate point and measure depth inside the rib cage.
use super::*;

#[derive(Clone, Copy)]
struct Vertex(Vec3, usize);

pub(super) struct RibCage {
    triangles: Vec<[Vertex; 3]>,
    points: Vec<(usize, Vertex)>,
    rest_from_actor: Mat4,
    width: f32,
    height: f32,
}

impl RibCage {
    pub(super) fn fitted(body: &HumanAssembly) -> Self {
        Self::new(body, false)
    }

    pub(super) fn hair(body: &HumanAssembly) -> Self {
        Self::new(body, true)
    }

    fn new(body: &HumanAssembly, hair: bool) -> Self {
        let skin = body.activity_skin.as_ref().unwrap();
        let j = &body.local_joints;
        let rest_from_actor = Mat4::from_rotation_translation(
            crate::scene::procedural_indoor::humans::rig::cranial_rotation(j, 0.),
            j[0],
        )
        .inverse();
        let height = j[2].distance(j[0]);
        let width = j[9].distance(j[5]);
        let mut points = Vec::new();
        let mut triangles = Vec::new();
        for (&surface, part) in &body.parts {
            let vertex = |i: usize| {
                Vertex(
                    Vec3::from(part.positions[i]),
                    skin.parts[&surface][i] as usize,
                )
            };
            if matches!(
                surface,
                HumanSurface::Top | HumanSurface::Shirt | HumanSurface::Skin
            ) {
                for ids in part.indices.as_chunks::<3>().0 {
                    let tri = ids.map(|i| vertex(i as usize));
                    if tri.iter().all(|v| {
                        let bone = skin.palette[v.1].bones[0];
                        bone <= 3 || (hair && matches!(bone, 4 | 5 | 9))
                    }) {
                        let c =
                            rest_from_actor.transform_point3((tri[0].0 + tri[1].0 + tri[2].0) / 3.);
                        if c.x.abs() < 0.74 * width
                            && (-0.25 * height..1.38 * height).contains(&c.y)
                        {
                            triangles.push(tri);
                        }
                    }
                }
            }
            if hair && surface != HumanSurface::Hair {
                continue;
            }
            // The loose fall has two thin surfaces and graduated tips. Sample
            // both across the garment as the head and torso change direction.
            let sampled = if hair {
                body.groom_binding.rear_locks.clone()
            } else {
                0..part.positions.len()
            };
            for i in sampled.step_by(if hair { 1 } else { 23 }) {
                let v = vertex(i);
                let k = skin.palette[v.1].bones[0];
                if hair {
                    let p = rest_from_actor.transform_point3(v.0);
                    let neck = rest_from_actor.transform_point3(j[3]);
                    if p.y < neck.y + 0.012 {
                        points.push((3, v));
                    }
                    continue;
                }
                let group = match (surface, k) {
                    (HumanSurface::Lip | HumanSurface::Eye | HumanSurface::Brow, _) => 0,
                    (HumanSurface::Skin, 4)
                        if (v.0 - j[4]).dot(body.local_head_rotation * Vec3::Y)
                            > -0.015 * height =>
                    {
                        0
                    }
                    (
                        HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top,
                        6 | 7 | 10 | 11,
                    ) => 1,
                    (HumanSurface::Trousers | HumanSurface::Skin, 13 | 17)
                        if v.0.distance_squared(j[k as usize + 1])
                            < (0.68 * j[k as usize].distance(j[k as usize + 1])).powi(2) =>
                    {
                        2
                    }
                    _ => continue,
                };
                points.push((group, v));
            }
        }
        assert!(triangles.len() > 64 && (hair || (0..3).all(|g| points.iter().any(|v| v.0 == g))));
        Self {
            triangles,
            points,
            rest_from_actor,
            width,
            height,
        }
    }

    pub(super) fn depth(&self, body: &HumanAssembly, f: &Frame) -> [f32; 4] {
        let inverse = self.rest_from_actor * f.bones[2].inverse();
        let m: Vec<_> = body
            .activity_skin
            .as_ref()
            .unwrap()
            .palette
            .iter()
            .map(|b| inverse * b.matrix(f))
            .collect();
        let at = |v: Vertex| m[v.1].transform_point3(v.0);
        // Restrict to the ribs. Adjacent upper arms and upper thighs normally
        // meet the shoulder and pelvis. Their attachment seams are excluded.
        let mut candidates: Vec<_> = self
            .points
            .iter()
            .filter_map(|&(group, v)| {
                let p = at(v);
                let inside = if group == 3 {
                    p.x.abs() < 0.57 * self.width
                        && (-0.18 * self.height..1.32 * self.height).contains(&p.y)
                } else {
                    p.x.abs() < 0.36 * self.width
                        && (0.43 * self.height..0.95 * self.height).contains(&p.y)
                };
                inside.then_some((group, p, f32::INFINITY, f32::NEG_INFINITY))
            })
            .collect();
        let mut worst = [0.0_f32; 4];
        if candidates.is_empty() {
            return worst;
        }
        for tri in &self.triangles {
            let [a, b, c] = tri.map(at);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let (ab, ac) = (b - a, c - a);
            let det = ab.xy().perp_dot(ac.xy());
            if det.abs() < 1e-9 {
                continue;
            }
            for (_, p, front, back) in &mut candidates {
                if p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y {
                    continue;
                }
                let d = p.xy() - a.xy();
                let u = d.perp_dot(ac.xy()) / det;
                let v = ab.xy().perp_dot(d) / det;
                if u >= 0. && v >= 0. && u + v <= 1. {
                    let z = a.z + u * ab.z + v * ac.z;
                    *front = front.min(z);
                    *back = back.max(z);
                }
            }
        }
        for (group, p, front, back) in candidates {
            let intrusion = if group == 3 {
                // A lone collar/neck face also intersects rays outside the
                // silhouette. A point is inside only between distinct hits.
                if !(front < p.z && p.z < back) {
                    continue;
                }
                back - p.z
            } else {
                (p.z - front).min(back - p.z)
            };
            worst[group] = worst[group].max(intrusion);
        }
        worst
    }
}

#[test]
fn long_hair_stays_outside_the_dressed_back_during_reach_walk_and_head_turns() {
    use crate::scene::procedural_indoor::humans::hair::HairStyle;
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    // Keep the original long ponytail even when room attendance changes.
    let source = sample_person(
        17_680_755_473_817_749_980,
        63,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    assert_eq!(
        HairStyle::from_id(source.hairstyle),
        Some(HairStyle::Ponytail)
    );
    let mut fixtures = vec![source];
    for (i, style) in [
        HairStyle::Ponytail,
        HairStyle::HighPonytail,
        HairStyle::Braid,
        HairStyle::TwinBraids,
        HairStyle::StraightLong,
        HairStyle::WavyLong,
        HairStyle::CurlyLong,
        HairStyle::LayeredLong,
        HairStyle::Locs,
        HairStyle::Bob,
        HairStyle::AsymmetricBob,
    ]
    .into_iter()
    .enumerate()
    {
        let mut h = sample_person(
            [3010, 3011, 104, 227, 422, 29, 51, 147, 313, 33, 84][i],
            0,
            Vec3::ZERO,
            0.,
            [
                HumanPoseKind::StandingRelaxed,
                HumanPoseKind::StandingWalking,
                HumanPoseKind::StandingReading,
            ][i % 3],
            None,
            false,
        );
        h.set_hairstyle(style);
        h.appearance.as_mut().unwrap().hair_program.drop_m = [0.32, 0.46, 0.58][i % 3];
        fixtures.push(h);
    }
    let mut worst = 0.0_f32;
    let mut samples = 0;
    for h in fixtures {
        let mut t = take(Action::FloorReach);
        t.actor_id = h.id;
        t.facial_motion = FacialMotion::sample(&h, &room, 7.95, false);
        room.humans = vec![h.clone()];
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 160,
            strict: false,
            selected: vec![h.id],
            clearance_fallbacks: vec![],
            actors: vec![t.clone()],
        });
        let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, &h);
        let mut back = RibCage::hair(&body);
        if h.seed == 227 {
            // Move a probe 2 cm inside an actual back triangle. This checks
            // the sign and scale of the garment ray test in the actor's frame.
            let center = |t: &[Vertex; 3]| (t[0].0 + t[1].0 + t[2].0) / 3.;
            let triangle = back
                .triangles
                .iter()
                .filter(|t| {
                    let p = back.rest_from_actor.transform_point3(center(t));
                    p.x.abs() < 0.16 * back.width
                        && (0.64 * back.height..0.86 * back.height).contains(&p.y)
                })
                .max_by(|a, b| {
                    let local =
                        |t: &[Vertex; 3]| back.rest_from_actor.transform_point3(center(t)).z;
                    local(a).total_cmp(&local(b))
                })
                .unwrap();
            let behind = back
                .rest_from_actor
                .inverse()
                .transform_vector3(0.02 * Vec3::Z);
            let outer_triangle = *triangle;
            let v = Vertex(center(triangle) - behind, triangle[0].1);
            let original = std::mem::replace(&mut back.points, vec![(3, v)]);
            let bind = Frame {
                face: None,
                fingers: Default::default(),
                bones: [Mat4::IDENTITY; 21],
                joints: body.local_joints.as_slice().try_into().unwrap(),
                head: body.local_head_rotation,
            };
            let injected = back.depth(&body, &bind)[3];
            assert!(
                injected > 0.019,
                "back-surface positive control: {injected}"
            );
            let saved = std::mem::replace(&mut back.triangles, vec![outer_triangle]);
            assert_eq!(
                back.depth(&body, &bind)[3],
                0.,
                "an isolated face encloses no cloth volume"
            );
            back.triangles = saved;
            eprintln!("HAIR_CONTROL injected_depth_m={injected:.5}");
            back.points = original;
        }
        assert!(
            back.points.len() > 10,
            "rear hair probes: seed {} style {} count {}",
            h.seed,
            h.hairstyle,
            back.points.len()
        );
        let mut deepest = 0.0_f32;
        for action in [
            Action::FloorReach,
            Action::Reach,
            Action::Look,
            Action::Walk,
        ] {
            if action == Action::Walk {
                t = super::super::walking::walk(&h, h.seed);
            }
            t.action = action;
            t.sample_floor_motion(93000, &h, 160);
            t.sample_gestures(93000, &h, 160, 399);
            if action == Action::Look {
                let mut legacy = t.clone();
                legacy.facial_motion = None;
                for f in legacy.clip(160, &h, &body).0.iter().step_by(8) {
                    deepest = deepest.max(back.depth(&body, f)[3]);
                    samples += 1;
                }
            }
            for f in t.clip(160, &h, &body).0.iter().step_by(8) {
                deepest = deepest.max(back.depth(&body, f)[3]);
                samples += 1;
            }
        }
        eprintln!(
            "HAIR_GARMENT style={:?} seed={} posterior_probes={} deepest_m={deepest:.5}",
            HairStyle::from_id(h.hairstyle),
            h.seed,
            back.points.len()
        );
        worst = worst.max(deepest);
    }
    eprintln!("HAIR_RESULT samples={samples} deepest_m={worst:.5}");
    assert!(worst < 0.003, "hair inside dressed back: {worst}");
}
