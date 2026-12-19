//! Test the posed skin and clothes. Cast a line through the actual garment
//! triangles at each candidate point and measure depth inside the rib cage.
use super::*;

#[derive(Clone, Copy)]
struct Vertex(Vec3, usize);

#[derive(Clone, Copy, PartialEq)]
enum Fall {
    Front,
    Back,
}

pub(super) struct RibCage {
    triangles: Vec<[Vertex; 3]>,
    points: Vec<(usize, Vertex)>,
    rest_from_actor: Mat4,
    width: f32,
    height: f32,
    fall: Option<Fall>,
}

impl RibCage {
    pub(super) fn fitted(body: &HumanAssembly) -> Self {
        Self::new(body, None, false)
    }

    pub(super) fn hair(body: &HumanAssembly) -> Self {
        Self::new(body, Some(Fall::Back), false)
    }

    /// Include every fitted forearm and finger vertex, even when the hand
    /// uses the independent gesture palette. Sampling misses cuff contacts
    /// when a seam or garment tessellation changes the vertex order.
    pub(super) fn dressed_arms(body: &HumanAssembly) -> Self {
        Self::new(body, None, true)
    }

    fn new(body: &HumanAssembly, fall: Option<Fall>, full_arms: bool) -> Self {
        let hair = fall.is_some();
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
            ) || (fall == Some(Fall::Front) && surface == HumanSurface::Seam)
            {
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
            let binding = &body.groom_binding;
            let sampled = match fall {
                Some(Fall::Back) => binding.rear_locks.clone(),
                Some(Fall::Front) => binding.rear_locks.end..binding.fringe_vertices.start,
                None => 0..part.positions.len(),
            };
            for i in sampled.step_by(if hair || full_arms { 1 } else { 23 }) {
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
                if full_arms {
                    let bone = digits::body_bone(k as usize);
                    if matches!(
                        surface,
                        HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top
                    ) && matches!(bone, 6..=8 | 10..=12)
                    {
                        points.push((1, v));
                    }
                    if i % 23 != 0 || matches!(bone, 6..=8 | 10..=12) {
                        continue;
                    }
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
            fall,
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
        project(
            &mut candidates,
            self.triangles.iter().map(|tri| tri.map(at)),
        );
        for (group, p, front, back) in candidates {
            let intrusion = if group == 3 {
                // A lone collar/neck face also intersects rays outside the
                // silhouette. A point is inside only between distinct hits.
                if !(front < p.z && p.z < back) {
                    continue;
                }
                if self.fall == Some(Fall::Front) {
                    p.z - front
                } else {
                    back - p.z
                }
            } else {
                (p.z - front).min(back - p.z)
            };
            worst[group] = worst[group].max(intrusion);
        }
        worst
    }
}

/// Check the visible front in the ordinary, unskinned mesh as well.
/// Measure against triangles emitted for the garment, independently of
/// the coarser support field used to fit the locks.
fn front_of_shirt(body: &HumanAssembly, bound: &HumanAssembly) -> (usize, f32) {
    let j = &body.local_joints;
    let local = Mat4::from_rotation_translation(
        crate::scene::procedural_indoor::humans::rig::cranial_rotation(j, 0.),
        j[0],
    )
    .inverse();
    let width = j[9].distance(j[5]);
    let height = j[2].distance(j[0]);
    let groom = &body.groom_binding;
    let hair = &body.parts[&HumanSurface::Hair];
    let mut tips = hair.positions[groom.rear_locks.end..groom.fringe_vertices.start]
        .iter()
        .map(|&p| local.transform_point3(p.into()))
        .filter(|p| p.x.abs() < width * 0.54 && (0.12 * height..height * 1.10).contains(&p.y))
        .map(|p| (3, p, f32::INFINITY, f32::NEG_INFINITY))
        .collect::<Vec<_>>();
    if tips.is_empty() {
        return (0, 0.);
    }
    // A hand resting in front of the chest can be much nearer than
    // the collar. Reuse the shoulder labels from the matching bind mesh.
    let skin = bound.activity_skin.as_ref().unwrap();
    for surface in [HumanSurface::Top, HumanSurface::Shirt, HumanSurface::Seam] {
        if let Some(part) = body.parts.get(&surface) {
            if part.indices.is_empty() {
                continue;
            }
            assert!(
                bound.parts[&surface].indices == part.indices
                    && bound.parts[&surface].positions == part.positions
            );
            project(
                &mut tips,
                part.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|indices| {
                        indices.iter().all(|&i| {
                            matches!(
                                skin.palette[skin.parts[&surface][i as usize] as usize].bones[0],
                                0..=5 | 9
                            )
                        })
                    })
                    .map(|indices| {
                        indices.map(|i| local.transform_point3(part.positions[i as usize].into()))
                    }),
            );
        }
    }
    let mut hits = 0;
    let mut deepest = 0.0_f32;
    for (_, p, front, back) in tips {
        if back - front > 0.1 {
            deepest = deepest.max(p.z - front);
            hits += 1;
        }
    }
    (hits, deepest)
}

#[test]
fn front_lengths_clear_the_sweater_and_raised_lapels() {
    use crate::scene::procedural_indoor::humans::{body, build_human};
    // Look down in knitwear, stand in a blazer with locs, lean into
    // a cardigan and sit in a jacket with layered sections.
    for (seed, slug) in [
        (5_021_440, 12_020_791_543_138_118_741),
        (5_020_319, 12_174_723_373_166_053_834),
        (5_020_336, 373_197_941_604_474_042),
        (5_020_336, 4_568_033_615_983_757_495),
    ] {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
        let wearer = room.wearer(slug);
        let mut earlier = wearer.clone();
        let cut = &mut earlier.appearance.as_mut().unwrap().hair_program;
        assert!(cut.collar_drape);
        cut.collar_drape = false;
        let original = build_human(&earlier);
        let current = build_human(wearer);
        let body = body::build_gesturing(wearer);
        let (old_hits, first) = front_of_shirt(&original, &body);
        let (hits, revised) = front_of_shirt(&current, &body);
        assert!(
            old_hits > 8 && hits * 10 >= old_hits * 9 && first > 0.005 && revised < 0.002,
            "{seed} {slug}: {old_hits} {hits} {first} {revised}"
        );
        let check = RibCage::new(&body, Some(Fall::Front), false);
        let bind = Frame {
            joints: body.local_joints.as_slice().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            fingers: [None, None],
            face: None,
            head: body.local_head_rotation,
        };
        assert!(check.points.len() > 8 && check.depth(&body, &bind)[3] < 0.002);
        assert_eq!(original.local_joints, current.local_joints);
        // Creases can split shading normals, but no triangles are added.
        let hair = |a: &HumanAssembly| a.parts[&HumanSurface::Hair].indices.len();
        assert_eq!(hair(&original), hair(&current));
        let before = &original.parts[&HumanSurface::Hair].positions;
        let after = &current.parts[&HumanSurface::Hair].positions;
        let collar = &current.groom_binding;
        assert_eq!(original.groom_binding.rear_locks, collar.rear_locks);
        assert_eq!(
            before[..collar.rear_locks.end],
            after[..collar.rear_locks.end]
        );
        assert_eq!(
            before[collar.fringe_vertices.clone()],
            after[collar.fringe_vertices.clone()]
        );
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

// Each surface triangle only needs to visit points in its horizontal span.
fn project(candidates: &mut [(usize, Vec3, f32, f32)], triangles: impl Iterator<Item = [Vec3; 3]>) {
    candidates.sort_unstable_by(|a, b| a.1.x.total_cmp(&b.1.x));
    for [a, b, c] in triangles {
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let (ab, ac) = (b - a, c - a);
        let det = ab.xy().perp_dot(ac.xy());
        if det.abs() < 1e-9 {
            continue;
        }
        let first = candidates.partition_point(|v| v.1.x < lo.x);
        for (_, p, front, back) in &mut candidates[first..] {
            if p.x > hi.x {
                break;
            }
            if p.y < lo.y || p.y > hi.y {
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
}

/// Probe the lower locks against both the moving torso and the
/// independently built chair. Screen-space proximity alone cannot
/// distinguish the two sides of a slat or a turn through open air.
#[test]
#[ignore = "seated hair, shoulder and backrest during full fast takes"]
fn seated_locks_clear_both_the_jacket_and_the_chair_during_turns() {
    use crate::scene::procedural_indoor::{motion, objects, preparation::SceneGeometry};
    let cfg = HumanMotionConfig::parse(transitions::SEATED_POLICY).unwrap();
    let mut tested = 0;
    let mut moving = 0;
    let mut total = 0;
    let mut max_shirt = 0_f32;
    let mut max_chair = 0_f32;
    let mut crossings = 0;
    let mut tested_locks = 0;
    for seed in (93000..93036).chain(0..24).chain([28, 99, 116, 256]) {
        let (layout, density, people) = if seed >= 93000 {
            (IndoorLayout::Conference, 0.65, 0.85)
        } else {
            (IndoorLayout::Mixed, 0.7, 0.7)
        };
        let mut scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, people).unwrap();
        stage(&mut scene, &cfg);
        select(&mut scene, &cfg);
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare_world(&mut scene, &mut geometry);
        for (h, b) in scene.humans.iter().zip(&geometry.humans) {
            if !h
                .pose_program
                .as_ref()
                .is_some_and(|p| p.pan_posture.is_some())
                || b.groom_binding.rear_locks.is_empty()
            {
                continue;
            }
            let Some(act) = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
            else {
                continue;
            };
            let chair = &scene.objects[h.chair.unwrap()];
            let seat = objects::chairs::seat_surface_height(chair, scene.generator_version);
            let seat_mesh = objects::build_object(chair);
            let mut triangles = Vec::new();
            for g in seat_mesh.parts.values() {
                for face in g.indices.as_chunks::<3>().0 {
                    let tri = face.map(|i| Vec3::from(g.positions[i as usize]));
                    if tri.iter().any(|p| p.y > seat + 0.054) && tri.iter().any(|p| p.z >= 0.030) {
                        triangles.push(tri);
                    }
                }
            }
            let contact = RibCage::hair(b);
            if contact.points.is_empty() {
                continue;
            }
            let clip = b.fast_clip.as_ref().unwrap();
            let skin = b.activity_skin.as_ref().unwrap();
            let mut shirt = 0_f32;
            let mut depth = 0_f32;
            let mut outside = 0_f32;
            let mut turn = 0_f32;
            let first = clip.at(act.phase(0.)).head;
            for t in 0..=24 {
                let frame = clip.at(act.phase(t as f32 / 24.));
                turn = turn.max(first.angle_between(frame.head));
                shirt = shirt.max(contact.depth(b, &frame)[3]);
                let m: Vec<_> = skin
                    .palette
                    .iter()
                    .map(|binding| binding.matrix(&frame))
                    .collect();
                let mut locks: Vec<_> = contact
                    .points
                    .iter()
                    .map(|&(g, v)| {
                        (
                            g,
                            m[v.1].transform_point3(v.0),
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                        )
                    })
                    .collect();
                project(&mut locks, triangles.iter().copied());
                for (_, p, front, rear) in locks {
                    if !front.is_finite() || front < 0.03 || p.y < seat + 0.054 {
                        continue;
                    }
                    tested_locks += 1;
                    depth = depth.max(p.z - front);
                    outside = outside.max(p.z - rear);
                }
                total += 1;
            }
            eprintln!("BOTH_SIDES {seed} {} cut={} turn={:.2} shirt={shirt:.5} chair={depth:.5} beyond={outside:.5}",h.id,h.hairstyle,turn.to_degrees());
            tested += 1;
            moving += usize::from(turn > 0.1);
            crossings += usize::from(outside > 0.001);
            max_shirt = max_shirt.max(shirt);
            max_chair = max_chair.max(depth);
        }
    }
    eprintln!("BOTH_SIDES {tested} sitters {moving} turns {total} frames {tested_locks} lock samples over chair {crossings} through, shoulder {max_shirt:.6} chair {max_chair:.6}");
    assert!(tested >= 125 && moving >= 100 && total >= 3100 && tested_locks > 4_000_000);
    // Allow surface contact and modest compression against the cushion.
    // Passing through the rear of the backrest is always a failure.
    assert!(max_chair < 0.019);
    assert!(max_shirt < 0.003);
    assert_eq!(crossings, 0);
}
