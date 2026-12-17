use super::*;
use crate::scene::procedural_indoor::humans::body;
use bevy::mesh::VertexAttributeValues;

mod displays;
mod pages;
mod teaching;

fn motion(seed: u64) -> FacialMotion {
    FacialMotion {
        seed,
        seconds: 7.95,
        speaking: seed.is_multiple_of(2),
        articulated: true,
    }
}

fn uvs(mesh: &Mesh) -> &[[f32; 2]] {
    let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap() else {
        panic!("expected an eye chart")
    };
    uv
}

#[test]
fn both_moving_charts_converge_and_recover_the_fitted_iris_after_arbitrary_seeks() {
    for (seed, pose) in [
        (12, HumanPoseKind::StandingReading),
        (43, HumanPoseKind::StandingWalking),
        (61, HumanPoseKind::StandingPreparing),
        (422, HumanPoseKind::StandingConversation),
    ] {
        let h = sample_person(seed, 0, Vec3::ZERO, 0., pose, None, false);
        let body = body::build_expressive(&h);
        let rig = body.facial_rig.as_ref().unwrap();
        let gaze = Gaze::fit(&body, motion(seed), None, true).unwrap();
        let eye = &body.parts[&HumanSurface::Eye];
        let mut mesh = eye.clone().into_mesh_base();
        let head = rig.head;
        let frame = pose::Frame {
            joints: body.local_joints.as_slice().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            head,
            fingers: default(),
            face: None,
        };
        let clip = Clip(vec![frame.clone(), frame]);
        let mut peak = 0_f32;
        let mut saved = vec![];
        for t in [0.44, 0.17, 0.6, 0.3, 0.87, 0., 1., 0.44] {
            let target = gaze.target(&clip, t, &clip.0[0], None);
            assert!((target.length() - gaze.rest.length()).abs() < 1e-5);
            gaze.apply(&mut mesh, &clip, t, &clip.0[0], None);
            let uv = uvs(&mesh);
            if t == 0. || t == 1. {
                assert_eq!(uv, eye.uvs);
            }
            if t == 0.44 {
                if saved.is_empty() {
                    saved = uv.to_vec();
                } else {
                    assert_eq!(uv, saved);
                }
            }
            let mut seen = [false; 2];
            for s in &gaze.sites {
                seen[s.eye] = true;
                // Reconstruct from the actual fitted vertex and the common
                // target, independent of the runtime delta and stored indices.
                let to = target - gaze.offsets[s.eye];
                let [u, v] = eyes::basis(to.normalize(), s.eye);
                let p = head.inverse() * (Vec3::from(eye.positions[s.index]) - rig.eyes[s.eye]);
                let radius = h.eye_optics().unwrap().iris_radius_m;
                let expected = Vec2::splat(0.5)
                    + Vec2::new(p.dot(u), p.dot(v)) / (2. * eyes::CHART_EXTENT * radius);
                let actual = Vec2::from(uv[s.index]);
                assert!(
                    expected.distance(actual) < 0.0001,
                    "seed {seed} expected {expected} actual {actual}"
                );
                peak = peak.max(actual.distance(s.uv));
            }
            assert_eq!(seen, [true, true]);
            for (initial, current) in eye.uvs.iter().zip(uv) {
                if *initial == [0., 0.] {
                    assert_eq!(initial, current);
                }
            }
            let mut updated = eye.clone();
            updated.uvs.copy_from_slice(uv);
            let diameter = eyes::tests::mesh_iris_diameter(&updated);
            assert!((diameter - 2. * h.eye_optics().unwrap().iris_radius_m).abs() < 0.00001);
        }
        assert!(peak > 0.002, "no visible shift {seed}");
    }
}

#[test]
fn timing_is_seeded_anticipates_turns_and_respects_near_work() {
    let person = sample_person(
        12,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingReading,
        None,
        false,
    );
    let body = body::build_expressive(&person);
    let head = body.local_head_rotation;
    let frame = pose::Frame {
        joints: body.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        head,
        fingers: default(),
        face: None,
    };
    let mut clip = Clip(vec![frame; 160]);
    for f in &mut clip.0[80..] {
        f.head *= Quat::from_rotation_y(0.35);
    }
    let mut patterns = std::collections::BTreeSet::new();
    for seed in 0..128 {
        let gaze = Gaze::fit(&body, motion(seed), None, true).unwrap();
        assert!(gaze.rest.length() < 1.1);
        let mut bins = Vec::new();
        for i in 0..160 {
            let t = i as f32 / 159.;
            let target = gaze.target(&clip, t, &clip.normalized(t), None);
            assert!(gaze.rest.angle_between(target) < 0.075);
            bins.push(((angles(target).x - angles(gaze.rest).x) * 100.).round() as i32);
        }
        patterns.insert(bins);
    }
    assert_eq!(patterns.len(), 128);
    let mut gaze = Gaze::fit(&body, motion(22), None, true).unwrap();
    gaze.anchors.clear();
    let lead = gaze.target(&clip, 79. / 159., &clip.0[79], None);
    assert!(angles(lead).x < angles(gaze.rest).x - 0.02);
    assert!(
        angles(gaze.target(&clip, 110. / 159., &clip.0[110], None)).distance(angles(gaze.rest))
            < 1e-5
    );
    assert!(Gaze::fit(
        &body,
        FacialMotion {
            seconds: f32::INFINITY,
            ..motion(1)
        },
        None,
        true
    )
    .is_none());
}

#[test]
#[ignore = "interleaved CPU cost of independent gaze on a fitted, animated conference speaker"]
fn eye_chart_playback_cost() {
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    use std::{hint::black_box, time::Instant};
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::Conference, 0.65, 0, 1.).unwrap();
    let h = room
        .humans
        .iter()
        .find(|h| h.pose.seated() && h.chair.is_some())
        .unwrap();
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    a.facial_motion = Some(motion(h.seed));
    a.action = SupportedAction::Seated {
        hands: [SeatedHandMotion::Still, SeatedHandMotion::Wrist],
    };
    a.seated_gesture = Some(SeatedGesture::Explain);
    room.supported_activities.push(a.clone());
    let mut body = body::build_for_scene(&room, h);
    let actor = Participant::new(a, &mut body, h).unwrap();
    let gaze = actor.gaze.as_deref().unwrap();
    let mut surfaces = actor
        .skin
        .parts
        .iter()
        .map(|(kind, indices)| {
            let mesh = body.parts[kind].clone().into_mesh();
            (
                *kind,
                indices,
                SurfaceRest::new(&mesh, indices, &actor.changing),
                mesh,
            )
        })
        .collect::<Vec<_>>();
    let mut pose = actor.sample;
    let mut palette = actor.matrices;
    let mut timings: [Vec<f64>; 2] = default();
    let mut uv_us = vec![];
    for i in 0..104 {
        for path in [i % 2, 1 - i % 2] {
            let t = i as f32 / 104.;
            let start = Instant::now();
            actor.clip.sample_into(t, &mut pose);
            for &j in &actor.moving_palette {
                palette[j] = SkinTransform::from_matrix(actor.skin.palette[j].matrix(&pose));
            }
            for (kind, indices, rest, mesh) in &mut surfaces {
                black_box(rest.deform(mesh, indices, &palette));
                if path == 1 && *kind == HumanSurface::Eye {
                    let eye_start = Instant::now();
                    gaze.apply(mesh, &actor.clip, t, &pose, None);
                    uv_us.push(eye_start.elapsed().as_secs_f64() * 1e6);
                }
                black_box(mesh);
            }
            if i >= 8 {
                timings[path].push(start.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    eprintln!(
        "EYE_PLAYBACK actor={} sites={} median_full_skin_us={:?} median_uv_us={:.2}",
        h.id,
        gaze.sites.len(),
        timings.map(median),
        median(uv_us)
    );
}

#[test]
fn revisiting_the_same_body_phase_updates_only_the_face_and_recovers_on_seek() {
    use crate::camera::{Playback, PlaybackMode};
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let mut room =
        IndoorManifest::generate_with_humans(93006, IndoorLayout::Conference, 0.65, 0, 1.).unwrap();
    let config = crate::human_motion::HumanMotionConfig {
        engine: crate::human_motion::HumanMotionEngine::Procedural,
        max_actors: 16,
        fraction: 1.,
        locomotion_fraction: 0.,
        frames: 640,
        ..default()
    };
    fast::select(&mut room, &config);
    let mut a = room
        .supported_activities
        .iter()
        .find(|a| a.facial_motion.is_some_and(|p| p.speaking))
        .unwrap()
        .clone();
    let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let mut body = body::build_for_scene(&room, h);
    // The headrest holds this actor's head. Seek by exactly whole cycles.
    a.head_still = true;
    a.table_attention = None;
    a.cadence_variation = 0.;
    a.start_cycle = 0.;
    a.cycles = 8.;
    assert!(a.fits_actor(h));
    let actor = Participant::new(a, &mut body, h).unwrap();
    let mut app = App::new();
    app.init_resource::<Assets<Mesh>>()
        .insert_resource(Playback {
            mode: PlaybackMode::Still,
            ..default()
        })
        .add_systems(Update, super::super::apply);
    let world = app.world_mut();
    let root = world
        .spawn((
            actor,
            IndoorHumanInstance {
                id: h.id,
                local_joints: body.local_joints.clone(),
                local_head_rotation: body.local_head_rotation,
            },
            Aabb::default(),
        ))
        .id();
    let [skin, eye] = [HumanSurface::Skin, HumanSurface::Eye].map(|surface| {
        let mesh = body.parts[&surface].clone().into_mesh_base();
        let handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
        world.spawn((
            ChildOf(root),
            Mesh3d(handle.clone()),
            IndoorHumanSurface(surface),
            Aabb::default(),
        ));
        handle
    });
    let mut sample = |t| {
        app.world_mut().resource_mut::<Playback>().progress = t;
        app.update();
        let world = app.world();
        let meshes = world.resource::<Assets<Mesh>>();
        let pose = world.get::<IndoorHumanInstance>(root).unwrap();
        let p = meshes
            .get(&skin)
            .unwrap()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        (
            pose.local_joints.clone(),
            p.to_vec(),
            uvs(meshes.get(&eye).unwrap()).to_vec(),
        )
    };
    let first = sample(0.);
    let mut changes = [0; 2];
    for i in 1..=8 {
        let next = sample(i as f32 / 8.);
        assert_eq!(first.0, next.0);
        changes[0] += usize::from(first.1 != next.1);
        changes[1] += usize::from(first.2 != next.2);
    }
    assert!(changes.iter().all(|&n| n >= 3), "{changes:?}");
    assert!(first == sample(0.) && first == sample(0.));
    eprintln!("HELD_HEAD same_phase_seeks=8 skin_and_eye_changes={changes:?}");
}

#[test]
fn free_actors_can_hold_a_fixation_across_either_clip_boundary() {
    let h = sample_person(
        43,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let mut body = body::build_expressive(&h);
    let head = body.local_head_rotation;
    let frame = pose::Frame {
        joints: body.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        head,
        fingers: default(),
        face: None,
    };
    let clip = Clip(vec![frame.clone(), frame]);
    let mut shifted = [[0; 2]; 2];
    for (i, version) in [461, 462].into_iter().enumerate() {
        let rig = body.facial_rig.as_mut().unwrap();
        rig.generator_version = version;
        rig.take_seconds = Some(7.95);
        for seed in 0..96 {
            let gaze = Gaze::fit(&body, motion(seed), None, true).unwrap();
            for (edge, total) in shifted[i].iter_mut().enumerate() {
                let target = |t| gaze.target(&clip, t, &clip.0[0], None);
                let start = target(edge as f32);
                let adjacent = target(if edge == 0 { 0.0001 } else { 0.9999 });
                assert!(start.angle_between(adjacent) < 0.01);
                assert!(start.angle_between(gaze.rest) < 0.185);
                *total += usize::from(start != gaze.rest);
            }
        }
    }
    eprintln!("ONGOING_GAZE shifted_of_96_old_new={shifted:?}");
    assert_eq!(shifted[0], [0, 0]);
    assert!(shifted[1].iter().all(|n| (46..94).contains(n)));
}

#[test]
fn near_work_stays_by_the_hands_during_fitted_looks() {
    use crate::{human_motion::HumanMotionConfig, scene::procedural_indoor::layout::IndoorLayout};
    let cfg = HumanMotionConfig::parse(
        r#"{"engine":"procedural","frames":160,"fraction":1,"locomotion_fraction":0,
        "prompt_sampling":{"gesture":0,"exercise":0,"dance":0,"idle":1,"floor":0}}"#,
    )
    .unwrap();
    let mut room = IndoorManifest::generate(94300, IndoorLayout::OpenOffice, 0.65, 0).unwrap();
    let mut error = [0f32; 2];
    let mut samples = 0;
    for seed in 12..24 {
        let pose = if seed % 2 == 0 {
            HumanPoseKind::StandingReading
        } else {
            HumanPoseKind::StandingPreparing
        };
        room.humans = vec![sample_person(seed, 0, Vec3::ZERO, 0., pose, None, false)];
        fast::select(&mut room, &cfg);
        let take = &room.fast_human_motion.as_ref().unwrap().actors[0];
        assert_eq!(take.action, fast::Action::Look);
        let h = &room.humans[0];
        let mut body = body::build_for_scene(&room, h);
        let clip = take.clip(cfg.frames, h, &body);
        let clock = take.facial_motion.unwrap();
        let free = Gaze::fit(&body, clock, None, false).unwrap();
        assert!(free.work.is_none());
        let actor = Participant::from_clip(Some(clock), None, &mut body, clip).unwrap();
        let gaze = actor.gaze.as_deref().unwrap();
        let work = gaze.work.as_ref().unwrap();
        let mut scratch = actor.clip.0[0].clone();
        for i in 0..=318 {
            let t = i as f32 / 318.;
            actor.clip.sample_into(t, &mut scratch);
            assert_eq!(&scratch.joints[5..13], &body.local_joints[5..13]);
            let eye = scratch.bones[4].transform_point3(work.midpoint);
            for (k, model) in [&free, gaze].into_iter().enumerate() {
                let target = model.target(&actor.clip, t, &scratch, None);
                let a = angles(target);
                assert!(a.x.abs() <= 0.401 && (-0.521..=0.241).contains(&a.y));
                let ray = scratch.head * target;
                error[k] += ray.angle_between(work.point - eye);
            }
            samples += 1;
        }
    }
    eprintln!(
        "NEAR_WORK samples={samples} mean_target_drift_deg={:?}",
        error.map(|e| (e / samples as f32).to_degrees())
    );
    assert!(error[1] < error[0] * 0.75);
}
