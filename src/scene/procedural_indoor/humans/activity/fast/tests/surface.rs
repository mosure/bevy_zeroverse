use super::*;
use crate::scene::procedural_indoor::humans::activity::pose::Frame;
mod contact;
mod limbs;

#[test]
fn paced_walking_arms_clear_the_dressed_chest_through_swing_and_greeting() {
    let mut deepest = [0_f32; 2];
    let mut baseline = deepest;
    let mut keys = 0;
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
        let ribs = contact::RibCage::fitted(&body);
        for gestures in [false, true] {
            let mut old = walking::walk_version(&h, seed, 401);
            let mut new = walking::walk_version(&h, seed, 402);
            if gestures {
                old.sample_gestures(seed, &h, 180, 401);
                new.sample_gestures(seed, &h, 180, 402);
            }
            for (t, peak) in [(&old, &mut baseline), (&new, &mut deepest)] {
                for f in t.clip(180, &h, &body).0.iter().step_by(5) {
                    let d = ribs.depth(&body, f);
                    for i in 0..2 {
                        peak[i] = peak[i].max(d[i]);
                    }
                    keys += 1;
                }
            }
        }
    }
    eprintln!("WALK_SURFACE old_new_source_keys={keys} control_face_forearm_m={baseline:?} current_face_forearm_m={deepest:?}");
    assert!(
        deepest[0] < 0.003 && deepest[1] <= baseline[1] + 0.003,
        "{deepest:?} control {baseline:?}"
    );
}

#[test]
fn coiled_and_clippered_crowns_and_brows_stay_on_the_head_during_a_turn() {
    use crate::scene::procedural_indoor::humans::{body::build_for_scene, hair::HairStyle};
    let mut room = IndoorManifest::generate(543, IndoorLayout::Coworking, 0.52, 0).unwrap();
    for style in [
        HairStyle::TightCurls,
        HairStyle::Afro,
        HairStyle::Buzz,
        HairStyle::SidePart,
        HairStyle::Swept,
        HairStyle::Pixie,
    ] {
        let coiled = matches!(style, HairStyle::TightCurls | HairStyle::Afro);
        let h = (0..2048)
            .map(|seed| {
                sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    HumanPoseKind::StandingRelaxed,
                    None,
                    false,
                )
            })
            .find(|h| h.hairstyle == style as u8 && (coiled || h.worn_clipper().is_some()))
            .unwrap();
        let mut look = take(Action::Look);
        look.actor_id = h.id;
        room.humans = vec![h.clone()];
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 160,
            strict: false,
            selected: vec![h.id],
            clearance_fallbacks: vec![],
            actors: vec![look.clone()],
        });
        let body = build_for_scene(&room, &h);
        let skin = body.activity_skin.as_ref().unwrap();
        let mut old = h.clone();
        let cut = &mut old.appearance.as_mut().unwrap().hair_program;
        cut.coil_groups = None;
        cut.clipper = None;
        old.pose_program
            .as_mut()
            .unwrap()
            .expression
            .as_mut()
            .unwrap()
            .eyes = None;
        let control = build_for_scene(&room, &old);
        assert_eq!(body.local_joints, control.local_joints);
        assert_eq!(
            body.parts[&HumanSurface::Eye].positions,
            control.parts[&HumanSurface::Eye].positions
        );
        let extra = body.parts[&HumanSurface::Hair].indices.len() as isize
            - control.parts[&HumanSurface::Hair].indices.len() as isize;
        if coiled {
            assert!(
                (80 * 3..=160 * 80 * 3).contains(&extra),
                "{style:?} extra indices {extra}"
            );
        } else {
            assert!(extra <= 0, "{style:?} clipper taper added triangles");
        }
        let clip = look.clip(160, &h, &body);
        assert!(clip
            .0
            .iter()
            .any(|f| clip.0[0].head.angle_between(f.head) > 0.15));
        for surface in [HumanSurface::Hair, HumanSurface::Brow, HumanSurface::Eye] {
            let part = &body.parts[&surface];
            let bindings = &skin.parts[&surface];
            assert_eq!(part.positions.len(), bindings.len());
            for f in clip.0.iter().step_by(23) {
                for (&p, &i) in part.positions.iter().zip(bindings).step_by(5) {
                    let p = Vec3::from_array(p);
                    let at = skin.palette[i as usize].matrix(f).transform_point3(p);
                    assert!(at.distance(f.bones[4].transform_point3(p)) < 0.00001);
                }
            }
        }
    }
}

#[test]
fn exposed_fringe_tucked_buns_and_spectacles_follow_the_turning_head() {
    use crate::scene::procedural_indoor::humans::{body::build_gesturing, hair::HairStyle};
    for (seed, style) in [
        (38, HairStyle::Bob),
        (119, HairStyle::Pixie),
        (423, HairStyle::WavyLong),
        (21, HairStyle::Bun),
        (52, HairStyle::Bun),
    ] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        h.set_hairstyle(style);
        h.glasses = true;
        let p = &mut h.appearance.as_mut().unwrap().hair_program;
        p.bangs = 0.88;
        p.fit_style(h.seed, style);
        let body = build_gesturing(&h);
        let hair = &body.parts[&HumanSurface::Hair];
        let fall = &body.groom_binding.fall_indices;
        let ids = if style == HairStyle::Bun {
            &hair.indices[fall.clone()]
        } else {
            &hair.indices[fall.end..]
        };
        assert!(!ids.is_empty());
        let skin = body.activity_skin.as_ref().unwrap();
        let mut look = take(Action::Look);
        look.actor_id = h.id;
        let clip = look.clip(160, &h, &body);
        assert!(clip
            .0
            .iter()
            .any(|f| f.head.angle_between(clip.0[0].head) > 0.15));
        for surface in [
            HumanSurface::Hair,
            HumanSurface::Brow,
            HumanSurface::Eyewear,
        ] {
            let part = &body.parts[&surface];
            let indices = if surface == HumanSurface::Hair {
                ids
            } else {
                &part.indices
            };
            for f in clip.0.iter().step_by(17) {
                for &i in indices.iter().step_by(7) {
                    let p = Vec3::from_array(part.positions[i as usize]);
                    let binding = skin.parts[&surface][i as usize] as usize;
                    let p_moved = skin.palette[binding].matrix(f).transform_point3(p);
                    assert!(p_moved.distance(f.bones[4].transform_point3(p)) < 1e-5);
                }
            }
        }
    }
}

#[test]
fn loc_roots_follow_the_head_and_rear_lengths_clear_moving_clothing() {
    use crate::scene::procedural_indoor::humans::{body::build_gesturing, hair::HairStyle};
    let mut peak = 0_f32;
    let mut frames = 0;
    for (seed, pose, length) in [
        (52, HumanPoseKind::StandingWalking, 0.88),
        (79, HumanPoseKind::SeatedTalking, 0.18),
        (132, HumanPoseKind::SeatedTalking, 1.),
    ] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            pose,
            pose.seated().then_some(0),
            false,
        );
        h.set_hairstyle(HairStyle::Locs);
        let cut = &mut h.appearance.as_mut().unwrap().hair_program;
        cut.drop_m = 0.43;
        cut.loc_cut.as_mut().unwrap().length_fraction = length;
        let body = build_gesturing(&h);
        let clip = if pose.seated() {
            let activity = SupportedActivity::sample(&h, 1.).unwrap();
            Clip::new(&activity, &h, &body).0
        } else {
            walking::walk_version(&h, seed, 402).clip(160, &h, &body).0
        };
        let skin = body.activity_skin.as_ref().unwrap();
        let hair = &body.parts[&HumanSurface::Hair];
        let roots: std::collections::BTreeSet<_> = hair.indices
            [body.groom_binding.fall_indices.clone()]
        .iter()
        .map(|&i| i as usize)
        .filter(|&i| hair.uvs[i][1] == 0.)
        .collect();
        assert!(roots.len() >= 160);
        let back = contact::RibCage::hair(&body);
        let mut local_peak = 0.0_f32;
        for f in clip.iter().step_by(4) {
            for &i in &roots {
                let rest = Vec3::from(hair.positions[i]);
                let binding = skin.parts[&HumanSurface::Hair][i] as usize;
                let at = skin.palette[binding].matrix(f).transform_point3(rest);
                assert!(at.distance(f.bones[4].transform_point3(rest)) < 1e-5);
            }
            local_peak = local_peak.max(back.depth(&body, f)[3]);
            frames += 1;
        }
        println!(
            "actor {seed} {pose:?}, posterior intrusion {:.3} mm",
            local_peak * 1000.
        );
        peak = peak.max(local_peak);
    }
    println!(
        "seated and walking locs, {frames} poses, maximum posterior garment intrusion {:.3} mm",
        peak * 1000.
    );
    assert!(frames >= 55 && peak < 0.003);
}

/// Check the dressed surface in the coordinate frame of the exported chest.
/// A perfect joint trajectory can still leave the shirt behind the shoulders.
struct Probes {
    chest: Vec<(Vec3, usize)>,
    shoulders: [Vec<(Vec3, usize)>; 2],
}

impl Probes {
    fn new(body: &HumanAssembly) -> Self {
        let skin = body.activity_skin.as_ref().unwrap();
        let j = &body.local_joints;
        let spine = j[2] - j[0];
        let right = (j[9] - j[5]).normalize();
        let width = j[9].distance(j[5]);
        let mut chest = Vec::new();
        let mut shoulders = [vec![], vec![]];
        let limb_or_head: [bool; digits::SKIN_BONES] = std::array::from_fn(|i| i >= 4);
        for (&surface, part) in &body.parts {
            if !matches!(
                surface,
                HumanSurface::Top | HumanSurface::Shirt | HumanSurface::Skin
            ) {
                continue;
            }
            for (v, &b) in part.positions.iter().zip(&skin.parts[&surface]).step_by(3) {
                let p = Vec3::from(*v);
                let d = p - j[0];
                let h = d.dot(spine) / spine.length_squared();
                // Underarm cloth can bend with the sleeve. The independent
                // rigid chest check uses vertices fully weighted to the trunk.
                if (0.65..0.94).contains(&h)
                    && d.dot(right).abs() < width * 0.29
                    && skin.palette[b as usize]
                        .first_moving_bone(&limb_or_head)
                        .is_none()
                {
                    chest.push((p, b as usize));
                }
                for (i, k) in [5, 9].into_iter().enumerate() {
                    let primary = usize::from(skin.palette[b as usize].bones[0]);
                    if (primary <= 3 || primary == k)
                        && p.distance_squared(j[k]) < (0.25 * width).powi(2)
                    {
                        shoulders[i].push((p, b as usize));
                    }
                }
            }
        }
        assert!(
            chest.len() >= 12 && shoulders.iter().all(|s| s.len() >= 8),
            "chest {}, shoulders {:?}, width {width}",
            chest.len(),
            shoulders.each_ref().map(Vec::len)
        );
        Self { chest, shoulders }
    }

    fn errors(&self, body: &HumanAssembly, f: &Frame) -> [f32; 2] {
        let skin = body.activity_skin.as_ref().unwrap();
        let m: Vec<_> = skin.palette.iter().map(|b| b.matrix(f)).collect();
        let mut errors = [0.0_f32; 2];
        for &(p, b) in &self.chest {
            let at = m[b].transform_point3(p);
            errors[0] = errors[0].max(at.distance(f.bones[2].transform_point3(p)));
        }
        for (i, k) in [5, 9].into_iter().enumerate() {
            for &(p, b) in &self.shoulders[i] {
                let radius = p.distance(body.local_joints[k]);
                errors[1] = errors[1].max(m[b].transform_point3(p).distance(f.joints[k]) - radius);
            }
        }
        errors
    }
}

#[test]
fn dressed_torso_and_shoulders_follow_the_fitted_pose() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    // The archived 93000/63 desk worker from generator 402. Keep the actual
    // wearer and chair fit when newer furniture changes the room's object IDs.
    let mut reported = sample_person(
        1_786_252_594_154_804_658,
        63,
        Vec3::ZERO,
        0.,
        HumanPoseKind::SeatedWorking,
        Some(4),
        false,
    );
    reported.head_yaw = -0.11735908;
    let fitted = reported.pose_program.as_mut().unwrap();
    fitted.chair_seat_height_m = Some(0.5090577);
    fitted.stance = 0.23772189;
    fitted.stride = 0.0094405385;
    fitted.arm_reach = [0.61994684, 0.42597094];
    fitted.arm_elevation = [-0.046873063, -0.27469724];
    fitted.arm_sweep = [0.36718342, 0.3042533];
    reported.joints = fitted.solve(
        reported.stature,
        reported.build,
        reported.shoulder_width,
        true,
    );
    crate::scene::procedural_indoor::humans::update_bounds(&mut reported);
    // Use the same dressed worker both at the desk and after rising. The
    // standing squat solver assumes a standing pelvis and two planted feet.
    room.humans = vec![reported.clone()];
    assert!(reported.pose.seated());
    select(&mut room, &policy());
    let seat = room
        .supported_activities
        .iter()
        .find(|a| a.actor_id == reported.id)
        .unwrap();
    assert!(matches!(seat.action, SupportedAction::Seated { .. }));
    let seated_body =
        crate::scene::procedural_indoor::humans::body::build_for_scene(&room, &reported);
    let seat_clip = Clip::new(seat, &reported, &seated_body);
    let seated_ribs = contact::RibCage::fitted(&seated_body);
    for f in seat_clip.0.iter().step_by(4) {
        assert!(seated_ribs.depth(&seated_body, f)[..3]
            .iter()
            .all(|&d| d < 0.012));
    }
    let mut incompatible = room.fast_human_motion.clone().unwrap();
    let mut squat = take(Action::FloorReach);
    squat.actor_id = reported.id;
    incompatible.actors = vec![squat];
    room.supported_activities.clear();
    assert!(incompatible
        .validate(&room)
        .unwrap_err()
        .contains("standing actor"));
    let mut actors = vec![crate::scene::procedural_indoor::humans::standing_at(
        &reported,
        reported.position,
        reported.yaw,
        reported.neighbor,
    )];
    for (seed, pose) in [
        (7, HumanPoseKind::StandingRelaxed),
        (104, HumanPoseKind::StandingPresenting),
        (227, HumanPoseKind::StandingReading),
        (422, HumanPoseKind::StandingWalking),
        (29, HumanPoseKind::StandingReading),
        (51, HumanPoseKind::StandingWalking),
        (147, HumanPoseKind::StandingRelaxed),
        (313, HumanPoseKind::StandingPresenting),
        (552, HumanPoseKind::StandingWalking),
        (982, HumanPoseKind::StandingRelaxed),
    ] {
        actors.push(sample_person(seed, 0, Vec3::ZERO, 0., pose, None, false));
    }
    // Keep a partly bare thigh in this fixture if the wardrobe weights change.
    // A proxy built solely from the trouser leg misses the knee during a deep reach.
    let mut shorts = sample_person(
        51,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let garment = &mut shorts.appearance.as_mut().unwrap().garment;
    garment.trouser_coverage = -0.45;
    let wear = garment.legwear.as_mut().unwrap();
    wear.cut = crate::scene::procedural_indoor::humans::garments::LegCut::WalkingShorts;
    wear.turnup_m = 0.;
    actors.push(shorts);
    let mut worst = [0.0_f32; 2];
    let mut penetration = [0.0_f32; 3];
    let mut samples = 0;
    let mut contact_samples = 0;
    for h in actors {
        room.humans = vec![h.clone()];
        let mut t = take(Action::FloorReach);
        t.actor_id = h.id;
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 160,
            strict: false,
            selected: vec![h.id],
            clearance_fallbacks: vec![],
            actors: vec![t.clone()],
        });
        let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, &h);
        let probes = Probes::new(&body);
        let ribs = contact::RibCage::fitted(&body);
        if h.id == 63 {
            // Positive control on the real dress mesh: putting the mouth
            // inside the chest must register as a substantial penetration.
            let lip = &body.parts[&HumanSurface::Lip].positions;
            let center = lip.iter().map(|&p| Vec3::from(p)).sum::<Vec3>() / lip.len() as f32;
            let mut bad = Frame {
                joints: body.local_joints.as_slice().try_into().unwrap(),
                face: None,
                fingers: Default::default(),
                bones: [Mat4::IDENTITY; 21],
                head: body.local_head_rotation,
            };
            bad.bones[4] = Mat4::from_translation(bad.joints[0].lerp(bad.joints[2], 0.73) - center);
            let injected = ribs.depth(&body, &bad)[0];
            eprintln!("DRESSED_CONTROL injected_face_depth_m={injected:.5}");
            assert!(injected > 0.035);
        }
        for action in [
            Action::Bend,
            Action::FloorReach,
            Action::Converse,
            Action::Reach,
            Action::Wave,
            Action::Look,
            Action::Stretch,
            Action::Sway,
        ] {
            t.action = action;
            t.sample_floor_motion(93000, &h, 160);
            t.sample_gestures(93000, &h, 160, 399);
            let clip = t.clip(160, &h, &body);
            if matches!(action, Action::Stretch | Action::Sway) {
                let skin = body.activity_skin.as_ref().unwrap();
                let active = clip.moving_bones();
                for (surface, ids) in &skin.parts {
                    if matches!(
                        surface,
                        HumanSurface::Sole | HumanSurface::Shoes | HumanSurface::ShoeDetail
                    ) {
                        assert!(ids.iter().all(|&id| skin.palette[id as usize]
                            .first_moving_bone(&active)
                            .is_none()));
                    }
                }
            }
            for f in clip.0.iter().step_by(4) {
                for (w, e) in worst.iter_mut().zip(probes.errors(&body, f)) {
                    *w = w.max(e);
                }
                samples += 1;
            }
            // A thigh or returning forearm can cross the shirt between
            // stride samples. Check both lowering and overhead work densely.
            let contact_stride = if matches!(
                action,
                Action::Bend | Action::FloorReach | Action::Stretch | Action::Sway
            ) {
                1
            } else {
                9
            };
            for (n, f) in clip.0.iter().enumerate().step_by(contact_stride) {
                contact_samples += 1;
                for (group, (w, d)) in penetration.iter_mut().zip(ribs.depth(&body, f)).enumerate()
                {
                    if d > 0.012 && d > *w {
                        eprintln!("DRESSED_INTRUSION actor_seed={} action={action:?} frame={n} group={group} depth_m={d:.5}", h.seed);
                    }
                    *w = w.max(d);
                }
            }
        }
    }
    eprintln!("DRESSED_UPPER frames={samples} max_chest_displacement_m={:.5} max_shoulder_separation_m={:.5}", worst[0], worst[1]);
    eprintln!(
        "DRESSED_CONTACT frames={contact_samples} max_face_forearm_thigh_depth_m={penetration:?}"
    );
    assert!(worst[0] < 0.025 && worst[1] < 0.025, "{worst:?}");
    assert!(penetration.iter().all(|&d| d < 0.012), "{penetration:?}");
}

#[test]
fn dressed_shoulders_follow_seated_mat_cardio_walk_and_pickup_clips() {
    let mut seen = [false; 6];
    let mut contacts = [[0.0_f32; 3]; 6];
    let mut worst = [0.0_f32; 2];
    let mut frames = 0;
    let mut hair_depths = [0.0_f32; 6];
    let mut pickups = 0;
    for (kind, layout) in [
        IndoorLayout::Coworking,
        IndoorLayout::YogaStudio,
        IndoorLayout::CyclingStudio,
        IndoorLayout::FitnessRoom,
        IndoorLayout::Hallway,
        IndoorLayout::Gymnasium,
    ]
    .into_iter()
    .enumerate()
    {
        'fixtures: for seed in 93000..93100 {
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            let mut cfg = policy();
            cfg.locomotion_fraction = if kind == 4 { 1. } else { 0. };
            if kind == 5 {
                cfg.prompt_sampling.floor = 12.;
            }
            stage(&mut room, &cfg);
            select(&mut room, &cfg);
            for h in &room.humans {
                let supported = room.supported_activities.iter().find(|a| {
                    a.actor_id == h.id
                        && matches!(
                            (kind, a.action),
                            (0, SupportedAction::Seated { .. })
                                | (1, SupportedAction::Stretch)
                                | (2, SupportedAction::Pedal { .. })
                                | (3, SupportedAction::BeltWalk)
                        )
                });
                let free = room
                    .fast_human_motion
                    .as_ref()
                    .unwrap()
                    .actors
                    .iter()
                    .find(|a| {
                        a.actor_id == h.id
                            && matches!((kind, a.action), (4, Action::Walk) | (5, Action::PickUp))
                    });
                if supported.is_none() && free.is_none() {
                    continue;
                }
                // Exercise a long worn groom on each real supported pose.
                use crate::scene::procedural_indoor::humans::hair::HairStyle;
                let mut fitted = h.clone();
                fitted.hairstyle = [
                    HairStyle::WavyLong,
                    HairStyle::Ponytail,
                    HairStyle::Braid,
                    HairStyle::LayeredLong,
                    HairStyle::CurlyLong,
                    HairStyle::TwinBraids,
                ][kind] as u8;
                fitted.appearance.as_mut().unwrap().hair_program.drop_m = 0.46;
                let h = &fitted;
                let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, h);
                let clip = if let Some(a) = supported {
                    let mut a = a.clone();
                    if !fit_pedals(&mut a, h, &body.local_joints) {
                        continue;
                    }
                    Clip::new(&a, h, &body)
                } else {
                    free.unwrap().clip(cfg.frames, h, &body)
                };
                let probes = Probes::new(&body);
                let pickup = free.filter(|a| a.action == Action::PickUp);
                let ribs = if pickup.is_some() {
                    contact::RibCage::dressed_arms(&body)
                } else {
                    contact::RibCage::fitted(&body)
                };
                let back = contact::RibCage::hair(&body);
                for (index, f) in clip.0.iter().enumerate() {
                    // A fully extended forearm can briefly cut through a
                    // shirt as the ball is approached or released. Exercise
                    // every such source frame, including the shorter actors.
                    if index % 6 != 0
                        && !pickup.is_some_and(|a| {
                            let grip = a
                                .pickup
                                .unwrap()
                                .movement(index as f32 / 20., a.frequency_hz)
                                .0;
                            grip > 0. && grip < 1.
                        })
                    {
                        continue;
                    }
                    hair_depths[kind] = hair_depths[kind].max(back.depth(&body, f)[3]);
                    let depths = ribs.depth(&body, f);
                    assert!(depths[..3].iter().all(|&d| d < 0.012),
                        "room {seed}, actor {}, frame {index}, dressed face/forearm/thigh depths {depths:?}", h.seed);
                    for (w, d) in contacts[kind].iter_mut().zip(depths) {
                        *w = w.max(d);
                    }
                }
                for f in clip.0.iter().step_by(2) {
                    for (w, e) in worst.iter_mut().zip(probes.errors(&body, f)) {
                        *w = w.max(e);
                    }
                    frames += 1;
                }
                seen[kind] = true;
                if kind == 5 {
                    pickups += 1;
                    if pickups < 6 {
                        continue 'fixtures;
                    }
                }
                break 'fixtures;
            }
        }
    }
    eprintln!("DRESSED_ACTIVITIES frames={frames} seated_mat_bike_treadmill_walk_pickup={seen:?} max_chest_shoulder_m={worst:?}");
    eprintln!("DRESSED_ACTIVITY_CONTACT seated_mat_bike_treadmill_walk_pickup={contacts:?}");
    eprintln!("HAIR_ACTIVITY seated_mat_bike_treadmill_walk_pickup_m={hair_depths:?}");
    assert!(hair_depths.iter().all(|&d| d < 0.003), "{hair_depths:?}");
    assert!(seen.iter().all(|v| *v) && worst[0] < 0.025 && worst[1] < 0.025);
    assert_eq!(pickups, 6);
    assert!(
        contacts.iter().flatten().all(|&d| d < 0.012),
        "{contacts:?}"
    );
}

#[test]
fn raised_wrist_does_not_pull_triangles_out_of_the_jacket_hem() {
    let mut scene =
        IndoorManifest::generate_with_humans(93003, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    let policy=HumanMotionConfig::parse(r#"{"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,"prompt_sampling":{"gesture":1,"exercise":0,"dance":0,"idle":0,"floor":0}}"#).unwrap();
    // This was wearer 126 in room 93003. Its standing pose and blazer are
    // defined by the person seed independently of the room's current cast.
    let mut wearer = sample_person(
        4_756_809_044_670_362_201,
        126,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    wearer.head_yaw = -0.07780605;
    assert_eq!(wearer.outfit, HumanOutfit::Blazer);
    scene.humans = vec![wearer];
    select(&mut scene, &policy);
    let fast = scene.fast_human_motion.as_ref().unwrap();
    let a = fast.actors.iter().find(|a| a.actor_id == 126).unwrap();
    let h = scene.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&scene, h);
    let clip = a.clip(fast.frames, h, &body);
    let skin = body.activity_skin.as_ref().unwrap();
    let s = a
        .gestures
        .as_ref()
        .unwrap()
        .strokes
        .iter()
        .find(|s| s.start_s >= 0. && (s.start_s + s.duration_s) * 20. < fast.frames as f32)
        .unwrap();
    assert!(body.fitted_surfaces.is_none());
    let mut worst = 0_f32;
    for t in [0., 0.22, 0.40, 0.52, 0.70, 0.85, 1.] {
        let phase = (s.start_s + s.duration_s * t) * 20. / (fast.frames - 1) as f32;
        let frame = clip.normalized(phase);
        let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(&frame)).collect();
        for (&surface, g) in &body.parts {
            let points: Vec<_> = g.positions.iter().map(|&p| Vec3::from(p)).collect();
            let moved: Vec<_> = points
                .iter()
                .zip(&skin.parts[&surface])
                .map(|(&p, &i)| matrices[i as usize].transform_point3(p))
                .collect();
            let mut peak = 0_f32;
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| i as usize);
                for (v, w) in [(a, b), (b, c), (c, a)] {
                    peak = peak.max(moved[v].distance(moved[w]) - points[v].distance(points[w]));
                }
            }
            assert!(
                peak < 0.04,
                "room 93003 actor 126 {surface:?} stretch {peak:.4} m at stroke {t}"
            );
            worst = worst.max(peak);
        }
    }
    eprintln!("DRESSED_GESTURE room=93003 actor=126 samples=7 max_edge_elongation_m={worst:.6}");
}

#[test]
fn seated_gestures_do_not_deepen_forearm_or_face_contact_with_the_dressed_chest() {
    let mut peak = [0_f32; 2];
    let mut added = [0_f32; 2];
    let mut keys = 0;
    let mut failures = Vec::new();
    for seed in [13, 115, 241, 422, 773, 1949] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
        // This actor turns away from the lap hand. A sparse subset of
        // vertices can miss the inside cuff cutting across the shirt.
        let ribs = if seed == 422 {
            contact::RibCage::dressed_arms(&body)
        } else {
            contact::RibCage::fitted(&body)
        };
        let mut a = SupportedActivity::sample(&h, 1.).unwrap();
        let mut phrases = (0..64)
            .find_map(|i| SeatedPhrases::sample(&h, &a, 0.32, 1., &mut stream(seed, i)))
            .unwrap();
        use SeatedHandMotion::{Arm, Forearm, Still, Wrist};
        for (kind, hands, torso) in [
            (StrokeKind::Greeting, [Arm; 2], None),
            (StrokeKind::RaiseHand, [Arm; 2], None),
            (StrokeKind::Beckon, [Arm; 2], None),
            (StrokeKind::Count, [Arm; 2], None),
            (StrokeKind::Count, [Still; 2], Some(0.)),
            (StrokeKind::Count, [Forearm, Still], Some(0.)),
            (StrokeKind::RaiseHand, [Wrist, Forearm], Some(0.)),
            (StrokeKind::Beckon, [Arm; 2], Some(0.45)),
        ] {
            phrases.strokes[0].kind = kind;
            phrases.strokes[0].wave_arc = None;
            a.seated_phrases = Some(phrases.clone());
            a.fit_seated_hands(hands, true);
            a.table_attention = torso.map(|torso_share| TableAttention {
                yaw_rad: if seed % 2 == 0 { 0.80 } else { -0.80 },
                pitch_rad: -0.23,
                hold_until: 0.61,
                torso_share,
            });
            let clip = Clip::new(&a, &h, &body);
            let base = ribs.depth(&body, &clip.0[0]);
            let mut first_failure = true;
            for (i, f) in clip.0.iter().enumerate().step_by(5) {
                let depth = ribs.depth(&body, f);
                if seed == 422 {
                    assert!(
                        depth[1] <= 0.003,
                        "turned torso {kind:?} {hands:?} key {i} {depth:?}"
                    );
                }
                for j in 0..2 {
                    peak[j] = peak[j].max(depth[j]);
                    added[j] = added[j].max(depth[j] - base[j]);
                    if first_failure && depth[j] > base[j] + 0.003 {
                        failures.push(format!("body {seed} {kind:?} {hands:?} key {i} face/forearm {depth:?} bind {base:?}, tucked {:?}, wrist travel {:?}", body.tucked_forearms.get(), [7,11].map(|k| f.joints[k].distance(body.local_joints[k]))));
                        first_failure = false;
                    }
                }
                keys += 1;
            }
        }
    }
    eprintln!("SEATED_SURFACE sampled_keys={keys} deepest_face_forearm_m={peak:?} increase_over_rest_m={added:?}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn speech_marks_preserve_the_fitted_neck_hands_supports_and_legacy_clock() {
    use crate::scene::procedural_indoor::humans::body;
    let mut marked = 0;
    let mut max_turn = 0_f32;
    let mut extra_depth = 0_f32;
    let mut contact_keys = 0;
    let mut room =
        IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 0.).unwrap();
    for seed in [13, 34, 74, 115] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingConversation,
            None,
            false,
        );
        let mut sample = take(Action::Converse);
        sample.sample_gestures(0, &h, 160, 458);
        sample.facial_motion = FacialMotion::sample(&h, &room, 7.95, true);
        room.humans = vec![h.clone()];
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 160,
            strict: false,
            selected: vec![h.id],
            clearance_fallbacks: vec![],
            actors: vec![sample],
        });
        let mut body = body::build_for_scene(&room, &h);
        let ribs = contact::RibCage::fitted(&body);
        let pivot =
            skeleton::speech_pivot(body.local_joints[4], body.local_head_rotation, h.stature);
        for key in 0..8 {
            let mut t = take(Action::Converse);
            t.sample_gestures(key, &h, 160, 458);
            t.facial_motion = Some(FacialMotion {
                seed: seed + key,
                seconds: 7.95,
                speaking: true,
                articulated: true,
            });
            body.facial_rig.as_mut().unwrap().generator_version = 457;
            let old = t.clip(160, &h, &body);
            body.facial_rig.as_mut().unwrap().generator_version = 458;
            let new = t.clip(160, &h, &body);
            let replay = t.clip(160, &h, &body);
            let mut peak = 0_f32;
            for (index, (a, b)) in old.0.iter().zip(&new.0).enumerate() {
                assert_eq!(b.head, replay.0[index].head);
                assert_eq!(b.face, replay.0[index].face);
                assert_eq!(&a.joints[..4], &b.joints[..4]);
                assert_eq!(&a.joints[5..], &b.joints[5..]);
                assert_eq!(a.fingers, b.fingers);
                assert!(b.head.is_normalized());
                assert!(
                    a.bones[4]
                        .transform_point3(pivot)
                        .distance(b.bones[4].transform_point3(pivot))
                        < 0.00001
                );
                assert!(
                    b.bones[4]
                        .transform_point3(body.local_joints[4])
                        .distance(b.joints[4])
                        < 0.00001
                );
                if index == 0 || index == 159 || b.face.is_none() {
                    assert_eq!(a.head, b.head);
                }
                let angle = a.head.angle_between(b.head);
                if angle > 0.02 && index % 6 == 0 {
                    let before = ribs.depth(&body, a);
                    let after = ribs.depth(&body, b);
                    extra_depth = extra_depth.max(after[0] - before[0]);
                    contact_keys += 1;
                }
                peak = peak.max(angle);
            }
            marked += usize::from(peak > 0.025);
            max_turn = max_turn.max(peak);
        }
    }
    eprintln!(
        "SPEECH marked={marked}/32 peak_deg={:.2}",
        max_turn.to_degrees()
    );
    eprintln!("SPEECH_CONTACT sampled={contact_keys} extra_depth_m={extra_depth}");
    assert!(contact_keys > 50 && extra_depth < 0.003);
    assert!(marked >= 26 && max_turn < 0.16);
}

#[test]
fn waiting_gestures_follow_the_hand_and_preserve_the_dressed_body() {
    let room = IndoorManifest::generate_with_humans(94301, IndoorLayout::Cafeteria, 0.65, 0, 0.85)
        .unwrap();
    let mut peak = [0_f32; 4];
    let mut sides = [0; 2];
    let mut keys = 0;
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
        let ribs = contact::RibCage::fitted(&body);
        let mut t = walking::walk_version(&h, seed, 459);
        t.wait_in_place(&room, &h, 160, None, &[Action::Converse, Action::Reach]);
        assert_eq!(t.action, Action::Reach);
        let g = t.gestures.as_ref().unwrap();
        assert!(g.valid(&t, 160, &room));
        let clip = t.clip(160, &h, &body);
        let rest = &clip.0[0];
        let base = ribs.depth(&body, rest);
        for (i, f) in clip.0.iter().enumerate() {
            assert_eq!(&f.joints[13..], &rest.joints[13..]);
            if i > 0 {
                peak[2] = peak[2].max(f.head.angle_between(clip.0[i - 1].head).to_degrees());
                for wrist in [7, 11] {
                    peak[3] =
                        peak[3].max(f.joints[wrist].distance(clip.0[i - 1].joints[wrist]) * 20.);
                }
            }
            if i % 4 == 0 {
                let depth = ribs.depth(&body, f);
                for j in 0..2 {
                    peak[j] = peak[j].max(depth[j] - base[j]);
                }
                keys += 1;
            }
        }
        for stroke in &g.strokes {
            let mid = clip.normalized((stroke.start_s + 0.51 * stroke.duration_s) * 20. / 159.);
            let side = usize::from(stroke.right_lead);
            let wrist = 7 + 4 * side;
            sides[side] += 1;
            let to_hand = mid.joints[wrist].lerp(mid.joints[wrist + 1], 0.5) - mid.joints[4];
            let angle = (mid.head * Vec3::NEG_Z).angle_between(to_hand).to_degrees();
            assert!(
                angle < 20. && to_hand.length() > 0.24,
                "seed {seed} aim {angle} {to_hand:?}"
            );
            assert!(mid.joints[wrist].distance(rest.joints[wrist]) > 0.20);
            assert!(mid.fingers[side].is_some() && mid.fingers[1 - side].is_none());
        }
    }
    eprintln!("WAITING_SURFACE keys={keys} hands={sides:?} added_face_forearm_m_head_step_deg_wrist_mps={peak:?}");
    assert!(sides.into_iter().all(|n| n > 1));
    assert!(
        peak[0] < 0.003 && peak[1] < 0.003 && peak[2] < 10. && peak[3] < 3.6,
        "{peak:?}"
    );
}

#[test]
fn solo_walkers_flex_their_hands_without_losing_contact_or_folding_into_clothes() {
    let mut scene = IndoorManifest::generate(93002, IndoorLayout::Hallway, 0.65, 0).unwrap();
    scene.humans.clear();
    let mut arms = [0; 2];
    let mut peak = [0_f32; 5];
    let mut closest = f32::INFINITY;
    let mut samples = 0;
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
        let ribs = contact::RibCage::fitted(&body);
        let mut gesture = walking::walk_version(&h, seed, 460);
        gesture.sample_gestures(seed, &h, 180, 460);
        let g = gesture.gestures.as_mut().unwrap();
        g.strokes.truncate(1);
        let s = &mut g.strokes[0];
        s.kind = StrokeKind::Greeting;
        s.duration_s = 2.05;
        s.start_s = 0.7;
        s.other_hand = 0.;
        s.wave_arc = None;
        let flex = (0..24)
            .find_map(|i| {
                scene.seed = i;
                let mut copy = gesture.clone();
                Audience::new(&[]).fit_encounter(&scene, &h, &mut copy, std::iter::empty());
                let seq = copy.gestures.as_ref().unwrap();
                assert!(seq.valid(&copy, 180, &scene) && !seq.strokes[0].kind.is_wave());
                (seq.strokes[0].kind == StrokeKind::HandStretch).then_some(copy)
            })
            .unwrap();
        let mut plain = gesture.clone();
        plain.gestures = None;
        let control = plain.clip(180, &h, &body);
        for (side, amplitude) in [(0, 0.65), (1, 0.98)] {
            let mut t = flex.clone();
            t.amplitude = amplitude;
            t.gestures.as_mut().unwrap().strokes[0].right_lead = side == 1;
            let clip = t.clip(180, &h, &body);
            let wrist = 7 + side * 4;
            arms[side] += 1;
            for i in 14..=55 {
                let (f, rest) = (&clip.0[i], &control.0[i]);
                assert_eq!(f.joints[13..], rest.joints[13..]);
                let hand = f.joints[wrist].midpoint(f.joints[wrist + 1]) - f.joints[4];
                closest = closest.min(hand.length());
                if i % 3 == 0 {
                    let d = ribs.depth(&body, f);
                    let base = ribs.depth(&body, rest);
                    peak[0] = peak[0].max(d[0] - base[0]);
                    peak[1] = peak[1].max(d[1] - base[1]);
                    samples += 1;
                }
                peak[2] = peak[2].max(f.head.angle_between(clip.0[i - 1].head).to_degrees());
                peak[3] = peak[3].max(
                    f.joints[wrist].distance(clip.0[i - 1].joints[wrist])
                        * crate::human_motion::POSE_HZ,
                );
                if i == 35 {
                    assert!(f.fingers[side].is_some() && f.fingers[1 - side].is_none());
                    peak[4] = peak[4].max((f.head * Vec3::NEG_Z).angle_between(hand).to_degrees());
                }
            }
        }
    }
    eprintln!("WALK_FLEX samples={samples} hands={arms:?} min_face_hand_m={closest:.3} added_face_forearm_m_head_step_deg_wrist_mps_aim_deg={peak:?}");
    assert!(peak[0] < 0.003 && peak[1] < 0.003 && closest > 0.20);
    assert!(peak[2] < 12. && peak[3] < 4. && peak[4] < 20.);
}

mod desks;
