use super::super::super::humans::{
    activity::{
        ArmSweep, Clip, SeatedHandMotion, SupportedAction, ARM_CLEARANCE_VERSION,
        SEATED_REACH_VERSION,
    },
    exercise::ExerciseSupport,
};
use super::*;

pub(super) struct Rider {
    pub index: usize,
    pub chair: usize,
    pub chair_local: Bounds,
    pub can_swivel: bool,
}

/// Admit moving skin in the person's fitted frame. Every influenced vertex
/// stays inside its group's clip envelope for all interpolated timesteps.
pub(super) async fn admit(
    scene: &mut IndoorManifest,
    g: &mut SceneGeometry,
    tree: &mut Tree,
    cameras: &[Bounds],
    people: &mut [Bounds],
) -> Vec<Rider> {
    let mut riders = Vec::new();
    for mut a in std::mem::take(&mut scene.supported_activities) {
        cooperate().await;
        let Some(i) = scene.humans.iter().position(|h| h.id == a.actor_id) else {
            continue;
        };
        let h = &scene.humans[i];
        if !a.fits_actor(h)
            || a.support_id >= scene.objects.len()
            || scene
                .supported_activities
                .iter()
                .any(|other| other.actor_id == h.id)
        {
            continue;
        }
        let body = &g.humans[i];
        // Exercise faces are only defined on a full fast take. An older
        // manifest cannot silently reinterpret them as a short looping clip.
        if !matches!(a.action, SupportedAction::Seated { .. })
            && a.facial_motion.is_some_and(|face| {
                a.take_rig(body).and_then(|r| r.take_seconds) != Some(face.seconds)
            })
        {
            continue;
        }
        let Some(skin) = &body.activity_skin else {
            continue;
        };
        if !super::super::super::humans::activity::fit_pedals(&mut a, h, &body.local_joints) {
            continue;
        }
        a.table_attention = a.table_attention.map(|p| p.fit(body));
        let tf = h.transform();
        // Respect the authored hand contacts even if only the head can move.
        let mut allowed = None;
        let mut regions = [None, None, None];
        let mut arm_sweep = None;
        // A blocked cardio user can keep the fitted pedal/stride without upper-body
        // movement. At shared tables try a fixed-elbow gesture before reducing
        // to wrist motion, even for a sitter who hasn't turned toward a peer.
        // Each retry rechecks the whole moving skin, including shoulder seams.
        let elbow_gestures = h.elbow_gestures(scene);
        let shared = elbow_gestures
            && scene.generator_version >= super::super::super::humans::activity::facial::VERSION;
        let mut compact_stroke = shared;
        let mut shorter_turn = shared && scene.generator_version >= SEATED_REACH_VERSION;
        let mut restore_amplitude = None;
        let attempts = 5
            + usize::from(a.take_rig(body).is_some() && !shared)
            + 3 * usize::from(shared)
            + usize::from(shorter_turn)
            + 2 * usize::from(elbow_gestures)
            + usize::from(a.table_attention.is_some())
            + usize::from(a.table_attention.is_some_and(|p| p.torso_share > 0.));
        for _ in 0..attempts {
            let clip = Clip::new(&a, h, body);
            let (full, moved) = skin.envelopes(&clip, a.take_rig(body));
            let ignore = if h.exercise_support().is_some() {
                std::slice::from_ref(&a.support_id)
            } else {
                &[]
            };
            let mut installed = |shape: Sweep, bb: Bounds, excluded: &[usize]| {
                tree.hits_context(
                    shape,
                    bb,
                    Contacts {
                        floor: Some(h.position.y),
                        carried: excluded,
                        ..default()
                    },
                )
            };
            let mut blocked = [false; 2];
            let mut head_blocked = false;
            let mut has_motion = false;
            for (bone, local) in moved
                .into_iter()
                .enumerate()
                .filter(|(_, b)| b.0.is_finite())
            {
                has_motion = true;
                let shape = Sweep {
                    frame: tf,
                    local,
                    shape: SweepShape::Box,
                };
                let bb = shape.world();
                let actor_blocked = cameras.iter().any(|&b| overlaps(b, bb))
                    || people
                        .iter()
                        .enumerate()
                        .any(|(idx, &b)| idx != i && overlaps(b, bb));
                if !actor_blocked {
                    if !installed(shape, bb, ignore) {
                        continue;
                    }
                    // Only dispute a broad hit confined to the actor's own
                    // chair. A curved backrest or a narrow pad can lie in the
                    // empty space between opposite corners of a sleeve's box.
                    // Recheck the complete fitted triangles against all objects.
                    let region_slot = match bone {
                        4 if scene.generator_version >= 494 => Some(0),
                        5 if scene.generator_version >= 540 => Some(1),
                        9 if scene.generator_version >= 540 => Some(2),
                        _ => None,
                    };
                    if shared
                        && h.chair == Some(a.support_id)
                        && region_slot.is_some_and(|slot| {
                            !installed(shape, bb, std::slice::from_ref(&a.support_id))
                                && regions[slot]
                                    .get_or_insert_with(|| skin.joint_regions(body, bone))
                                    .clear(&clip, |local| {
                                        let region = Sweep { local, ..shape };
                                        installed(region, region.world(), ignore)
                                    })
                        })
                    {
                        continue;
                    }
                }
                if matches!(a.action, SupportedAction::Seated { .. }) && (5..13).contains(&bone) {
                    blocked[(bone - 5) / 4] = true;
                } else {
                    head_blocked = bone == 4;
                    blocked = [true; 2];
                    break;
                }
            }
            if !has_motion {
                break;
            }
            // The room index cannot detect contact with the moving actor's
            // own clothes. Use the same shortening rules as a blocked reach.
            let room_clear = blocked == [false; 2];
            if room_clear && scene.generator_version >= ARM_CLEARANCE_VERSION {
                if let SupportedAction::Seated { hands } = a.action {
                    // A turn toward a tablemate carries both arms around
                    // the waist even when neither has its own gesture.
                    if hands != [SeatedHandMotion::Still; 2]
                        || ArmSweep::turns_beside_leg(
                            body,
                            scene.generator_version,
                            a.table_attention,
                        )
                    {
                        blocked = arm_sweep
                            .get_or_insert_with(|| ArmSweep::fit(body, scene.generator_version))
                            .blocked(&clip, hands);
                    }
                }
            }
            if blocked == [false; 2] {
                allowed = Some((full, clip));
                break;
            }
            if head_blocked && !shared && a.take_rig(body).is_some() {
                // Retry without the added face envelope before reducing the
                // original exercise form or dropping the equipment drive.
                a.facial_motion = None;
                continue;
            }
            if a.cardio_form.take().is_some() {
                continue;
            }
            if let Some(attention) = a.table_attention.as_mut().filter(|p| p.torso_share > 0.) {
                attention.torso_share = 0.;
                continue;
            }
            // A headrest can obstruct a peer-directed turn even when the
            // original gaze and both arms clear. Retest them before giving up.
            if head_blocked && a.table_attention.take().is_some() {
                continue;
            }
            let SupportedAction::Seated { hands } = a.action else {
                break;
            };
            if shared && head_blocked && !a.head_still {
                a.head_still = true;
                continue;
            }
            if shared && head_blocked && a.head_still && a.facial_motion.take().is_some() {
                // The face itself is obstructed. Keep a clear arm gesture.
                continue;
            }
            let arm_blocked = (0..2).any(|i| blocked[i] && hands[i] == SeatedHandMotion::Arm);
            if compact_stroke && !head_blocked && arm_blocked {
                compact_stroke = false;
                restore_amplitude = Some(a.amplitude);
                a.amplitude *= 0.60;
                continue;
            }
            // A compact stroke can miss the desk but roll the other palm
            // into the shirt. Try one shorter turn before pinning a wrist.
            // Rebuild and recheck the entire take against all obstacles.
            if shorter_turn && room_clear && arm_blocked && restore_amplitude.is_some() {
                shorter_turn = false;
                a.amplitude *= 2. / 3.;
                continue;
            }
            if let Some(full_amplitude) = restore_amplitude.take() {
                a.amplitude = full_amplitude;
            }
            let remaining = std::array::from_fn(|i| {
                if blocked[i] {
                    let next = hands[i].smaller(elbow_gestures);
                    if next == SeatedHandMotion::Forearm && body.tucked_forearms()[i] {
                        // A bent arm touching the shirt must stay planted.
                        // With the dressed sweep, a free wrist can still
                        // turn if the palm and digits clear all obstacles.
                        if scene.generator_version >= ARM_CLEARANCE_VERSION {
                            SeatedHandMotion::Wrist
                        } else {
                            SeatedHandMotion::Still
                        }
                    } else {
                        next
                    }
                } else {
                    hands[i]
                }
            });
            if remaining == hands {
                break;
            }
            a.fit_seated_hands(remaining, elbow_gestures);
        }
        let Some((full, clip)) = allowed else {
            continue;
        };
        let mut bb = transformed(full, tf);
        if matches!(a.action, SupportedAction::Pedal { .. }) {
            use super::super::super::objects::public::cardio;
            let o = &scene.objects[a.support_id];
            let cardio::Equipment::Cycle(fit) = cardio::installed(o, scene.generator_version)
            else {
                continue;
            };
            let equipment = o.transform();
            let drive = fit.moving_bounds(o.size);
            if drive.iter().any(|&local| {
                let shape = Sweep {
                    local,
                    frame: equipment,
                    shape: SweepShape::Box,
                };
                let b = shape.world();
                cameras.iter().any(|&c| overlaps(c, b))
                    || people
                        .iter()
                        .enumerate()
                        .any(|(idx, &other)| idx != i && overlaps(other, b))
                    || tree.hits_context(
                        shape,
                        b,
                        Contacts {
                            floor: Some(o.position.y),
                            carried: &[o.id],
                            ..default()
                        },
                    )
            }) {
                continue;
            }
            bb = drive
                .into_iter()
                .fold(bb, |b, v| union(b, transformed(v, equipment)));
        }
        if let Some(ExerciseSupport::Treadmill { usable_m, .. }) = h.exercise_support() {
            // Feet and their swing clearance must fit between stationary deck rails.
            let scale = h.stature / 1.75;
            // Reversal in the airborne phase overshoots each contact by at
            // most 4.44% of the step length (extrema of the cubic swing).
            let swing_margin = 0.045 * (body.local_joints[15].z - body.local_joints[19].z).abs();
            if [15, 19].iter().any(|&k| {
                let foot = body.local_joints[k];
                foot.x.abs() + 0.083 * scale >= usable_m.x * 0.5
                    || foot.z.abs() + swing_margin + 0.26 * scale >= usable_m.y * 0.5
            }) {
                continue;
            }
        }
        if h.chair == Some(a.support_id)
            && h.waiting_seat().is_none()
            && h.worktop_contact.is_none()
        {
            let o = &scene.objects[a.support_id];
            if o.kind == super::super::super::layout::ObjectKind::Chair
                && super::super::super::objects::chairs::parameters_at(o, scene.generator_version)
                    .casters
            {
                let rel =
                    Transform::from_matrix(o.transform().to_matrix().inverse() * tf.to_matrix());
                riders.push(Rider {
                    index: i,
                    chair: o.id,
                    chair_local: transformed(full, rel),
                    can_swivel: swivel_clear(&g.objects[o.id], body, rel),
                });
            }
        }
        g.humans[i].fast_clip = Some(clip);
        a.swept_bounds = Some(bb);
        people[i] = union(people[i], bb);
        scene.supported_activities.push(a);
    }
    riders
}

/// A caster base translates with the seat but does not yaw with the pan.
/// Bound its radial reach in horizontal slices. If a shin or shoe enters the
/// possible spindle sweep, keep the authored relative pose during rolling.
fn swivel_clear(
    chair: &Assembly,
    body: &super::super::super::humans::HumanAssembly,
    rel: Transform,
) -> bool {
    let Some(base) = chair.joints.get(1) else {
        return false;
    };
    let mut radii = [0.0_f32; 12];
    let height = base
        .parts
        .iter()
        .flat_map(|key| &chair.parts[key].positions)
        .map(|p| p[1])
        .fold(0.0_f32, f32::max)
        + 0.002;
    let scale = radii.len() as f32 / height;
    let layer = |y: f32| (y.max(0.) * scale) as usize;
    for key in &base.parts {
        let g = &chair.parts[key];
        for tri in g.indices.as_chunks::<3>().0 {
            let p = tri.map(|v| Vec3::from(g.positions[v as usize]));
            let (lo, hi) = bounds(p.into_iter());
            let high = layer(hi.y).min(radii.len() - 1);
            let low = layer(lo.y).min(high);
            let r = p.into_iter().map(|p| p.xz().length()).fold(0., f32::max) + 0.002;
            for slot in &mut radii[low..=high] {
                *slot = slot.max(r);
            }
        }
    }
    for g in body.parts.values() {
        for tri in g.indices.as_chunks::<3>().0 {
            let p = tri.map(|v| rel.transform_point(Vec3::from(g.positions[v as usize])));
            let (lo, hi) = bounds(p.into_iter());
            let low = layer(lo.y);
            if low >= radii.len() {
                continue;
            }
            let high = layer(hi.y).min(radii.len() - 1);
            let closest = Vec2::ZERO.clamp(lo.xz(), hi.xz()).length();
            if radii[low..=high].iter().any(|&r| r > 0. && closest <= r) {
                return false;
            }
        }
    }
    true
}
