//! AnnyBody surface, retargeted with its full skinning weights. Garments are
//! offset shells of that surface; no substitute primitive body is rendered.
use super::rig::{segment, torso_segment};
use super::{HumanAssembly, HumanPoseKind, HumanSurface, IndoorHuman};
use bevy::prelude::*;
use burn_human::AnnyBody;
#[cfg(test)]
use burn_human::AnnyInput;
use std::sync::{Mutex, OnceLock};
mod eyelids;
mod hands;
mod lap;
mod nails;
mod panel;
mod saddle;
mod seat_fit;
mod template;
mod worktop;

#[cfg(feature = "human_motion")]
pub(crate) use crate::procedural_human::reference::installed;
type CachedPerson = (IndoorHuman, HumanAssembly);
static CACHE: Mutex<std::collections::VecDeque<CachedPerson>> =
    Mutex::new(std::collections::VecDeque::new());
const CACHE_CAPACITY: usize = 24;

fn reference() -> &'static AnnyBody {
    &crate::procedural_human::reference::get()
        .expect("AnnyBody reference required for indoor people")
        .body
}

/// Cache each required combination of body, hand and facial bindings on first use. Fitted
/// positions, garment transfers and swept bounds remain specific to the actor.
pub(super) fn activity_bindings(
    fingers: bool,
    face: bool,
) -> &'static [super::activity::binding::Binding] {
    use super::activity::binding;
    static BINDINGS: [OnceLock<Box<[binding::Binding]>>; 4] = [const { OnceLock::new() }; 4];
    BINDINGS[usize::from(fingers) + 2 * usize::from(face)].get_or_init(|| {
        let body = reference();
        let (labels, parents) = body.bone_hierarchy();
        let map = binding::bone_map(labels, parents, fingers, face);
        let (ids, weights) = body.skinning_bindings();
        let influences = *ids.shape.last().unwrap();
        let mut sources: Box<[_]> = ids
            .data
            .chunks_exact(influences)
            .zip(weights.data.chunks_exact(influences))
            .map(|(ids, weights)| binding::source(ids, weights, &map))
            .collect();
        if face {
            eyelids::anchor_corners(body, &mut sources);
        }
        sources
    })
}

#[cfg(test)]
#[test]
fn shared_activity_weights_match_every_reference_vertex() {
    use super::activity::binding;
    let body = reference();
    let (labels, parents) = body.bone_hierarchy();
    let (indices, weights) = body.skinning_bindings();
    let n = *indices.shape.last().unwrap();
    for fingers in [false, true] {
        let cached = activity_bindings(fingers, false);
        assert!(std::ptr::eq(cached, activity_bindings(fingers, false)));
        let map = binding::bone_map(labels, parents, fingers, false);
        assert_eq!(cached.len() * n, indices.data.len());
        assert_eq!(indices.data.len(), weights.data.len());
        for ((cached, ids), ws) in cached
            .iter()
            .zip(indices.data.chunks_exact(n))
            .zip(weights.data.chunks_exact(n))
        {
            assert!(*cached == binding::source(ids, ws, &map));
        }
        assert_eq!(cached.iter().any(|b| b.bones[0] >= 21), fingers);
    }
}

pub(super) fn build(h: &IndoorHuman) -> HumanAssembly {
    cached(h, HumanAssembly::clone)
}

// A standalone material palette can precede full geometry construction.
// Copy the small shared contours, never the mesh, on that lookup. Keep the
// critical section short and do the actual body construction outside it.
fn cached<T>(h: &IndoorHuman, take: impl FnOnce(&HumanAssembly) -> T) -> T {
    if let Some((_, mesh)) = CACHE.lock().unwrap().iter().find(|(person, _)| person == h) {
        return take(mesh);
    }
    let mesh = build_uncached(h, reference());
    let result = take(&mesh);
    let mut cache = CACHE.lock().unwrap();
    if cache.len() == CACHE_CAPACITY {
        cache.pop_front();
    }
    cache.push_back((h.clone(), mesh));
    result
}

pub(crate) fn palette_grooms(people: &[IndoorHuman]) -> super::grooming::GroomLines {
    let mut lines = super::grooming::GroomLines::default();
    for h in people {
        let Some(fit) = h.portrait() else {
            continue;
        };
        let beard = fit.detail.is_some()
            && h.appearance
                .as_ref()
                .is_some_and(|a| a.face.stubble > 0. && a.face.groom.is_some());
        if beard || h.worn_clipper().is_some() {
            cached(h, |mesh| lines.record(h.id, &mesh.groom_binding));
        }
    }
    lines
}

fn build_uncached(h: &IndoorHuman, body: &AnnyBody) -> HumanAssembly {
    build_impl(h, body, false, None).0
}

/// Reference weights are immutable. A tie belongs to the first positive
/// influence, exactly as in the weighted skinning traversal.
fn dominant_bones(body: &AnnyBody) -> &'static [usize] {
    static BONES: OnceLock<Box<[usize]>> = OnceLock::new();
    BONES.get_or_init(|| {
        let (ids, weights) = body.skinning_bindings();
        let n = *ids.shape.last().unwrap();
        ids.data
            .chunks_exact(n)
            .zip(weights.data.chunks_exact(n))
            .map(|(ids, ws)| {
                let mut best = (0.0_f32, 0);
                for (&bone, &weight) in ids.iter().zip(ws) {
                    if bone >= 0 && weight as f32 > best.0 {
                        best = (weight as f32, bone as usize);
                    }
                }
                best.1
            })
            .collect()
    })
}

/// The reference topology and its dominant skinning weights are shared. Only
/// the positions of the hand vertices vary with shape, finger curl and pose.
fn hand_vertices(dominant: &[usize], labels: &[String]) -> &'static [Vec<usize>; 2] {
    static INDICES: OnceLock<[Vec<usize>; 2]> = OnceLock::new();
    INDICES.get_or_init(|| {
        let hand: Vec<_> = labels
            .iter()
            .map(|bone| {
                (bone.starts_with("wrist")
                    || bone.starts_with("finger")
                    || bone.starts_with("metacarpal"))
                .then(|| usize::from(bone.ends_with(".R")))
            })
            .collect();
        let mut ids = [Vec::new(), Vec::new()];
        for (i, &bone) in dominant.iter().enumerate() {
            if let Some(side) = hand[bone] {
                ids[side].push(i);
            }
        }
        ids
    })
}

fn hand_radii(
    posed: &[Vec3],
    dominant: &[usize],
    labels: &[String],
    wrists: [Vec3; 2],
) -> [f32; 2] {
    let hands = hand_vertices(dominant, labels);
    std::array::from_fn(|side| {
        hands[side]
            .iter()
            .map(|&i| wrists[side].distance_squared(posed[i]))
            .fold(0., f32::max)
            .sqrt()
    })
}

pub(crate) fn build_for_scene(scene: &super::IndoorManifest, h: &IndoorHuman) -> HumanAssembly {
    if super::activity::has_skin(scene, h.id) {
        let fingers = scene
            .supported_activities
            .iter()
            .any(|a| a.actor_id == h.id && a.seated_phrases.is_some())
            || scene.fast_human_motion.as_ref().is_some_and(|m| {
                m.actors
                    .iter()
                    .find(|a| a.actor_id == h.id)
                    .is_some_and(|a| {
                        a.gestures
                            .as_ref()
                            .is_some_and(|g| g.finger_expression.is_some())
                            || (scene.generator_version >= 399
                                && a.action == super::activity::fast::Action::Walk
                                && m.clearance_fallbacks.iter().any(|action| {
                                    matches!(
                                        action,
                                        super::activity::fast::Action::Converse
                                            | super::activity::fast::Action::Reach
                                    )
                                }))
                    })
            });
        let face = scene
            .supported_activities
            .iter()
            .any(|a| a.actor_id == h.id && a.facial_motion.is_some())
            || scene.fast_human_motion.as_ref().is_some_and(|m| {
                m.actors
                    .iter()
                    .any(|a| a.actor_id == h.id && a.facial_motion.is_some())
            });
        let rig = ActivityRig::new(fingers, face);
        let mut body = build_impl(h, reference(), false, Some(rig)).0;
        if let Some(rig) = body.facial_rig.as_mut() {
            rig.generator_version = scene.generator_version;
            if scene.generator_version >= super::activity::facial::TAKE_VERSION {
                rig.take_seconds = scene.fast_human_motion.as_ref().and_then(|take| {
                    let seconds = take.frames.checked_sub(1)? as f32 / crate::human_motion::POSE_HZ;
                    (seconds > 0. && take.frames <= crate::human_motion::MAX_CLIP_FRAMES)
                        .then_some(seconds)
                });
            }
        }
        body
    } else {
        build(h)
    }
}

#[cfg(test)]
pub(crate) fn build_gesturing(h: &IndoorHuman) -> HumanAssembly {
    build_impl(h, reference(), false, Some(ActivityRig::Fingers)).0
}

#[cfg(test)]
pub(crate) fn build_expressive(h: &IndoorHuman) -> HumanAssembly {
    build_impl(h, reference(), false, Some(ActivityRig::Face)).0
}

/// Motion-only rest preparation; static people take the original cached path.
#[cfg(feature = "human_motion")]
pub(crate) fn build_rest(h: &IndoorHuman) -> (HumanAssembly, RestSkin) {
    let (mesh, rest) = build_impl(h, reference(), true, None);
    (mesh, rest.expect("requested rest skin"))
}

#[cfg_attr(not(feature = "human_motion"), allow(dead_code))]
pub(crate) struct RestSkin {
    pub dental_starts: Option<[usize; 2]>,
    pub phenotype: Vec<f64>,
    pub bones: Vec<Mat4>,
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub scale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActivityRig {
    Body,
    Fingers,
    Face,
    FaceAndFingers,
}

impl ActivityRig {
    fn new(fingers: bool, face: bool) -> Self {
        match (fingers, face) {
            (false, false) => Self::Body,
            (true, false) => Self::Fingers,
            (false, true) => Self::Face,
            (true, true) => Self::FaceAndFingers,
        }
    }
    fn face(self) -> bool {
        matches!(self, Self::Face | Self::FaceAndFingers)
    }
    fn fingers(self) -> bool {
        matches!(self, Self::Fingers | Self::FaceAndFingers)
    }
}

fn build_impl(
    h: &IndoorHuman,
    body: &AnnyBody,
    motion_rest: bool,
    activity_rig: Option<ActivityRig>,
) -> (HumanAssembly, Option<RestSkin>) {
    let bind_activity = activity_rig.is_some();
    let fingers = activity_rig.is_some_and(ActivityRig::fingers);
    let shape = super::morphology::phenotype(h);
    let phenotype: Vec<_> = body
        .metadata()
        .metadata
        .phenotype_labels
        .iter()
        .map(|name| shape.value(name))
        .collect();
    let template = template::fit(body, &phenotype, motion_rest);
    // Anny is Z-up, faces -Y. Indoor people are Y-up, facing -Z; this is a
    // proper rotation, including the left/right mapping (not a reflection).
    let rotate = |p: &[f64]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
    let mut vertices: Vec<_> = template
        .vertices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| rotate(p))
        .collect();
    let (labels, parents) = body.bone_hierarchy();
    let heads: Vec<_> = template
        .heads
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| rotate(p))
        .collect();
    let index = |name: &str| {
        labels
            .iter()
            .position(|n| n == name)
            .expect("Anny default rig bone")
    };
    let head = |name: &str| heads[index(name)];
    let lo = vertices
        .iter()
        .copied()
        .fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let hi = vertices
        .iter()
        .copied()
        .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    let scale = h.stature / (hi.y - lo.y);
    let mut resolved_joints = h.joints.clone();
    let rest_pelvis = (head("upperleg01.L") + head("upperleg01.R")) * 0.5;
    let rest_chest = (head("upperarm01.L") + head("upperarm01.R")) * 0.5;
    let rest_shoulders = [head("upperarm01.L"), head("upperarm01.R")];
    let eye_bones = [index("eye.L"), index("eye.R")];
    let eyes = eye_bones.map(|i| heads[i]);
    let gaze = h.eye_optics().map(|optics| {
        let eye_from_pivot = (eyes[0] + eyes[1]) * 0.5 - head("head");
        (
            optics,
            super::eyes::posed_fixation(h, eye_from_pivot, scale),
        )
    });
    if let Some(form) = h.appearance.as_ref().and_then(|a| a.form) {
        let expression = h
            .pose_program
            .as_ref()
            .and_then(|p| p.expression)
            .unwrap_or_default();
        form.fit(
            &mut vertices,
            &body.faces_quads().data,
            eyes,
            rest_pelvis,
            rest_chest,
            expression,
        );
        let mut aperture =
            expression.lid_angles(form.lid_angles, gaze.map_or(0., |(_, (_, follow))| follow));
        if let Some((_, (target, _))) = gaze.filter(|_| h.portrait().is_some()) {
            eyelids::follow_gaze(&vertices, eyes, target, &mut aperture);
        }
        eyelids::fit(body, &mut vertices, eyes, aperture);
    }
    let dominant = dominant_bones(body);
    let groom_bounds = super::hair::groom_bounds(h, &vertices, dominant, index("head"));
    let nasal_lining = h
        .appearance
        .as_ref()
        .and_then(|a| a.form?.profile)
        .map(|profile| profile.fit(body, &mut vertices, eyes));
    let fitted_eyes = h
        .appearance
        .as_ref()
        .and_then(|a| a.form?.orbits)
        .map_or(eyes, |orbits| {
            orbits.fit(body, &mut vertices, eyes, dominant)
        });
    if let Some(fit) = h.portrait() {
        super::oral::contact::fit(
            &mut vertices,
            fit.lip_pressure,
            fit.detail.map(|d| d.lip_curve),
        );
    }
    let pigment = h.face_pigment().and_then(|p| p.lips);
    let mouth = pigment
        .and_then(|p| p.oral)
        .map(|oral| super::oral::Mouth::fit(&vertices, oral));
    let fitted_arch = h.portrait_detail().is_some();
    if let Some(mouth) = mouth.as_ref().filter(|_| fitted_arch) {
        mouth.fit_interior(&mut vertices, &body.faces_quads().data);
    }
    let hand_bones = (!motion_rest
        && (h.worktop_contact.is_some() || h.pose_program.is_some() || fingers))
        .then(|| ["L", "R"].map(|side| hands::HandBones::new(index, side)));
    let make_transforms = |p: &[Vec3]| {
        // The program's chest is the shoulder girdle, not the spine01 bone head.
        // Mapping spine01 here elongated the torso above it and bunched the shoulders.
        let torso = torso_segment(rest_pelvis, rest_chest, rest_shoulders, p, scale);
        let head_rotation = if motion_rest {
            Quat::IDENTITY
        } else {
            super::rig::head_rotation(p, h)
        };
        // Rest neck bones tilt forward anatomically. Aligning that vector with an
        // upright target rotates the whole skull backwards. Preserve the rest skull
        // orientation in the program's torso frame, and anchor its actual rig pivot.
        let neck = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            head_rotation,
            p[4] - Vec3::Y * 0.055 * scale,
        ) * Mat4::from_translation(-head("head"));
        let mut transforms = vec![torso; labels.len()];
        for (i, name) in labels.iter().enumerate() {
            transforms[i] = if parents[i] >= 0 {
                transforms[parents[i] as usize]
            } else {
                torso
            };
            if name.starts_with("neck") || name == "head" {
                transforms[i] = neck;
            }
            for (side, arm, leg) in [("L", 5, 13), ("R", 9, 17)] {
                let bone = |base: &str| head(&format!("{base}.{side}"));
                if !name.ends_with(&format!(".{side}")) {
                    continue;
                }
                if name.starts_with("upperarm") {
                    transforms[i] = segment(
                        bone("upperarm01"),
                        bone("lowerarm01"),
                        p[arm],
                        p[arm + 1],
                        scale,
                    );
                } else if name.starts_with("lowerarm") {
                    transforms[i] = segment(
                        bone("lowerarm01"),
                        bone("wrist"),
                        p[arm + 1],
                        p[arm + 2],
                        scale,
                    );
                } else if name.starts_with("wrist") {
                    let which = (arm - 5) / 4;
                    let grip = h.pose_program.as_ref().and_then(|p| p.handle(which));
                    transforms[i] = if !motion_rest
                        && (grip.is_some()
                            || h.worktop_contact.as_ref().is_some_and(|c| c.palms[which])
                            || super::poses::lap::palm_down(h, p, which))
                    {
                        super::rig::palm_segment(
                            bone("wrist"),
                            bone("finger3-1"),
                            (bone("finger5-1") - bone("finger2-1"))
                                * if side == "L" { 1. } else { -1. },
                            grip.map_or(Vec3::Y, |g| g.up),
                            p[arm + 2],
                            p[arm + 3],
                            scale,
                        )
                    } else {
                        let rest = bone("wrist");
                        let knuckle = bone("finger3-1");
                        let m = segment(rest, knuckle, p[arm + 2], p[arm + 3], scale);
                        if let Some(palm) =
                            super::poses::PalmPose::free(h, p, which).filter(|_| !motion_rest)
                        {
                            let across = (bone("finger5-1") - bone("finger2-1"))
                                * if which == 0 { 1. } else { -1. };
                            palm.turn(m, (knuckle - rest).cross(across), p, which)
                        } else {
                            m
                        }
                    };
                } else if name.starts_with("upperleg") {
                    transforms[i] = segment(
                        bone("upperleg01"),
                        bone("lowerleg01"),
                        p[leg],
                        p[leg + 1],
                        scale,
                    );
                } else if name.starts_with("lowerleg") {
                    transforms[i] = segment(
                        bone("lowerleg01"),
                        bone("foot"),
                        p[leg + 1],
                        p[leg + 2],
                        scale,
                    );
                } else if name.starts_with("foot") {
                    transforms[i] =
                        segment(bone("foot"), bone("toe2-1"), p[leg + 2], p[leg + 3], scale);
                }
            }
        }
        if let Some(hands) = &hand_bones {
            for (arm, hand) in hands.iter().enumerate() {
                hand.pose(arm, h, p, &heads, parents, &mut transforms);
            }
        }
        if motion_rest {
            transforms.fill(Mat4::from_scale(Vec3::splat(scale)));
        }
        transforms
    };
    if !motion_rest {
        let torso = torso_segment(
            rest_pelvis,
            rest_chest,
            rest_shoulders,
            &resolved_joints,
            scale,
        );
        super::rig::attach_shoulders(torso, rest_shoulders, &mut resolved_joints);
    }
    let mut transforms = make_transforms(&resolved_joints);
    let (bone_ids, weights) = body.skinning_bindings();
    let influences = *bone_ids.shape.last().unwrap();
    let skin_vertex = |i: usize, transforms: &[Mat4]| {
        let mut q = Vec3::ZERO;
        let mut total = 0.0;
        for influence in 0..influences {
            let at = i * influences + influence;
            let w = weights.data[at] as f32;
            let bone = bone_ids.data[at];
            if bone < 0 || w <= 0.0 {
                continue;
            }
            q += transforms[bone as usize].transform_point3(vertices[i]) * w;
            total += w;
        }
        if total > 0.0 {
            q / total
        } else {
            transforms[0].transform_point3(vertices[i])
        }
    };
    if !motion_rest {
        if let Some(seat) = h.fitted_pan_height() {
            // Only probe the rest mesh near the pelvis and feet. Resolve both
            // knees before the full-body skinning pass used by every person.
            let probes = vertices.iter().enumerate().filter_map(|(i, v)| {
                let foot = (v.y - lo.y) * scale < 0.18;
                (foot || ((v.y - rest_pelvis.y) * scale).abs() < 0.26)
                    .then(|| (foot, skin_vertex(i, &transforms)))
            });
            if seat_fit::fit(h, seat, &mut resolved_joints, probes) {
                transforms = make_transforms(&resolved_joints);
            }
        }
    }
    let mut posed: Vec<_> = (0..vertices.len())
        .map(|i| skin_vertex(i, &transforms))
        .collect();
    if !motion_rest && h.pose.seated() {
        let changed = lap::settle(h, &mut resolved_joints, &posed, body, dominant);
        if changed.iter().any(|&v| v) {
            transforms = make_transforms(&resolved_joints);
            for (arm, _) in changed.iter().enumerate().filter(|(_, v)| **v) {
                for &i in &lap::arm_vertices(body)[arm] {
                    posed[i] = skin_vertex(i, &transforms);
                }
            }
        }
    }
    let bearing = h
        .exercise_support()
        .and_then(|s| s.cycle())
        .filter(|_| !motion_rest)
        .map(|c| {
            saddle::Bearing::new(c.saddle, &posed, &body.faces_quads().data, h.fitted_rider())
        });
    if let Some(patch) = &bearing {
        let initial = resolved_joints.clone();
        let target = h
            .appearance
            .as_ref()
            .map_or(0.008, |a| a.garment.trouser_ease);
        if let Some(gap) = patch
            .gap(&posed)
            .filter(|gap| (target - gap).abs() >= 0.001)
        {
            let offset = saddle::fitted_height(gap - target, |requested| {
                let dy = saddle::place_pelvis(&initial, &mut resolved_joints, requested);
                transforms = make_transforms(&resolved_joints);
                for &i in &patch.vertices {
                    posed[i] = skin_vertex(i, &transforms);
                }
                (dy, patch.gap(&posed).unwrap_or(f32::INFINITY) - target)
            });
            saddle::place_pelvis(&initial, &mut resolved_joints, offset);
            transforms = make_transforms(&resolved_joints);
            for (i, point) in posed.iter_mut().enumerate() {
                *point = skin_vertex(i, &transforms);
            }
        }
    }
    let foot_support = if motion_rest {
        0.
    } else {
        h.foot_support_height()
    };
    let floor = if !motion_rest && h.pose == HumanPoseKind::Cycling {
        // Both pedals, both grips and the saddle already have an absolute datum.
        0.
    } else {
        posed.iter().map(|p| p.y).fold(f32::INFINITY, f32::min) - foot_support
    };
    if !motion_rest {
        if let Some(contact) = &h.worktop_contact {
            // Only the two small arm chains are re-solved; body morphology is
            // evaluated once. Grounding comes from unchanged feet. Fit the
            // actual Anny palm, not a spherical hand proxy or a nominal height.
            for _ in 0..6 {
                let mut max_error = 0.0_f32;
                for (arm, side) in ["L", "R"].into_iter().enumerate() {
                    if !contact.palms[arm] {
                        continue;
                    }
                    let suffix = format!(".{side}");
                    let min = posed
                        .iter()
                        .enumerate()
                        .filter(|(i, p)| {
                            let name = &labels[dominant[*i]];
                            name.ends_with(&suffix)
                                && (name.starts_with("wrist") || name.starts_with("metacarpal"))
                                && super::contact::palm_region(
                                    &resolved_joints,
                                    arm,
                                    **p,
                                    h.stature / 1.75,
                                )
                        })
                        .map(|(_, p)| p.y - floor)
                        .fold(f32::INFINITY, f32::min);
                    let error = contact.height + 0.0005 - min;
                    max_error = max_error.max(error.abs());
                    let wrist = resolved_joints[7 + arm * 4] + Vec3::Y * error;
                    contact.arm(
                        &mut resolved_joints,
                        arm,
                        wrist,
                        h.stature / 1.75,
                        h.arm_lengths(),
                    );
                }
                transforms = make_transforms(&resolved_joints);
                for (i, point) in posed.iter_mut().enumerate() {
                    *point = skin_vertex(i, &transforms);
                }
                if max_error < 0.0002 {
                    break;
                }
            }
        }
    }
    // Ground the deformed feet exactly. The skeleton is anchored to footwear in
    // placement; a small sole offset avoids a floating shell at the floor.
    for p in &mut posed {
        p.y -= floor;
    }
    let p = &resolved_joints;
    // The skin and its attachments must share the same bone deformation.
    // During motion binding these are the Anny rest transforms. Using the
    // grounded static pose here grounds free hair strands a second time.
    let torso = transforms[index("spine01")];
    let neck = transforms[index("head")];
    let head_rotation = if motion_rest {
        Quat::IDENTITY
    } else {
        super::rig::head_rotation(p, h)
    };
    // The early estimate drives eyelid shaping. Once the person has
    // settled onto the floor, aim through the actual fitted eye centres.
    // A centimetre of floor or socket correction matters on a small page.
    let gaze = match (gaze, h.pose_program.as_ref().and_then(|p| p.study_target_m)) {
        (Some((optics, initial)), Some(aim)) if !motion_rest => {
            let origin =
                neck.transform_point3(fitted_eyes[0].midpoint(fitted_eyes[1])) - Vec3::Y * floor;
            let target = head_rotation.inverse() * (aim.point() - origin);
            Some((
                optics,
                super::eyes::study_direction(aim, target).unwrap_or(initial),
            ))
        }
        _ => gaze,
    };
    let faces = &body.faces_quads().data;
    let mut normals = vec![Vec3::ZERO; posed.len()];
    for q in faces.as_chunks::<4>().0 {
        for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
            let [a, b, c] = tri.map(|i| i as usize);
            let normal = (posed[b] - posed[a]).cross(posed[c] - posed[a]);
            for i in [a, b, c] {
                normals[i] += normal;
            }
        }
    }
    for n in &mut normals {
        *n = n.normalize_or(Vec3::Y);
    }
    let uv = &body.metadata().static_data.texture_coordinates.data;
    let fitted_blink = activity_rig
        .filter(|rig| rig.face())
        .and_then(|_| h.portrait())
        .map(|fit| eyelids::closure::fit(&vertices, fitted_eyes, fit.upper_lid_share));
    let mut sources = activity_rig.map(|rig| {
        let base = activity_bindings(rig.fingers(), rig.face());
        match &fitted_blink {
            Some(blink) => {
                let mut weights = blink.bind(base);
                super::oral::contact::bind(&mut weights);
                std::borrow::Cow::Owned(weights)
            }
            None => std::borrow::Cow::Borrowed(base),
        }
    });
    let mut mesh = HumanAssembly {
        fitted_surfaces: bind_activity.then(Default::default),
        facial_rig: activity_rig.filter(|rig| rig.face()).map(|_| {
            use super::activity::facial::WorkFocus;
            let fitted = |p| neck.transform_point3(p) - Vec3::Y * floor;
            let eyes = fitted_eyes.map(fitted);
            let closure = fitted_blink.as_ref().map_or_else(
                || eyelids::blink_angles(&posed, eyes, head_rotation),
                |blink| blink.angles,
            );
            Box::new(super::activity::facial::Rig {
                eyes,
                take_seconds: None,
                generator_version: bevy_zeroverse_capture::GENERATOR_VERSION,
                optics: gaze.map(|(optics, (target, _))| (optics, target)),
                work_focus: match h.pose_program.as_ref().and_then(|p| p.study_target_m) {
                    Some(super::poses::StudyTarget::Page(_)) => Some(WorkFocus::Page),
                    Some(super::poses::StudyTarget::Board(_)) => Some(WorkFocus::Display),
                    // A speaker can move, so leave their listener free to glance away.
                    Some(super::poses::StudyTarget::Presenter(_)) => None,
                    None if h
                        .pose_program
                        .as_ref()
                        .is_some_and(|p| p.seated_focus_m.is_some()) =>
                    {
                        (h.pose == HumanPoseKind::SeatedWorking).then_some(WorkFocus::Display)
                    }
                    _ => gaze
                        .filter(|(_, (target, _))| target.length() < 1.1)
                        .map(|_| WorkFocus::Hands),
                },
                closure,
                fitted_closure: fitted_blink.is_some(),
                head: head_rotation,
                jaw: fitted(head("jaw")),
                scale,
            })
        }),
        hand_rig: fingers.then(|| {
            let hands = hand_bones.as_ref().expect("fitted digit chains");
            Box::new(std::array::from_fn(|side| {
                hands[side].fit_gesture(side, &heads, &transforms, floor)
            }))
        }),
        skin_mapping: h
            .appearance
            .as_ref()
            .and_then(|a| a.face.complexion.as_ref())
            .filter(|tone| tone.pigment.is_some())
            .map(|tone| {
                super::complexion::SkinMapping::new([head("eye.L"), head("eye.R")], tone, h)
            }),
        local_head_rotation: head_rotation,
        local_joints: resolved_joints
            .iter()
            .map(|p| *p - Vec3::Y * floor)
            .collect(),
        ..Default::default()
    };
    // The head landmark follows the cranial rotation about the actual rig pivot,
    // rather than remaining at the unrotated program's nominal centre.
    mesh.local_joints[4] =
        p[4] - Vec3::Y * (floor + 0.055 * scale) + head_rotation * Vec3::Y * (0.055 * scale);
    mesh.hand_radii = hand_radii(
        &posed,
        dominant,
        labels,
        [mesh.local_joints[7], mesh.local_joints[11]],
    );
    let torso_vertices: Vec<_> = vertices
        .iter()
        .enumerate()
        .filter(|(i, v)| {
            let bone = &labels[dominant[*i]];
            v.y > rest_pelvis.y - 0.06
                && v.y < rest_chest.y + 0.05
                && (bone.starts_with("spine") || bone.starts_with("breast"))
        })
        .map(|(_, v)| v)
        .collect();
    let front = torso_vertices
        .iter()
        .map(|v| v.z)
        .fold(f32::INFINITY, f32::min);
    let back = torso_vertices
        .iter()
        .map(|v| v.z)
        .fold(f32::NEG_INFINITY, f32::max);
    let left = torso_vertices
        .iter()
        .map(|v| v.x)
        .fold(f32::INFINITY, f32::min);
    let right = torso_vertices
        .iter()
        .map(|v| v.x)
        .fold(f32::NEG_INFINITY, f32::max);
    mesh.body_measurements = super::morphology::BodyMeasurements {
        rest_stature_metres: (hi.y - lo.y) * scale,
        rest_shoulder_bone_span_metres: head("upperarm01.L").distance(head("upperarm01.R")) * scale,
        rest_torso_width_metres: (right - left) * scale,
        rest_torso_depth_metres: (back - front) * scale,
        shoulder_attachment_offset_metres: if motion_rest {
            0.0
        } else {
            [("L", 5), ("R", 9)]
                .into_iter()
                .map(|(side, joint)| {
                    torso
                        .transform_point3(head(&format!("upperarm01.{side}")))
                        .distance(p[joint])
                })
                .fold(0.0, f32::max)
        },
    };
    let waist = rest_pelvis.y
        + (rest_chest.y - rest_pelvis.y) * h.appearance.as_ref().map_or(0.14, |a| a.hem_fraction);
    let mut garment = h
        .appearance
        .as_ref()
        .map_or_else(Default::default, |a| a.garment.clone());
    // A fitted shirt collar carries the cut depth of its actual opening.
    // Earlier outfits used one shallow neckline underneath decorative wings.
    if h.outfit.collared() && garment.collar.is_none() {
        garment.neckline_depth *= 0.18;
    }
    let mut cut = super::garments::GarmentCut {
        waist,
        lap_rise: garment.hem.map_or([0.; 2], |hem| hem.seated_rise(h)),
        neck: head("neck01").y,
        neck_binding: None,
        chest: rest_chest.y - 0.03,
        depth_center: (front + back) * 0.5,
        fit: super::garments::fit::TorsoFit::new(&torso_vertices, waist, rest_chest.y)
            .with_program(
                &garment,
                h.appearance.as_ref().is_some_and(|a| a.layers.is_some()),
            ),
        legs: ["L", "R"].map(|side| {
            let suffix = format!(".{side}");
            let leg: Vec<_> = vertices
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let name = &labels[dominant[i]];
                    (name.ends_with(&suffix)
                        && (name.starts_with("upperleg") || name.starts_with("lowerleg")))
                    .then_some(p)
                })
                .collect();
            super::garments::legs::LegFit::new(
                &leg,
                head(&format!("upperleg01.{side}")),
                head(&format!("foot.{side}")),
                &garment,
            )
        }),
        shoe_top: (head("foot.L").y + head("foot.R").y) * 0.5 + 0.015,
        // Only a posed, planted palm constrains a cuff. An animation's
        // neutral fitting mesh has no worktop in its rest space.
        cuff_support: h
            .worktop_contact
            .as_ref()
            .filter(|_| !motion_rest)
            .map_or([None; 2], |c| c.palms.map(|held| held.then_some(c.height))),
        cuffs: std::array::from_fn(|i| {
            let side = ["L", "R"][i];
            let elbow = head(&format!("lowerarm01.{side}"));
            let wrist = head(&format!("wrist.{side}"));
            let coverage = h.appearance.as_ref().map_or(0.95, |a| a.sleeve_coverage);
            garment.cuff(h.outfit, coverage, i, rest_shoulders[i], elbow, wrist)
        }),
        leg_cuffs: ["L", "R"].map(|side| {
            let knee = head(&format!("lowerleg01.{side}"));
            let ankle = head(&format!("foot.{side}"));
            garment.leg_cuff(head(&format!("upperleg01.{side}")), knee, ankle)
        }),
        sock_tops: garment.legwear.and_then(|w| w.socks).map(|s| {
            ["L", "R"].map(|side| {
                let ankle = head(&format!("foot.{side}"));
                let knee = head(&format!("lowerleg01.{side}"));
                (
                    ankle.lerp(knee, s.shin_fraction),
                    (knee - ankle).normalize(),
                )
            })
        }),
        program: garment,
    };
    let footwear = h
        .appearance
        .as_ref()
        .map_or_else(Default::default, |a| a.footwear.clone());
    let mut cuffs = footwear
        .is_grip_sock()
        .then(|| super::footwear::Cuffs::fit(&mut cut, &vertices, footwear.collar_raise));
    let mut offsets = vec![0.0; posed.len()];
    let mut incident_faces = vec![0_u32; posed.len()];
    for q in faces.as_chunks::<4>().0 {
        let bone = &labels[dominant[q[0] as usize]];
        let center = q.iter().map(|&i| vertices[i as usize]).sum::<Vec3>() * 0.25;
        let surface = cut.surface(h, center, bone);
        let ease = match surface {
            HumanSurface::Top | HumanSurface::Shirt => match h.outfit {
                super::HumanOutfit::Knitwear | super::HumanOutfit::Tee => 0.006,
                super::HumanOutfit::Shirt | super::HumanOutfit::Polo => 0.012,
                super::HumanOutfit::Blazer | super::HumanOutfit::Cardigan => 0.021,
            },
            HumanSurface::Trousers => 0.008,
            HumanSurface::Shoes => 0.005,
            _ => 0.0,
        };
        let ease = if matches!(
            surface,
            HumanSurface::Top | HumanSurface::Shirt | HumanSurface::Trousers
        ) {
            h.appearance.as_ref().map_or(ease, |a| {
                a.garment_ease
                    * if surface == HumanSurface::Trousers {
                        a.garment.trouser_ease / a.garment_ease.max(0.001)
                    } else {
                        1.0
                    }
            })
        } else {
            ease
        };
        for &i in q {
            offsets[i as usize] += ease;
            incident_faces[i as usize] += 1;
        }
    }
    // All material parts must share boundary positions. Offsetting each face's
    // material independently opens visible cracks around collars and cuffs.
    for (offset, count) in offsets.iter_mut().zip(incident_faces) {
        *offset /= count.max(1) as f32;
    }
    let fold_joints = [
        "lowerarm01.L",
        "lowerarm01.R",
        "lowerleg01.L",
        "lowerleg01.R",
    ]
    .map(head);
    let drape = super::garments::drape::Drape::new(h, waist, cut.chest, [front, back], fold_joints);
    // Cuffs, trouser cuts and the neckline are defined in rest space. All
    // face corners sharing a vertex use the same cut, including at UV seams.
    let vertex_cuts: Vec<_> = vertices
        .iter()
        .zip(dominant)
        .map(|(&v, &bone)| cut.vertex_cut(h, v, &labels[bone]))
        .collect();
    for (i, offset) in offsets.iter_mut().enumerate() {
        let surface = vertex_cuts[i].1;
        if matches!(
            surface,
            HumanSurface::Skin | HumanSurface::Eye | HumanSurface::Socks
        ) {
            *offset = 0.0;
            continue;
        }
        if *offset > 0.006 {
            *offset = (*offset + drape.offset(vertices[i]) * scale).max(0.002);
        }
    }
    let mut garment_positions: Vec<_> = posed
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let surface = vertex_cuts[i].1;
            let mut rest_delta = cut.ease(vertices[i], surface);
            let mut thickness = offsets[i];
            // The edge is cut *between* vertices. Abruptly dropping a full
            // offset to bare skin at the next vertex makes a serrated collar
            // and pulls exposed skin into the shirt. Roll both the loose
            // shell and the chest shaping back into the same shared rim.
            if let Some(depth) = cut.program.facing_depth_m.filter(|&d| {
                -vertex_cuts[i].0 < d && matches!(surface, HumanSurface::Top | HumanSurface::Shirt)
            }) {
                let t = (-vertex_cuts[i].0 / depth).clamp(0., 1.);
                let weight = 0.10 + 0.90 * t * t * (3. - 2. * t);
                thickness *= weight;
                rest_delta *= weight;
            }
            if matches!(surface, HumanSurface::Top | HumanSurface::Shirt) {
                thickness = panel::shell(
                    &cut,
                    vertices[i],
                    vertex_cuts[i].0,
                    scale,
                    thickness,
                    &mut rest_delta,
                );
            }
            let shell = *p + normals[i] * thickness;
            if rest_delta == Vec3::ZERO {
                return shell.with_y(shell.y.max(0.));
            }
            let mut delta = Vec3::ZERO;
            let mut total = 0.0;
            for k in 0..influences {
                let at = i * influences + k;
                let id = bone_ids.data[at];
                let w = weights.data[at] as f32;
                if id >= 0 && w > 0.0 {
                    delta += transforms[id as usize].transform_vector3(rest_delta) * w;
                    total += w;
                }
            }
            let q = shell + delta / total.max(1e-6);
            q.with_y(q.y.max(0.0))
        })
        .collect();
    if !motion_rest {
        if let Some(patch) = &bearing {
            patch.settle_garment(&mut garment_positions);
        }
        if let Some(pan) = h.pose_program.as_ref().and_then(|p| p.chair_seat_height_m) {
            seat_fit::settle_clothing(
                pan,
                h.pose_program
                    .as_ref()
                    .and_then(|p| p.pan_posture)
                    .map(|fit| fit.front_m),
                mesh.local_joints[0],
                rest_pelvis,
                scale,
                &vertices,
                &mut garment_positions,
            );
        }
        if let Some(contact) = &h.worktop_contact {
            for (arm, patch) in worktop::forearms(dominant, labels, faces)
                .iter()
                .enumerate()
            {
                if contact.palms[arm] {
                    mesh.contacts.push(patch.settle(
                        contact,
                        &mut garment_positions,
                        &vertex_cuts,
                        &mesh.local_joints,
                        arm,
                        h.stature / 1.75,
                    ));
                }
            }
        }
    }
    if let Some(tension) = cut.program.panel_tension.filter(|v| *v > 0.) {
        // Reuse the thickness scratch once the shell is complete. All seams,
        // buttons and material boundaries must follow the finished surface.
        panel::settle(
            &cut,
            &vertices,
            &vertex_cuts,
            &posed,
            &mut garment_positions,
            torso.transform_vector3(Vec3::NEG_Z).normalize_or_zero(),
            tension,
            &mut offsets,
        );
    }
    if !motion_rest {
        if let Some(arm) = h.pose_program.as_ref().and_then(|p| p.tablet_arm) {
            arm.settle_sleeve(&mut garment_positions, body, dominant, labels);
        }
    }
    if let Some((patch, weights)) = bearing
        .as_ref()
        .filter(|patch| patch.rear_bearing)
        .zip(sources.as_mut())
    {
        patch.hold_clothing(&garment_positions, weights.to_mut());
    }
    let activity_sources = sources.as_deref();
    // Bind once after clothing thickness and seated support fitting. The
    // resulting colour boundaries move with the same animation as the cloth.
    cut.fit_binding(
        &vertices,
        &garment_positions,
        h.stature / 1.75,
        faces,
        &vertex_cuts,
    );
    normals.fill(Vec3::ZERO);
    for q in faces.as_chunks::<4>().0 {
        for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
            let [a, b, c] = tri.map(|i| i as usize);
            let n = (garment_positions[b] - garment_positions[a])
                .cross(garment_positions[c] - garment_positions[a]);
            for i in [a, b, c] {
                normals[i] += n;
            }
        }
    }
    for n in &mut normals {
        *n = n.normalize_or(Vec3::Y);
    }
    // Every build in this process uses the same installed reference. Skinning
    // bindings and quad topology are independent of the phenotype and pose.
    static FACIAL_TOPOLOGY: OnceLock<super::face::projection::Topology> = OnceLock::new();
    let facial_topology = FACIAL_TOPOLOGY.get_or_init(|| {
        let head = index("head");
        let mut facial = vec![false; parents.len()];
        for (i, &parent) in parents.iter().enumerate() {
            facial[i] = i == head || (parent >= 0 && facial[parent as usize]);
        }
        super::face::projection::Topology::new(faces, posed.len(), |i| facial[dominant[i]])
    });
    let mut beard_line = h
        .portrait_detail()
        .filter(|_| {
            h.appearance
                .as_ref()
                .is_some_and(|a| a.face.groom.is_some() && a.face.stubble > 0.)
        })
        .map(|_| Vec::new());
    let beard = h
        .appearance
        .as_ref()
        .filter(|a| a.face.stubble > 0.)
        .map(|a| {
            super::face::BeardRegion::new(
                &vertices,
                faces,
                facial_topology,
                [head("eye.L"), head("eye.R")],
                a.face.groom,
                a.face.portrait,
            )
        });
    let uv_faces = &body
        .metadata()
        .static_data
        .face_texture_coordinate_indices
        .data;
    let eye_charts = gaze.map(|(optics, (target, _))| {
        super::eyes::EyeCharts::new(optics, target, eye_bones, fitted_eyes, scale)
    });
    static LIP_UVS: OnceLock<Vec<[Vec2; 4]>> = OnceLock::new();
    let lip_uvs = pigment.map(|_| {
        LIP_UVS.get_or_init(|| {
            super::anatomy::lip_uvs(faces, &body.metadata().static_data.template_vertices.data)
        })
    });
    let mut nasal_faces = nasal_lining
        .filter(|_| mesh.skin_mapping.is_some())
        .into_iter()
        .flat_map(|lining| lining.faces());
    let mut next_nasal = nasal_faces.next();
    let mut margins = h
        .face_pigment()
        .and_then(|p| p.lid_margins)
        .into_iter()
        .flat_map(|[upper, lower]| {
            eyelids::margins(body)
                .iter()
                .map(move |&(i, w)| (i, w.map(|t| if t >= 0. { upper * t } else { -lower * t })))
        });
    let mut next_margin = margins.next();
    let mut lash_charts = Vec::new();
    let mut plates =
        if h.portrait().is_some() && h.face_pigment().is_some_and(|p| p.finish.is_some()) {
            nails::charts()
        } else {
            &[]
        };

    for (i, (q, texture_indices)) in faces
        .as_chunks::<4>()
        .0
        .iter()
        .zip(uv_faces.as_chunks::<4>().0)
        .enumerate()
    {
        use super::anatomy::MouthRegion;
        use super::oral::Tissue;
        let region = super::anatomy::mouth_region(i);
        let tongue = mouth.is_some() && super::oral::TONGUE_QUADS.contains(&i);
        let lip = matches!(region, MouthRegion::Lip(_))
            || (region == MouthRegion::Lining && lip_uvs.is_some())
            || tongue;
        let mut corners: [_; 4] = std::array::from_fn(|k| {
            let i = q[k] as usize;
            let t = texture_indices[k] as usize;
            super::garments::GarmentVertex {
                rest: vertices[i],
                position: garment_positions[i],
                normal: normals[i],
                // Anny has separate vertex and face-corner UV indices at seams.
                uv: Vec2::new(uv[t * 2] as f32, uv[t * 2 + 1] as f32),
                skin_field: vertex_cuts[i].0,
                binding: activity_sources.map(|sources| sources[i]),
            }
        });
        if let Some((_, weights)) = next_margin.filter(|(face, _)| i == *face) {
            next_margin = margins.next();
            // Relief uses the continuous face chart on both sides of the
            // lashes. Save the pigment strip by drawn corner so it follows
            // any vertex splits at hard creases, including a closed eye.
            let strip: [_; 4] = std::array::from_fn(|k| {
                super::complexion::lid_margin_uv(corners[k].uv, weights[k]).to_array()
            });
            for tri in [[0, 1, 2], [0, 2, 3]] {
                let start = mesh.part(HumanSurface::Skin).indices.len();
                super::garments::emit(&tri.map(|k| corners[k]), HumanSurface::Skin, &mut mesh);
                if mesh.part(HumanSurface::Skin).indices.len() > start {
                    lash_charts.push((start, tri.map(|k| strip[k])));
                }
            }
            continue;
        }
        let fitted = if let Some((_, weights)) = next_nasal.filter(|(face, _)| i == *face) {
            next_nasal = nasal_faces.next();
            for (v, w) in corners.iter_mut().zip(weights) {
                v.uv = super::complexion::nasal_uv(v.uv, w);
            }
            true
        } else if let Some((_, uv)) = plates.first().filter(|(id, _)| *id == i) {
            for (v, &point) in corners.iter_mut().zip(uv) {
                v.uv = point;
            }
            plates = &plates[1..];
            true
        } else {
            false
        };
        if fitted {
            for tri in [[0, 1, 2], [0, 2, 3]] {
                super::garments::emit_with_uv(
                    &tri.map(|k| corners[k]),
                    HumanSurface::Skin,
                    &mut mesh,
                    |v| v.uv,
                );
            }
            continue;
        }
        if let Some(uvs) = lip_uvs.filter(|_| lip) {
            for (k, corner) in corners.iter_mut().enumerate() {
                corner.uv = match (region, &mouth) {
                    (MouthRegion::Lip(slot), _) => uvs[slot as usize][k],
                    (_, Some(m)) if tongue => {
                        if mesh.facial_rig.is_some() {
                            corner.binding = Some(m.tongue_binding(corner.rest));
                        }
                        m.tissue_uv(Tissue::Tongue, corner.rest)
                    }
                    (_, Some(m)) => m.tissue_uv(Tissue::Lining, corner.rest),
                    _ => Vec2::new(0.025 + 0.034 * corner.uv.x, 0.1 + 0.8 * corner.uv.y),
                };
            }
        }
        if let Some(chart) = eye_charts
            .as_ref()
            .and_then(|c| c.for_bone(dominant[q[0] as usize]))
        {
            chart.map_face(&mut corners);
        }
        for tri in [[0, 1, 2], [0, 2, 3]] {
            let triangle = tri.map(|i| corners[i]);
            if lip {
                super::garments::emit(&triangle, HumanSurface::Lip, &mut mesh);
            } else if beard.is_some()
                && triangle
                    .iter()
                    .all(|v| v.rest.y > cut.neck && v.skin_field > 0.)
                && !labels[dominant[q[0] as usize]].starts_with("eye.")
            {
                beard
                    .as_ref()
                    .unwrap()
                    .append(triangle, &mut mesh, beard_line.as_mut());
            } else {
                cut.append(
                    h,
                    &labels[dominant[q[0] as usize]],
                    triangle,
                    &mut mesh,
                    cuffs.as_mut(),
                );
            }
        }
    }
    mesh.skin_mapping = None;
    let collar = super::hair::RaisedPanels::mark(h, &mesh);
    super::garments::details::append(
        h,
        &cut,
        &vertices,
        faces,
        &garment_positions,
        &normals,
        &mut mesh,
    );
    if !motion_rest {
        if let Some(contact) = &h.worktop_contact {
            contact.support_stitching(&mut mesh, h.stature / 1.75);
        }
    }
    // Replace recolored anatomical feet with a padded last and separate sole.
    // The rest body remains available for weight transfer and collision checks.
    mesh.parts.remove(&HumanSurface::Shoes);
    for side in ["L", "R"] {
        let suffix = format!(".{side}");
        let mut points = Vec::new();
        let mut contact_height = f32::INFINITY;
        for (i, &point) in vertices.iter().enumerate() {
            if point.y <= cut.shoe_top + footwear.collar_raise + 0.018
                && labels[dominant[i]].ends_with(&suffix)
            {
                points.push(point);
                contact_height = contact_height.min(posed[i].y);
            }
        }
        let ankle = head(&format!("foot.{side}"));
        let mut last = transforms[index(&format!("foot.{side}"))];
        if footwear.is_grip_sock()
            || (foot_support > 0.
                && h.pose_program
                    .as_ref()
                    .and_then(|p| p.stool_support)
                    .is_some_and(|s| s.frame_front_m.is_some() && s.uses_rail(h.stature)))
        {
            last = super::footwear::level_sole(last, ankle);
        }
        super::footwear::append(
            &footwear,
            &points,
            super::footwear::FootFrame {
                heel_pitch: if motion_rest {
                    0.
                } else {
                    h.pose_program
                        .as_ref()
                        .map_or(0., |p| p.heel_roll(usize::from(side == "R")))
                },
                ankle,
                toe: head(&format!("toe2-1.{side}")),
                posed_from_rest: last,
                contact_height: if let Some(activity) =
                    h.exercise_support().filter(|_| !motion_rest)
                {
                    activity.sole_heights()[usize::from(side == "R")]
                } else if foot_support > 0.
                    || (!motion_rest
                        && h.pose_program
                            .as_ref()
                            .is_some_and(|p| p.push_off_rad.is_some()))
                {
                    foot_support
                } else {
                    contact_height
                },
                shoe_top: cut.shoe_top,
            },
            &mut mesh,
            cuffs.as_mut(),
        );
    }
    // Eye and eyewear details attach to Anny's facial rig, following head turns.
    let face_rotation = head_rotation;
    let mut eyes = Vec::new();
    for (i, centre) in eye_bones.into_iter().zip(fitted_eyes) {
        let eye = transforms[i].transform_point3(centre) - Vec3::Y * floor;
        eyes.push(eye);
        if eye_charts.is_none() {
            super::face::iris(h.seed, eye, face_rotation, scale, &mut mesh);
        }
    }
    super::face::append(
        h,
        &posed,
        &normals,
        facial_topology,
        activity_sources.filter(|_| mesh.facial_rig.is_some()),
        &eyes,
        face_rotation,
        scale,
        &mut mesh,
    );
    // Older manifests placed fasteners at source vertices. New garments share
    // the fitted panel projection in garments::details.
    if h.outfit.buttoned() && h.appearance.as_ref().is_none_or(|a| a.layers.is_none()) {
        for row in 0..6 {
            let y = if h.outfit == super::HumanOutfit::Polo {
                if row > 2 {
                    continue;
                }
                cut.neck - 0.035 - row as f32 * 0.027
            } else {
                cut.waist + (cut.chest - cut.waist) * (row as f32 + 0.5) / 6.0
            };
            let at = vertices
                .iter()
                .enumerate()
                .filter(|(_, v)| v.x.abs() < 0.025 && v.z < cut.depth_center)
                .min_by(|(_, a), (_, b)| {
                    ((a.y - y).abs() + a.x.abs()).total_cmp(&((b.y - y).abs() + b.x.abs()))
                })
                .map(|(i, _)| i);
            if let Some(i) = at {
                let detail = mesh.part(HumanSurface::Detail);
                let start = detail.positions.len();
                detail.ellipsoid(
                    Vec3::new(0.0028, 0.0028, 0.0012),
                    Transform::from_translation(garment_positions[i] + normals[i] * 0.002)
                        .with_rotation(Quat::from_rotation_arc(Vec3::Z, normals[i])),
                );
                if let Some(sources) = activity_sources {
                    let count = detail.positions.len() - start;
                    mesh.record_bindings(
                        HumanSurface::Detail,
                        start,
                        std::iter::repeat_n(Some(sources[i]), count),
                    );
                }
            }
        }
    }
    let posed_from_head = Mat4::from_translation(-Vec3::Y * floor) * neck;
    let forehead = h.appearance.as_ref().and_then(|a| {
        let style = super::hair::HairStyle::from_id(h.hairstyle)?;
        (a.hair_program.fringe_hem.is_some() && a.hair_program.wears_fringe(style)).then(|| {
            (
                super::hair::ForeheadLandmarks::new(fitted_eyes, &mesh, posed_from_head),
                facial_topology,
            )
        })
    });
    let mut groom_binding = super::hair::append(
        h,
        &vertices,
        &posed,
        &garment_positions,
        &normals,
        body,
        dominant,
        labels,
        head_rotation,
        super::hair::HairFrame {
            groom_bounds,
            eye_level: h
                .portrait()
                .map(|_| fitted_eyes[0].midpoint(fitted_eyes[1]).y),
            forehead,
            animated: motion_rest || bind_activity,
            head: posed_from_head,
            torso: Mat4::from_translation(-Vec3::Y * floor) * torso,
            head_origin: head("head"),
        },
        collar,
        &mut mesh,
    );
    // The deformed surface contains sharp creases at bent joints. Split their
    // shading normals instead of interpolating a normal through the back face.
    for (&surface, g) in &mut mesh.parts {
        let mut attached = mesh
            .fitted_surfaces
            .as_mut()
            .and_then(|parts| parts.get_mut(&surface));
        if let Some(bindings) = &mut attached {
            bindings.resize(g.positions.len(), None);
        }
        for triangle in g.indices.as_chunks_mut::<3>().0 {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|i| Vec3::from_array(g.positions[i as usize]));
            let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
            if triangle
                .iter()
                .any(|i| n.dot(Vec3::from_array(g.normals[*i as usize])) < 0.0)
            {
                for i in triangle {
                    let source = *i as usize;
                    *i = g.positions.len() as u32;
                    if surface == HumanSurface::Hair && !groom_binding.torso_weights.is_empty() {
                        groom_binding
                            .torso_weights
                            .push(groom_binding.torso_weights[source]);
                    }
                    g.positions.push(g.positions[source]);
                    if let Some(bindings) = &mut attached {
                        bindings.push(bindings[source]);
                    }
                    g.uvs.push(g.uvs[source]);
                    g.normals.push(n.to_array());
                }
            }
        }
    }
    #[cfg(test)]
    {
        mesh.groom_binding.rear_locks = groom_binding.rear_locks.clone();
        mesh.groom_binding.fall_indices = groom_binding.fall_indices.clone();
        mesh.groom_binding.fringe_vertices = groom_binding.fringe_vertices.clone();
    }
    if bind_activity || motion_rest {
        mesh.groom_binding = groom_binding;
    } else {
        // Pigment baking needs the projected edge even on a static head.
        mesh.groom_binding.clipper_line = groom_binding.clipper_line;
    }
    mesh.groom_binding.beard_line = beard_line.filter(|edges| !edges.is_empty()).map(Into::into);
    // Work on the final UVs, including the fitted hairline. Delaying this
    // until after the crease split keeps vertex and motion indices unchanged.
    if let Some(skin) = mesh.parts.get_mut(&HumanSurface::Skin) {
        if let Some(lines) = super::complexion::lines::Lines::for_wearer(h) {
            lines.shade(skin, head_rotation);
        }
        for (start, strip) in lash_charts {
            for (&index, uv) in skin.indices[start..start + 3].iter().zip(strip) {
                skin.uvs[index as usize] = uv;
            }
        }
    }
    // Append the constructed teeth after source crease splitting. Each rigid arch
    // stays contiguous, including in the learned rig's rest-weight transfer.
    let dental_starts = mouth.as_ref().map(|mouth| {
        mouth.append(
            &mut mesh,
            Mat4::from_translation(-Vec3::Y * floor) * neck,
            h.seed,
            fitted_arch,
        )
    });
    if let Some(sources) = activity_sources {
        use super::activity::binding;
        let fitted = mesh.fitted_surfaces.take().unwrap();
        mesh.activity_skin = Some(binding::bind(
            &mesh,
            &posed,
            &garment_positions,
            sources,
            &fitted,
        ));
    }
    let rest = motion_rest.then(|| {
        let basis = Mat4::from_cols(
            Vec3::NEG_X.extend(0.0),
            Vec3::Z.extend(0.0),
            Vec3::Y.extend(0.0),
            Vec4::W,
        );
        let basis =
            Mat4::from_translation(-Vec3::Y * floor) * Mat4::from_scale(Vec3::splat(scale)) * basis;
        let bones = template
            .frames
            .as_ref()
            .expect("motion rest requested joint frames")
            .as_chunks::<16>()
            .0
            .iter()
            .map(|m| {
                basis
                    * Mat4::from_cols_array(&std::array::from_fn(|i| m[(i % 4) * 4 + i / 4] as f32))
            })
            .collect();
        let mut indices = Vec::with_capacity(vertices.len());
        let mut sparse_weights = Vec::with_capacity(vertices.len());
        for i in 0..vertices.len() {
            let mut values: Vec<_> = (0..influences)
                .filter_map(|k| {
                    let at = i * influences + k;
                    (bone_ids.data[at] >= 0 && weights.data[at] > 0.0)
                        .then_some((bone_ids.data[at] as u16, weights.data[at] as f32))
                })
                .collect();
            values.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            values.truncate(4);
            values.resize(4, (0, 0.0));
            let sum: f32 = values.iter().map(|v| v.1).sum();
            indices.push(std::array::from_fn(|k| values[k].0));
            sparse_weights.push(std::array::from_fn(|k| values[k].1 / sum.max(1e-8)));
        }
        RestSkin {
            dental_starts,
            phenotype,
            bones,
            positions: garment_positions,
            indices,
            weights: sparse_weights,
            scale,
        }
    });
    (mesh, rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    use std::collections::HashSet;

    #[test]
    fn upright_program_does_not_pitch_the_cranium_backwards() {
        for seed in 0..128 {
            let program = super::super::poses::PoseProgram::sample(
                seed,
                super::super::HumanPoseKind::StandingRelaxed,
            );
            let joints = program.solve(1.75, 1.0, 0.43, false);
            let rotation = super::super::rig::cranial_rotation(&joints, 0.0);
            let up = (joints[2] - joints[0]).normalize();
            assert!((rotation * Vec3::Y).distance(up) < 1e-5);
            assert!((rotation * Vec3::NEG_Z).y.abs() < 0.15);
        }
    }

    #[test]
    fn scalp_and_fibres_have_finite_orthogonal_tangent_frames() {
        use bevy::mesh::VertexAttributeValues;
        let human = super::super::sample_person(
            8646405506642607100,
            0,
            Vec3::ZERO,
            0.0,
            super::super::HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let geometry = build(&human).parts.remove(&HumanSurface::Hair).unwrap();
        let mesh = geometry.into_mesh();
        let Some(VertexAttributeValues::Float32x4(tangents)) =
            mesh.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            panic!("missing hair tangents")
        };
        let Some(VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!("missing hair normals")
        };
        for (t, n) in tangents.iter().zip(normals) {
            let t = Vec4::from_array(*t);
            let n = Vec3::from_array(*n);
            assert!(
                t.is_finite() && (t.truncate().length() - 1.0).abs() < 0.001,
                "invalid tangent {t}"
            );
            assert!(
                t.truncate().dot(n).abs() < 0.001,
                "nonorthogonal tangent frame {t} / {n}"
            );
        }
    }

    #[test]
    fn garments_preserve_anny_body_and_uv_seams_above_constructed_footwear() {
        let scene = IndoorManifest::generate(31, IndoorLayout::Mixed, 0.65, 1).unwrap();
        let body = reference();
        let original_vertices: HashSet<_> = body.faces_quads().data.iter().copied().collect();
        let data = &body.metadata().static_data;
        let (bone_ids, weights) = body.skinning_bindings();
        let influences = *bone_ids.shape.last().unwrap();
        let (labels, _) = body.bone_hierarchy();
        let retained = |vertex: i64| {
            let base = vertex as usize * influences;
            let k = (0..influences)
                .max_by(|&a, &b| weights.data[base + a].total_cmp(&weights.data[base + b]))
                .unwrap();
            let name = &labels[bone_ids.data[base + k] as usize];
            !["lowerleg", "foot", "toe", "eye."]
                .iter()
                .any(|prefix| name.starts_with(prefix))
        };
        let expected_uvs: HashSet<_> = data
            .face_texture_coordinate_indices
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(body.faces_quads().data.as_chunks::<4>().0)
            .filter(|(_, q)| q.iter().all(|&i| retained(i)))
            .flat_map(|(uv, _)| uv)
            .map(|&i| {
                let i = i as usize * 2;
                [
                    data.texture_coordinates.data[i] as f32,
                    data.texture_coordinates.data[i + 1] as f32,
                ]
                .map(f32::to_bits)
            })
            .collect();
        assert!(!scene.humans.is_empty());
        for mut human in scene.humans {
            // Inspect the underlying source UVs with facial hair removed.
            // Both fitted grooms and the legacy stubble field partition skin.
            if let Some(appearance) = &mut human.appearance {
                appearance.face.groom = None;
                appearance.face.stubble = 0.;
            }
            let fitted = build(&human);
            let pigment = human
                .appearance
                .as_mut()
                .and_then(|a| a.face.complexion.as_mut())
                .and_then(|tone| tone.pigment.take());
            let mesh = build(&human);
            // Fitted facial pigments have their own charts. Garments and
            // other original surfaces must still retain the source atlas.
            for (surface, part) in &mesh.parts {
                if *surface == HumanSurface::Lip && pigment.is_some_and(|p| p.lips.is_some()) {
                    assert!(part.uvs != fitted.parts[surface].uvs);
                } else if *surface == HumanSurface::Hair {
                    // The fitted groom has its own charts. Refitting against
                    // different facial landmarks can change them slightly.
                    // Identical inputs must still reproduce every UV exactly.
                    let replay = build_uncached(&human, body);
                    assert!(part.uvs == replay.parts[surface].uvs);
                    let other = &fitted.parts[surface].uvs;
                    assert_eq!(part.uvs.len(), other.len());
                    let mut delta = part.uvs.iter().flatten().zip(other.iter().flatten());
                    assert!(delta.all(|(a, b)| (a - b).abs() < 5e-6));
                } else if !matches!(surface, HumanSurface::Skin | HumanSurface::Brow) {
                    assert_eq!(part.uvs, fitted.parts[surface].uvs, "{surface:?}");
                }
            }
            if pigment.is_some() {
                assert!(
                    mesh.parts[&HumanSurface::Skin].uvs != fitted.parts[&HumanSurface::Skin].uvs
                );
            }
            let vertices: HashSet<_> = mesh
                .parts
                .iter()
                .filter(|(surface, _)| !matches!(surface, HumanSurface::Hair | HumanSurface::Seam))
                .flat_map(|(_, g)| &g.positions)
                .map(|p| p.map(f32::to_bits))
                .collect();
            // Shoes replace the feet and eyeballs have their own optical chart.
            // Retain the source seams everywhere else on the original atlas.
            assert!(vertices.len() >= original_vertices.len() * 9 / 10);
            assert!(vertices.len() < original_vertices.len() * 2);
            let uvs: HashSet<_> = mesh
                .parts
                .iter()
                // Stand collars partition the original body into the seam material.
                .filter(|(s, _)| !matches!(s, HumanSurface::Hair))
                .flat_map(|(_, g)| &g.uvs)
                .map(|uv| uv.map(f32::to_bits))
                .collect();
            assert!(
                expected_uvs.is_subset(&uvs),
                "Anny face-corner UV seams must survive material splitting"
            );
        }
    }
}

#[cfg(test)]
mod stool_contact_tests;

#[cfg(test)]
mod portrait_tests;
