//! Offer individual cushions to the ordinary seat draw. A sofa has a fixed
//! transform; each wearer has their own origin and a small turn toward the room.
use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorObject, objects::seating::places::Sofa, program::SOCIAL_SPACE_VERSION,
};
use std::rc::Rc;

pub(super) struct Bay {
    pub bank: usize,
    index: usize,
    shared: Rc<Sofa>,
}

pub(super) fn offer(scene: &IndoorManifest, seats: &mut Vec<Seat>) {
    if scene.generator_version < SOCIAL_SPACE_VERSION {
        return;
    }
    for o in scene
        .objects
        .iter()
        .filter(|o| o.kind == ObjectKind::Sofa && o.solid && !o.neighbor)
    {
        let shared = Rc::new(Sofa::new(o, scene.generator_version));
        seats.extend((0..shared.places.len()).map(|index| {
            Seat::Sofa(Bay {
                bank: o.id,
                index,
                shared: Rc::clone(&shared),
            })
        }));
    }
}

impl Bay {
    pub(super) fn fit(
        &self,
        scene: &IndoorManifest,
        engagement: f32,
        rng: &mut ChaCha8Rng,
        room: &RoomGeometry,
    ) -> Option<IndoorHuman> {
        let bank = &scene.objects[self.bank];
        let place = &self.shared.places[self.index];
        let pose = seated_pose(false, false, engagement, rng);
        let mut h = sample_person(
            rng.random(),
            scene.objects.len() + scene.humans.len(),
            bank.position,
            bank.yaw,
            pose,
            Some(bank.id),
            bank.neighbor,
        );
        let mut base = h.pose_program.take()?;
        let seat = poses::WaitingSeat {
            bay: self.index,
            seat_height_m: place.center.y,
        };
        base.waiting_seat = Some(seat);
        let mut r = stream(h.seed, u64::from_le_bytes(*b"SofaPose"));
        let target = bank
            .transform()
            .transform_point(place.center)
            .with_y(bank.position.y);
        // Positive yaw turns a sitter on the right toward the other cushions.
        // Some face out into the room instead. The torso can turn separately
        // even if the apron leaves little room to rotate the feet.
        let inward = (place.center.x * 0.23).clamp(-0.24, 0.24);
        let swivel = if r.random_bool(0.62) { inward } else { 0. };
        let scale = h.stature / 1.75;
        let setback = place.center.z - place.lip_z;
        let shoe_room = (0.205 * scale + 0.015 - setback).max(0.);
        for attempt in 0..3 {
            let mut pose = base.clone();
            let turn = match attempt {
                0 => (swivel + r.random_range(-0.21..0.21)).clamp(-0.35, 0.35),
                1 => r.random_range(-0.12..0.12),
                _ => 0.,
            };
            pose.stride = (shoe_room - turn.abs() * pose.stance * 0.52).clamp(0., 0.065)
                * r.random_range(0.25..0.98);
            pose.torso_twist = (swivel - turn + r.random_range(-0.25..0.25)).clamp(-0.46, 0.46);
            pose.lean.x = r.random_range(-0.11..0.11);
            pose.lean.y = match attempt {
                0 => r.random_range(-0.30..0.15),
                1 => r.random_range(-0.25..-0.06),
                _ => base.lean.y,
            };
            // A brief reply over the lap is easier to fit between neighbours
            // than a standing speaker's full lateral reach. Leave room for
            // a listening gesture, an ordinary rest or a wider explanation.
            let speaking = h.pose == HumanPoseKind::SeatedTalking;
            if attempt == 0 && r.random_bool(if speaking { 0.64 } else { 0.17 }) {
                let lead = if r.random_bool(0.48) {
                    usize::from(place.center.x < 0.)
                } else {
                    r.random_range(0..2)
                };
                pose.arm_elevation[lead] = if speaking {
                    r.random_range(-0.48..0.12)
                } else {
                    r.random_range(-0.68..-0.31)
                };
                pose.arm_sweep[lead] = r.random_range(-0.34..0.23);
                pose.arm_reach[lead] = r.random_range(0.58..0.86);
                rest_arms(&mut h, pose, Some(lead), &mut r);
            } else {
                fit_lap(&mut h, pose, &mut r);
            }
            // Anchor the pelvis even for a turned sitter with a shifted hip.
            h.yaw = bank.yaw + turn;
            h.position = target - Quat::from_rotation_y(h.yaw) * h.joints[0].with_y(0.);
            update_bounds(&mut h);
            if fits(scene, bank, &self.shared, &h, seat)
                && placement_clear_with_columns(scene, &h, &room.columns)
            {
                return Some(h);
            }
        }
        None
    }
}

pub(super) fn valid(
    scene: &IndoorManifest,
    bank: &IndoorObject,
    h: &IndoorHuman,
    seat: poses::WaitingSeat,
) -> bool {
    scene.generator_version >= SOCIAL_SPACE_VERSION
        && bank.solid
        && bank.neighbor == h.neighbor
        && h.pose.seated()
        && fits(
            scene,
            bank,
            &Sofa::new(bank, scene.generator_version),
            h,
            seat,
        )
}

fn fits(
    scene: &IndoorManifest,
    bank: &IndoorObject,
    sofa: &Sofa,
    h: &IndoorHuman,
    seat: poses::WaitingSeat,
) -> bool {
    let Some(place) = sofa.places.get(seat.bay) else {
        return false;
    };
    let local = bank.transform().compute_affine().inverse() * h.transform().compute_affine();
    let pt = |i: usize| local.transform_point3(h.joints[i]);
    let hip = pt(0);
    let scale = h.stature / 1.75;
    if (seat.seat_height_m - place.center.y).abs() > 0.0001
        || (hip.y - seat.pelvis_height(h.stature)).abs() > 0.001
        || hip.xz().distance_squared(place.center.xz()) > 0.001_f32.powi(2)
        || local.translation.y.abs() > 0.001
        || local.transform_vector3(Vec3::NEG_Z).z > -0.935
        || place.width < 0.34 * h.build * scale
    {
        return false;
    }
    for (heel, toe, radius) in footwear::seated_soles(h) {
        if local
            .transform_point3(heel)
            .z
            .max(local.transform_point3(toe).z)
            + radius
            > place.lip_z
        {
            return false;
        }
    }
    for knee in [14, 18] {
        if pt(knee).z.max(pt(knee + 1).z) + 0.085 * h.build > place.lip_z
            || pt(knee).y < seat.seat_height_m + 0.042
        {
            return false;
        }
    }
    let (lo, hi) = h.bounds();
    if !attendance::standing_access(scene, lo, hi) {
        return false;
    }
    // The outer furniture box is intentionally allowed to contain its
    // occupants. Test the dressed body against the *other* parts of this
    // same sofa, including throw pillows and neighbouring chaise returns.
    collision_capsules(h).into_iter().all(|(a, b, r)| {
        let (a, b) = (local.transform_point3(a), local.transform_point3(b));
        sofa.obstacles
            .iter()
            .all(|&(lo, hi)| !box_hit(a, b, r, lo, hi))
    })
}
