use super::*;
use crate::scene::procedural_indoor::motion::{construction::rigid, MotionKind};

/// One telescoping leaf in car-local coordinates, before the car's metric scale.
pub(super) struct Leaf {
    closed_x: f32,
    parked_x: f32,
    y: f32,
    track_z: f32,
    size: [f32; 3],
}

impl Leaf {
    fn x(&self, opening: f32) -> f32 {
        self.closed_x + (self.parked_x - self.closed_x) * opening
    }

    pub(super) fn bounds(&self, opening: f32) -> ([f32; 3], [f32; 3]) {
        ([self.x(opening), self.y, self.track_z], self.size)
    }
}

pub(super) fn leaves(p: &ElevatorProgram) -> impl Iterator<Item = Leaf> + '_ {
    let sides: &[f32] = if p.centered {
        &[-1., 1.]
    } else {
        std::slice::from_ref(&p.opening_side)
    };
    let bank = (p.portal_right - p.portal_left) / sides.len() as f32;
    let width = bank / p.leaves_per_side as f32;
    let height = p.portal_top - p.threshold;
    sides.iter().flat_map(move |&side| {
        let parked_x = if side < 0. {
            p.portal_left - width * 0.5
        } else {
            p.portal_right + width * 0.5
        };
        (0..p.leaves_per_side).map(move |i| Leaf {
            closed_x: if p.centered {
                side * (i as f32 + 0.5) * width
            } else {
                p.portal_left + (i as f32 + 0.5) * width
            },
            parked_x,
            y: p.threshold + height * 0.5,
            track_z: 0.46 - p.recess - i as f32 * 0.026,
            size: [width - 0.0015, height - 0.003, 0.014],
        })
    })
}

pub(super) fn build(
    a: &mut Assembly,
    car: &IndoorObject,
    p: &ElevatorProgram,
    version: u32,
    station: Option<&Station>,
) {
    let seed = car.seed ^ u64::from_le_bytes(*b"LiftDoor");
    // The readout and call lamps keep their captured state for the clip.
    // A landing cannot open onto a car that its indicator places on another floor.
    let drive = (version >= DOOR_MOTION_VERSION
        && a.motion_selected(MotionKind::Door, seed)
        && station.is_some_and(|s| s.displayed_floor == s.levels.floor && s.registered.is_none()))
    .then(|| {
        let threshold = stream(seed, u64::from_le_bytes(*b"LiftStop")).random_range(0.30..0.70);
        let target = if p.opening < threshold { 1. } else { 0. };
        // Sample the drive and its timing once for the whole bank. Clearance
        // must shorten every track together to preserve their speed ratios.
        let mut joint = rigid(MotionKind::Door, seed, Vec3::ZERO, Vec3::Y, 0., Vec3::ZERO);
        joint.coupled = true;
        (target, joint)
    });
    for leaf in leaves(p) {
        let (pos, size) = leaf.bounds(p.opening);
        let build_panel = |a: &mut Assembly| {
            panel(a, car, p.doors, "door", pos, size);
            panel(
                a,
                car,
                Surface::Rubber,
                "door",
                [pos[0] - size[0] * 0.46, pos[1], pos[2] + 0.008],
                [0.002, size[1] * 0.97, 0.001],
            );
        };
        if let Some((target, joint)) = &drive {
            let mut joint = joint.clone();
            joint.translation.x = (leaf.x(*target) - pos[0]) * car.size.x;
            let mut moving = Assembly::default();
            build_panel(&mut moving);
            a.articulated(moving, joint);
        } else {
            build_panel(a);
        }
    }
}
