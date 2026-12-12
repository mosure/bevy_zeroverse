//! A visitor uses an individual compartment, occasionally two in a larger bank.
use super::*;
use crate::scene::procedural_indoor::motion::{
    construction::rigid, HingedPanel, MotionKind, PanelSource,
};

#[derive(Clone, Copy)]
pub(super) struct Visit {
    first: [usize; 2],
    second: Option<[usize; 2]>,
}

impl Visit {
    pub(super) fn sample(
        a: &Assembly,
        o: &IndoorObject,
        p: &LockerProgram,
        version: u32,
    ) -> Option<Self> {
        let seed = o.seed ^ u64::from_le_bytes(*b"UseLocks");
        if version < OPERATING_VERSION
            || p.front == 3
            || !a.motion_selected(MotionKind::Cabinet, seed)
        {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"PickTier"));
        let first = Self::pick(p, None, &mut r)?;
        let second = if p.compartments() >= 6 && r.random_bool(0.32) {
            Self::pick(p, Some(first), &mut r)
        } else {
            None
        };
        Some(Self { first, second })
    }

    fn pick(p: &LockerProgram, skip: Option<[usize; 2]>, r: &mut impl Rng) -> Option<[usize; 2]> {
        let cells = p
            .bays
            .iter()
            .enumerate()
            .flat_map(|(bay, b)| {
                b.open
                    .iter()
                    .enumerate()
                    .map(move |(tier, &open)| ([bay, tier], open))
            })
            .filter(|(cell, _)| Some(*cell) != skip);
        // An ajar compartment can be in use even in a bank of mostly shut doors.
        // Sample the starting state first, then uniformly among actual matching bays.
        let mut count = [0usize; 2];
        for (_, open) in cells.clone() {
            count[usize::from(open)] += 1;
        }
        let open = count[1] > 0 && (count[0] == 0 || r.random_bool(0.5));
        let available = std::num::NonZeroUsize::new(count[usize::from(open)])?;
        let rank = r.random_range(0..available.get());
        cells
            .filter(|&(_, state)| state == open)
            .nth(rank)
            .map(|(cell, _)| cell)
    }

    pub(super) fn includes(self, cell: [usize; 2]) -> bool {
        self.first == cell || self.second == Some(cell)
    }
}

#[derive(Clone, Copy)]
pub(super) struct DoorUse {
    cell: [usize; 2],
    seed: u64,
    turn: f32,
}

impl DoorUse {
    pub(super) fn sample(
        bank_seed: u64,
        cell @ [bay, tier]: [usize; 2],
        start: f32,
        side: f32,
    ) -> Self {
        let seed = bank_seed ^ u64::from_le_bytes(*b"LockLeaf") ^ ((bay as u64) << 8) ^ tier as u64;
        let mut r = stream(seed, u64::from_le_bytes(*b"LockStop"));
        let target = if start > 0. && r.random_bool(0.80) {
            0.
        } else {
            let min = (start.to_degrees() + 14.).max(18.);
            r.random_range(min..98.).to_radians()
        };
        Self {
            cell,
            seed,
            turn: -side * (target - start),
        }
    }

    pub(super) fn contact(self) -> String {
        let [bay, tier] = self.cell;
        format!("contact_locker_{bay}_{tier}")
    }

    pub(super) fn install(self, a: &mut Assembly, leaf: Assembly, rest: Transform, pivot: Vec3) {
        let mut joint = rigid(
            MotionKind::Cabinet,
            self.seed,
            pivot,
            Vec3::Y,
            self.turn,
            Vec3::ZERO,
        );
        joint.frame = Transform::from_translation(pivot).with_rotation(rest.rotation);
        let center = rest.rotation.inverse() * (rest.translation - pivot);
        let (lo, hi) = leaf.bounds();
        joint.hinged_panel = Some(Box::new(HingedPanel {
            source: PanelSource::Locker(self.cell),
            handle: None,
            bounds: (lo + center, hi + center),
        }));
        joint.attachment = Some(self.contact());
        let mut positioned = Assembly::default();
        append_at(&mut positioned, leaf, rest);
        a.articulated(positioned, joint);
    }
}
