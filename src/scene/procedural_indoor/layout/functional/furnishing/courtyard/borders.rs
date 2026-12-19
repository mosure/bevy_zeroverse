//! A low planter can shelter loose seats from the open edge. It also serves
//! as a planted screen alongside a covered walk. Never obstruct the entry.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION, plants::bed::Collection,
};
use rand::seq::SliceRandom;

impl PlantingPlan {
    pub(super) fn borders(
        self,
        room: &mut IndoorManifest,
        roof: CourtyardRoof,
        collection: Collection,
        structure: &PlacementStructure,
        budget: usize,
        planted: &mut Vec<Vec2>,
    ) {
        if room.generator_version < OPEN_EDGE_VERSION || budget == 0 {
            return;
        }
        let mut r = stream(room.seed, u64::from_le_bytes(*b"EdgeBeds"));
        // (axis normal to the edge, high end of that axis). A run beside
        // another run can turn a corner or flank the open space.
        let mut edges = [(0, false), (0, true), (1, false)];
        edges.shuffle(&mut r);
        let half = 0.5 * room.room_size.xz();
        let exposed = |&(axis, high): &(usize, bool)| {
            if high {
                roof.max[axis] == half[axis]
            } else {
                roof.min[axis] == -half[axis]
            }
        };
        let out = edges.iter().any(exposed);
        let chance = match self {
            Self::Border { .. } => 0.57,
            Self::Groves { .. } => 0.34,
            Self::Garden => 0.19,
        };
        if !r.random_bool(chance + if out { 0.19 } else { 0. }) {
            return;
        }
        if out && r.random_bool(0.80) {
            edges.sort_by_key(|edge| !exposed(edge));
        } else if let Self::Border { axis, side } = self {
            edges.sort_by_key(|&edge| edge != (axis, side > 0.));
        }
        let count = if budget > 1 && r.random_bool(0.43) {
            2
        } else {
            1
        };
        let mut remaining = count;
        let options = collection.specimens();
        let stock = collection.border_variant(options[r.random_range(0..options.len())]);
        let opening = roof.max - roof.min;
        let depth = r.random_range(0.88..1.42);
        let extent = r.random_range(1.28..2.44_f32).min(room.room_size.y - 0.36);
        for (axis, high) in edges {
            let run = 1 - axis;
            let far = (opening[run] - 0.70).min(4.48);
            if far < 2.18 {
                continue;
            }
            let length = r.random_range(2.12..far);
            let size = Vec3::new(length, extent, depth);
            // Local +Z is the back of the trough. A climbing screen
            // belongs between its plants and the outer walk or railing.
            let yaw = if axis == 0 { FRAC_PI_2 } else { 0. } + if high { 0. } else { PI };
            let inset = depth * 0.5 + r.random_range(0.19..0.55);
            let mut at = Vec2::ZERO;
            at[axis] = if high {
                roof.max[axis] - inset
            } else {
                roof.min[axis] + inset
            };
            let margin = 0.5 * length + 0.13;
            for _ in 0..4 {
                at[run] = r.random_range((roof.min[run] + margin)..(roof.max[run] - margin));
                let proposal = FloorProposal {
                    kind: ObjectKind::PlantingBed,
                    position: Vec3::new(at.x, 0., at.y),
                    size,
                    yaw,
                };
                if let Some(id) =
                    room.public_fit_at_offsets(0, proposal, &mut r, structure, &[Vec2::ZERO], |o| {
                        o.variant = stock;
                        true
                    })
                {
                    planted.push(room.objects[id].position.xz());
                    remaining -= 1;
                    break;
                }
            }
            if remaining == 0 {
                break;
            }
        }
    }
}
