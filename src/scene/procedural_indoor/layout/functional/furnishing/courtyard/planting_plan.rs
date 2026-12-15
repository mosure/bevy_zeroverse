use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::{LANDSCAPED_COURT_VERSION, TERRACE_VERSION},
    plants::{
        bed::{tree_well::TreeWell, Collection},
        landscape::Habit,
    },
};

/// Normalized planting positions relative to the actual sky opening. A border
/// leaves a larger continuous paved area. Paired groves leave its middle open.
#[derive(Clone, Copy)]
pub(super) enum PlantingPlan {
    Garden,
    Border { axis: usize, side: f32 },
    Groves { axis: usize, first_side: f32 },
}

impl PlantingPlan {
    pub(super) fn for_room(seed: u64, version: u32) -> Self {
        if version < TERRACE_VERSION {
            return Self::Garden;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"CourtUse"));
        let axis = r.random_range(0..2);
        let side = if r.random_bool(0.5) { -1. } else { 1. };
        match r.random_range(0..10) {
            0..=3 => Self::Garden,
            4..=6 => Self::Border {
                axis,
                side: if axis == 1 { -1. } else { side },
            },
            _ => Self::Groves {
                axis,
                first_side: side,
            },
        }
    }

    pub(super) fn site(self, mut point: Vec2, group: usize) -> Vec2 {
        match self {
            Self::Garden => (),
            Self::Border { axis, side } => point[axis] = 0.28 * side + point[axis] * 0.28,
            Self::Groves { axis, first_side } => {
                let side = if group.is_multiple_of(2) {
                    first_side
                } else {
                    -first_side
                };
                point[axis] = 0.265 * side + point[axis] * 0.30;
            }
        }
        point
    }

    pub(super) fn dining_probability(self) -> f64 {
        match self {
            Self::Garden => 0.52,
            Self::Border { .. } => 0.84,
            Self::Groves { .. } => 0.36,
        }
    }

    pub(super) fn bed(self, mut size: Vec3, opening: Vec2, yaw: f32) -> (Vec3, f32) {
        if let Self::Border { axis, .. } = self {
            // A border bed runs along its garden edge. Crop its length to the
            // clear opening; individual shrubs retain their metric proportions.
            size.x = (size.x * 1.22).min(opening[1 - axis] * 0.72);
            size.z *= 0.90;
            let along = if axis == 0 { FRAC_PI_2 } else { 0. };
            (size, along + yaw * 0.055)
        } else {
            (size, yaw)
        }
    }

    pub(super) fn fit_bed(
        self,
        room: &mut IndoorManifest,
        roof: CourtyardRoof,
        planting: Collection,
        structure: &PlacementStructure,
    ) -> Option<usize> {
        let mut bed_rng = stream(room.seed, u64::from_le_bytes(*b"YardLand"));
        if !bed_rng.random_bool(0.78) {
            return None;
        }
        if room.generator_version >= LANDSCAPED_COURT_VERSION {
            if let Some(id) = self.fit_tree(room, roof, planting, structure) {
                return Some(id);
            }
        }
        let center = (roof.min + roof.max) * 0.5;
        let opening = roof.max - roof.min;
        let collection = planting.specimens();
        let size = Vec3::new(
            bed_rng.random_range(2.15..3.80),
            bed_rng.random_range(1.30..2.95),
            bed_rng.random_range(1.08..1.85),
        );
        let species = collection[bed_rng.random_range(0..collection.len())];
        let variant = planting.bed_variant(species, room.generator_version);
        for _ in 0..8 {
            let proposal_site = Vec2::new(
                bed_rng.random_range(-0.32..0.32),
                bed_rng.random_range(-0.38..0.20),
            );
            let at = center + opening * self.site(proposal_site, 0);
            let (size, yaw) = self.bed(size, opening, bed_rng.random_range(-PI..PI));
            let proposal = FloorProposal {
                kind: ObjectKind::PlantingBed,
                position: Vec3::new(at.x, 0., at.y),
                size,
                yaw,
            };
            if let Some(id) =
                room.public_fit_with_structure(0, proposal, &mut bed_rng, structure, |o| {
                    o.variant = variant;
                    let (lo, hi) = o.bounds();
                    lo.xz().cmpge(roof.min).all() && hi.xz().cmple(roof.max).all()
                })
            {
                return Some(id);
            }
        }
        None
    }

    fn fit_tree(
        self,
        room: &mut IndoorManifest,
        roof: CourtyardRoof,
        collection: Collection,
        structure: &PlacementStructure,
    ) -> Option<usize> {
        let mut r = stream(room.seed, u64::from_le_bytes(*b"CourtOak"));
        if !r.random_bool(0.62) {
            return None;
        }
        let habit = Habit::sample(collection, &mut r);
        let aspect = habit.radius_ratio(&mut r);
        let opening = roof.max - roof.min;
        let center = (roof.min + roof.max) * 0.5;
        let headroom = room.minimum_ceiling_height(roof.min, roof.max) - 0.34;
        let largest = headroom
            .min((opening.min_element() - 0.32) / (2. * aspect))
            .min(5.5);
        if largest <= 2.55 {
            return None;
        }
        // Draw from the usable range. Clamping an oversized nursery tree
        // would put most apices on the same plane beneath the gallery eave.
        let height = r.random_range(2.55..largest);
        let radius = height * aspect;
        let margin = Vec2::splat(radius + 0.09);
        let variant = TreeWell::variant(collection, habit);
        // Reserve the whole crown at placement time. A tree in a narrow pot
        // would otherwise fit the path at ground level and obstruct it above.
        for i in 0..8 {
            let site = Vec2::new(r.random_range(-0.47..0.47), r.random_range(-0.47..0.37));
            let at =
                (center + opening * self.site(site, i)).clamp(roof.min + margin, roof.max - margin);
            let proposal = FloorProposal {
                kind: ObjectKind::PlantingBed,
                position: Vec3::new(at.x, 0., at.y),
                size: Vec3::new(2. * radius, height, 2. * radius),
                yaw: 0.,
            };
            if let Some(id) = room.public_fit_with_structure(0, proposal, &mut r, structure, |o| {
                o.variant = variant;
                let (lo, hi) = o.bounds();
                lo.xz().cmpge(roof.min).all() && hi.xz().cmple(roof.max).all()
            }) {
                return Some(id);
            }
        }
        None
    }
}
