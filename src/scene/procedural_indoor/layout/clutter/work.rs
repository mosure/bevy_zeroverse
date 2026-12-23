//! Place belongings at the working edge of the admitted top. This runs
//! before populating the room, so an empty chair can still have a notebook.
use super::*;
use crate::scene::procedural_indoor::{
    layout::dining_places::{facing_edge, nearest_edge, MAX_DINING_REACH_M},
    objects::tables,
    placement::rotated_half,
};
use std::cell::OnceCell;

#[derive(Clone, Copy)]
pub(super) struct Place {
    pub seat: usize,
    chair: Vec2,
    front: Vec2,
    edge: Vec2,
    inward: Vec2,
}

impl Place {
    pub(super) fn at_table(
        scene: &IndoorManifest,
        table: &IndoorObject,
        outline: &OnceCell<Vec<Vec2>>,
    ) -> Vec<Self> {
        let inverse = table.transform().compute_affine().inverse();
        scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
            .filter_map(|o| {
                let chair = inverse.transform_point3(o.position).xz();
                let front = (Quat::from_rotation_y(o.yaw - table.yaw) * Vec3::NEG_Z).xz();
                let top = outline.get_or_init(|| tables::outline(table));
                let (edge, tangent) =
                    facing_edge(top, chair, front).or_else(|| nearest_edge(top, chair))?;
                let inward = tangent.perp();
                let d = edge - chair;
                // A pulled-away or turned chair need not claim the centre.
                (d.length_squared() < 0.78_f32.powi(2) && d.dot(front) > 0. && d.dot(inward) > 0.)
                    .then_some(Self {
                        seat: o.id,
                        chair,
                        front,
                        edge,
                        inward,
                    })
            })
            .collect()
    }

    pub(super) fn reachable(&self, p: Vec2) -> bool {
        let delta = p - self.chair;
        delta.length_squared() <= MAX_DINING_REACH_M.powi(2)
            && self.front.dot(delta) > 0.10
            && self.front.perp_dot(delta).abs() < 0.56
    }

    pub(super) fn at(&self, lateral: f32, inset: f32) -> Vec3 {
        let p = self.edge + self.inward * inset + self.inward.perp() * lateral;
        Vec3::new(p.x, 0., p.y)
    }

    pub(super) fn yaw(&self) -> f32 {
        (-self.inward.x).atan2(-self.inward.y)
    }
}

/// A central bowl, meeting microphone or stationery tray can serve several
/// people. Limit the number of kits independently of the size of the top.
pub(super) struct Shared {
    places: Vec<Place>,
    supplies: usize,
    equipment: usize,
    bowls: usize,
    phones: usize,
    pads: usize,
    spill: f64,
}

impl Shared {
    pub(super) fn plan(
        scene: &IndoorManifest,
        table: &IndoorObject,
        program: &items::SurfaceProgram,
        budget: &mut SurfaceBudget,
        outline: &OnceCell<Vec<Vec2>>,
    ) -> Option<Self> {
        if table.kind != ObjectKind::Table || budget.chairs == 0 {
            return None;
        }
        let places = Place::at_table(scene, table, outline);
        let mut r = stream(table.seed, u64::from_le_bytes(*b"WorkBays"));
        let [writing, reading, food, technical, _, storage] = program.task_weights;
        let craft = (writing + technical + 0.5 * storage).min(1.);
        let units = budget.chairs as f32;
        // A dense table can host several things per person. Additional width
        // between facing seats does not create another row of attendees.
        let per_chair = r.random_range(1.15..3.45) + program.occupancy * 0.81;
        let max_items = 2 + (units * per_chair).round() as usize;
        budget.count_limit = budget.count_limit.min(max_items);
        budget.drink_limit = budget
            .drink_limit
            .min((units * r.random_range(0.55..1.37) + r.random::<f32>()).round() as usize);
        let mut count = |expected: f32| (expected + r.random::<f32>()) as usize;
        // Stationery is shared. Additional conference seats are much less
        // predictive of a second kit than of more personal notebooks.
        let supplies = count(
            if scene.generator_version
                >= crate::scene::procedural_indoor::program::SOCIAL_SPACE_VERSION
                && budget.chairs >= 5
                && !scene.is_dining_table(table)
            {
                (0.045 + 0.42 * craft) * (1. + units / 32.)
            } else {
                (0.07 + 0.61 * craft) * (1. + units / 24.)
            },
        );
        let equipment = count((0.09 + 0.58 * technical + 0.27 * storage) * (1. + units / 20.));
        let bowls = count((0.15 + 1.85 * food) * (1. + units / 14.)).min(4);
        let phones = (units * r.random_range(0.14..1.03) + r.random::<f32>()) as usize;
        let pads =
            (units * (r.random_range(0.27..0.91) + writing + reading) + r.random::<f32>()) as usize;
        Some(Self {
            places,
            supplies,
            equipment,
            bowls,
            phones,
            pads,
            spill: r.random_range(0.016..0.135),
        })
    }

    pub(super) fn permits(&self, budget: &SurfaceBudget, kind: ObjectKind) -> bool {
        use ObjectKind::*;
        let count = |k| budget.count(k);
        match kind {
            Printer => false,
            Phone => count(Phone) < self.phones,
            Notebook | Notepad => count(Notebook) + count(Notepad) < self.pads,
            Stapler | TapeDispenser | PenHolder => {
                count(Stapler) + count(TapeDispenser) + count(PenHolder) < self.supplies
            }
            DeskFan | DeskLamp | DeskOrganizer | DocumentTray | StorageBox => {
                count(DeskFan)
                    + count(DeskLamp)
                    + count(DeskOrganizer)
                    + count(DocumentTray)
                    + count(StorageBox)
                    < self.equipment
            }
            Bowl => count(Bowl) < self.bowls,
            _ => true,
        }
    }

    pub(super) fn for_one_person(&self, kind: ObjectKind, r: &mut ChaCha8Rng) -> bool {
        use ObjectKind::*;
        !self.places.is_empty()
            && (is_drink(kind)
                || matches!(
                    kind,
                    Phone | Notebook | Notepad | Pencil | Headphones | Bag | Books
                ))
            && !r.random_bool(self.spill)
    }

    pub(super) fn proposal(
        &self,
        cluster: &composition::ItemCluster,
        kind: ObjectKind,
        size: Vec3,
        program: &items::SurfaceProgram,
        r: &mut ChaCha8Rng,
    ) -> Option<(Vec3, f32)> {
        // Two choices favour the active cluster without repeatedly picking
        // the exact same chair on long boards.
        let mut place = self.places[r.random_range(0..self.places.len())];
        if r.random_bool(f64::from(program.clustering)) {
            let other = self.places[r.random_range(0..self.places.len())];
            if other.edge.distance_squared(cluster.center)
                < place.edge.distance_squared(cluster.center)
            {
                place = other;
            }
        }
        let turn = if is_drink(kind) || !r.random_bool(0.42 + 0.52 * f64::from(program.alignment)) {
            r.random_range(-PI..PI)
        } else {
            r.random_range(-0.65..0.65)
        };
        let depth = rotated_half(size.xz(), turn).y;
        let inset = depth + r.random_range(0.046..0.32);
        let offset = r.random_range(-0.39..0.39);
        let at = place.at(offset, inset);
        place.reachable(at.xz()).then_some((at, place.yaw() + turn))
    }
}

#[cfg(test)]
mod tests;
