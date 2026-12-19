//! A stapler serves a group. A phone belongs to one person. Several pads
//! and pencils can belong to the same person. These are ceilings on loose
//! proposals, never a shopping list or a reason to remove installed items.
use super::*;

pub(super) struct Inventory {
    tools: usize,
    pots: usize,
    phones: usize,
    places: usize,
    pads: usize,
    bowls: usize,
    pencils: usize,
    separation: f32,
    pub(super) drinks: usize,
}

impl Inventory {
    pub(super) fn sample(support: &IndoorObject, chairs: usize) -> Self {
        let mut r = stream(support.seed, u64::from_le_bytes(*b"DeskKits"));
        // Allow for standing users or missing chairs on a large work surface.
        // An unusually wide personal desk needn't be shared.
        let area = support.size.x * support.size.z;
        let places = chairs
            .max((area / r.random_range(1.1..2.1)) as usize)
            .max(1);
        Self {
            tools: places.div_ceil(r.random_range(4..=10)).min(3),
            pots: places.div_ceil(r.random_range(2..=5)),
            phones: places + usize::from(r.random_bool(0.18)),
            places,
            pads: places + r.random_range(0..=places),
            bowls: usize::MAX,
            pencils: places * r.random_range(2..=4),
            separation: r.random_range(0.68..1.24),
            drinks: places + r.random_range(0..=places),
        }
    }

    /// Loose props at a meal are drawn from the usable seats, including
    /// booth places. A high clutter draw can still fill a table with food
    /// without also equipping every diner with a pad, phone and spare bowl.
    pub(super) fn at_meal(&mut self, table: u64, seats: usize, working: bool) {
        let mut r = stream(table, u64::from_le_bytes(*b"MealKits"));
        let mut units =
            |lo: f32, hi: f32| (seats as f32 * r.random_range(lo..hi) + r.random::<f32>()) as usize;
        self.phones = units(0.08, 0.76);
        self.pads = if working {
            units(0.16, 0.84)
        } else {
            units(0., 0.32)
        };
        self.bowls = units(0.04, 0.43).min(3);
    }

    pub(super) fn permits(&self, kind: ObjectKind, count: usize) -> bool {
        use ObjectKind::*;
        let limit = match kind {
            CoffeeMaker | Kettle | Printer | DeskLamp | DeskFan | Bag | TissueBox | Plant
            | Vase | DeskOrganizer | DocumentTray => 1,
            Stapler | TapeDispenser => self.tools,
            PenHolder => self.pots,
            Headphones => self.places,
            Speaker => 2,
            Phone => self.phones,
            Bowl => self.bowls,
            Notebook | Notepad => self.pads,
            Pencil => self.pencils,
            _ => return true,
        };
        count < limit
    }

    pub(super) fn separated(
        &self,
        scene: &IndoorManifest,
        support: &IndoorObject,
        kind: ObjectKind,
        pos: Vec3,
    ) -> bool {
        !matches!(
            kind,
            ObjectKind::Stapler | ObjectKind::TapeDispenser | ObjectKind::PenHolder
        ) || !scene.objects.iter().rev().any(|o| {
            o.kind == kind
                && o.support == Some(support.id)
                && o.position.xz().distance_squared(pos.xz()) < self.separation * self.separation
        })
    }
}
