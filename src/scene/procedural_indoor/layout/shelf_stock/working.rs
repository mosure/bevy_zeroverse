//! A wall ledge can supply the nearby activity. Let practical storage
//! compete with display before the plants and loose articles take the deck.
use super::*;
use crate::scene::procedural_indoor::clutter::beverages::{cups, glassware};

pub(super) const VERSION: u32 = 567;

// Sample the activity on the accessible side of the shelf. Shelves often
// sit just outside the inset rectangle of their enclosing zone.
fn service_area(room: &IndoorManifest, shelf: &IndoorObject) -> bool {
    use IndoorLayout::*;
    let p = shelf
        .transform()
        .transform_point(Vec3::Z * (shelf.size.z * 0.5 + 0.22));
    let activity = room.program.as_ref().and_then(|program| {
        program
            .containing_zone(p.xz())
            .map(|id| program.zones[id].activity)
    });
    matches!(
        activity.unwrap_or(room.layout),
        Kitchen | Kitchenette | Cafe | Breakroom | Restaurant | Cafeteria
    )
}

impl IndoorManifest {
    // Both the early dressing passes and the final stock pass must make
    // this call independently of the current occupants or object IDs.
    pub(in super::super) fn working_shelf(&self, shelf: &IndoorObject) -> bool {
        if self.generator_version < VERSION
            || shelf.kind != ObjectKind::WallShelf
            || shelf.neighbor
            || self.program.is_none()
            || self.density <= 0.
        {
            return false;
        }
        let use_level = self.density * self.domain().map_or(0., |d| d.clutter);
        let weight = if service_area(self, shelf) {
            1.18
        } else {
            0.61
        };
        let mut r = stream(shelf.seed, u64::from_le_bytes(*b"StockUse"));
        r.random::<f32>() < (weight * use_level.sqrt()).min(0.85)
    }
}

pub(super) enum Use {
    Pantry,
    Run(Stock),
    Single(ObjectKind),
}

pub(super) fn pick(
    room: &IndoorManifest,
    shelf: &IndoorObject,
    program: &items::SurfaceProgram,
    height: f32,
    depth: f32,
    r: &mut ChaCha8Rng,
) -> Use {
    use ObjectKind::*;
    let nearby = nearby::activity(room, shelf);
    let reachable = ((1.98 - height) / 0.56).clamp(0., 1.);
    let [work, reading, food, technical, _, archive] = program.task_weights;
    // Room use only affects odds. A tea station in a workspace can store
    // glasses, and a restaurant counter can also carry books or a speaker.
    let service = if service_area(room, shelf) {
        2.7
    } else {
        0.028
    };
    let pantry = (service + 0.36 * food + 3.65 * nearby.service) * (0.40 + 0.6 * reachable);
    let office = (0.19 + work + 1.6 * nearby.office) * reachable;
    let media = (0.065 + technical + 1.1 * nearby.sound) * (1. - 0.42 * reachable);
    let choices = [
        (Use::Pantry, pantry, depth > 0.076),
        (
            Use::Run(Stock::Box),
            0.19 + archive + 0.29 * (1. - reachable),
            depth > 0.13,
        ),
        (Use::Run(Stock::Books), 0.17 + reading * 0.6, depth > 0.16),
        (Use::Run(Stock::Stack), 0.12 + reading * 0.38, depth > 0.116),
        (Use::Run(Stock::Files), office * 0.61, depth > 0.22),
        (Use::Single(DeskOrganizer), office * 0.62, !nearby.files),
        (
            Use::Single(DocumentTray),
            office,
            !nearby.files && depth > 0.30,
        ),
        (Use::Single(Notebook), office * 0.45, !nearby.files),
        (Use::Single(Speaker), media, !nearby.speaker),
    ];
    let mut choice = r.random::<f32>() * choices.iter().filter(|c| c.2).map(|c| c.1).sum::<f32>();
    for (kind, weight, enabled) in choices {
        if enabled {
            choice -= weight;
            if choice < 0. {
                return kind;
            }
        }
    }
    Use::Run(Stock::Stack)
}

pub(super) fn tableware(kind: ObjectKind) -> bool {
    matches!(
        kind,
        ObjectKind::Mug | ObjectKind::DrinkingGlass | ObjectKind::Dishware
    )
}

#[derive(Clone, Copy)]
struct Lot {
    kind: ObjectKind,
    size: Vec3,
    variant: u32,
    finish: u64,
}

impl Lot {
    fn sample(depth: f32, r: &mut ChaCha8Rng) -> Option<Self> {
        use ObjectKind::*;
        let finish = r.random();
        let choice = r.random::<f32>();
        let (kind, size, variant) = if choice < 0.22 && depth > 0.164 {
            Stock::Supply(Dishware).product(depth, r)?
        } else if choice < 0.43 && depth > 0.123 {
            let d = r.random_range(0.123..depth.min(0.226));
            (
                Dishware,
                Vec3::new(d, d * r.random_range(0.32..0.54), d),
                dishware::EMPTY_BOWL,
            )
        } else if choice < 0.73 && depth > 0.111 {
            (Mug, items::sizing::loose(Mug, r)?, 0)
        } else {
            (DrinkingGlass, glassware::Stock::catalog(finish).size, 0)
        };
        Some(Self {
            kind,
            size,
            variant,
            finish,
        })
    }

    fn item(self, room: &IndoorManifest, id: usize, r: &mut ChaCha8Rng) -> IndoorObject {
        let mut o = room.candidate(self.kind, Vec3::ZERO, self.size, 0., r);
        o.support = Some(id);
        o.solid = false;
        match self.kind {
            ObjectKind::Mug => cups::store(&mut o, self.finish),
            ObjectKind::DrinkingGlass => glassware::Stock::catalog(self.finish).store(&mut o),
            _ => {
                o.variant = self.variant;
                o.finish_seed = Some(self.finish);
            }
        }
        o
    }
}

impl Ledge {
    pub(super) fn pantry(
        &mut self,
        room: &mut IndoorManifest,
        structure: &PlacementStructure,
        depth: f32,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let mut lot = Lot::sample(depth, r);
        let slots = r.random_range(1..=4);
        for n in 0..slots {
            if n > 0 && r.random_bool(0.28) {
                lot = Lot::sample(depth, r);
            }
            let Some(product) = lot else { break };
            let mut item = product.item(room, self.support_id, r);
            if self.fit(room, structure, Stock::Supply(product.kind), &mut item, r) {
                room.objects.push(item);
            } else {
                // A smaller product may still fit; never shrink a place
                // setting just to fill a gap.
                lot = Lot::sample(depth, r);
            }
            if self.gaps.is_empty() {
                break;
            }
        }
        if room.generator_version >= cups::PUT_AWAY {
            self.turn_handles(room, structure);
        }
        room.objects.len() > self.first_prop
    }

    /// Dress a complete row once, after reserving all the places. A bad
    /// angle leaves the original position and heading intact, without
    /// evicting a neighbour or consuming the next product's random draw.
    fn turn_handles(&self, room: &mut IndoorManifest, structure: &PlacementStructure) {
        let support = &room.objects[self.support_id];
        let half = support.size.xz() * 0.5 - Vec2::splat(EDGE);
        let inverse = support.transform().compute_affine().inverse();
        let yaw = support.yaw;
        for i in self.first_prop..room.objects.len() {
            let o = &room.objects[i];
            let Some(angle) = cups::shelf_heading(o, self.alignment, room.generator_version) else {
                continue;
            };
            let occupied =
                inverse.transform_point3(o.position).xz().abs() + rotated_half(o.size.xz(), angle);
            if occupied.cmpgt(half).any() {
                continue;
            }
            let mut turned = o.clone();
            turned.yaw = yaw + angle;
            if self.clear(room, structure, &turned) {
                room.objects[i].yaw = turned.yaw;
            }
        }
    }

    pub(super) fn beside_last(
        &self,
        room: &IndoorManifest,
        half: f32,
        r: &mut ChaCha8Rng,
    ) -> Option<f32> {
        let support = &room.objects[self.support_id];
        let last = room.objects.last()?;
        let x = (last.position - support.position).dot(support.transform().rotation * Vec3::X);
        let reach = rotated_half(last.size.xz(), last.yaw - support.yaw).x
            + half
            + EDGE
            + r.random_range(0.008..0.055);
        let dx = if r.random_bool(0.5) { reach } else { -reach };
        [x + dx, x - dx].into_iter().find(|&p| {
            self.gaps
                .iter()
                .any(|&(lo, hi)| lo <= p - half && p + half <= hi)
        })
    }
}
