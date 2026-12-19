//! Mounting, rooting and leaf habit are separate decisions. A common plant
//! collection can fill a hanging vessel, cover a frame or climb across a wall.
use super::*;
mod climbing;
mod herbs;
mod mesh;
mod mosaic;
mod trays;
mod vessels;
use trays::Trays;
mod nursery;
mod runner;
#[cfg(test)]
mod tests;

const SOIL_RECESS_M: f32 = 0.012;
const TIP_RADIUS_M: f32 = 0.0023;

// Bed groups 1–3 are ground plots, 4 holds trees, 5–7 are planted borders.
// Keep a representative species as the remainder for inventories.
pub(crate) fn variant(stock: Collection) -> u32 {
    let principal = match stock {
        Collection::Woodland => 4,
        Collection::Tropical => 11,
        Collection::DryGarden => 7,
    };
    (8 + stock as u32) * SPECIES + principal
}

pub(crate) fn stock(o: &IndoorObject) -> Option<Collection> {
    if o.kind != ObjectKind::PlantingBed {
        return None;
    }
    [
        Collection::Woodland,
        Collection::Tropical,
        Collection::DryGarden,
    ]
    .into_iter()
    .find(|&c| variant(c) == o.variant)
}

#[derive(serde::Serialize)]
struct Row {
    min_m: Vec3,
    max_m: Vec3,
    plants: Vec<Plant>,
}

#[derive(serde::Serialize)]
struct Plant {
    cluster: Cluster,
    habit: Habit,
    spread_m: f32,
    fullness: f32,
    trail_m: f32,
    leaf_label: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub(crate) enum Style {
    Tiers,
    Cascade,
    Vessels,
    Tapestry,
    Climber,
}

impl Style {
    pub(crate) fn choose(seed: u64, collection: Collection) -> Self {
        // Match the dry beds with succulents in pots or pockets rather than
        // trailing tropical vines. The aspect ratio need not give away the kit.
        let draw = stream(seed, u64::from_le_bytes(*b"GrowWall")).random_range(0..100);
        match draw {
            0..=18 => Self::Tiers,
            19..=34 => match collection {
                Collection::DryGarden if draw < 25 => Self::Tapestry,
                Collection::DryGarden => Self::Vessels,
                _ => Self::Cascade,
            },
            35..=55 => Self::Vessels,
            56..=80 => Self::Tapestry,
            _ => Self::Climber,
        }
    }
}

#[derive(serde::Serialize)]
pub(crate) struct WallGarden {
    collection: Collection,
    style: Style,
    planting: Planting,
}

#[derive(serde::Serialize)]
#[serde(untagged)]
enum Planting {
    Trays(Trays),
    Vessels(vessels::Group),
    Tapestry(mosaic::Panel),
    Climber(climbing::Frame),
}

impl WallGarden {
    pub(crate) fn sample(o: &IndoorObject) -> Option<Self> {
        let collection = stock(o)?;
        let style = Style::choose(o.seed, collection);
        let planting = match style {
            Style::Tiers | Style::Cascade => {
                Planting::Trays(Trays::sample(o, collection, style == Style::Cascade))
            }
            Style::Vessels => Planting::Vessels(vessels::Group::sample(o, collection)),
            Style::Tapestry => Planting::Tapestry(mosaic::Panel::sample(o, collection)),
            Style::Climber => Planting::Climber(climbing::Frame::sample(o, collection)),
        };
        Some(Self {
            collection,
            style,
            planting,
        })
    }

    pub(in super::super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        match &self.planting {
            Planting::Trays(g) => g.build(a, o),
            Planting::Vessels(g) => g.build(a, o),
            Planting::Tapestry(g) => g.build(a, o),
            Planting::Climber(g) => g.build(a, o),
        }
    }

    pub(in super::super) fn sight_boxes(&self, o: &IndoorObject, emit: impl FnMut(Vec3, Vec3)) {
        match &self.planting {
            Planting::Trays(g) => g.sight_boxes(o, emit),
            Planting::Vessels(g) => g.sight_boxes(o, emit),
            Planting::Tapestry(g) => g.sight_boxes(o, emit),
            Planting::Climber(g) => g.sight_boxes(o, emit),
        }
    }
}
