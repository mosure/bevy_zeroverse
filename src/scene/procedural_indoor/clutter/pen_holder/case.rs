//! Portable stationery. Keep the tray, loose tools and lid in one
//! assembly so a moving desk can carry them without parenting each pen.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline_at;

mod packing;
mod shell;
#[cfg(test)]
mod tests;

pub(crate) const VERSION: u32 = 514;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[repr(u32)]
pub(crate) enum Style {
    // Lower IDs are ordinary upright desk pots.
    Pouch = 3,
    Box,
    Tin,
}

impl Style {
    pub(crate) fn sample(r: &mut impl Rng) -> Self {
        match r.random_range(0..100) {
            0..46 => Self::Pouch,
            46..68 => Self::Box,
            _ => Self::Tin,
        }
    }
    pub(crate) fn size(self, r: &mut impl Rng) -> Vec3 {
        match self {
            Self::Pouch => Vec3::new(
                r.random_range(0.166..0.242),
                r.random_range(0.040..0.093),
                r.random_range(0.047..0.104),
            ),
            Self::Box => Vec3::new(
                r.random_range(0.172..0.239),
                r.random_range(0.026..0.065),
                r.random_range(0.064..0.126),
            ),
            Self::Tin => Vec3::new(
                r.random_range(0.175..0.238),
                r.random_range(0.024..0.042),
                r.random_range(0.054..0.111),
            ),
        }
    }

    pub(crate) fn identify(o: &IndoorObject, version: u32) -> Option<Self> {
        if version < VERSION
            || o.kind != ObjectKind::PenHolder
            || o.size.x < 0.16
            || o.size.y < 0.023
            || o.size.z < 0.045
        {
            return None;
        }
        match o.variant {
            3 if o.size.y >= 0.04 => Some(Self::Pouch),
            4 => Some(Self::Box),
            5 => Some(Self::Tin),
            _ => None,
        }
    }
}

#[derive(serde::Serialize)]
pub(crate) struct Case {
    pub style: Style,
    pub stock: Surface,
    pub tools: Vec<packing::Tool>,
    shape: f32,
    // For closed boxes this is the line where the lid meets the box.
    // For an open tin it's the floor, above the inverted cover.
    split: f32,
    taper: f32,
    tab: f32,
    reverse: bool,
}

impl Case {
    pub(crate) fn sample(o: &IndoorObject, version: u32) -> Option<Self> {
        let style = Style::identify(o, version)?;
        let mut model = stream(o.seed, u64::from_le_bytes(*b"PenCases"));
        let mut dye = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"TwillLot"),
        );
        let (stock, shape, split, taper) = match style {
            Style::Pouch => (
                [Surface::Fabric, Surface::Leather, Surface::FabricAlt][dye.random_range(0..3)],
                model.random_range(2.4..6.5),
                0.,
                model.random_range(0.60..0.91),
            ),
            Style::Box => (
                [
                    Surface::Wood,
                    Surface::Plastic,
                    Surface::Plastic,
                    Surface::Metal,
                ][dye.random_range(0..4)],
                model.random_range(4.3..10.),
                model.random_range(0.46..0.82),
                model.random_range(0.79..0.96),
            ),
            Style::Tin => (
                [Surface::Metal, Surface::Plastic, Surface::Accent][dye.random_range(0..3)],
                model.random_range(5.8..9.2),
                model.random_range(0.17..0.29),
                model.random_range(0.82..0.92),
            ),
        };
        let tools = if style == Style::Tin {
            packing::contents(o, o.size.y * split)
        } else {
            Vec::new()
        };
        Some(Self {
            style,
            stock,
            tools,
            shape,
            split,
            taper,
            tab: model.random_range(0.40..0.88),
            reverse: model.random(),
        })
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let label = o.kind.class_name();
        match self.style {
            Style::Pouch => self.pouch(a, label, o.size),
            Style::Box => self.closed(a, label, o.size),
            Style::Tin => self.open(a, label, o.size),
        }
    }
}
