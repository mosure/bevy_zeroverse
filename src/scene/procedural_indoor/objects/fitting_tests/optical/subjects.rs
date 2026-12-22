//! Pick actual installed shapes. Using the nth item of a broad class can
//! silently turn a test of a sport valve into a second test of a twist cap.
use super::*;
use crate::scene::procedural_indoor::plants::SPECIES;

#[derive(Clone, Copy, Debug)]
pub(super) enum Subject {
    Item(ObjectKind, usize),
    Headset { flat: bool },
    BenchPad { inclined: bool },
    FloorPc,
    CompactPc,
    Headwear,
    Outerwear,
    Luggage(bags::BagStyle),
    Lid(&'static str),
    PrintedRibs,
    ServingBowl(&'static str),
    Outline(&'static str),
    Woody { supported: bool, index: usize },
    Stool(usize),
    Cushion(usize),
}

impl Subject {
    fn matches(self, o: &IndoorObject) -> bool {
        use ObjectKind::*;
        match self {
            Self::Item(kind, _) => o.kind == kind,
            Self::Headset { flat } => {
                o.kind == Headphones && accessories::headphones::parameters(o).flat == flat
            }
            Self::BenchPad { inclined } => {
                o.kind == WeightBench
                    && audit::program(o)["tilt"].as_f64().is_some_and(|a| {
                        if inclined {
                            a > 0.1
                        } else {
                            a == 0.
                        }
                    })
            }
            Self::FloorPc => o.kind == PcTower && o.support.is_none() && o.size.y >= 0.11,
            Self::CompactPc => o.kind == PcTower && o.size.y < 0.11 && o.support.is_some(),
            Self::Headwear => o.kind == CoatRack && !audit::program(o)["headwear"].is_null(),
            Self::Outerwear => {
                o.kind == CoatRack
                    && audit::program(o)["garments"]
                        .as_array()
                        .is_some_and(|v| !v.is_empty())
            }
            Self::Luggage(style) => o.kind == Bag && bags::parameters(o).style == style,
            Self::Lid(top) => o.kind == WaterBottle && audit::program(o)["mould"]["top"] == top,
            Self::PrintedRibs => {
                if o.kind != WaterBottle {
                    return false;
                }
                let stock = audit::program(o);
                stock["style"] == 0 && !stock["mould"]["label_band_m"].is_null()
            }
            Self::ServingBowl(shape) => {
                o.kind == Bowl && audit::program(o)["section"]["outline"] == shape
            }
            Self::Outline(shape) => {
                if o.kind != Vase {
                    return false;
                }
                let stock = audit::program(o);
                stock["cut_stems"].is_null() && stock["section"]["outline"] == shape
            }
            Self::Woody { supported, .. } => {
                o.kind == Plant
                    && o.support.is_some() == supported
                    && matches!(o.variant % SPECIES, 0 | 6 | 12 | 13)
            }
            Self::Stool(_) => o.kind == Chair && matches!(o.variant, 6 | 7),
            Self::Cushion(_) => {
                o.kind == Chair
                    && !matches!(o.variant, 6..=9)
                    && matches!(
                        chairs::parameters(o).seat_surface,
                        Surface::Fabric | Surface::FabricAlt | Surface::Leather
                    )
            }
        }
    }

    pub(super) fn select(self, scene: &IndoorManifest) -> &IndoorObject {
        let index = match self {
            Self::Item(_, i) | Self::Stool(i) | Self::Cushion(i) | Self::Woody { index: i, .. } => {
                i
            }
            _ => 0,
        };
        scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && self.matches(o))
            .nth(index)
            .unwrap_or_else(|| panic!("room {} ({:?}) needs {self:?}", scene.seed, scene.layout))
    }
}
