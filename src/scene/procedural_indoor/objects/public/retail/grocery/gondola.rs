//! Adjustable shelves for ambient groceries, with stock facing the available aisles.
use super::*;

mod rail;
mod stock;
#[cfg(test)]
mod tests;

pub(in super::super) const VERSION: u32 = 309;

#[derive(Clone, Copy)]
struct Deck {
    top: f32,
    projection: f32,
    clearance: f32,
}

struct Gondola {
    seed: u64,
    width: f32,
    // In the plane perpendicular to an aisle, the back of a usable deck.
    root_z: f32,
    front_only: bool,
    plinth: f32,
    thickness: f32,
    lip: f32,
    pitch: f32,
    facings: usize,
    stock: f32,
    decks: Vec<Deck>,
    products: [(Sku, Vec3); 4],
}

impl Gondola {
    fn sample(o: &IndoorObject, levels: usize, facings: usize, stock: f32, version: u32) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"ShopDeck"));
        let plinth = r.random_range(0.073..0.14);
        let thickness = r.random_range(0.016..0.029);
        let lip = r.random_range(0.010..0.027);
        let spine = r.random_range(0.027..0.052);
        let taper = r.random_range(0.0..0.28);
        let front_only = version >= GROCERY_FRONTS_VERSION && o.variant & SINGLE_BROWSING_FACE != 0;
        let depth = if front_only {
            // Recess the uprights for a deeper single run, with enough space
            // behind it for a closed back. Keep the front edge on the aisle.
            (o.size.z * stream(o.seed, u64::from_le_bytes(*b"ShopWall")).random_range(0.68..0.88))
                .min(0.61)
        } else {
            0.5 * (o.size.z - spine)
        };
        let root_z = if front_only {
            o.size.z * 0.5 - depth
        } else {
            spine * 0.5
        };
        let pitch = (o.size.x - 0.08) / facings as f32;
        let mut top = plinth + thickness;
        let weights: Vec<f32> = (0..levels).map(|_| r.random_range(0.79..1.24)).collect();
        let unit = (o.size.y - top) / weights.iter().sum::<f32>();
        let mut decks = Vec::with_capacity(levels);
        for (i, weight) in weights.into_iter().enumerate() {
            let step = weight * unit;
            let fraction = i as f32 / (levels - 1) as f32;
            decks.push(Deck {
                top,
                projection: depth * (1. - taper * fraction),
                clearance: if i + 1 == levels {
                    step
                } else {
                    step - thickness - lip
                },
            });
            top += step;
        }
        let clearance = decks
            .iter()
            .map(|deck| deck.clearance)
            .fold(f32::INFINITY, f32::min);
        let bags = r.random_range(0.16..0.80);
        let products = assortment(o).map(|mut sku| {
            let mut shape = stream(o.seed, u64::from_le_bytes(*b"ShopWrap") ^ sku.lot as u64);
            if sku.pack == Pack::Carton && shape.random_bool(bags) {
                sku.pack = Pack::PaperBag;
            }
            let size = sku.pack.size(pitch, clearance, &mut shape);
            (sku, size)
        });
        Self {
            seed: o.seed,
            width: o.size.x,
            root_z,
            front_only,
            plinth,
            thickness,
            lip,
            pitch,
            facings,
            stock,
            decks,
            products,
        }
    }

    fn row_count(&self) -> usize {
        self.decks.len() * if self.front_only { 1 } else { 2 }
    }
    fn face(&self, row: usize) -> (usize, bool) {
        if self.front_only {
            (row, true)
        } else {
            (row / 2, row % 2 == 1)
        }
    }

    fn backing(&self, a: &mut Assembly, size: Vec3, frame: Surface) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"ShopBack"));
        let height = size.y - self.plinth;
        let base = self.plinth + height * 0.5;
        let rear = -0.5 * size.z + 0.027;
        let depth = self.root_z - rear;
        // A closed carcass set back from the ends, with a narrow reveal
        // around removable rear panels. The back never enters the usable depth.
        board(
            a,
            frame,
            FIXTURE,
            Vec3::new(0., base, rear + depth * 0.5),
            Vec3::new(size.x - 0.05, height, depth),
        );
        let count = (size.x / r.random_range(0.52..0.98)).round().clamp(1., 5.) as usize;
        let pitch = (size.x - 0.092) / count as f32;
        let gap = r.random_range(0.006..0.018);
        let inset = r.random_range(0.018..0.054);
        let thickness = r.random_range(0.008..0.020);
        for i in 0..count {
            let x = (i as f32 + 0.5 - count as f32 * 0.5) * pitch;
            board(
                a,
                frame,
                FIXTURE,
                Vec3::new(x, base, rear - 0.5 * thickness),
                Vec3::new(pitch - gap, height - 2. * inset, thickness),
            );
        }
    }

    fn frame(&self, a: &mut Assembly, size: Vec3, frame: Surface, tagged: bool) {
        let Self {
            width,
            root_z,
            plinth,
            thickness,
            lip,
            ..
        } = *self;
        board(
            a,
            frame,
            FIXTURE,
            Vec3::Y * (plinth * 0.5),
            Vec3::new(width - 0.08, plinth, size.z - 0.09),
        );
        if self.front_only {
            self.backing(a, size, frame);
        } else {
            board(
                a,
                frame,
                FIXTURE,
                Vec3::Y * ((size.y + plinth) * 0.5),
                Vec3::new(width - 0.05, size.y - plinth, 2. * root_z),
            );
        }
        let holder = if tagged { rail::HOLDER } else { 0. };
        for deck in &self.decks {
            let depth = deck.projection - holder;
            let faces: &[f32] = if self.front_only { &[1.] } else { &[-1., 1.] };
            for &sign in faces {
                board(
                    a,
                    frame,
                    FIXTURE,
                    Vec3::new(
                        0.,
                        deck.top - thickness * 0.5,
                        sign * (root_z + depth * 0.5),
                    ),
                    Vec3::new(width, thickness, depth),
                );
                // The shelf edge turns down below its bearing surface. Recess
                // the return slightly so its face never coincides with the edge.
                let outer = root_z + depth;
                board(
                    a,
                    frame,
                    FIXTURE,
                    Vec3::new(0., deck.top - thickness - lip * 0.5, sign * (outer - 0.007)),
                    Vec3::new(width - 0.012, lip, 0.010),
                );
            }
        }
    }
}

pub(in super::super) fn build(
    a: &mut Assembly,
    o: &IndoorObject,
    levels: usize,
    facings: usize,
    stock: f32,
    frame: Surface,
    version: u32,
) {
    let rack = Gondola::sample(o, levels, facings, stock, version);
    let tagged = package_print::tickets::used(o, version);
    rack.frame(a, o.size, frame, tagged);
    let mut prices = tagged.then(|| rail::Rail::new(&rack, a));
    let mut lots: [Vec<(Vec3, f32, f32)>; 4] = Default::default();
    rack.place(|p| {
        if let Some(prices) = prices.as_mut() {
            prices.item(&rack, &p);
        }
        let (sin, cos) = p.yaw.sin_cos();
        lots[p.sku].push((p.base, sin, cos));
    });
    if let Some(mut prices) = prices {
        prices.finish(&rack);
    }
    let shapes = (version >= GROCERY_FRONTS_VERSION).then(|| {
        // All copies in a lot use one label die. Most of the wordmark is
        // between u=0.28 and 0.46. Placement adds individual yaw on top.
        let mut r = stream(o.seed, u64::from_le_bytes(*b"ShopTurn"));
        std::array::from_fn(|_| package::PackageShape {
            front_u: Some(r.random_range(0.324..0.426)),
            ..Default::default()
        })
    });
    build_lots(a, rack.products, lots, shapes);
}

/// Stock on one shelf face, in increasing fixture-local X. Occupied slots
/// identify a product lot, including when its foremost copy is set back.
#[derive(Debug, serde::Serialize, PartialEq)]
pub struct GondolaRow {
    pub level: usize,
    pub positive_z: bool,
    pub slots: Vec<Option<usize>>,
    pub side_by_side_copies: usize,
    pub rear_copies: usize,
}

/// Metric deck heights, usable depths for each stocked face, and replayable merchandise
/// positions by shelf row. A shelf against a blocked aisle only has positive-Z
/// rows. Product lot indices are local to this fixture.
#[derive(Debug, serde::Serialize, PartialEq)]
pub struct GondolaStock {
    pub deck_heights_m: Vec<f32>,
    pub deck_depths_m: Vec<f32>,
    pub package_forms: [&'static str; 4],
    pub rows: Vec<GondolaRow>,
}

/// Replay the same placements used by the mesh without constructing any geometry.
pub fn gondola_stock(o: &IndoorObject, generator_version: u32) -> Option<GondolaStock> {
    if generator_version < VERSION || !dry_gondola(o) {
        return None;
    }
    let Installation::Gondola {
        levels,
        facings,
        stock,
        ..
    } = parameters(o)
    else {
        return None;
    };
    let rack = Gondola::sample(o, levels, facings, stock, generator_version);
    let mut rows: Vec<_> = (0..rack.row_count())
        .map(|i| {
            let (level, positive_z) = rack.face(i);
            GondolaRow {
                level,
                positive_z,
                slots: vec![None; facings],
                side_by_side_copies: 0,
                rear_copies: 0,
            }
        })
        .collect();
    rack.place(|p| {
        let row = &mut rows[p.row];
        row.slots[p.slot] = Some(p.sku);
        match p.facing {
            stock::Facing::Front => (),
            stock::Facing::Beside => row.side_by_side_copies += 1,
            stock::Facing::Behind => row.rear_copies += 1,
        }
    });
    Some(GondolaStock {
        deck_heights_m: rack.decks.iter().map(|d| d.top).collect(),
        deck_depths_m: rack.decks.iter().map(|d| d.projection).collect(),
        package_forms: rack.products.map(|(s, _)| s.pack.name()),
        rows,
    })
}
