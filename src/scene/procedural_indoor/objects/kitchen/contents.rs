//! Shelf contents are packed in the actual cavity, independently on each shelf.
use super::*;
use crate::scene::procedural_indoor::placement::{Footprint, SurfacePattern};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) enum StoredProgram {
    Dish(dishware::DishProgram),
    Package(packaging::PackageProgram),
}
impl StoredProgram {
    fn half_extents(&self, yaw: f32) -> Vec2 {
        match self {
            Self::Dish(p) => p.half_extents(yaw),
            Self::Package(p) => p.half_extents(yaw),
        }
    }
    fn height(&self) -> f32 {
        match self {
            Self::Dish(p) => p.stack_height(),
            Self::Package(p) => p.body.y,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct StoredItem {
    pub position: Vec3,
    pub size: Vec3,
    pub yaw: f32,
    pub pantry: bool,
    pub style: u8,
    pub count: u32,
    pub half_extents: Vec2,
    pub construction: StoredProgram,
    pub finish_seed: u64,
}
impl StoredItem {
    pub fn footprint(&self) -> Footprint {
        Footprint {
            center: self.position.xz(),
            half: self.half_extents,
            yaw: self.yaw,
        }
    }
    pub fn transform(&self) -> Transform {
        Transform::from_translation(self.position).with_rotation(Quat::from_rotation_y(self.yaw))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShelfStock {
    Tableware,
    Pantry,
    Refrigerated,
    BeverageCart,
    ServingCart,
}

pub(crate) fn shelf_contents(
    o: &IndoorObject,
    level: u32,
    bounds: (Vec2, Vec2),
    y: f32,
    clearance: f32,
    version: u32,
) -> Vec<StoredItem> {
    let stock = match o.kind {
        ObjectKind::Refrigerator => ShelfStock::Refrigerated,
        ObjectKind::Pantry => ShelfStock::Pantry,
        _ => ShelfStock::Tableware,
    };
    stock.pack(o.seed, level, bounds, y, clearance, version)
}

impl ShelfStock {
    pub(crate) fn pack(
        self,
        seed: u64,
        level: u32,
        bounds: (Vec2, Vec2),
        y: f32,
        clearance: f32,
        version: u32,
    ) -> Vec<StoredItem> {
        let cart = matches!(self, Self::BeverageCart | Self::ServingCart);
        let mut r = stream(seed, 8020 + level as u64);
        let pattern = SurfacePattern::sample(&mut r);
        let span = bounds.1 - bounds.0;
        let capacity =
            ((span.x * span.y / 0.035).ceil() as usize).clamp(1, if cart { 3 } else { 6 });
        let target = r.random_range(1..=capacity);
        let mut items: Vec<StoredItem> = Vec::with_capacity(target);
        let collection_finish = r.random_bool(0.55).then(|| r.random::<u64>());
        for _ in 0..target {
            let pantry = match self {
                Self::Tableware => false,
                Self::Refrigerated => true,
                Self::Pantry => r.random_bool(0.78),
                Self::BeverageCart => r.random_bool(0.39),
                Self::ServingCart => r.random_bool(0.14),
            };
            let style: u8 = if pantry {
                r.random_range(0..6)
            } else if self == Self::BeverageCart && r.random_bool(0.73) {
                r.random_range(2..5)
            } else if self == Self::ServingCart && r.random_bool(0.59) {
                r.random_range(0..2)
            } else {
                r.random_range(0..5)
            };
            let size = if self == Self::Refrigerated {
                let w = r.random_range(0.075..0.23);
                Vec3::new(w, r.random_range(0.085..0.30), w * r.random_range(0.8..1.0))
            } else if pantry {
                let w = r.random_range(0.075..0.25);
                Vec3::new(w, r.random_range(0.07..0.29), w * r.random_range(0.72..1.0))
            } else {
                super::super::super::items::sizing::dish(style, &mut r)
            };
            let seed = r.random();
            let count = r.random_range(1..=5);
            let construction = if pantry {
                StoredProgram::Package(packaging::parameters(size, style, seed))
            } else {
                StoredProgram::Dish(dishware::parameters_at(size, style, count, seed, version))
            };
            let finish_seed = collection_finish.unwrap_or_else(|| r.random());
            // Keep physical dimensions. Oversize supplies are omitted, rather than
            // squeezed to the cavity size or accumulated at a clamped maximum.
            if construction.height() + 0.012 > clearance {
                continue;
            }
            for _ in 0..if cart { 8 } else { 20 } {
                let yaw = pattern.yaw(&mut r);
                // Admission uses exactly the program later built, including handles
                // and the protruding label skin. No second approximate shape model.
                let half = construction.half_extents(yaw);
                let Some(p) = pattern.propose_half(bounds, half, yaw, 0.008, &mut r) else {
                    continue;
                };
                if items.iter().any(|i| p.overlaps(i.footprint(), 0.008)) {
                    continue;
                }
                items.push(StoredItem {
                    position: Vec3::new(p.center.x, y, p.center.y),
                    size,
                    yaw,
                    pantry,
                    style,
                    count,
                    half_extents: half,
                    construction,
                    finish_seed,
                });
                break;
            }
        }
        items
    }
}

pub(super) fn cold_shelf(
    o: &IndoorObject,
    p: &KitchenProgram,
    product: &appliances::program::ApplianceProgram,
    level: usize,
    version: u32,
) -> Vec<StoredItem> {
    let (depth, z) = body(o, p);
    let half = (o.size.x - 0.018) * 0.45;
    let y = product.shelf_levels_m[level];
    let top = product
        .shelf_levels_m
        .get(level + 1)
        .copied()
        .unwrap_or(product.shelf_top_m);
    shelf_contents(
        o,
        level as u32,
        (
            Vec2::new(-half, z - depth * 0.42),
            Vec2::new(half, z + depth * 0.42),
        ),
        y + 0.007,
        top - y - 0.020,
        version,
    )
}

pub(super) fn case_shelf(
    o: &IndoorObject,
    level: u32,
    size: Vec3,
    y: f32,
    z: f32,
    count: u32,
    version: u32,
) -> Vec<StoredItem> {
    let Vec3 { x: w, y: h, z: d } = size;
    shelf_contents(
        o,
        level,
        (
            Vec2::new(-w * 0.5 + 0.025, z - d * 0.5 + 0.025),
            Vec2::new(w * 0.5 - 0.025, z + d * 0.5 - 0.025),
        ),
        y,
        (h - 0.05) / count as f32 - 0.018,
        version,
    )
}

/// For material-only previews, resolve just the stocked shelves without
/// constructing any triangles. Normal generation already has the mesh keys.
pub(crate) fn visit_prints(
    o: &IndoorObject,
    version: u32,
    mut visit: impl FnMut((Surface, usize)),
) {
    use super::super::services::cart::{
        self,
        stock::{CartJob, ShelfLoad},
    };
    let mut read = |items: Vec<StoredItem>| {
        for item in items {
            if let StoredProgram::Package(p) = item.construction {
                if let Some(key) = p.print(item.finish_seed) {
                    visit(key);
                }
            }
        }
    };
    match o.kind {
        ObjectKind::Refrigerator | ObjectKind::Pantry => {
            let p = parameters(o);
            if !p.contents {
                return;
            }
            if o.kind == ObjectKind::Refrigerator {
                let product = appliances::program::parameters(o);
                for level in 0..product.shelf_levels_m.len() {
                    read(cold_shelf(o, &p, &product, level, version));
                }
            } else {
                let (d, z) = body(o, &p);
                let (size, toe) = cabinet::case_size(o, d);
                for (level, y) in cabinet::levels(toe, size.y, p.shelves) {
                    read(case_shelf(o, level, size, y, z, p.shelves, version));
                }
            }
        }
        ObjectKind::MobileCart
            if matches!(
                CartJob::read(o, version),
                CartJob::Beverage | CartJob::TableService
            ) =>
        {
            let p = cart::parameters_at(o, version);
            for level in 0..p.shelf_tops.len().saturating_sub(1) {
                if let ShelfLoad::Service(items) = ShelfLoad::sample(o, &p, level, version) {
                    read(items);
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn build(a: &mut Assembly, items: &[StoredItem], version: u32) {
    for item in items {
        match &item.construction {
            StoredProgram::Package(p) => {
                packaging::build(a, item.transform(), p, item.finish_seed, version)
            }
            StoredProgram::Dish(p) => dishware::build(a, item.transform(), p, item.finish_seed),
        }
    }
}
