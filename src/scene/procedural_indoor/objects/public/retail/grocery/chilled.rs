use super::*;

mod legacy;
mod plan;
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 360;

fn products(o: &IndoorObject, case: RefrigeratedCase) -> [(Sku, Vec3); 4] {
    let shelf = case.shelf(o.size, 0);
    let pitch = (shelf.half_width - 0.012) * 2. / case.facings as f32;
    assortment(o).map(|sku| {
        let (surface, _) = sku.pack.face();
        let size = sku.pack.size(
            pitch,
            shelf.clearance,
            &mut stream(o.seed, 0x434f_4c44 + surface as u64 * 16 + sku.lot as u64),
        );
        (sku, size)
    })
}

/// One physical package in case-local coordinates. Shelf zero is the bottom
/// deck, lane zero is at -X, and tier zero rests directly on the shelf.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ChilledPackage {
    pub product: usize,
    pub shelf: usize,
    pub lane: usize,
    pub tier: usize,
    pub base_m: Vec3,
    pub yaw_radians: f32,
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub struct RefrigeratedStock {
    pub package_forms: [&'static str; 4],
    pub package_sizes_m: [Vec3; 4],
    pub print_lots: [usize; 4],
    pub packages: Vec<ChilledPackage>,
}

/// Replay the stocked merchandise without constructing meshes. The detailed
/// stocking policy is available on multideck cases from generator 360.
pub fn refrigerated_stock(o: &IndoorObject, generator_version: u32) -> Option<RefrigeratedStock> {
    if generator_version < VERSION {
        return None;
    }
    let case = refrigerated_case(o)?;
    let stock = products(o, case);
    let mut packages = Vec::new();
    plan::place(o, case, &stock, |p| packages.push(p));
    Some(RefrigeratedStock {
        package_forms: stock.map(|(sku, _)| sku.pack.name()),
        package_sizes_m: stock.map(|(_, size)| size),
        print_lots: stock.map(|(sku, _)| sku.lot),
        packages,
    })
}

pub(in super::super) fn stock(
    a: &mut Assembly,
    o: &IndoorObject,
    case: RefrigeratedCase,
    version: u32,
) {
    let stock = products(o, case);
    let mut lots: [Vec<(Vec3, f32, f32)>; 4] = Default::default();
    let mut copy = |sku: usize, base: Vec3, yaw: f32| {
        let (sin, cos) = yaw.sin_cos();
        lots[sku].push((base, sin, cos));
    };
    let shapes = if version >= VERSION {
        plan::place(o, case, &stock, |p| {
            copy(p.product, p.base_m, p.yaw_radians)
        });
        let mut r = stream(o.seed, u64::from_le_bytes(*b"ColdForm"));
        Some(std::array::from_fn(|_| package::PackageShape {
            body: r.random_range(-1.0..1.0),
            closure: r.random_range(-1.0..1.0),
            chilled: true,
            front_u: Some(0.375),
        }))
    } else {
        legacy::place(o, case, stock.map(|(_, s)| s), |i, _, p| {
            copy(i, p.base, p.yaw)
        });
        None
    };
    build_lots(a, stock, lots, shapes);
}
