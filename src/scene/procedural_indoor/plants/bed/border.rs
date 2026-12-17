//! A long trough can carry a row of a single nursery stock, a succession
//! of plants with low infill, or a loose mixed flowering border. Plant at
//! the soil surface inside the actual rim, not the enclosing rectangle.
use super::*;

pub(super) fn row(
    o: &IndoorObject,
    ground: &Ground,
    collection: Collection,
    trellis: Option<&Trellis>,
) -> Vec<Crown> {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"BedBands"));
    let half = ground.radii_m;
    let pitch = (half.y * r.random_range(1.36..2.26)).max(0.58);
    let count = ((2. * half.x / pitch).round() as usize).clamp(2, 4);
    let interval = 2. * half.x / count as f32;
    let phase = if r.random_bool(0.5) { 1. } else { -1. };
    let offset = r.random_range(0.04..0.28);
    let mixed = r.random_range(0..6);
    let mut crowns = Vec::with_capacity(count);
    for i in 0..count {
        let x = interval * (i as f32 + r.random_range(0.36..0.64)) - half.x;
        let row = if i.is_multiple_of(2) { phase } else { -phase };
        let stagger = row * offset + r.random_range(-0.095..0.095);
        let z = half.y
            * if trellis.is_some() {
                -0.26 + stagger * 0.6
            } else {
                stagger
            };
        let grade = ground.at(Vec2::new(x, z));
        let mut growth = stream(o.seed, u64::from_le_bytes(*b"PlotGrow") + i as u64);
        let underplant = mixed >= 2 && !i.is_multiple_of(2);
        let species = if underplant {
            let lower = collection.companions();
            lower[growth.random_range(0..lower.len())]
        } else if mixed >= 4 && i != 0 {
            let shrubs = collection.specimens();
            shrubs[growth.random_range(0..shrubs.len())]
        } else {
            o.variant % SPECIES
        };
        let stock = sample_size(species, false, &mut growth);
        let aspect = stock.y / stock.xz().min_element();
        let fraction = if underplant {
            growth.random_range(0.45..0.84)
        } else {
            growth.random_range(0.81..1.)
        };
        let clearance = trellis.map_or(grade.clearance_m, |t| grade.clearance_m.min(t.front() - z));
        let width_m = ((o.size.y - grade.height_m) * fraction / aspect)
            .min(interval * growth.random_range(0.84..1.30))
            .min(clearance * growth.random_range(1.63..1.96));
        crowns.push(Crown {
            species,
            seed: growth.random(),
            root_m: Vec3::new(x, grade.height_m, z),
            yaw_radians: growth.random_range(-PI..PI),
            width_m,
            height_m: width_m * aspect,
        });
    }
    crowns
}
