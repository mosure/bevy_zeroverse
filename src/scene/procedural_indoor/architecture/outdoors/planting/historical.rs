use super::*;

pub(in super::super) fn historical(p: &Parcel, template: &IndoorObject) -> Vec<IndoorObject> {
    let mut rng = stream(p.seed, 2);
    let count: i32 = if p.kind == 3 {
        2
    } else {
        rng.random_range(1..=4)
    };
    let pergola_plant_height = (p.kind == 3).then(|| pergola::Program::sample(p).headroom() - 0.12);
    let mut plants = Vec::with_capacity(count as usize);
    for i in 0..count {
        let mut plant: IndoorObject = template.clone();
        plant.kind = ObjectKind::Plant;
        plant.seed = rng.random();
        plant.size = Vec3::new(
            p.size.x * 0.26,
            rng.random_range(1.0..pergola_plant_height.unwrap_or(3.4)),
            p.size.y * 0.40,
        );
        plant.variant = plants::sample_species(plant.size, &mut rng);
        if p.kind != 3 {
            let width = (p.size.x / count as f32 * rng.random_range(0.70..0.95))
                .min(p.size.y * if p.kind == 2 { 0.40 } else { 0.70 });
            plant.size = Vec3::new(width, rng.random_range(1.1..4.5), width);
            // Temperate branching trees/shrubs and bamboo, instead of a row of
            // identical tropical indoor pots. Each keeps the existing leaf mesh.
            plant.variant = [6, 10, 13][rng.random_range(0..3)];
            if plant.size.y / width > 5.5 {
                plant.variant = 10;
            }
        }
        plant.position = Vec3::new(p.center.x, 0.03, p.center.y)
            + Quat::from_rotation_y(p.yaw)
                * Vec3::X
                * ((i as f32 - (count - 1) as f32 * 0.5) * p.size.x * 0.30);
        if p.kind != 3 {
            let x = (i as f32 + rng.random_range(0.25..0.75)) / count as f32 - 0.5;
            let z = if p.kind == 2 {
                rng.random_range(-0.22..-0.12)
            } else {
                rng.random_range(-0.15..0.05)
            };
            plant.position = Vec3::new(p.center.x, 0.025, p.center.y)
                + Quat::from_rotation_y(p.yaw) * Vec3::new(x * p.size.x * 0.8, 0., z * p.size.y);
        }
        plant.yaw = p.yaw
            + if p.kind == 3 {
                0.
            } else {
                rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)
            };
        plants.push(plant);
    }
    plants
}
