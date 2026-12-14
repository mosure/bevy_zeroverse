//! A side station is stocked from the staff edge. Plates, dry tumblers
//! and folded cloths share small service lots. Leave a strip for passing
//! dishes on the guest edge, even at the busiest stations.
use super::*;
use crate::scene::procedural_indoor::{
    clutter::beverages::glassware::Stock, items::sizing, objects::kitchen::dishware,
    placement::rotated_half,
};

const HANDOFF: f32 = 0.225;

#[derive(Clone, Copy)]
enum Supply {
    Plates,
    Glasses,
    Cloth,
    Dishes,
    Cups,
}

impl IndoorManifest {
    pub(super) fn furnish_side_station(&mut self, index: usize, counter: &IndoorObject) {
        let mut r = stream(counter.seed, u64::from_le_bytes(*b"SidePrep"));
        let lots = self.house_glassware(index);
        let glass = lots[usize::from(r.random_bool(0.29))];
        let mut groups = Vec::with_capacity(4);
        // A clearing station can carry loose ware. A reset station carries
        // stacks and clean glasses, possibly with a bar cloth or spare cups.
        let clearing = r.random_bool(0.20);
        if clearing || r.random_bool(0.42) {
            groups.push(Supply::Dishes);
        }
        if !clearing && r.random_bool(0.76) {
            groups.push(Supply::Plates);
        }
        if !clearing && (groups.is_empty() || r.random_bool(0.66)) {
            groups.push(Supply::Glasses);
        }
        if r.random_bool(0.57) {
            groups.push(Supply::Cloth);
        }
        if groups.len() < 4 && r.random_bool(0.34) {
            groups.push(Supply::Cups);
        }
        groups.shuffle(&mut r);
        let width = counter.size.x - 0.10;
        let count = groups.len().min((width / 0.35) as usize).max(1);
        let run = width.min(count as f32 * r.random_range(0.48..0.94));
        let pitch = run / count as f32;
        let start = -0.5 * width + (width - run) * r.random_range(0.03..0.97);
        for (i, group) in groups.into_iter().take(count).enumerate() {
            let x = start + (i as f32 + 0.5) * pitch;
            self.place_supply(counter, group, glass, x, pitch, &mut r);
        }
    }

    fn place_supply(
        &mut self,
        counter: &IndoorObject,
        group: Supply,
        glass: Stock,
        center: f32,
        span: f32,
        r: &mut ChaCha8Rng,
    ) {
        let (kind, size, quantity) = match group {
            Supply::Plates => {
                let d = r.random_range(0.236..0.327);
                (
                    ObjectKind::Dishware,
                    Vec3::new(d, r.random_range(0.09..0.15), d),
                    1,
                )
            }
            Supply::Dishes => {
                let d = r.random_range(0.165..0.271);
                (
                    ObjectKind::Dishware,
                    Vec3::new(d, r.random_range(0.074..0.16), d),
                    r.random_range(1..=2),
                )
            }
            Supply::Glasses => (ObjectKind::DrinkingGlass, glass.size, r.random_range(2..=5)),
            Supply::Cloth => (
                ObjectKind::KitchenTowel,
                sizing::loose(ObjectKind::KitchenTowel, r).unwrap(),
                1,
            ),
            Supply::Cups => {
                let d = r.random_range(0.08..0.105);
                (
                    ObjectKind::CoffeeCup,
                    Vec3::new(d, r.random_range(0.072..0.125), d),
                    r.random_range(1..=3),
                )
            }
        };
        let depth = counter.size.z - HANDOFF - 0.045;
        let gap = r.random_range(0.024..0.057);
        let cols = quantity
            .min(((span - 0.012) / (size.x + gap)) as usize)
            .max(1);
        let rows = quantity
            .div_ceil(cols)
            .min(((depth + gap) / (size.z + gap)) as usize)
            .max(1);
        let slack = Vec2::new(span, depth)
            - Vec2::new((size.x + gap) * cols as f32, (size.z + gap) * rows as f32)
            + gap;
        let mid = Vec2::new(center, -counter.size.z * 0.5 + 0.045 + depth * 0.5)
            + slack * Vec2::new(r.random_range(-0.39..0.39), r.random_range(-0.42..0.16));
        for i in 0..quantity.min(cols * rows) {
            let ij = Vec2::new((i % cols) as f32, (i / cols) as f32);
            let layout = ij - Vec2::new((cols - 1) as f32, (rows - 1) as f32) * 0.5;
            let point = mid + layout * (size.xz() + gap);
            let jitter = Vec2::new(r.random_range(-0.25..0.25), r.random_range(-0.25..0.25)) * gap;
            let angle = r.random_range(-0.35..0.35);
            let mut item = self.candidate(kind, Vec3::ZERO, size, 0., r);
            match group {
                Supply::Glasses => glass.store(&mut item),
                Supply::Plates => {
                    item.variant = dishware::SPARE_PLATES;
                    item.finish_seed = counter.finish_seed;
                }
                Supply::Dishes => {
                    // These are empty pieces of the dining service. Loose
                    // house tumblers already have a separate stock group.
                    let bowl =
                        stream(item.seed, u64::from_le_bytes(*b"SideDish")).random_bool(0.56);
                    item.variant = if bowl {
                        dishware::EMPTY_BOWL
                    } else {
                        dishware::SIDE_PLATE
                    };
                    item.size.y *= if bowl { 0.79 } else { 0.34 };
                    item.finish_seed = counter.finish_seed;
                }
                Supply::Cloth | Supply::Cups => item.finish_seed = counter.finish_seed,
            }
            for (yaw, offset) in [(angle, jitter), (0., Vec2::ZERO)] {
                let half = rotated_half(size.xz(), yaw);
                let at = point + offset;
                if (at.x - center).abs() + half.x > span * 0.5 - 0.01
                    || at.y + half.y > counter.size.z * 0.5 - HANDOFF
                    || at.y - half.y < -counter.size.z * 0.5 + 0.02
                {
                    continue;
                }
                item.position =
                    counter
                        .transform()
                        .transform_point(Vec3::new(at.x, counter.size.y, at.y));
                item.yaw = counter.yaw + yaw;
                if self.admit_supported_prop(counter, item.clone()) {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{clutter::beverages::glassware::Glass, validation};

    #[test]
    fn working_stock_stays_on_the_staff_side_and_uses_the_table_glass_lots() {
        let mut counts = [0usize; 6];
        let mut arrangements = std::collections::BTreeSet::new();
        for seed in 486800..486864 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Restaurant, 0.65, 0, 0.)
                    .unwrap();
            validation::validate_layout(&scene).unwrap();
            let station = scene
                .objects
                .iter()
                .find(|o| !o.neighbor && o.kind == ObjectKind::ServiceCounter)
                .unwrap();
            let lots = scene.house_glassware(0);
            let mut kinds = Vec::new();
            for o in scene
                .objects
                .iter()
                .filter(|o| o.support == Some(station.id))
            {
                assert!(scene.prop_clear(o, station, 0.012));
                let local = station
                    .transform()
                    .compute_affine()
                    .inverse()
                    .transform_point3(o.position);
                let half = rotated_half(o.size.xz(), o.yaw - station.yaw);
                assert!((local.y - station.size.y).abs() < 1e-4);
                assert!(
                    local.z + half.y + HANDOFF <= station.size.z * 0.5 + 1e-5,
                    "{seed} {:?} at {local:?}",
                    o.kind
                );
                let kind = match o.kind {
                    ObjectKind::DrinkingGlass => {
                        assert!(Glass::for_object(o).water_depth_fraction.is_none());
                        assert!(lots.iter().any(|&lot| {
                            let mut expected = o.clone();
                            lot.store(&mut expected);
                            expected.finish_seed == o.finish_seed
                                && expected.variant == o.variant
                                && lot.size == o.size
                        }));
                        0
                    }
                    ObjectKind::Dishware if o.variant == dishware::SPARE_PLATES => {
                        let stack = dishware::object_parameters(o, scene.generator_version);
                        assert!(stack.plate.is_some() && (2..=5).contains(&stack.count));
                        1
                    }
                    ObjectKind::Dishware => {
                        let piece = dishware::object_parameters(o, scene.generator_version);
                        assert_eq!(piece.count, 1);
                        assert!(piece.plate.is_some() || piece.bowl.is_some());
                        assert!(dishware::served_style(o).is_none());
                        2
                    }
                    ObjectKind::KitchenTowel => 3,
                    ObjectKind::CoffeeCup => 4,
                    _ => 5,
                };
                counts[kind] += 1;
                kinds.push(kind);
            }
            assert!(!kinds.is_empty(), "{seed}");
            arrangements.insert(kinds);
        }
        eprintln!(
            "station stock {counts:?}, {} arrangements",
            arrangements.len()
        );
        assert!(counts[..5].iter().all(|&n| n >= 5) && arrangements.len() > 18);
    }
}
