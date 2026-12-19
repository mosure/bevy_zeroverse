//! Contents of an admitted dining place setting, in the hollow dish's local
//! frame. Inventory, appliances and stacked dishes use the bare dish builder.
use super::{dishware::DishProgram, *};
mod bakery;
mod citrus;
mod lunch;
pub(super) mod soup;
pub(crate) use bakery::biscuit;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Serving {
    Empty,
    Toast,
    Fruit,
    Soup,
    Biscuit,
    Sandwich,
    Flatbread,
    Bagel,
}

pub(crate) fn sample(o: &IndoorObject, version: u32) -> Option<Serving> {
    dishware::served_style(o)?;
    for_dish(o, &dishware::object_parameters(o, version), version)
}

fn flat_radius(d: &DishProgram) -> f32 {
    // Use the inscribed circle of the actual faceted, possibly oval foot.
    // It is a conservative support surface at every yaw, including 10-gons.
    d.serving_floor_radius() * d.aspect.min_element() * (PI / d.segments as f32).cos()
}

pub(super) fn for_dish(o: &IndoorObject, d: &DishProgram, version: u32) -> Option<Serving> {
    let style = dishware::served_style(o)?;
    // A pastry saucer shouldn't produce a miniature sandwich. Test the
    // usable well rather than the rim or the conservative object envelope.
    if version >= 499 && style == 0 && flat_radius(d) >= 0.046 {
        let mut menu = stream(o.seed, u64::from_le_bytes(*b"LunchLot"));
        match menu.random_range(0..100) {
            0..=24 if flat_radius(d) >= 0.052 => return Some(Serving::Sandwich),
            25..=45 if flat_radius(d) >= 0.052 => return Some(Serving::Flatbread),
            46..=60 => return Some(Serving::Bagel),
            _ => {}
        }
    }
    let mut r = stream(o.seed, 0x4d45_414c_504c_4154);
    Some(if r.random_bool(0.37) {
        Serving::Empty
    } else if style == 0 && r.random_bool(0.64) {
        let diameter = o.size.x.min(o.size.z) * 0.8;
        if diameter < 0.13
            || r.random_bool(f64::from(((0.215 - diameter) / 0.095).clamp(0.05, 0.92)))
        {
            Serving::Biscuit
        } else {
            Serving::Toast
        }
    } else if style == 1 && r.random_bool(0.66) {
        Serving::Soup
    } else {
        Serving::Fruit
    })
}

pub(super) fn build(
    a: &mut Assembly,
    o: &IndoorObject,
    d: &DishProgram,
    meal: Serving,
    version: u32,
) {
    let mut r = stream(o.seed, 0x5345_5256_464f_4f44);
    let flat = flat_radius(d);
    let floor = d.interior_floor();
    match meal {
        Serving::Empty => {}
        Serving::Toast => bakery::toast(a, flat, floor, o.size.y, &mut r, version),
        Serving::Biscuit => bakery::biscuit(a, flat, floor, o.size.y, &mut r, version),
        Serving::Bagel => bakery::bagel(a, flat, floor, o.size.y, &mut r),
        Serving::Sandwich => lunch::sandwich(a, flat, floor, o.size.y, &mut r, version),
        Serving::Flatbread => lunch::flatbread(a, flat, floor, o.size.y, &mut r, version),
        Serving::Fruit => {
            let count = r.random_range(3..=7);
            let stock_radius = (flat * r.random_range(0.18..0.25)).min(0.0145);
            let mut fruit: Vec<(Vec2, f32)> = Vec::with_capacity(count);
            let stock = if r.random_bool(0.53) {
                "food#finish100"
            } else {
                "food#finish101"
            };
            // A few loose grapes look lost on a dinner plate. Cut a larger
            // fruit to share the space, with room left for a smaller bunch.
            let slices = if version >= 499 && flat >= 0.036 && r.random_bool(0.79) {
                if flat > 0.063 && r.random_bool(0.58) {
                    2
                } else {
                    1
                }
            } else {
                0
            };
            for i in 0..count {
                let radius = if i < slices {
                    let fraction = if slices == 2 { 0.35..0.44 } else { 0.49..0.69 };
                    (flat * r.random_range(fraction)).clamp(0.023, 0.044)
                } else {
                    stock_radius * r.random_range(0.76..1.06)
                };
                let center = if fruit.is_empty() {
                    if slices > 0 {
                        Vec2::from_angle(r.random_range(-PI..PI))
                            * (flat - radius)
                            * r.random_range(0.61..0.94)
                    } else {
                        flat * Vec2::new(r.random_range(-0.32..0.32), r.random_range(-0.32..0.32))
                    }
                } else {
                    // Grow an irregular touching cluster from its existing
                    // neighbors. Bound work and keep all fruit on the foot.
                    let Some(center) = (0..10).find_map(|_| {
                        let (parent, other) = fruit[r.random_range(0..fruit.len())];
                        let v = parent
                            + Vec2::from_angle(r.random_range(-PI..PI))
                                * (radius + other)
                                * r.random_range(1.001..1.10);
                        (v.length() + radius <= flat
                            && fruit
                                .iter()
                                .all(|(p, rr)| v.distance_squared(*p) >= (radius + rr).powi(2)))
                        .then_some(v)
                    }) else {
                        continue;
                    };
                    center
                };
                fruit.push((center, radius));
                if i < slices {
                    let thickness = r
                        .random_range(0.005_f32..0.014)
                        .min((o.size.y - floor) * 0.94);
                    citrus::slice(a, center, floor, radius, thickness, &mut r);
                    continue;
                }
                let height = (radius * r.random_range(0.77..1.12)).min((o.size.y - floor) * 0.47);
                a.part(Surface::Ceramic, stock).small_ellipsoid(
                    Vec3::new(radius, height, radius * r.random_range(0.75..1.)),
                    Transform::from_xyz(center.x, floor + height, center.y)
                        .with_rotation(Quat::from_rotation_y(r.random_range(-PI..PI))),
                );
            }
        }
        Serving::Soup if version >= soup::INTRODUCED => soup::Soup::sample(o, d).build(a, d),
        Serving::Soup => {
            let fill = d.liquid_height(r.random_range(0.18..0.74));
            let radius = d.liquid_radius(fill);
            d.liquid_surface(a.part(Surface::Ceramic, "food#finish105"), radius, fill);
            let radius = d.inscribed_radius(radius);
            let count = r.random_range(0..=4);
            let phase = r.random_range(0.0..TAU);
            for i in 0..count {
                let angle = phase + TAU * (i as f32 + r.random_range(-0.10..0.10)) / count as f32;
                let distance = radius * r.random_range(0.25..0.48);
                let side = (radius * r.random_range(0.11..0.19)).min(0.015);
                let h = side * 0.67;
                a.part(Surface::Terracotta, "food#finish103").cuboid(
                    Vec3::new(side, h, side * r.random_range(0.68..1.)),
                    h * 0.11,
                    Transform::from_xyz(
                        distance * angle.cos() * d.aspect.x,
                        fill + h * 0.17,
                        distance * angle.sin() * d.aspect.y,
                    )
                    .with_rotation(Quat::from_rotation_y(r.random_range(-PI..PI))),
                );
            }
        }
    }
}
