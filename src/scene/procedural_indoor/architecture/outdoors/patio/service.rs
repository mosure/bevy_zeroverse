//! The small silhouettes read from an adjacent building. The room's clutter
//! distribution chooses occupied tabletops. Each setting is sampled once in
//! table coordinates, with slat bearing and umbrella sockets accounted for.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Piece {
    Cup,
    Flask,
    Vase,
    Book,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Item {
    kind: Piece,
    radius: f32,
    height: f32,
    center: Vec2,
    yaw: f32,
}

pub(in super::super) struct Service {
    table: Transform,
    seed: u64,
    items: Vec<Item>,
}

impl Dining {
    pub(in super::super) fn service(&self, p: &Parcel, scene: &IndoorManifest) -> Service {
        let mut table = self.transform(p);
        let slats = match &self.furniture {
            Furniture::Picnic { top, .. } => {
                table.translation.y += top.y;
                Some(garden::GardenFurniture::stock(p.seed, *top))
            }
            Furniture::Cafe(c) => {
                table.translation.y += c.height;
                None
            }
        };
        let mut set = Service {
            table,
            seed: p.seed,
            items: Vec::new(),
        };
        let amount = scene.clutter.sample(p.seed);
        if scene.generator_version < OPEN_EDGE_VERSION || amount <= 0. {
            return set;
        }
        let mut r = stream(p.seed, u64::from_le_bytes(*b"OutDiner"));
        let count = 1 + (amount * r.random_range(1.7..3.5)).round() as usize;
        let meeting = r.random_bool(0.27);
        let first: usize = r.random_range(0..24);
        for i in 0..count.min(4) {
            let (kind, radius, height) = match r.random::<f32>() {
                v if i == 0 && v < 0.31 => (
                    Piece::Vase,
                    r.random_range(0.045..0.077),
                    r.random_range(0.10..0.23),
                ),
                v if i == 0 && meeting && v < 0.84 => (
                    Piece::Book,
                    r.random_range(0.116..0.162),
                    r.random_range(0.016..0.043),
                ),
                v if v > 0.79 => (
                    Piece::Flask,
                    r.random_range(0.034..0.049),
                    r.random_range(0.18..0.31),
                ),
                _ => (
                    Piece::Cup,
                    r.random_range(0.036..0.05),
                    r.random_range(0.082..0.151),
                ),
            };
            let shared = kind == Piece::Vase;
            for trial in 0..5 {
                let slot = first + i + trial;
                let center = match &self.furniture {
                    Furniture::Picnic { top, .. } => {
                        let x = if shared {
                            r.random_range(-0.22..0.22)
                        } else {
                            r.random_range(-0.39..0.39)
                        };
                        let side = if slot.is_multiple_of(2) { 1. } else { -1. };
                        let z = if shared {
                            r.random_range(-0.1..0.1)
                        } else {
                            side * r.random_range(0.14..0.36)
                        };
                        let center = top.xz() * Vec2::new(x, z);
                        if !(center.abs() + radius + 0.016).cmplt(top.xz() * 0.5).all()
                            || !slats.unwrap().bears(
                                *top,
                                center.y - radius * 0.52,
                                center.y + radius * 0.52,
                            )
                        {
                            continue;
                        }
                        center
                    }
                    Furniture::Cafe(c) => {
                        let seat = c.seats[slot % c.seats.len()].center.normalize();
                        let axis = Vec2::from_angle(r.random_range(-0.47..0.47)).rotate(seat);
                        let socket = c.shade.as_ref().map_or(0., |s| s.mast + 0.024 + radius);
                        let edge = c.radius * 0.98 - radius - 0.012;
                        if socket >= edge {
                            continue;
                        }
                        let t = if shared {
                            r.random_range(0.0..0.42)
                        } else {
                            r.random_range(0.46..1.)
                        };
                        axis * (socket + (edge - socket) * t)
                    }
                };
                if set
                    .items
                    .iter()
                    .all(|o| o.center.distance(center) > o.radius + radius + 0.025)
                {
                    set.items.push(Item {
                        kind,
                        radius,
                        height,
                        center,
                        yaw: r.random_range(0.0..TAU),
                    });
                    break;
                }
            }
        }
        set
    }
}

impl Service {
    pub(in super::super) fn measure(&self, out: &mut Vec<(&'static str, f32)>) {
        out.push(("exterior_patio_tabletop_items", self.items.len() as f32));
    }

    pub(in super::super) fn build(&self, a: &mut Assembly) {
        for item in &self.items {
            let tf = self.table
                * Transform::from_xyz(item.center.x, 0., item.center.y)
                    .with_rotation(Quat::from_rotation_y(item.yaw));
            let r = item.radius;
            let h = item.height;
            // Use the same two finishes across a setting. Section changes
            // are in the silhouette, without coplanar labels or decals.
            let mut part = |surface, kind: ObjectKind, profile: &[(f32, f32)]| {
                a.part(
                    surface,
                    &exterior::label(surface, kind.class_name(), self.seed),
                )
                .lathe(profile, 10, tf);
            };
            match item.kind {
                Piece::Cup => {
                    part(
                        Surface::Paint,
                        ObjectKind::CoffeeCup,
                        &[(0., 0.003), (0.71 * r, 0.), (0.93 * r, h - 0.015)],
                    );
                    part(
                        Surface::Metal,
                        ObjectKind::CoffeeCup,
                        &[
                            (0.93 * r, h - 0.015),
                            (r, h - 0.012),
                            (r, h - 0.005),
                            (0.85 * r, h),
                            (0., h),
                        ],
                    );
                }
                Piece::Flask => {
                    part(
                        Surface::Metal,
                        ObjectKind::WaterBottle,
                        &[
                            (0., 0.003),
                            (0.9 * r, 0.),
                            (r, 0.016),
                            (r, h * 0.73),
                            (0.53 * r, h * 0.84),
                        ],
                    );
                    part(
                        Surface::Paint,
                        ObjectKind::WaterBottle,
                        &[
                            (0.53 * r, h * 0.84),
                            (0.58 * r, h * 0.86),
                            (0.58 * r, h),
                            (0., h),
                        ],
                    );
                }
                Piece::Vase => {
                    part(
                        Surface::Terracotta,
                        ObjectKind::Vase,
                        &[
                            (0., 0.003),
                            (0.62 * r, 0.),
                            (r, 0.39 * h),
                            (0.49 * r, h * 0.83),
                            (0.53 * r, h),
                            (0.43 * r, h),
                            (0.36 * r, h * 0.78),
                            (0., h * 0.73),
                        ],
                    );
                }
                Piece::Book => {
                    let part = |s| exterior::label(s, ObjectKind::Books.class_name(), self.seed);
                    let size = Vec3::new(1.15 * r, h, 1.56 * r);
                    let at = |y| tf * Transform::from_xyz(0., y, 0.);
                    a.part(Surface::Paint, &part(Surface::Paint)).cuboid(
                        size - Vec3::new(0.008, 0.004, 0.008),
                        0.,
                        at((h - 0.004) * 0.5),
                    );
                    a.part(Surface::FabricAlt, &part(Surface::FabricAlt))
                        .cuboid(Vec3::new(size.x, 0.004, size.z), 0., at(h - 0.002));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
