use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, objects::tables::bistro::Shade};

mod chair;
mod table;
#[cfg(test)]
mod tests;

/// Small parts viewed from behind the glazing need the highlight along
/// the main edge. Keep just the four corners of each inset ring.
fn plank(g: &mut Geometry, size: Vec3, round: f32, tf: Transform) {
    let [x, z] = (size.xz() * 0.5).to_array();
    g.profile_slab(
        &[
            Vec2::new(-x, -z),
            Vec2::new(x, -z),
            Vec2::new(x, z),
            Vec2::new(-x, z),
        ],
        size.y,
        round,
        tf,
    );
}

pub(super) struct Setting {
    top: Surface,
    pub(super) radius: f32,
    pub(super) height: f32,
    seat_stock: Surface,
    pub(super) seats: Vec<Seat>,
    pub(super) shade: Option<Shade>,
    stock: Option<(table::Table, chair::Chair)>,
}

pub(super) struct Seat {
    pub(super) center: Vec2,
    yaw: f32,
    width: f32,
    height: f32,
    back: f32,
}

impl Setting {
    /// Chairs are generated in circular order. Leave the broadest gap
    /// unguarded, including when it straddles the first and last chair.
    pub(super) fn entrance(&self) -> Vec2 {
        let mut widest = 0.;
        let mut direction = Vec2::ZERO;
        for (i, s) in self.seats.iter().enumerate() {
            let t = &self.seats[(i + 1) % self.seats.len()];
            let start = s.center.x.atan2(s.center.y);
            let gap = (t.center.x.atan2(t.center.y) - start).rem_euclid(TAU);
            if gap > widest {
                let mid = start + gap * 0.5;
                direction = Vec2::new(mid.sin(), mid.cos());
                widest = gap;
            }
        }
        direction
    }

    pub(super) fn sample(r: &mut impl Rng, p: &Parcel, version: u32) -> Self {
        let radius = r.random_range(0.34..0.56);
        let height = r.random_range(0.72..0.79);
        let count = r.random_range(2..=4);
        let first = r.random_range(0.0..TAU);
        let width = r.random_range(0.37..0.46);
        let seat_height = r.random_range(0.43..0.475);
        let back = r.random_range(0.76..0.89);
        let seats = (0..count)
            .map(|i| {
                let phase = first + i as f32 * TAU / count as f32 + r.random_range(-0.17..0.17);
                let center = Vec2::new(phase.sin(), phase.cos())
                    * (radius + width * 0.5 + r.random_range(0.12..0.24));
                Seat {
                    center,
                    yaw: phase + PI + r.random_range(-0.15..0.15),
                    width,
                    height: seat_height,
                    back,
                }
            })
            .collect();
        let max_shade = (p.size.min_element() * 0.5 - 0.08).min(1.64);
        let shade = (p.kind == 2 && max_shade >= 1.0 && r.random_bool(0.60)).then(|| {
            let radius = r.random_range(0.98..=max_shade);
            // Outdoor commercial frames have heavier posts. Sample hardware
            // independently so the dining plan and canvas stay unchanged.
            let mast = if version >= OPEN_EDGE_VERSION {
                let mut hardware = stream(p.seed, u64::from_le_bytes(*b"CafePost"));
                hardware.random_range(0.0355..0.040) + 0.026 * (radius - 0.98)
            } else {
                0.021
            };
            Shade {
                radius,
                mast,
                edge: r.random_range(2.10..2.34),
                rise: r.random_range(0.26..0.47),
                hem: r.random_range(0.024..0.118),
                ribs: [6, 8, 10][r.random_range(0..3)],
            }
        });
        Self {
            // Separate stock from the layout stream. Changing a chair or
            // the edge of a tabletop must not change the parcel or its approach.
            stock: (version >= OPEN_EDGE_VERSION).then(|| {
                let mut table = stream(p.seed, u64::from_le_bytes(*b"DeckBase"));
                let mut chair = stream(p.seed, u64::from_le_bytes(*b"DeckBack"));
                (
                    table::Table::sample(&mut table, first, count),
                    chair::Chair::sample(&mut chair),
                )
            }),
            top: [Surface::Metal, Surface::WoodEdge, Surface::Concrete][r.random_range(0..3)],
            radius,
            height,
            seats,
            seat_stock: if r.random_bool(0.52) {
                Surface::WoodEdge
            } else {
                Surface::Paint
            },
            shade,
        }
    }

    pub(super) fn clear_radius(&self) -> f32 {
        self.seats
            .iter()
            .map(|s| s.center.length() + s.width * 0.72 + 0.22)
            .fold(self.shade.as_ref().map_or(0., |s| s.radius), f32::max)
    }

    pub(super) fn build(&self, a: &mut Assembly, seed: u64, tf: Transform) {
        if let Some((table, chair)) = self.stock {
            table.build(a, self, seed, tf);
            for s in &self.seats {
                chair.build(a, s, self.seat_stock, seed, s.frame(tf));
            }
            if let Some(shade) = &self.shade {
                shade.build(a, tf, seed, self.height - table.thickness - 0.001);
            }
        } else {
            self.legacy(a, seed, tf);
        }
    }

    pub(super) fn measure(&self, out: &mut Vec<(&'static str, f32)>) {
        if let Some((table, chair)) = self.stock {
            table.measure(out);
            chair.measure(out, &self.seats[0]);
        }
    }

    fn legacy(&self, a: &mut Assembly, seed: u64, tf: Transform) {
        let part = |s, name| exterior::label(s, name, seed);
        let foot = self.radius * 0.56;
        // The socket continues into the pedestal, leaving room for the sleeve.
        let bore = self
            .shade
            .as_ref()
            .map_or(0., |s| (s.mast + 0.003).max(0.025));
        let shaft = (bore + 0.006).max(0.049);
        let pedestal = a.part(Surface::Metal, &part(Surface::Metal, "table"));
        pedestal.lathe(
            &[
                (foot, 0.),
                (foot, 0.026),
                (0.069, 0.076),
                (shaft, 0.11),
                (shaft, self.height - 0.055),
                (0.115, self.height - 0.033),
            ],
            16,
            tf,
        );
        let r = self.radius;
        let h = self.height;
        let stock = a.part(self.top, &part(self.top, "table"));
        stock.lathe(
            &[
                (bore, h - 0.033),
                (r - 0.008, h - 0.033),
                (r, h - 0.026),
                (r, h - 0.006),
                (r - 0.006, h),
                (bore, h),
                (bore, h - 0.033),
            ],
            24,
            tf,
        );
        for seat in &self.seats {
            seat.build(a, tf, seed, self.seat_stock);
        }
        if let Some(shade) = &self.shade {
            shade.build(a, tf, seed, self.height - 0.034);
        }
    }
}

impl Seat {
    fn frame(&self, tf: Transform) -> Transform {
        Transform::from_translation(tf.transform_point(self.center.extend(0.).xzy()))
            .with_rotation(tf.rotation * Quat::from_rotation_y(self.yaw))
    }

    fn build(&self, a: &mut Assembly, tf: Transform, seed: u64, stock: Surface) {
        let frame = self.frame(tf);
        let (w, h) = (self.width, self.height);
        let metal = a.part(
            Surface::Metal,
            &exterior::label(Surface::Metal, "chair", seed),
        );
        let leg = 0.014;
        for x in [-1_f32, 1.] {
            // Bent side frames support the seat and continue up its back.
            let side =
                |across: f32, y, z: f32| frame.transform_point(Vec3::new(x * across * w, y, z * w));
            metal.tube(
                &[
                    side(0.45, leg, 0.40),
                    side(0.37, h - 0.04, 0.33),
                    side(0.37, h - 0.04, -0.34),
                    side(0.44, leg, -0.43),
                ],
                leg,
                7,
            );
            metal.tube(
                &[
                    side(0.37, h - 0.04, -0.34),
                    side(0.38, self.back - 0.028, -0.49),
                ],
                leg,
                7,
            );
            for (across, depth) in [(0.45, 0.40), (0.44, -0.43)] {
                metal.lathe(
                    &[(0.017, 0.), (0.017, 0.020), (leg, 0.024)],
                    7,
                    Transform::from_translation(side(across, 0., depth)),
                );
            }
        }
        let boards = a.part(stock, &exterior::label(stock, "chair", seed));
        let pitch = 0.88 * w / 3.;
        for i in -1..=1 {
            let at = frame.transform_point(Vec3::new(0., h - 0.017, i as f32 * pitch));
            boards.cuboid(
                Vec3::new(w, 0.034, pitch - 0.009),
                0.006,
                Transform::from_translation(at).with_rotation(frame.rotation),
            );
        }
        let back = frame.transform_point(Vec3::new(0., self.back - 0.061, -0.49 * w));
        boards.cuboid(
            Vec3::new(w, 0.116, 0.028),
            0.009,
            Transform::from_translation(back)
                .with_rotation(frame.rotation * Quat::from_rotation_x(-0.15)),
        );
    }
}
