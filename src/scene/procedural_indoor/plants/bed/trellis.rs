//! A climbing row behind the lower specimen plants. Train the woody stems
//! against actual rails, rooting both the standards and the plants at grade.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION, materials::exterior,
};

#[derive(serde::Serialize)]
pub(super) struct Trellis {
    stock: Surface,
    center_z: f32,
    half_span: f32,
    post: f32,
    top: f32,
    bays: usize,
    slats: usize,
    slat_height: f32,
    spacing: f32,
    blade: f32,
    bloom: Option<usize>,
    seed: u64,
}

impl Trellis {
    pub(super) fn sample(
        o: &IndoorObject,
        version: u32,
        g: &Ground,
        stock: Collection,
    ) -> Option<Self> {
        if version < OPEN_EDGE_VERSION
            || !Collection::is_border(o.variant)
            || o.size.y < 1.45
            || g.radii_m.x < 0.8
            || g.radii_m.y < 0.30
        {
            return None;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"YardVine"));
        if !r.random_bool(if stock == Collection::DryGarden {
            0.23
        } else {
            0.56
        }) {
            return None;
        }
        let top = o.size.y * r.random_range(0.84..0.99);
        let half_span = g.radii_m.x * r.random_range(0.68..0.80);
        let center_z = g.radii_m.y * r.random_range(0.48..0.61);
        let metal = r.random_bool(0.41);
        let post = if metal {
            r.random_range(0.028..0.049)
        } else {
            r.random_range(0.049..0.077)
        };
        let bay = r.random_range(1.13..2.18);
        let bays = ((2. * half_span / bay).ceil() as usize).clamp(1, 3);
        let pitch = r.random_range(0.16..0.36);
        let slats = (((top - g.edge_height_m) / pitch).round() as usize).clamp(3, 10);
        let slat_height = if metal {
            r.random_range(0.012..0.044)
        } else {
            r.random_range(0.030..0.078)
        };
        Some(Self {
            stock: if metal {
                Surface::Metal
            } else {
                Surface::WoodEdge
            },
            center_z,
            half_span,
            top,
            bays,
            post,
            slats,
            slat_height,
            spacing: r.random_range(0.22..0.48),
            blade: if stock == Collection::Tropical {
                r.random_range(0.105..0.158)
            } else {
                r.random_range(0.070..0.127)
            },
            bloom: r
                .random_bool(0.57)
                .then(|| exterior::petal_slot(o.seed.rotate_left(17))),
            seed: r.random(),
        })
    }

    pub(super) fn front(&self) -> f32 {
        self.center_z - self.post * 0.5 - 0.030
    }

    pub(super) fn sight_box(&self, base: f32, size: Vec3) -> (Vec3, Vec3) {
        let depth = self.blade * 1.12 + 0.058;
        let hi = (self.center_z + depth).min(0.5 * size.z);
        let lo = self.center_z - depth;
        let span = (self.half_span + depth).min(0.5 * size.x);
        (
            Vec3::new(0., (base + self.top) * 0.5, (hi + lo) * 0.5),
            Vec3::new(span, (self.top - base) * 0.5, (hi - lo) * 0.5),
        )
    }

    pub(super) fn build(&self, a: &mut Assembly, g: &Ground) {
        let label = exterior::label(self.stock, "other_prop", self.seed);
        let width = 2. * self.half_span / self.bays as f32;
        let pigment = self.bloom.map(|i| format!("other_prop#finish{i}"));
        for i in 0..=self.bays {
            let x = width * i as f32 - self.half_span;
            let base = g.at(Vec2::new(x, self.center_z)).height_m - 0.035;
            a.box_part(
                self.stock,
                &label,
                Vec3::new(x, 0.5 * (base + self.top), self.center_z),
                Vec3::new(self.post, self.top - base, self.post),
                0.,
            );
            if i == 0 {
                continue;
            }
            let bottom = g.edge_height_m + 0.13;
            let step = (self.top - bottom - 0.080) / (self.slats - 1) as f32;
            for j in 0..self.slats {
                let y = bottom + j as f32 * step;
                a.box_part(
                    self.stock,
                    &label,
                    Vec3::new(x - width * 0.5, y, self.center_z),
                    Vec3::new(
                        width - self.post + 0.003,
                        self.slat_height.min(step * 0.58),
                        self.post * 0.60,
                    ),
                    0.,
                );
            }
            let runs = ((width / self.spacing).round() as usize).clamp(2, 5);
            for k in 0..runs {
                let pitch = (width - self.post) / runs as f32;
                let mid = x - self.post * 0.5 - pitch * (k as f32 + 0.5);
                let slot = i * 8 + k;
                self.train(a, g, mid, pitch, slot, pigment.as_deref());
            }
        }
    }

    fn train(
        &self,
        a: &mut Assembly,
        g: &Ground,
        x: f32,
        pitch: f32,
        slot: usize,
        pigment: Option<&str>,
    ) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"Climbing") + slot as u64);
        // Root and produce the leaves on the same side of the bars. A few
        // shoots turn to the back, so the silhouette works from both walks.
        let sign = if r.random_bool(0.71) { -1. } else { 1. };
        let phase = r.random_range(-PI..PI);
        let wind = r.random_range(2.8..7.6);
        let wander = pitch * r.random_range(0.12..0.36);
        let z = self.center_z + sign * (self.post * 0.30 + 0.007);
        let root_x = x + wander * phase.sin();
        let base = g.at(Vec2::new(root_x, z)).height_m - 0.012;
        let height = (self.top - base - 0.065) * r.random_range(0.54..1.);
        let nodes = ((height / r.random_range(0.073..0.127)).round() as usize).clamp(6, 16);
        let mut path = [Vec3::ZERO; 17];
        for (i, point) in path[..=nodes].iter_mut().enumerate() {
            let t = i as f32 / nodes as f32;
            let drift = wander * (phase + wind * t).sin();
            *point = Vec3::new(
                x + drift,
                base + height * t,
                z + sign * 0.012 * (TAU * t).sin().abs(),
            );
        }
        a.part(Surface::Bark, "other_prop")
            .tapered_tube(&path[..=nodes], 0.009, 0.003, 5);
        for (i, &at) in path[1..=nodes].iter().enumerate() {
            let hand = if (i + slot).is_multiple_of(2) {
                1.
            } else {
                -1.
            };
            let inclination = if i == 0 {
                0.11
            } else {
                r.random_range(-0.58..0.22)
            };
            for side in [hand, -hand] {
                if side != hand && r.random_bool(0.33) {
                    continue;
                }
                let angle = r.random_range(0.24..1.21_f32);
                let dir =
                    Vec3::new(side * angle.cos(), inclination, sign * angle.sin()).normalize();
                // Shorten leaves near the back lip of particularly slim troughs.
                let room = (g.radii_m.y - at.z * sign + 0.014).min(g.radii_m.x - at.x.abs());
                let length = (self.blade * r.random_range(0.63..1.09))
                    .min(room)
                    .min(0.156);
                let end = dir * length;
                let mid = at + end * 0.54;
                let width = dir.cross(Vec3::Y).normalize() * length * r.random_range(0.25..0.48);
                let fold = Vec3::Y * length * r.random_range(0.05..0.19);
                let surface = if r.random_bool(0.38) {
                    Surface::LeafLight
                } else {
                    Surface::Leaf
                };
                leaf::append_strip::<5, 12>(
                    a.part(surface, "other_prop"),
                    [at, mid - width, mid + fold, mid + width, at + end],
                    [[0.5, 0.], [0., 0.54], [0.5, 0.54], [1., 0.54], [0.5, 1.]],
                );
            }
            if let Some(label) = pigment.filter(|_| i * 2 >= nodes && r.random_bool(0.40)) {
                let radius = r.random_range(0.019..0.047);
                let axis = Vec3::new(hand * 0.24, 0.46, sign).normalize();
                let tangent = axis.cross(Vec3::Y).normalize();
                let up = tangent.cross(axis);
                let tip = at + axis * 0.052;
                a.part(Surface::LeafLight, "other_prop")
                    .tube(&[at, tip], 0.002, 4);
                let mesh = a.part(Surface::LeafLight, label);
                for j in 0..5 {
                    let (s, c) = (phase + j as f32 * TAU / 5.).sin_cos();
                    let radial = (tangent * c + up * s) * radius;
                    let w = radial.cross(axis) * 0.44;
                    let mid = tip + radial * 0.65 + axis * (radius * 0.25);
                    leaf::append_strip::<5, 12>(
                        mesh,
                        [
                            tip,
                            mid - w,
                            mid - axis * 0.004,
                            mid + w,
                            tip + radial + axis * (radius * 0.21),
                        ],
                        [[0.5, 0.], [0., 0.62], [0.5, 0.62], [1., 0.62], [0.5, 1.]],
                    );
                }
            }
        }
    }
}
