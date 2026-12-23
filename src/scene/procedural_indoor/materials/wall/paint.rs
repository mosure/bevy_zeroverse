//! Paint placement in the local frame of a plaster face. The room supplies
//! the datum, the wall supplies the actual extent, sills and uninterrupted
//! piers. No furnishing, person or camera is needed to make the choice.
use crate::scene::procedural_indoor::{
    envelope::{courtyard::frontage::Arch, polygon, EnvelopeWall},
    layout::{stream, IndoorManifest},
};
use bevy::math::{Vec2, Vec3Swizzles};
use rand::Rng;

#[derive(Clone, Copy)]
pub(crate) enum Field {
    Whole,
    Dado(f32),
    Upper(f32),
    Stripe(Vec2),
    Bay(Vec2),
    Arch(Arch),
}

const VERSION: u32 = 565;

fn style(seed: u64) -> u32 {
    stream(seed, u64::from_le_bytes(*b"PaintCut")).random_range(0..100)
}

pub(super) fn divided(scene: &IndoorManifest) -> bool {
    scene.generator_version >= VERSION && style(scene.seed) < 60
}

struct Plaster<'a> {
    wall: &'a EnvelopeWall,
    half: f32,
    bottom: f32,
    top: f32,
}

impl Plaster<'_> {
    // Only count stock below the lower end of a sloping ceiling. Both
    // colours must survive the holes even without the extra gable triangle.
    fn area(&self, left: f32, right: f32, bottom: f32, top: f32) -> f32 {
        let origin = Vec2::new(left, bottom);
        let end = Vec2::new(right, top);
        let missing = self
            .wall
            .aperture_bounds()
            .map(|(a, b)| {
                (b.min(end) - a.max(origin))
                    .max(Vec2::ZERO)
                    .element_product()
            })
            .sum::<f32>();
        ((end - origin).element_product() - missing).max(0.)
    }

    fn useful(&self, field: Field) -> bool {
        let (l, r, b, t) = (-self.half, self.half, self.bottom, self.top);
        let area = self.area(l, r, b, t);
        let ink = match field {
            Field::Dado(y) => self.area(l, r, b, y),
            Field::Upper(y) => self.area(l, r, y, t),
            Field::Stripe(band) => self.area(l, r, band.x, band.y),
            Field::Bay(span) => self.area(span.x, span.y, b, t),
            // Arches fit entirely in opaque plaster.
            Field::Arch(arch) => arch
                .chords()
                .map(|(a, c)| (c.x - a.x) * ((a.y + c.y) * 0.5 - b))
                .sum(),
            Field::Whole => return true,
        };
        ink.min(area - ink) >= 0.95_f32.max(area * 0.105)
    }

    fn horizontal(&self, seed: u64, style: u32) -> Field {
        let mut r = stream(seed, u64::from_le_bytes(*b"WashLine"));
        let depth = self.top - self.bottom;
        let align = |y: f32, tolerance: f32| {
            self.wall
                .aperture_bounds()
                .flat_map(|(a, b)| [a.y, b.y])
                .filter(|v| {
                    (v - y).abs() <= tolerance && *v > self.bottom + 0.36 && *v < self.top - 0.36
                })
                .min_by(|a, b| (a - y).abs().total_cmp(&(b - y).abs()))
                .unwrap_or(y)
        };
        let tolerance = if r.random_bool(0.54) { 0.24 } else { 0.06 };
        if style < 17 && self.bottom < 0.48 {
            let y = r.random_range(0.79_f32..1.48).min(self.top - 0.55);
            Field::Dado(align(y, tolerance))
        } else if style < 29 || depth < 1.90 {
            let y = r
                .random_range(1.51_f32..2.46)
                .clamp(self.bottom + 0.46, self.top - 0.49);
            let y = align(y, tolerance);
            if r.random_bool(0.58) {
                Field::Upper(y)
            } else {
                Field::Dado(y)
            }
        } else {
            let y = r
                .random_range(0.83_f32..1.55)
                .clamp(self.bottom + 0.33, self.top - 1.15);
            let lo = align(y, 0.10);
            let hi = align((lo + r.random_range(0.46..1.19)).min(self.top - 0.32), 0.11);
            Field::Stripe(Vec2::new(lo, hi))
        }
    }

    fn vertical(&self, scene: &IndoorManifest, [a, b]: [Vec2; 2], arch: bool) -> Option<Field> {
        if self.half < 1.32 {
            return None;
        }
        let mut r = stream(
            scene.seed,
            u64::from_le_bytes(*b"PaintBay") ^ self.wall.edge as u64,
        );
        let mut jambs: Vec<_> = self
            .wall
            .aperture_bounds()
            .filter(|(_, b)| b.y > self.bottom)
            .map(|(a, b)| Vec2::new(a.x, b.x))
            .collect();
        // A structural T junction makes two different rooms out of one
        // exterior wall. Never spread a painted arch across both rooms.
        let along = (b - a).normalize();
        let centre = (a + b) * 0.5;
        if let Some(program) = &scene.program {
            for p in &program.partitions {
                let margin = p.thickness * 0.5 + 0.06;
                for end in [p.start, p.end] {
                    let point = p.position(end, 0.).xz();
                    if polygon::point_segment(point, a, b) <= margin {
                        let x = (point - centre).dot(along);
                        jambs.push(Vec2::new(x - margin, x + margin));
                    }
                }
            }
        }
        jambs.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        let span = polygon::widest_clear_span(Vec2::new(-self.half, self.half), &jambs);
        let width = span.y - span.x;
        if arch && width > 1.94 && self.top - self.bottom > 2.05 {
            // Keep the crown below the lowest ceiling and clear the jambs.
            let w = (width * r.random_range(0.45..0.87)).clamp(1.32, 4.65);
            let l = span.x + (width - w) * r.random_range(0.16..0.84);
            let head = r
                .random_range(2.05_f32..3.38)
                .clamp(self.bottom + 1.75, self.top - 0.22);
            let rise = (w * r.random_range(0.24..0.50)).min((head - self.bottom) * 0.55);
            return Some(Field::Arch(Arch {
                span: Vec2::new(l, l + w),
                head,
                rise,
            }));
        }
        // A colour return can stop at a corner. Otherwise paint a bay or
        // frame a group of windows, ending on the adjacent piers.
        let width = 2. * self.half * r.random_range(0.23..0.64);
        let left = match r.random_range(0..5) {
            0 => -self.half,
            1 => self.half - width,
            _ => -self.half + (2. * self.half - width) * r.random_range(0.20..0.80),
        };
        let snap = |mut x: f32, low: bool| {
            for j in &jambs {
                if x > j.x - 0.14 && x < j.y + 0.14 {
                    x = if low { j.x } else { j.y };
                }
            }
            if x.abs() > self.half - 0.32 {
                self.half * x.signum()
            } else {
                x
            }
        };
        Some(Field::Bay(Vec2::new(
            snap(left, true),
            snap(left + width, false),
        )))
    }
}

impl Field {
    /// Called only for a selected primary wall after giving murals priority.
    pub(crate) fn for_wall(scene: &IndoorManifest, edge: usize) -> Self {
        if !divided(scene) {
            return Self::Whole;
        }
        let Some(e) = &scene.envelope else {
            return Self::Whole;
        };
        let Some(wall) = e.walls.iter().find(|w| w.edge == edge) else {
            return Self::Whole;
        };
        let a = e.footprint[edge];
        let b = e.footprint[(edge + 1) % e.footprint.len()];
        let left = e.ceiling_height(scene.room_size, a);
        let right = e.ceiling_height(scene.room_size, b);
        let face = Plaster {
            wall,
            half: a.distance(b) * 0.5,
            bottom: wall.lining.map_or(0., |l| l.installed_height(left, right)),
            top: left.min(right),
        };
        if face.top - face.bottom < 1.25 || face.half < 0.68 {
            return Self::Whole;
        }
        let choice = style(scene.seed);
        if choice >= 39 {
            if let Some(field) = face
                .vertical(scene, [a, b], choice >= 49)
                .filter(|f| face.useful(*f))
            {
                return field;
            }
        }
        let band = face.horizontal(scene.seed, choice % 39);
        if face.useful(band) {
            band
        } else {
            Self::Whole
        }
    }
}
