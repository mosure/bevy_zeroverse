//! A partial sunshade projecting into the sky opening. Carry each blade
//! on outriggers anchored on a real gallery. Keep joints above the soffit,
//! approaches clear at grade and open sky between the blades.
use super::*;
use crate::scene::procedural_indoor::materials::exterior;

#[cfg(test)]
mod tests;

const SEAT: f32 = 0.005;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Rows {
    first: f32,
    step: f32,
    count: usize,
}

impl Rows {
    fn centers(self) -> impl Iterator<Item = f32> {
        (0..self.count).map(move |i| self.first + self.step * i as f32)
    }

    /// Measure the clipped union. At low sun angles the cast shadows of
    /// adjacent blades can merge, even though the blades themselves cannot.
    fn shaded(self, offset: f32, width: f32, limits: Vec2) -> f32 {
        let mut cursor = limits.x;
        let mut shade = 0.;
        for c in self.centers() {
            let start = (c + offset - width * 0.5).max(cursor);
            let end = (c + offset + width * 0.5).min(limits.y);
            shade += (end - start).max(0.);
            cursor = cursor.max(end);
        }
        shade
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Louvers {
    origin: Vec3,
    along: Vec2,
    width: f32,
    back: f32,
    reach: f32,
    arms: Rows,
    arm_width: f32,
    rise: f32,
    blades: Rows,
    chord: f32,
    gauge: f32,
    tilt: f32,
    timber: bool,
    stock: u64,
}

impl Louvers {
    pub(super) fn sample(scene: &IndoorManifest) -> Option<Self> {
        let roof = scene.envelope.as_ref()?.courtyard?;
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"SunStrip"));
        if !r.random_bool(0.39) {
            return None;
        }
        let depths = roof.walk_depths(scene.room_size);
        let corners = corners(roof.min, roof.max);
        for idx in installation_order(&mut r) {
            let side = corners[(idx + 1) % 4] - corners[idx];
            let span = side.length();
            if depths[idx] < 1.05 || span < 3.25 {
                continue;
            }
            let along = side / span;
            let inward = along.perp();
            let mut shape = stream(scene.seed, u64::from_le_bytes(*b"Outrig0A") + idx as u64);
            let width = (span - 0.34) * shape.random_range(0.58..1.0);
            let width = width.clamp(2.58, 10.60);
            let offset = shape.random_range(0.11..span - width - 0.11);
            let at = corners[idx] + along * (offset + width * 0.5);
            let reach = ((roof.max - roof.min).dot(inward.abs()) * shape.random_range(0.24..0.44))
                .clamp(1.08, shape.random_range(1.78..2.64))
                .min(depths[idx] * 1.05);
            let back = (reach * shape.random_range(0.35..0.65)).min(depths[idx] - 0.20);
            let lo = at - along * (width * 0.5) - inward * back;
            let hi = at + along * (width * 0.5) + inward * reach;
            let y = scene.room_size.y + roof.slab_m;
            if scene.objects.iter().any(|o| {
                if o.neighbor || o.position.y + o.size.y < y - 0.12 {
                    return false;
                }
                let (min, max) = o.bounds();
                max.y >= y - 0.12
                    && max.xz().cmpge(lo.min(hi) - 0.12).all()
                    && min.xz().cmple(lo.max(hi) + 0.12).all()
            }) {
                continue;
            }
            let timber = shape.random_bool(0.52);
            let end = shape.random_range(0.12..0.31);
            let bays = ((width - 2. * end) / shape.random_range(1.34..2.05)).ceil() as usize;
            let count = (reach / shape.random_range(0.28..0.46))
                .round()
                .clamp(3., 8.) as usize;
            let pitch = reach / count as f32;
            let gauge = if timber {
                shape.random_range(0.038..0.064)
            } else {
                shape.random_range(0.022..0.038)
            };
            let tilt = if timber && shape.random_bool(0.65) {
                0.
            } else {
                shape.random_range(0.12..0.79) * if shape.random_bool(0.5) { 1. } else { -1. }
            };
            return Some(Self {
                origin: Vec3::new(at.x, y, at.y),
                along,
                width,
                back,
                reach,
                arms: Rows {
                    first: end - width * 0.5,
                    step: (width - 2. * end) / bays as f32,
                    count: bays + 1,
                },
                arm_width: shape.random_range(0.065..0.125),
                rise: reach * shape.random_range(0.066..0.098) + 0.024,
                blades: Rows {
                    first: pitch * 0.5,
                    step: pitch,
                    count,
                },
                chord: pitch * shape.random_range(0.42..0.66),
                gauge,
                tilt,
                timber,
                stock: shape.random(),
            });
        }
        None
    }

    pub(crate) fn blade_count(self) -> usize {
        self.blades.count
    }

    fn center_height(self) -> f32 {
        self.rise + 0.5 * (self.tilt.sin().abs() * self.chord + self.tilt.cos() * self.gauge) - SEAT
    }

    pub(super) fn build(self, a: &mut Assembly) {
        let rotation = Quat::from_rotation_y(-self.along.y.atan2(self.along.x));
        let arm = Vec3::new(self.arm_width, self.rise + SEAT, self.reach + self.back);
        let label = |m| exterior::label(m, "other_structure", self.stock);
        let steel = a.part(Surface::Metal, &label(Surface::Metal));
        for x in self.arms.centers() {
            let offset = Vec3::new(x, (self.rise - SEAT) * 0.5, (self.reach - self.back) * 0.5);
            steel.cuboid(
                arm,
                0.,
                Transform::from_translation(self.origin + rotation * offset)
                    .with_rotation(rotation),
            );
        }
        let finish = if self.timber {
            Surface::WoodEdge
        } else {
            Surface::Metal
        };
        let blades = a.part(finish, &label(finish));
        let slat = Vec3::new(self.width, self.gauge, self.chord);
        for z in self.blades.centers() {
            let anchor = self.origin + rotation * Vec3::new(0., self.center_height(), z);
            blades.cuboid(
                slat,
                0.,
                Transform::from_translation(anchor)
                    .with_rotation(rotation * Quat::from_rotation_x(self.tilt)),
            );
        }
    }

    /// The exposure meter uses the projected cross section of each strip
    /// and its centre height at the short ends. Clip to the lit aperture,
    /// subtracting intersections between the two perpendicular families.
    /// The renderer and camera coverage use the actual closed meshes.
    pub(super) fn shadow_area(self, slope: Vec2, lo: Vec2, hi: Vec2) -> f32 {
        if hi.cmple(lo).any() {
            return 0.;
        }
        let local = |p: Vec2| Vec2::new(self.along.dot(p), self.along.perp().dot(p));
        let s = local(slope);
        let origin = self.origin.xz() - slope * (self.origin.y - 0.75);
        let a = local(lo - origin);
        let b = local(hi - origin);
        let x = Vec2::new(a.x.min(b.x), a.x.max(b.x));
        let z = Vec2::new(a.y.min(b.y), a.y.max(b.y));
        let clip = |a: Vec2, b: Vec2| Vec2::new(a.x.max(b.x), a.y.min(b.y));
        let length = |p: Vec2| (p.y - p.x).max(0.);
        let arm = -s * ((self.rise - SEAT) * 0.5);
        let blade = -s * self.center_height();
        let ax = clip(x, Vec2::new(-0.5, 0.5) * self.width + blade.x);
        let az = clip(z, Vec2::new(-self.back, self.reach) + arm.y);
        let (sin, cos) = self.tilt.sin_cos();
        let blades = |bounds| {
            self.blades.shaded(
                blade.y,
                (cos + s.y * sin).abs() * self.chord + (sin - s.y * cos).abs() * self.gauge,
                bounds,
            )
        };
        let arms = |bounds| {
            self.arms.shaded(
                arm.x,
                self.arm_width + s.x.abs() * (self.rise + SEAT),
                bounds,
            )
        };
        length(ax) * blades(z) + length(az) * arms(x) - blades(az) * arms(ax)
    }
}
