//! A shared incisal curve, with an individual contact sector for each
//! crown. A tilted tooth must never pass through the one beside it.
use super::*;

pub(super) struct Smile {
    rise: f32,
    wear: f32,
    spacing: f32,
    gap_m: f32,
    slant: f32,
}
impl Smile {
    pub(super) fn new(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"Incisor1"));
        Self {
            rise: r.random_range(0.00028..0.00118),
            wear: r.random(),
            spacing: r.random_range(0.001..0.022),
            // Only a minority of wearers have visible space between the
            // upper central incisors. Other proximal contacts stay close.
            gap_m: if r.random_bool(0.13) {
                r.random_range(0.00034..0.0015)
            } else {
                0.
            },
            slant: r.random_range(-0.00013..0.00013),
        }
    }

    pub(super) fn sector(
        &self,
        arch: &Arch,
        index: usize,
        mid: f32,
        delta: f32,
        crown: &Crown,
    ) -> Sector {
        let upper = arch.up > 0.;
        let side = mid.signum();
        let between = if upper && index == 0 {
            0.5 * self.gap_m / arch.radius
        } else {
            0.
        };
        let rise = if upper {
            [
                0.,
                self.rise,
                self.rise * 0.41 - 0.00019,
                0.00055 + 0.56 * self.rise,
            ][index]
        } else {
            [
                0.,
                0.19 * self.rise,
                0.06 * self.rise,
                0.00039 + 0.25 * self.rise,
            ][index]
        };
        Sector {
            mid: mid + side * 0.5 * between,
            half_width: (delta - between) * 0.5 * (1. - self.spacing),
            offset: rise + side * self.slant + 0.21 * crown.tilt,
            cusp: crown.cusp * (1.02 - 0.49 * self.wear),
            rounding: [0.056, 0.105, 0.142, 0.094][index] * (1. - 0.68 * self.wear),
        }
    }
}

pub(super) struct Sector {
    mid: f32,
    half_width: f32,
    offset: f32,
    cusp: f32,
    rounding: f32,
}

impl Sector {
    pub(super) fn tip(&self, arch: &Arch) -> Vec3 {
        arch.at(self.mid).0 + Vec3::Y * (self.offset * arch.up)
    }

    pub(super) fn point(
        &self,
        arch: &Arch,
        tooth: &Crown,
        row: usize,
        level: f32,
        [x, z]: [f32; 2],
    ) -> (Vec3, Vec3) {
        // Each vertex stays in its angular cell in normalised ellipse
        // space. Offset radially, not along a tangent to a neighbouring
        // tooth. The line of contact is widest just above the cutting edge.
        let width = [1. - self.rounding, 1., 0.966, 0.76][row];
        let across = if z > 0. {
            x * (1. + 0.08 * (1. - x.abs()))
        } else {
            x
        };
        let station = across * width;
        let shear = tooth.tilt * (2. * level - 0.68) / tooth.width;
        let angle = self.mid + self.half_width * (station + shear * (1. - station.abs()));
        let (s, c) = angle.sin_cos();
        let radial = Vec3::new(s, 0., -c * arch.depth);
        let tangent = Vec3::new(c, 0., s * arch.depth).normalize();
        let front = Vec3::Y.cross(tangent);
        let up = Vec3::Y * arch.up;
        let base = Vec3::new(0., arch.tip_y, arch.inset + arch.radius * arch.depth);
        let section = [0.34, 0.71, 1., 0.86][row];
        let half_depth = tooth.depth * 0.5 * section;
        let radius = arch.radius + half_depth * z / radial.length();
        let lift = tooth.height * level + (self.offset + self.cusp * x * x) * (1. - level);
        let p = base + radial * radius + up * lift;
        // Flatter labial faces roll into the interproximal contact.
        let slope = [-0.43, -0.12, 0., 0.26][row];
        let n = tangent * (x.powi(3) * (0.44 + 0.52 * x.abs().powi(4))) + front * z + up * slope;
        (p, n)
    }
}
