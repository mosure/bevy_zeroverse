//! One series of cuts shares a species, spread and degree of opening.
//! Individual stems vary in age, leaf placement and bend.
use super::*;
use crate::scene::procedural_indoor::geometry::patch::append_patch;

pub(super) struct Shoot {
    kind: Kind,
    size: f32,
    open: f32,
    petals: usize,
}

impl Shoot {
    pub fn new(kind: Kind, radius: f32, rise: f32, rng: &mut impl Rng) -> Self {
        Self {
            kind,
            size: radius.min(rise * 0.66) * rng.random_range(0.26..0.44),
            open: rng.random_range(0.15..0.85),
            petals: match kind {
                Kind::Tulips => 6,
                Kind::Daisies => rng.random_range(7..=12),
                _ => 0,
            },
        }
    }

    pub fn grow(
        &self,
        stems: &mut Geometry,
        tips: &mut Geometry,
        centres: &mut Geometry,
        [base, mid, end]: [Vec3; 3],
        rng: &mut impl Rng,
    ) {
        let axis = (end - mid).normalize();
        let turn = rng.random_range(0.0..TAU);
        let size = self.size * rng.random_range(0.80..1.06);
        let blade_count = match self.kind {
            Kind::Grasses => rng.random_range(6..=9),
            Kind::Eucalyptus => rng.random_range(4..=7),
            _ => rng.random_range(2..=4),
        };
        for j in 0..blade_count {
            let t = (j as f32 + rng.random_range(0.21..0.78)) / blade_count as f32;
            let angle = turn + j as f32 * 3.02 + rng.random_range(-0.24..0.24);
            let dir = Vec3::new(angle.cos(), 0., angle.sin());
            let w = dir.cross(Vec3::Y);
            let start = if t < 0.5 {
                base.lerp(mid, t * 2.)
            } else {
                mid.lerp(end, t * 2. - 1.)
            };
            match self.kind {
                Kind::Eucalyptus => {
                    // Opposite leaves with successively rotated pairs.
                    let (u, v) = (turn + (angle - turn) * 0.5).sin_cos();
                    let pair = Vec3::new(v, 0., u);
                    for sign in [-1., 1.] {
                        let span = size * (1.25 - 0.70 * t) * rng.random_range(0.74..1.22);
                        let point = pair * sign;
                        let dy = rng.random_range(0.24..0.68);
                        blade(
                            if j + 1 == blade_count { tips } else { stems },
                            start,
                            point * span + Vec3::Y * (dy * span),
                            point.cross(Vec3::Y) * (span * 0.44),
                            Vec3::Y * (0.13 * span),
                            0.79,
                        );
                    }
                }
                Kind::Grasses => {
                    // Some heads open like oats, others form a narrow spike.
                    // A pair of opposite glumes tapers towards the tip.
                    let len = (end - mid).length() * (1. - t * 0.48) * (0.29 + self.open * 0.23);
                    let spread = size.min(len) * (1. - 0.56 * t);
                    let (s, c) = (turn + j as f32 * 1.28).sin_cos();
                    let flat = Vec3::new(c, 0., s);
                    let d = (flat - axis * flat.dot(axis)).normalize();
                    for sign in [-1., 1.] {
                        let reach = spread * (0.19 + self.open * 0.53);
                        blade(
                            tips,
                            mid.lerp(end, t),
                            axis * (len * (0.90 + 0.09 * sign)) + d * (reach * sign),
                            axis.cross(d) * (spread * 0.14),
                            d * (spread * 0.08 * sign),
                            0.41,
                        );
                    }
                }
                Kind::Tulips | Kind::Daisies => {
                    let tulip = self.kind == Kind::Tulips;
                    let root = if tulip { base.lerp(mid, t) } else { start };
                    let (length, width, lift) = if tulip {
                        (1.28, 0.33, (mid.y - base.y) * rng.random_range(0.72..1.54))
                    } else {
                        (1.23, 0.27, size * rng.random_range(0.26..0.71))
                    };
                    blade(
                        stems,
                        root,
                        (dir * length + Vec3::Y * 0.07) * size + Vec3::Y * lift,
                        w * (size * width),
                        Vec3::Y * (size * 0.22),
                        0.52,
                    );
                }
            }
        }
        if self.petals == 0 {
            return;
        }
        // A broad disc of outer rays or a cupped bloom with two whorls.
        let bud = self.kind == Kind::Tulips;
        let x = axis.any_orthonormal_vector();
        let z = axis.cross(x);
        let open = (self.open + rng.random_range(-0.15..0.15)).clamp(0., 1.);
        if bud {
            stems.tapered_tube(
                &[end - axis * 0.0005, end + axis * (0.15 * size)],
                0.09 * size,
                0.17 * size,
                7,
            );
        } else {
            centres.tapered_tube(
                &[
                    end - axis * 0.0005,
                    end + axis * (0.21 * size),
                    end + axis * (0.30 * size),
                ],
                0.28 * size,
                0.16 * size,
                9,
            );
        }
        for j in 0..self.petals {
            let theta =
                turn + (j as f32 + rng.random_range(-0.055..0.055)) * TAU / self.petals as f32;
            let radial = x * theta.cos() + z * theta.sin();
            let (along, up, arch, width) = if bud {
                let outer = if j % 2 == 0 { 1. } else { 0.81 };
                (
                    outer * (0.21 + open * 0.36),
                    1.21,
                    outer * 0.27,
                    outer * 0.39,
                )
            } else {
                (0.98, 0.48 - open * 0.52, -0.08, 2.24 / self.petals as f32)
            };
            let scale = size * rng.random_range(0.87..1.03);
            let bend = if bud { radial } else { -axis };
            blade(
                tips,
                if bud {
                    end
                } else {
                    end + (radial * 0.08 + axis * 0.03) * size
                },
                (radial * along + axis * up) * scale,
                axis.cross(radial) * (scale * width),
                bend * (scale * arch),
                if bud { 0.86 } else { 1.04 },
            );
        }
    }
}

// Give broad petals and round leaves distinct shoulders at the tip.
// Narrow blades and glumes share a point and use eight triangles each.
fn blade(g: &mut Geometry, root: Vec3, delta: Vec3, side: Vec3, bend: Vec3, tip_width: f32) {
    let fold = delta.cross(side).normalize() * (0.23 * side.length());
    let a = root + delta * 0.38 + bend;
    let b = root + delta * 0.78 + bend * 0.66;
    if tip_width > 0.70 {
        let shoulder = root + delta * 0.94 + bend * 0.29;
        let lip = side * (tip_width * 0.56);
        append_patch(
            g,
            [
                root,
                a - side,
                a + fold,
                a + side,
                b - side * tip_width,
                b + fold * 0.8,
                b + side * tip_width,
                shoulder - lip,
                root + delta,
                shoulder + lip,
            ],
            [
                [0.5, 0.],
                [0., 0.38],
                [0.5, 0.38],
                [1., 0.38],
                [0., 0.78],
                [0.5, 0.78],
                [1., 0.78],
                [0.22, 0.94],
                [0.5, 1.],
                [0.78, 0.94],
            ],
            &[
                0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2, 2, 5, 6, 2, 6, 3, 4, 7, 8, 4, 8, 5, 5, 8, 9, 5,
                9, 6,
            ],
        );
        return;
    }
    append_patch(
        g,
        [
            root,
            a - side,
            a + fold,
            a + side,
            b - side * tip_width,
            b + fold * 0.8,
            b + side * tip_width,
            root + delta,
        ],
        [
            [0.5, 0.],
            [0., 0.38],
            [0.5, 0.38],
            [1., 0.38],
            [0., 0.78],
            [0.5, 0.78],
            [1., 0.78],
            [0.5, 1.],
        ],
        &[
            0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2, 2, 5, 6, 2, 6, 3, 4, 7, 5, 5, 7, 6,
        ],
    );
}
