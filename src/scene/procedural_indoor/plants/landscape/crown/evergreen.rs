//! Layered evergreen foliage. Each woody limb bears paired sprays from near
//! its collar to its tip. The open cut between successive tips is geometry.
use super::*;

impl Crown<'_> {
    pub(super) fn evergreen_bough(&mut self, base: Vec3, elbow: Vec3, end: Vec3, r: &mut impl Rng) {
        let horizontal = (end - base).xz();
        let span = horizontal.length();
        if span < 0.035 {
            return;
        }
        let along = horizontal.normalize_or(Vec2::X).extend(0.).xzy();
        let side = along.cross(Vec3::Y);
        let pairs = (span / r.random_range(0.13..0.20)).round().clamp(3., 8.) as usize;
        let stock = usize::from(r.random_bool(0.16));
        let low = self.tree.root.y + self.tree.height * self.tree.clear_stem;
        let high = self.tree.root.y + 0.975 * self.tree.height;
        let droop = if self.tree.seed & 1 == 0 { 0.54 } else { 0.22 };
        for i in 0..pairs {
            for sign in [-1., 1.] {
                let u = (i as f32 + r.random_range(0.15..0.85)) / pairs as f32;
                let start = if u < 0.5 {
                    base.lerp(elbow, 2. * u)
                } else {
                    elbow.lerp(end, 2. * u - 1.)
                };
                let reach = span * (0.56 - 0.36 * u) * r.random_range(0.85..1.10);
                let tip = start
                    + (along * r.random_range(0.36..0.70) + side * sign) * reach
                    + Vec3::Y * ((r.random_range(-0.24..0.35) - droop) * reach);
                let width = reach * r.random_range(0.24..0.41);
                let tip = tip.with_y(tip.y.clamp(low + width, high));
                self.needle_spray(start, tip, width, sign * r.random_range(-0.74..0.86), stock);
                // Foliage hangs below older wood; some younger shoots turn
                // upwards. A single horizontal fan disappears at eye level.
                let junction = start.lerp(tip, r.random_range(0.27..0.62));
                let pitch = if r.random_bool(0.30) {
                    r.random_range(0.49..0.91)
                } else {
                    -r.random_range(0.64..1.23)
                };
                let end = junction
                    + (along * r.random_range(0.27..0.65) + side * (0.30 * sign) + Vec3::Y * pitch)
                        * reach;
                self.needle_spray(
                    junction,
                    end.with_y(end.y.clamp(low + 0.57 * width, high)),
                    0.69 * width,
                    sign * r.random_range(0.25..1.2),
                    stock,
                );
            }
        }
    }

    pub(super) fn needle_spray(
        &mut self,
        base: Vec3,
        tip: Vec3,
        width: f32,
        roll: f32,
        stock: usize,
    ) {
        let direction = (tip - base).normalize();
        let side = Quat::from_axis_angle(direction, roll)
            * direction
                .cross(Vec3::Y)
                .try_normalize()
                .unwrap_or_else(|| direction.any_orthonormal_vector());
        let up = side.cross(direction);
        if width >= 0.05 {
            // Overlapping scales have a continuous core with deep notches on
            // either edge. Fold the two banks around the live central twig.
            let mut p = [base; 17];
            let mut uv = [[0.5, 0.]; 17];
            for (i, (t, fullness)) in [
                (0.25, 1.),
                (0.32, 0.34),
                (0.53, 0.78),
                (0.60, 0.23),
                (0.79, 0.49),
            ]
            .into_iter()
            .enumerate()
            {
                let rib = base.lerp(tip, t) + up * (0.65 * width * t * (1. - t));
                let spread = width * fullness;
                let k = 1 + i * 3;
                p[k] = rib;
                p[k + 1] = rib + (side - up * 0.42) * spread;
                p[k + 2] = rib - (side + up * 0.49) * spread;
                uv[k] = [0.5, t];
                uv[k + 1] = [0.5 + 0.5 * fullness, t];
                uv[k + 2] = [0.5 - 0.5 * fullness, t];
            }
            p[16] = tip;
            uv[16] = [0.5, 1.];
            append_leaf_patch(
                &mut self.foliage[stock],
                p,
                uv,
                &[
                    0, 2, 1, 0, 1, 3, 1, 2, 4, 2, 5, 4, 1, 4, 3, 3, 4, 6, 4, 5, 7, 5, 8, 7, 4, 7,
                    6, 6, 7, 9, 7, 8, 10, 8, 11, 10, 7, 10, 9, 9, 10, 12, 10, 11, 13, 11, 14, 13,
                    10, 13, 12, 12, 13, 15, 13, 14, 16, 13, 16, 15,
                ],
            );
            return;
        }
        let mut points = [base; 13];
        let mut uv = [[0.5, 0.]; 13];
        for i in 0..5 {
            let t = i as f32 * 0.25;
            points[i] = base.lerp(tip, t) + up * (0.5 * width * t * (1. - t));
            uv[i] = [0.5, t];
        }
        for i in 0..4 {
            let t = i as f32 * 0.25;
            let spread = width * (1. - 0.78 * t);
            for (j, sign) in [-1., 1.].into_iter().enumerate() {
                let k = 5 + 2 * i + j;
                let at = t + 0.245 + 0.07 * (0.75 - t) * sign;
                points[k] = base.lerp(tip, at) + side * (sign * spread) - up * (0.20 * spread);
                uv[k] = [0.5 + 0.5 * sign, at];
            }
        }
        append_leaf_patch(
            &mut self.foliage[stock],
            points,
            uv,
            &[
                0, 6, 1, 0, 1, 5, 1, 8, 2, 1, 2, 7, 2, 10, 3, 2, 3, 9, 3, 12, 4, 3, 4, 11,
            ],
        );
    }
}
