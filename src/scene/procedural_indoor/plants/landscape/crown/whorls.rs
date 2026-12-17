//! Conifer growth follows the length of the live crown. A young branch
//! near the top still has shoots of its own even when the branch is short.
use super::*;

impl Crown<'_> {
    pub(super) fn whorls(&mut self, phase: f32, leader: impl Fn(f32) -> Vec3, rng: &mut impl Rng) {
        let t = self.tree;
        let start = t.clear_stem;
        let step = rng.random_range(0.29..0.50);
        let levels = ((t.height * (0.925 - start) / step).round() as usize).clamp(7, 11);
        let taper = rng.random_range(0.64..1.22);
        let young = rng.random_range(0.235..0.335);
        let lift = rng.random_range(-0.018..0.053);
        let droop = rng.random_range(0.05..0.80);
        let spread = (0.925 - start) / (levels - 1) as f32;
        for row in 0..levels {
            let u = row as f32 / (levels - 1) as f32;
            let width = young + (0.78 - young) * (1. - u).powf(taper);
            let n = rng.random_range(4..=6);
            for i in 0..n {
                let angle = phase
                    + row as f32 * 2.40
                    + TAU * i as f32 / n as f32
                    + rng.random_range(-0.24..0.24);
                let level = (row as f32 + rng.random_range(-0.20..0.20)).max(0.);
                let y = start + level * spread;
                let from = leader(y);
                let rise = lift * (1. - u) + 0.033 * u + rng.random_range(-0.014..0.014);
                let tip = self.target(
                    angle,
                    width * rng.random_range(0.82..1.),
                    (y + rise).max(start + 0.025),
                );
                let bend = from.lerp(tip, 0.47) - Vec3::Y * (0.029 * t.height * (1. - u));
                let radius = 0.021 * from.distance(tip);
                self.wood
                    .tapered_tube(&[from, bend, tip], radius, radius * 0.16, 5);
                self.branchlets(from, bend, tip, droop * (1. - u), rng);
            }
        }
    }

    fn branchlets(&mut self, base: Vec3, bend: Vec3, tip: Vec3, sag: f32, rng: &mut impl Rng) {
        let axis = (tip - base).xz();
        let span = axis.length();
        let forward = axis.normalize_or(Vec2::X).extend(0.).xzy();
        let side = forward.cross(Vec3::Y);
        let pairs = (span / 0.16).round().clamp(3., 5.) as usize;
        let tint = usize::from(rng.random_bool(0.17));
        // A young shoot has a lower bound on its spread. Otherwise tapering
        // twice (branch, then shoot) leaves the top third almost bare.
        let flush = self.tree.radius * rng.random_range(0.080..0.129);
        for i in 0..pairs {
            for sign in [-1., 1.] {
                let u = (i as f32 + rng.random_range(0.16..0.84)) / pairs as f32;
                let from = if u < 0.5 {
                    base.lerp(bend, 2. * u)
                } else {
                    bend.lerp(tip, 2. * u - 1.)
                };
                let size = flush + span * (0.45 - 0.34 * u);
                let reach = size * rng.random_range(0.75..1.04);
                let width = size * rng.random_range(0.26..0.43);
                let delta = forward * rng.random_range(0.27..0.66)
                    + side * sign
                    + Vec3::Y * (rng.random_range(-0.29..0.42) - sag);
                let end = self.fan(
                    from,
                    from + delta * reach,
                    width,
                    sign * rng.random_range(-0.73..0.97),
                    tint,
                );
                // Cross the lateral spray with a hanging or ascending one.
                // Attach it to the real midrib, even at a boundary.
                let main = from.lerp(end, 0.40);
                let rise = if rng.random_bool(0.42) {
                    rng.random_range(0.64..1.12)
                } else {
                    -rng.random_range(0.68..1.25)
                };
                let end = main + (forward * 0.57 + side * sign * 0.27 + Vec3::Y * rise) * reach;
                self.fan(
                    main,
                    end,
                    0.84 * width,
                    sign * rng.random_range(0.17..1.35),
                    tint,
                );
            }
        }
    }

    /// Three slightly folded pairs of scales with a continuous rib. Reserve
    /// their full width inside the tree volume before fitting the sprig.
    fn fan(&mut self, start: Vec3, tip: Vec3, width: f32, roll: f32, tint: usize) -> Vec3 {
        let t = self.tree;
        let margin = (t.radius - (start - t.root).xz().length()).max(0.);
        let width = width
            .min(margin * 0.82)
            .min(t.height * 0.073)
            .min(0.84 * (t.root.y + t.height - start.y));
        let limit = t.radius - 1.15 * width;
        let horizontal = (tip - t.root).xz().clamp_length_max(limit);
        let height =
            (tip.y - t.root.y).clamp(t.clear_stem * t.height + width, t.height - 1.15 * width);
        let end = t.root + Vec3::new(horizontal.x, height, horizontal.y);
        let length = start.distance(end);
        if length < 0.002 || width < 0.001 {
            return start;
        }
        let width = width.min(0.58 * length);
        let dir = (end - start) / length;
        let across = Quat::from_axis_angle(dir, roll)
            * dir
                .cross(Vec3::Y)
                .try_normalize()
                .unwrap_or_else(|| dir.any_orthonormal_vector());
        let normal = across.cross(dir);
        let mut p = [start; 11];
        let mut uv = [[0.5, 0.]; 11];
        for (i, (at, f)) in [(0.40, 1.), (0.47, 0.36), (0.76, 0.66)]
            .into_iter()
            .enumerate()
        {
            let k = 3 * i + 1;
            p[k] = start.lerp(end, at);
            p[k + 1] = p[k] + (across - normal * 0.46) * (width * f);
            p[k + 2] = p[k] - (across + normal * 0.31) * (width * f);
            uv[k] = [0.5, at];
            uv[k + 1] = [0.5 + f * 0.5, at];
            uv[k + 2] = [0.5 - f * 0.5, at];
        }
        p[10] = end;
        uv[10] = [0.5, 1.];
        append_leaf_patch(
            &mut self.foliage[tint],
            p,
            uv,
            &[
                0, 2, 1, 0, 1, 3, 1, 2, 4, 2, 5, 4, 1, 4, 3, 3, 4, 6, 4, 5, 7, 5, 8, 7, 4, 7, 6, 6,
                7, 9, 7, 8, 10, 7, 10, 9,
            ],
        );
        end
    }
}
