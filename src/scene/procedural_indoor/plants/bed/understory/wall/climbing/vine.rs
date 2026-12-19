use super::*;

#[derive(serde::Serialize)]
pub(super) struct Vine {
    seed: u64,
    pub(super) wire: [Vec3; 2],
    climb: f32,
    span: f32,
    broad: f32,
    leaf_label: &'static str,
}

const SWAY_M: f32 = 0.026;

impl Vine {
    pub(super) fn sample(
        r: &mut impl Rng,
        mut wire: [Vec3; 2],
        leaf_label: &'static str,
        vigor: f32,
        behind: bool,
    ) -> Self {
        for p in &mut wire {
            p.z += if behind { -0.006 } else { 0.006 };
        }
        Self {
            seed: r.random(),
            wire,
            leaf_label,
            climb: (vigor + r.random_range(-0.18..0.39)).clamp(0.28, 0.99),
            span: r.random_range(0.113..0.238),
            broad: r.random_range(0.155..0.47),
        }
    }

    pub(super) fn build(
        &self,
        a: &mut Assembly,
        o: &IndoorObject,
        soil: f32,
        flowers: Option<&str>,
    ) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"GrowVine"));
        let [base, top] = self.wire;
        a.part(Surface::Metal, "other_prop")
            .tube(&self.wire, 0.0042, 4);
        let length = base.distance(top) * self.climb;
        let count = (length / r.random_range(0.094..0.157))
            .ceil()
            .clamp(4., 14.) as usize;
        let phase = r.random_range(0.0..TAU);
        let drift = r.random_range(2.7..10.5);
        let mut path = [Vec3::ZERO; 16];
        path[0] = base.with_y(soil - 0.003) + Vec3::Z * 0.034;
        let clip_every = (count / 3).max(2);
        for i in 0..=count {
            let t = i as f32 / count as f32;
            let (x, z) = (phase + drift * t).sin_cos();
            let wire = base.lerp(top, t * self.climb);
            let stalk = wire + Vec3::new(x * SWAY_M, 0., 0.038 + z * 0.010);
            if i > 0 && i.is_multiple_of(clip_every) {
                a.part(Surface::Metal, "other_prop")
                    .tube(&[wire, stalk], 0.0028, 3);
            }
            path[i + 1] = stalk;
        }
        a.part(Surface::Bark, "plant")
            .tapered_tube(&path[..count + 2], 0.0062, 0.0024, 5);
        for (j, &p) in path[2..count + 2].iter().enumerate() {
            let d = (0.5 * o.size.x - p.x.abs())
                .min(o.size.y - p.y)
                .min(p.y - soil - 0.016);
            let span = self.span.min(0.96 * d);
            let depth = 0.5 * o.size.z - p.z;
            let side = if j % 2 == 0 { 1. } else { -1. };
            for dir in [side, -side] {
                if dir != side && r.random_bool(0.24) {
                    continue;
                }
                let run = span * r.random_range(0.49..1.);
                let angle = r.random_range(-0.89..0.64_f32);
                let (s, c) = angle.sin_cos();
                let v = Vec3::new(
                    dir * c * run,
                    s * run,
                    (0.91 * run).min(depth) * r.random_range(0.18..0.91),
                );
                let w = Vec3::Z.cross(v) * self.broad * r.random_range(0.79..1.14);
                let mid = p + v * 0.29;
                let upper = p + v * 0.67;
                let fold = Vec3::Z * run * r.random_range(0.041..0.14);
                let shoulder = w * r.random_range(0.38..1.10);
                let surface = if r.random_bool(0.35) {
                    Surface::LeafLight
                } else {
                    Surface::Leaf
                };
                leaf::append_strip::<8, 24>(
                    a.part(surface, self.leaf_label),
                    [
                        p,
                        mid - w,
                        mid + fold,
                        mid + w,
                        upper - shoulder,
                        upper + fold * 0.88,
                        upper + shoulder,
                        p + v,
                    ],
                    [
                        [0.5, 0.],
                        [0., 0.29],
                        [0.5, 0.29],
                        [1., 0.29],
                        [0., 0.67],
                        [0.5, 0.67],
                        [1., 0.67],
                        [0.5, 1.],
                    ],
                );
            }
            if let Some(label) = flowers.filter(|_| r.random_bool(0.31)) {
                let shoot = Vec3::new(side * 0.46, 0.19, 1.).normalize();
                let end = p + shoot * (depth * 0.57).min(span * 0.55);
                a.part(Surface::LeafLight, "plant")
                    .tube(&[p, end], 0.0024, 3);
                let radius = span.min(depth) * r.random_range(0.21..0.38);
                leaf::blossom(
                    a.part(Surface::LeafLight, label),
                    &mut r,
                    end,
                    shoot,
                    radius,
                    phase + j as f32,
                );
            }
        }
    }

    pub(super) fn sight_boxes(
        &self,
        o: &IndoorObject,
        bed: f32,
        emit: &mut impl FnMut(Vec3, Vec3),
    ) {
        let [a, b] = self.wire;
        let reach = self.span + SWAY_M;
        let end = a.lerp(b, self.climb);
        let z = a.z - 0.008;
        let far = o.size.z * 0.5;
        let lo = Vec3::new(
            (a.x.min(end.x) - reach).max(-o.size.x * 0.5),
            bed - 0.019,
            z,
        );
        let hi = Vec3::new(
            (a.x.max(end.x) + reach).min(o.size.x * 0.5),
            (end.y + self.span).min(o.size.y),
            far,
        );
        emit((lo + hi) * 0.5, (hi - lo) * 0.5);
        // The exposed part of a wire is much thinner than the planting.
        let r = Vec3::splat(0.0043);
        emit((end + b) * 0.5, (b - end).abs() * 0.5 + r);
    }
}
