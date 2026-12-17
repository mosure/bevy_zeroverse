//! Small branching herbs and broad rosettes break up the upright fans.
//! Even on narrow shelves the petioles attach to the real bent stems.
use super::*;

impl Plant {
    pub(super) fn foliage(&self, a: &mut Assembly, flower: Option<&str>) {
        let c = &self.cluster;
        let mut r = stream(c.seed, u64::from_le_bytes(*b"HerbLeaf"));
        let raked = r.random_bool(0.76);
        let bud = flower.filter(|_| c.inflorescence);
        if raked && matches!(self.habit, Habit::Hosta | Habit::Lily) {
            self.herb(a, &mut r, bud);
            return;
        }
        if raked && matches!(self.habit, Habit::Aloe) {
            self.rosette(a, &mut r);
        } else {
            c.blades(a, self.habit, self.leaf_label, self.fullness, |p| {
                p.with_x(p.x * (self.spread_m / c.reach))
            });
        }
        if let Some(label) = bud {
            c.bloom(a, "plant", label);
        }
    }

    fn herb(&self, a: &mut Assembly, r: &mut impl Rng, flowers: Option<&str>) {
        let c = &self.cluster;
        let change = r.random_range(-PI..PI);
        let stems = if self.spread_m < 0.085 { 1 } else { 2 };
        let root = c.root - Vec3::Y * 0.003;
        let plane = Vec3::new(self.spread_m.min(c.reach * 1.83), 0., c.reach);
        let wide = matches!(self.habit, Habit::Hosta);
        let tone = if self.leaf_label == "plant" && r.random_bool(0.18) {
            Surface::LeafVariegated
        } else {
            Surface::Leaf
        };
        for branch in 0..stems {
            let direction = change + 3.0 * branch as f32;
            let tilt = radial(direction) * plane * r.random_range(0.18..0.42);
            let height = Vec3::Y * (c.rise * r.random_range(0.72..0.90));
            let elbow = c.root + 0.39 * height + 0.15 * tilt;
            let end = c.root + height + tilt;
            let thick = (c.reach * 0.044).min(0.0045);
            a.part(Surface::Leaf, "plant").tapered_tube(
                &[root, elbow, end],
                thick,
                thick * 0.45,
                4,
            );
            let pairs = if wide { 3 } else { 4 };
            for i in 0..pairs {
                let t = (i as f32 + r.random_range(0.33..0.62)) / pairs as f32;
                let petiole = if t <= 0.39 {
                    root.lerp(elbow, t / 0.39)
                } else {
                    elbow.lerp(end, (t - 0.39) / 0.61)
                };
                for sign in [-1., 1.] {
                    let blade =
                        radial(direction + 1.57 * i as f32 + r.random_range(-0.38..0.38)) * sign;
                    let age = 1. - 0.34 * t;
                    let rise =
                        (c.rise * r.random_range(0.10..0.34)).min(c.root.y + c.rise - petiole.y);
                    let run = blade * plane * r.random_range(0.55..0.81) * age;
                    // A shallow trough stretches the stem in X. Construct
                    // ribs across the *stretched* shoot to avoid a folded
                    // lamina when the two planting dimensions differ greatly.
                    let half_width = c.reach * (if wide { 0.40 } else { 0.28 }) * age;
                    let side = run.normalize().cross(Vec3::Y) * half_width;
                    let tip = petiole + run + Vec3::Y * rise;
                    let middle = petiole.lerp(tip, 0.49);
                    let rib = Vec3::Y
                        * (run.length() * 0.102)
                            .min(0.44 * half_width)
                            .min(0.45 * rise);
                    let color = if r.random_bool(0.19 + 0.34 * t as f64) {
                        Surface::LeafLight
                    } else {
                        tone
                    };
                    leaf::append_strip::<5, 12>(
                        a.part(color, self.leaf_label),
                        [petiole, middle - side, middle + rib, middle + side, tip],
                        [[0.5, 0.], [0., 0.49], [0.5, 0.49], [1., 0.49], [0.5, 1.]],
                    );
                }
            }
            if let Some(label) = flowers {
                let radius = (c.reach * 0.38).min(c.rise * 0.10).min(0.046);
                let axis = (Vec3::Y * 0.66 + Vec3::Z + radial(direction) * 0.42).normalize();
                leaf::blossom(
                    a.part(Surface::LeafLight, label),
                    r,
                    end,
                    axis,
                    radius,
                    direction,
                );
            }
        }
    }

    fn rosette(&self, a: &mut Assembly, r: &mut impl Rng) {
        let c = &self.cluster;
        let center = c.root - Vec3::Y * 0.003;
        let phase = r.random_range(-PI..PI);
        let count = r.random_range(11..=17);
        for i in 0..count {
            let dir = radial(phase + 2.399_963 * i as f32 + r.random_range(-0.17..0.17));
            let plane = Vec3::new(self.spread_m, 0., c.reach);
            let age = i as f32 / count as f32;
            let ray = dir * plane * (0.94 - 0.66 * age) * r.random_range(0.79..1.);
            let scale = r.random_range(0.17..0.32) * (1. - age * 0.58);
            let w = ray.normalize().cross(Vec3::Y) * c.reach * scale;
            let y = Vec3::Y * c.rise * (0.26 + 0.57 * age) * r.random_range(0.78..1.);
            let near = center + 0.27 * ray + 0.38 * y;
            let far = center + 0.68 * ray + 0.66 * y;
            let crease = Vec3::Y * (c.reach * 0.063).min(y.y * 0.175);
            let tone = if r.random_bool(0.08 + age as f64 * 0.66) {
                Surface::LeafLight
            } else {
                Surface::Leaf
            };
            leaf::append_strip::<8, 24>(
                a.part(tone, self.leaf_label),
                [
                    center,
                    near - w * 0.86,
                    near + crease,
                    near + w * 0.86,
                    far - w,
                    far + crease,
                    far + w,
                    center + ray + y,
                ],
                [
                    [0.5, 0.],
                    [0., 0.27],
                    [0.5, 0.27],
                    [1., 0.27],
                    [0., 0.68],
                    [0.5, 0.68],
                    [1., 0.68],
                    [0.5, 1.],
                ],
            );
        }
    }
}
