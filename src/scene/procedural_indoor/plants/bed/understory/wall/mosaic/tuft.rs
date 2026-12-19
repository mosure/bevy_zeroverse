//! Individual leaves project into the court. Ferns have alternating
//! leaflets along a bent stem. Broad leaves and drought-tolerant rosettes
//! fold around the midrib and get shorter towards the centre.
use super::*;

#[derive(Clone, Copy, serde::Serialize)]
enum Shoot {
    Frond,
    Strap,
    Rosette,
    Broad,
}

#[derive(serde::Serialize)]
pub(super) struct Tuft {
    seed: u64,
    pub(super) root: Vec3,
    spread: f32,
    reach: f32,
    label: &'static str,
    shoot: Shoot,
    bud: bool,
}

impl Tuft {
    pub(super) fn sample(
        r: &mut impl Rng,
        root: Vec3,
        spread: f32,
        reach: f32,
        stock: Collection,
        label: &'static str,
        flowering: bool,
    ) -> Self {
        use Shoot::*;
        let species = match stock {
            Collection::Woodland => [Frond, Broad, Frond, Strap, Broad],
            Collection::Tropical => [Broad, Strap, Frond, Broad, Rosette],
            Collection::DryGarden => [Rosette, Rosette, Strap, Broad, Rosette],
        };
        let shoot = species[r.random_range(0..species.len())];
        Self {
            root,
            spread,
            reach: reach.min(2.8 * spread),
            shoot,
            label,
            seed: r.random(),
            bud: flowering && spread > 0.086 && r.random_bool(0.59),
        }
    }

    pub(super) fn sight_box(&self, emit: &mut impl FnMut(Vec3, Vec3)) {
        let depth = 0.5 * self.reach;
        emit(
            self.root + Vec3::Z * depth,
            Vec3::new(self.spread, self.spread, depth + 0.003),
        );
    }

    pub(super) fn build(&self, a: &mut Assembly, flowers: Option<&str>) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"MatPlant"));
        let phase = r.random_range(-PI..PI);
        let face = if r.random_bool(0.41) {
            Surface::LeafLight
        } else {
            Surface::Leaf
        };
        let g = a.part(face, self.label);
        if matches!(self.shoot, Shoot::Frond) {
            for j in 0..3 {
                let theta = phase + 2.12 * j as f32 + r.random_range(-0.35..0.35);
                self.frond(g, theta, &mut r);
            }
        } else {
            let (width, shoulder, n) = match self.shoot {
                Shoot::Strap => (0.103, 0.79, r.random_range(8..=12)),
                Shoot::Rosette => (0.235, 0.73, r.random_range(9..=13)),
                Shoot::Broad => (0.356, 1.06, r.random_range(6..=9)),
                Shoot::Frond => unreachable!(),
            };
            let lean = Vec2::from_angle(phase).extend(0.) * r.random_range(0.01..0.43);
            for j in 0..n {
                let dir =
                    Vec2::from_angle(phase + 2.399_963 * j as f32 + r.random_range(-0.24..0.24))
                        .extend(0.);
                let axis = (dir + lean).normalize();
                let age = 1. - (j as f32 / n as f32);
                let run = self.spread * (0.29 + 0.70 * age) * r.random_range(0.75..1.);
                let x = axis * run;
                let w = axis.cross(Vec3::Z) * run * width * r.random_range(0.72..1.08);
                let z = Vec3::Z * self.reach * (1. - 0.48 * age) * r.random_range(0.70..1.);
                let ridge = Vec3::Z * (run * 0.068).min(z.z * 0.18);
                // Short blades on the edge of a frame emerge steeply.
                // Give the terminal fold less depth as the rise increases,
                // so it cannot hook back over the previous rib.
                let depth = z.z * (0.92 - 0.41 * age * age);
                let bend = (0.87 * z.z).min(depth + 0.16 * run * (run / z.z).min(1.));
                let lower = self.root + 0.27 * x + (0.69 * bend) * Vec3::Z;
                let upper = self.root + 0.64 * x + bend * Vec3::Z;
                let tip = self.root + x + depth * Vec3::Z;
                leaf::append_strip::<8, 24>(
                    g,
                    [
                        self.root,
                        lower - w - ridge,
                        lower,
                        lower + w - ridge,
                        upper - w * shoulder - ridge,
                        upper,
                        upper + w * shoulder - ridge,
                        tip,
                    ],
                    [
                        [0.5, 0.],
                        [0., 0.27],
                        [0.5, 0.27],
                        [1., 0.27],
                        [0.07, 0.64],
                        [0.5, 0.64],
                        [0.93, 0.64],
                        [0.5, 1.],
                    ],
                );
            }
        }
        if let Some(flower) = flowers.filter(|_| self.bud) {
            let tip = self.root + Vec3::Z * self.reach * 0.83;
            g.tapered_tube(&[self.root, tip], 0.0036, 0.0021, 4);
            let diameter = (0.43 * self.spread).min(0.42 * self.reach).min(0.113);
            leaf::blossom(
                a.part(Surface::LeafLight, flower),
                &mut r,
                tip,
                Vec3::Z,
                diameter * 0.5,
                phase,
            );
        }
    }

    fn frond(&self, g: &mut Geometry, theta: f32, r: &mut impl Rng) {
        let axis = Vec2::from_angle(theta).extend(0.);
        let side = axis.cross(Vec3::Z);
        let x = axis * self.spread * r.random_range(0.57..0.83);
        let z = Vec3::Z * self.reach * r.random_range(0.40..0.82);
        let bend = self.root + x * 0.35 + z * 0.85;
        let tip = self.root + x + z * 0.64;
        g.tapered_tube(&[self.root, bend, tip], 0.0031, 0.0015, 3);
        for j in 0..8 {
            let t = (j as f32 + r.random_range(0.08..0.83)) / 8.;
            let a = if t < 0.23 {
                self.root.lerp(bend, 0.42 + 0.58 * t / 0.23)
            } else {
                bend.lerp(tip, (t - 0.23) / 0.77)
            };
            let width = self.spread * (0.32 - 0.18 * t) * if j % 2 == 0 { 1. } else { -1. };
            let ray = width * side + x * 0.17;
            let across = Vec3::Z.cross(ray) * 0.18;
            let mid = a + 0.57 * ray;
            leaf::append_strip::<5, 12>(
                g,
                [
                    a,
                    mid - across,
                    mid + z * 0.032,
                    mid + across,
                    a + ray + z * r.random_range(-0.12..0.10),
                ],
                [[0.5, 0.], [0., 0.57], [0.5, 0.57], [1., 0.57], [0.5, 1.]],
            );
        }
    }
}
