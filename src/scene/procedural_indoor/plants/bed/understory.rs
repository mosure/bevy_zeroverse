//! A low planting layer shares each island's real soil and clearances.
//! Place small perennials in drifts with related leaf habits and an occasional
//! flush of bloom. Keep some gardens mulched, with no ground cover at all.
use super::*;
#[cfg(test)]
mod tests;
pub(crate) mod wall;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION, materials::exterior,
};

#[derive(serde::Serialize)]
pub(super) struct Drift {
    habit: Habit,
    pigment: Option<usize>,
    clusters: Vec<Cluster>,
}

#[derive(Clone, Copy, serde::Serialize)]
enum Habit {
    Sedge,
    Lily,
    Hosta,
    Aloe,
}

impl Habit {
    fn sample(collection: Collection, r: &mut impl Rng) -> Self {
        let stock = match collection {
            Collection::DryGarden => [Habit::Aloe, Habit::Sedge, Habit::Aloe],
            Collection::Tropical => [Habit::Lily, Habit::Hosta, Habit::Lily],
            Collection::Woodland => [Habit::Hosta, Habit::Sedge, Habit::Lily],
        };
        stock[r.random_range(0..3)]
    }
}

#[derive(serde::Serialize)]
struct Cluster {
    root: Vec3,
    reach: f32,
    rise: f32,
    inflorescence: bool,
    seed: u64,
}

impl Drift {
    pub(super) fn sample(
        o: &IndoorObject,
        version: u32,
        collection: Collection,
        grade: &Ground,
        top: f32,
        clearance: impl Fn(Vec2) -> f32,
    ) -> Option<Self> {
        if version < OPEN_EDGE_VERSION {
            return None;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BedDrift"));
        if r.random_bool(if collection == Collection::DryGarden {
            0.39
        } else {
            0.23
        }) {
            return None;
        }
        let habit = Habit::sample(collection, &mut r);
        let pigment = (!matches!(habit, Habit::Sedge) && r.random_bool(0.68))
            .then(|| exterior::petal_slot(o.seed));
        let fraction = r.random_range(0.26..0.86);
        let a = Vec2::from_angle(r.random_range(-PI..PI));
        let spread = if r.random_bool(0.42) {
            1.1
        } else {
            r.random_range(0.06..0.83)
        };
        let size = grade.radii_m;
        let distance = r
            .random_range(0.145..0.307_f32)
            .min(size.min_element() * 0.65);
        let density = r.random_range(0.44..0.93);
        let target = (density * size.element_product() * PI / (distance * distance))
            .round()
            .clamp(5., 25.) as usize;
        let mut clusters = Vec::<Cluster>::with_capacity(target);
        // Bounded dart throwing breaks up regular rings. Root sites reserve
        // their own ball, but neighbouring leaves can overlap at maturity.
        for _ in 0..6 * target {
            let q = Vec2::new(r.random_range(-1.0..1.), r.random_range(-1.0..1.));
            if q.dot(a) > spread {
                continue;
            }
            let point = q * size;
            let soil = grade.at(point);
            let reach = (distance * r.random_range(0.68..1.34))
                .min(soil.clearance_m - 0.007)
                .min(clearance(point));
            if reach < (0.52 * distance).max(0.066)
                || clusters.iter().any(|c| {
                    c.root.xz().distance_squared(point) < (0.56 * (reach + c.reach)).powi(2)
                })
            {
                continue;
            }
            let height = match habit {
                Habit::Sedge => r.random_range(0.94..1.66),
                Habit::Lily => r.random_range(0.69..1.37),
                Habit::Hosta => r.random_range(0.47..0.82),
                Habit::Aloe => r.random_range(0.58..1.19),
            };
            let rise = (height * reach).min(top - soil.height_m);
            if rise < 0.063 {
                continue;
            }
            clusters.push(Cluster {
                root: at_height(point, soil.height_m),
                reach,
                rise,
                inflorescence: pigment.is_some() && r.random_bool(fraction),
                seed: r.random(),
            });
            if clusters.len() == target {
                break;
            }
        }
        (clusters.len() >= 2).then_some(Self {
            habit,
            pigment,
            clusters,
        })
    }

    pub(super) fn top(&self) -> f32 {
        self.clusters
            .iter()
            .map(|c| c.root.y + c.rise)
            .fold(0., f32::max)
    }

    pub(super) fn build(&self, a: &mut Assembly) {
        let label = self.pigment.map(|s| format!("other_prop#finish{s}"));
        for c in &self.clusters {
            c.fan(a, self.habit, "other_prop");
            if let Some(label) = label.as_ref().filter(|_| c.inflorescence) {
                c.bloom(a, "other_prop", label);
            }
        }
    }
}

/// Distant dining planters use the nursery stock of the local gardens.
/// Grow directly into the exterior batch in world coordinates. Each clump
/// occupies one stratum of exposed soil, including both end margins.
pub(crate) fn plant_trough(
    a: &mut Assembly,
    collection: Collection,
    seed: u64,
    soil: Transform,
    size: Vec2,
) {
    let mut r = stream(seed, u64::from_le_bytes(*b"BoxFlora"));
    let habit = Habit::sample(collection, &mut r);
    let bloom = (!matches!(habit, Habit::Sedge) && r.random_bool(0.68))
        .then(|| format!("plant#finish{}", exterior::petal_slot(seed)));
    let ratio = match habit {
        Habit::Sedge => r.random_range(1.6..3.4),
        Habit::Lily => r.random_range(1.1..2.4),
        Habit::Hosta => r.random_range(0.56..1.32),
        Habit::Aloe => r.random_range(0.85..2.14),
    };
    let count = (size.x / (size.y * r.random_range(0.46..0.79)))
        .round()
        .clamp(3., 6.) as usize;
    let pitch = size.x / count as f32;
    // A shallow box constrains roots from front to back but still
    // permits a mature fan along the row. Retain sparse new plantings.
    let mut growth = stream(seed, u64::from_le_bytes(*b"FloraAge"));
    let age = if growth.random_bool(0.19) {
        0.
    } else {
        growth.random_range(0.48..1.)
    };
    let axis = soil.rotation * Vec3::X;
    for i in 0..count {
        let local = Vec3::new(
            (i as f32 + r.random_range(0.36..0.64)) * pitch - size.x * 0.5,
            0.,
            r.random_range(-0.12..0.12) * size.y,
        );
        let space = (size * 0.5 - local.xz().abs()) * 0.98;
        let reach = (pitch * r.random_range(0.71..1.02)).min(space.min_element());
        let vigor = age * growth.random_range(0.77..1.);
        let along = (pitch * 0.94).min(space.x).min(0.43).min(2.6 * reach);
        let extra = if matches!(habit, Habit::Sedge | Habit::Lily) {
            0.28
        } else {
            0.18
        };
        let plant = Cluster {
            root: soil.transform_point(local),
            reach,
            rise: (reach * ratio * r.random_range(0.86..1.16) + extra * vigor).clamp(0.135, 0.83),
            inflorescence: r.random_bool(0.7),
            seed: r.random(),
        };
        let span = (along / reach - 1.).max(0.) * vigor;
        plant.blades(a, habit, "plant", 1. + vigor, |v| {
            v + axis * (axis.dot(v) * span)
        });
        if let Some(label) = bloom.as_deref().filter(|_| plant.inflorescence) {
            plant.bloom(a, "plant", label);
        }
    }
}

impl Cluster {
    fn fan(&self, a: &mut Assembly, habit: Habit, class: &str) {
        self.blades(a, habit, class, 1., |v| v);
    }

    fn blades(
        &self,
        a: &mut Assembly,
        habit: Habit,
        class: &str,
        fullness: f32,
        stretch: impl Fn(Vec3) -> Vec3,
    ) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"BedBlade"));
        let surface = if r.random_bool(0.28) {
            Surface::LeafLight
        } else {
            Surface::Leaf
        };
        let g = a.part(surface, class);
        let (count, width, curl, shoulder) = match habit {
            Habit::Sedge => (r.random_range(10..=14), 0.048, 0.38, 0.51),
            Habit::Lily => (r.random_range(7..=11), 0.106, 0.27, 0.71),
            Habit::Hosta => (r.random_range(6..=10), 0.212, 0.18, 1.08),
            Habit::Aloe => (r.random_range(7..=12), 0.154, 0.06, 0.48),
        };
        let phase = r.random_range(0.0..TAU);
        for i in 0..count {
            let upright = i as f32 / (count - 1) as f32;
            let d = radial(phase + i as f32 * 2.399_963 + r.random_range(-0.31..0.31));
            let x = stretch(d * self.reach * (1. - 0.69 * upright) * r.random_range(0.71..0.99));
            let side = stretch(
                d.cross(Vec3::Y) * self.reach * width * r.random_range(0.64..1.13) * fullness,
            );
            // Stretch the crown along the planter but keep the blade's ribs
            // perpendicular to its own midrib. Skewed ribs can turn a whole
            // side inside out on the final bend in a narrow trough.
            let length = x.length();
            let across = x.cross(Vec3::Y) / length;
            let span = side.dot(across).min(self.reach * 0.34);
            let w = across * span;
            let y = Vec3::Y * self.rise * (0.61 + 0.39 * upright) * r.random_range(0.75..1.);
            let base = self.root - Vec3::Y * 0.003;
            let lower = self.root + x * 0.26 + y * 0.41;
            let mut upper = self.root + x * 0.63 + y * (0.72 + curl * 0.40);
            let tip = self.root + x + y * (1. - curl * (1. - upright));
            let fold = Vec3::Y * (span * 0.115).min(length * 0.055).min(self.rise * 0.045);
            // Let broad, low leaves recurve. On tall upright blades a sharp
            // hook would put the tip's normal on the other side of the rib.
            upper.y = upper.y.min(tip.y + length * 0.055 * (length / y.y).min(1.));
            leaf::append_strip::<8, 24>(
                g,
                [
                    base,
                    lower - w - fold,
                    lower,
                    lower + w - fold,
                    upper - w * shoulder - fold,
                    upper,
                    upper + w * shoulder - fold,
                    tip,
                ],
                [
                    [0.5, 0.],
                    [0., 0.30],
                    [0.5, 0.30],
                    [1., 0.30],
                    [0.06, 0.66],
                    [0.50, 0.66],
                    [0.94, 0.66],
                    [0.5, 1.],
                ],
            );
        }
    }

    fn bloom(&self, a: &mut Assembly, class: &str, label: &str) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"BedPetal"));
        let angle = r.random_range(-PI..PI);
        let lean = radial(angle) * self.reach * r.random_range(0.06..0.44);
        let top = self.root + Vec3::Y * (self.rise * 0.9) + lean;
        let radius = (self.reach * r.random_range(0.15..0.34)).min(0.055);
        let core = radius * 0.075;
        a.part(Surface::LeafLight, class).tapered_tube(
            &[
                self.root - Vec3::Y * 0.003,
                self.root + Vec3::Y * (self.rise * 0.43) + lean * 0.22,
                top,
            ],
            core * 1.27,
            core,
            5,
        );
        let petals = r.random_range(5..=8);
        let g = a.part(Surface::LeafLight, label);
        for i in 0..petals {
            let dir =
                radial(angle + TAU * (i as f32 + r.random_range(-0.05..0.05)) / petals as f32);
            let x = dir * radius * r.random_range(0.79..1.0);
            let w = x.cross(Vec3::Y) * (2.23 / petals as f32);
            let y = Vec3::Y * (self.rise * 0.08).min(radius * 0.4) * r.random_range(0.44..1.);
            let mid = top + x * 0.68 + y * 0.48;
            leaf::append_strip::<5, 12>(
                g,
                [top, mid - w, mid - y * 0.32, mid + w, top + x + y],
                [[0.5, 0.], [0., 0.62], [0.5, 0.62], [1., 0.62], [0.5, 1.]],
            );
        }
    }
}
