//! The terminal shoots carry their coloured bracts on the actual branch
//! tips. A trailing crown changes branch reach and foliage direction before
//! meshing, so gaps in a silhouette agree in colour, shadows and depth.
use super::*;
use crate::scene::procedural_indoor::materials::exterior;

pub(super) struct Flush {
    pub label: &'static str,
    pub fall: f32,
    pub bloom: Option<Blossoms>,
}

impl Flush {
    pub(super) fn sample(t: &Canopy) -> Self {
        let mut f = Self {
            label: "plant",
            fall: 0.,
            bloom: None,
        };
        let Some(stock) = t.planting.filter(|_| t.habit != Habit::Conifer) else {
            return f;
        };
        let mut r = stream(t.seed, u64::from_le_bytes(*b"TreeBud1"));
        if r.random_bool(if t.habit == Habit::FlatTopped {
            0.22
        } else {
            0.40
        }) {
            f.fall = r.random_range(0.14..0.32);
        }
        // A garden can mix evergreens, flowering trees and cultivars
        // grown for their foliage. Keep one palette per tree.
        if stock == Collection::Woodland && r.random_bool(0.41) {
            f.label = if r.random() {
                exterior::orchard::GOLD
            } else {
                exterior::orchard::COPPER
            };
        } else if r.random_bool(match stock {
            Collection::Tropical => 0.50,
            Collection::DryGarden => 0.32,
            Collection::Woodland => 0.39,
        }) {
            f.bloom = Some(Blossoms {
                slot: exterior::petal_slot(t.seed),
                rate: r.random_range(0.13..0.45),
                radius: r.random_range(0.034..0.071),
                phase: r.random_range(0.0..TAU),
                rng: r,
                geometry: Geometry::default(),
            });
        }
        f
    }
}

pub(super) struct Blossoms {
    slot: usize,
    rate: f32,
    radius: f32,
    phase: f32,
    rng: rand_chacha::ChaCha8Rng,
    geometry: Geometry,
}

impl Blossoms {
    pub(super) fn at_tip(&mut self, tree: &Canopy, base: Vec3, tip: Vec3) {
        // The whorl angle and diameter differ between adjacent terminals.
        // Use a separate sequence so even adding a showy cultivar cannot
        // move the rest of the branch skeleton or neighbouring leaves.
        let r = &mut self.rng;
        if !r.random_bool(self.rate.into()) {
            return;
        }
        let local = tip - tree.root;
        let room = (tree.radius - local.xz().length())
            .min(tree.height - local.y)
            .min(local.y - (tree.clear_stem - 0.045) * tree.height);
        let radius = (self.radius * r.random_range(0.76..1.17)).min(0.88 * room);
        if radius < 0.021 {
            return;
        }
        let axis = ((tip - base).normalize_or(Vec3::Y) + Vec3::Y * 0.64).normalize_or(Vec3::Y);
        self.phase += 2.4;
        leaf::blossom(&mut self.geometry, r, tip, axis, radius, self.phase);
    }

    pub(super) fn append(self, a: &mut Assembly) {
        if !self.geometry.indices.is_empty() {
            a.append_part(
                Surface::LeafLight,
                format!("plant#finish{}", self.slot),
                self.geometry,
            );
        }
    }
}
