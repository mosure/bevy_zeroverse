//! Rooted landscape trees in open garden parcels. Select sites before fitting a
//! mature crown so camera count and viewing direction never choose the planting.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::LANDSCAPED_COURT_VERSION;
use plants::landscape::{Canopy, Habit};
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 416;
const MAX_TREES: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Tree {
    pub stem: usize,
    pub canopy: Canopy,
}

/// Larger open plots are more likely to support a specimen. The same garden
/// may still be an entirely low planting, including on sparsely built sites.
pub(super) fn sites(scene: &IndoorManifest, parcels: &[Parcel]) -> Vec<usize> {
    if scene.generator_version < VERSION {
        return Vec::new();
    }
    let mut site = stream(scene.seed, u64::from_le_bytes(*b"TreeSite"));
    let chance = site.random_range(0.30..0.88);
    let mut ranks = Vec::new();
    for (i, p) in parcels.iter().enumerate().filter(|(_, p)| p.kind == 1) {
        let mut r = stream(p.seed, u64::from_le_bytes(*b"TreePlot"));
        if r.random_bool(chance) {
            ranks.push((i, r.random_range(0.50..1.50) * p.size.min_element()));
        }
    }
    ranks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut selected: Vec<_> = ranks.into_iter().take(MAX_TREES).map(|(i, _)| i).collect();
    // A pocket patio can use one unassigned planting slot. Its sampled dining
    // use still takes precedence when furnishing the site.
    if scene.generator_version >= LANDSCAPED_COURT_VERSION && selected.len() < MAX_TREES {
        let shared = scene.generator_version
            >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION;
        let span = if shared { 3.05 } else { 3.4 };
        let pocket = parcels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == 2 && p.size.min_element() >= span)
            .filter_map(|(i, p)| {
                // Do not spend a tree slot on a lot where the dining plan
                // takes the same space. Frame it exactly as in construction.
                if shared
                    && patio::Dining::fit(
                        &seating::patio_frame(p, scene.generator_version),
                        scene.generator_version,
                    )
                    .is_some()
                {
                    return None;
                }
                let mut r = stream(p.seed, u64::from_le_bytes(*b"PocketTr"));
                r.random_bool(if shared { 0.78 } else { 0.58 })
                    .then(|| (i, p.size.min_element() * r.random_range(0.62..1.38)))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((index, _)) = pocket {
            selected.push(index);
        }
    }
    selected
}

impl Tree {
    pub(super) fn fit(
        scene: &IndoorManifest,
        p: &Parcel,
        plants: &mut [IndoorObject],
    ) -> Option<Self> {
        let mut r = stream(p.seed, u64::from_le_bytes(*b"TreeForm"));
        let collection = planting::collection(scene.seed);
        let habit = Habit::sample(collection, &mut r);
        let aspect = habit.radius_ratio(&mut r);
        let clear_stem = habit.first_branch_fraction(&mut r);
        let target = r.random_range(3.4_f32..8.7);
        let yaw = r.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let narrow = r.random_range(0.73..1.);
        let seed = r.random();
        let sky = super::super::background::radius(scene) * 0.965;
        let frame = ground::Frame::new(p.center, p.yaw);
        // Also try two planting stations inside the bed. All other stems stay
        // where they grew, and the actual winning root feeds the soil mesh.
        let stations: [Vec2; 2] = std::array::from_fn(|_| {
            Vec2::new(r.random_range(-0.26..0.26), r.random_range(-0.26..0.26)) * p.size
        });
        let mut best: Option<Self> = None;
        let mut best_score = 0.;
        let shared = p.kind == 2
            && scene.generator_version
                >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION;
        for (stem, plant) in plants.iter().enumerate() {
            let original = frame.local(plant.position.xz());
            for at in [original, stations[0], stations[1]] {
                let lateral = (p.size * 0.5 - at.abs()).min_element() - 0.08;
                let root = frame.point(at, ground::PATIO);
                let mut height = target.min(lateral / aspect);
                let far = root.xz().length() + height * aspect;
                height = height.min((sky * sky - far * far).max(0.).sqrt() - root.y - 0.05);
                let mut beside = height;
                let mut fits = true;
                for (_, other) in plants.iter().enumerate().filter(|(j, _)| *j != stem) {
                    let gap = root.xz().distance(other.position.xz())
                        - other.size.xz().length() * 0.5
                        - 0.055;
                    beside = beside.min(gap / aspect);
                    // Below the first branch only the stem and its slight
                    // lean need clearance. Taller plants reserve their crowns.
                    let needed = if other.size.y < height * clear_stem - 0.12 {
                        0.16 * height * aspect
                    } else {
                        height * aspect
                    };
                    fits &= gap >= needed;
                }
                if !fits {
                    height = beside;
                }
                // A centred tree can consume the whole pocket terrace.
                // Favour sites with a full seat-and-approach strip along
                // an edge, leaving the bench planner to check every plant,
                // the actual coping and both approaches.
                let spare = (p.size * 0.5 + at.abs()).max_element() - height * aspect;
                let score = if shared && spare >= 1.27 {
                    height + 2.4
                } else {
                    height
                };
                if height >= 2.65 && score > best_score {
                    best_score = score;
                    best = Some(Self {
                        stem,
                        canopy: Canopy {
                            habit,
                            root,
                            height,
                            radius: height * aspect,
                            clear_stem,
                            narrow,
                            yaw,
                            seed,
                            planting: (scene.generator_version >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION)
                                .then_some(collection),
                        },
                    });
                }
            }
        }
        if let Some(t) = best {
            let plant = &mut plants[t.stem];
            plant.position = t.canopy.root;
            if p.kind == 2 {
                // The soil opening and bench approach both read these
                // parcel-aligned bounds; reserve every overhanging branch.
                plant.size = Vec3::new(2. * t.canopy.radius, t.canopy.height, 2. * t.canopy.radius);
                plant.yaw = p.yaw;
            }
        }
        best
    }

    pub(super) fn measure(self, out: &mut Vec<(&'static str, f32)>) {
        out.extend([
            ("exterior_tree_habit", self.canopy.habit as u8 as f32),
            ("exterior_tree_height_m", self.canopy.height),
            (
                "exterior_tree_crown_diameter_budget_m",
                2. * self.canopy.radius,
            ),
            (
                "exterior_tree_first_branch_m",
                self.canopy.clear_stem * self.canopy.height,
            ),
        ]);
    }
}
