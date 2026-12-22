//! Storage and display on ledges. Sample the use of a top independently
//! of its location in the object list, then fit stock between its occupants.
use super::*;
use crate::scene::procedural_indoor::{
    items,
    objects::{kitchen::dishware, literature, storage::bookcase::shelf_set, utilities::boxes},
    placement::rotated_half,
};
use surfaces::accents::top_bounds;

mod nearby;
#[cfg(test)]
mod tests;
mod working;

const EDGE: f32 = 0.016;

#[derive(Clone, Copy, PartialEq)]
enum Stock {
    Books,
    Files,
    Stack,
    Box,
    Vessel,
    Supply(ObjectKind),
}

impl Stock {
    fn choose(program: &items::SurfaceProgram, height: f32, r: &mut ChaCha8Rng) -> Self {
        // Local activity is a preference. A reading corner in a public room
        // can still have office files or a glazed bowl on its shelf.
        let [work, reading, food, technical, personal, storage] = program.task_weights;
        let high = ((height - 1.50) / 0.54).clamp(0., 1.);
        let weights = [
            (Self::Books, (0.22 + reading) * (1. - 0.70 * high)),
            (
                Self::Files,
                (0.13 + work + 0.38 * technical) * (1. - 0.94 * high),
            ),
            (Self::Stack, 0.12 + 0.39 * reading + 0.17 * work),
            (Self::Box, 0.21 + storage + 0.39 * technical + 0.52 * high),
            (Self::Vessel, 0.09 + 0.45 * food + 0.27 * personal),
        ];
        let mut choice = r.random::<f32>() * weights.iter().map(|(_, w)| w).sum::<f32>();
        for (kind, weight) in weights {
            choice -= weight;
            if choice <= 0. {
                return kind;
            }
        }
        Self::Vessel
    }

    fn product(self, depth: f32, r: &mut ChaCha8Rng) -> Option<(ObjectKind, Vec3, u32)> {
        use ObjectKind::*;
        match self {
            Self::Supply(Dishware) => {
                // An unserved stack of side plates, sized to the clear depth.
                let max = depth.min(0.28);
                if max <= 0.164 {
                    return None;
                }
                let d = r.random_range(0.164..max);
                let size = Vec3::new(d, r.random_range(0.07..0.14), d);
                Some((Dishware, size, dishware::SPARE_PLATES))
            }
            Self::Supply(kind) => Some((kind, items::sizing::loose(kind, r)?, 0)),
            Self::Books | Self::Files => {
                let (variant, size) = shelf_set::dimensions(self == Self::Files, depth, r)?;
                Some((Books, size, variant))
            }
            Self::Stack => {
                // Books lying flat normally have their long edge facing out.
                let max = depth.min(0.245);
                if max <= 0.116 {
                    return None;
                }
                let w = r.random_range(0.116..max);
                let (h, variant) = if r.random_bool(0.35) {
                    (r.random_range(0.016..0.049), literature::SINGLE_VOLUME)
                } else {
                    (r.random_range(0.065..0.158), 0)
                };
                Some((
                    Books,
                    Vec3::new(w, h, w * r.random_range(1.24..1.59)),
                    variant,
                ))
            }
            Self::Box => {
                let max = depth.min(0.355);
                if max <= 0.130 {
                    return None;
                }
                let d = r.random_range(0.13..max);
                let width = d * r.random_range(0.85..1.58);
                let height = d * r.random_range(0.43..0.94);
                Some((StorageBox, Vec3::new(width, height, d), 0))
            }
            Self::Vessel => {
                let kind = if r.random_bool(0.72) { Vase } else { Bowl };
                Some((kind, items::sizing::loose(kind, r)?, 0))
            }
        }
    }
}

impl IndoorManifest {
    pub(super) fn reserved_landing(&self, support: &IndoorObject) -> bool {
        support.kind == ObjectKind::Cabinet
            && self.generator_version >= shelf_set::VERSION
            && items::parameters(self, support).occupancy == 0.
    }

    pub(super) fn access_height(&self, support: &IndoorObject) -> f32 {
        let aisle = support
            .transform()
            .transform_point(Vec3::Z * (support.size.z * 0.5 + 0.31));
        support.position.y + support.size.y - self.floor_height(aisle.xz())
    }

    /// A low shelf can be a landing for keys or coffee. Lose that use
    /// gradually as the deck rises beyond convenient reach from the aisle.
    pub(super) fn display_shelf(&self, support: &IndoorObject) -> bool {
        support.kind == ObjectKind::WallShelf
            && self.generator_version >= shelf_set::VERSION
            && self.access_height(support)
                > stream(support.seed, u64::from_le_bytes(*b"LedgeUse")).random_range(0.98..1.51)
    }

    pub(super) fn furnish_shelf_stock(&mut self, structure: &PlacementStructure) {
        use ObjectKind::*;
        if self.generator_version < shelf_set::VERSION || self.density <= 0. {
            return;
        }
        let use_level = self.domain().map_or(0.5, |d| d.clutter) * self.density;
        for id in 0..self.objects.len() {
            let support = &self.objects[id];
            if support.neighbor {
                continue;
            }
            let preference = match support.kind {
                WallShelf if self.display_shelf(support) => 1.18,
                Bookcase => 1.,
                Cabinet | DrawerUnit => 0.71,
                WallShelf => 0.54,
                _ => continue,
            };
            let program = items::parameters(self, support);
            let mut r = stream(support.seed, u64::from_le_bytes(*b"TopStock"));
            let load = (use_level * program.occupancy).sqrt();
            let working = self.working_shelf(support);
            if !working && r.random::<f32>() >= (load * preference).min(0.94) {
                continue;
            }
            let height = self.access_height(support);
            let (lo, hi) = top_bounds(support, self.generator_version);
            let tf = support.transform().compute_affine().inverse();
            // Occupied intervals include foliage and the rotated footprint
            // of each item. A ledge has one accessible row, not a desk grid.
            let mut gaps = vec![(lo.x + EDGE, hi.x - EDGE)];
            for o in self.objects.iter().filter(|o| o.support == Some(id)) {
                let x = tf.transform_point3(o.position).x;
                let half = rotated_half(o.size.xz(), o.yaw - support.yaw).x + EDGE;
                reserve(&mut gaps, x, half);
            }
            if gaps.is_empty() {
                continue;
            }
            let mut ledge = Ledge {
                support_id: id,
                depth: (lo.y, hi.y),
                gaps,
                alignment: program.alignment,
                first_prop: self.objects.len(),
            };
            let depth = hi.y - lo.y - 2. * EDGE;
            let mut stock = Stock::choose(&program, height, &mut r);
            let slots = 1 + (load * (hi.x - lo.x) * r.random_range(0.48..2.1)).min(2.) as usize;
            let supply = if working {
                match working::pick(self, support, &program, height, depth, &mut r) {
                    working::Use::Pantry => {
                        if ledge.pantry(self, structure, depth, &mut r) {
                            continue;
                        }
                        stock = Stock::Box;
                        None
                    }
                    // A monitor speaker or organiser serves the whole
                    // ledge. Do not repeat it as a row of identical stock.
                    working::Use::Single(kind) => Some((0, kind)),
                    working::Use::Run(s) => {
                        stock = s;
                        None
                    }
                }
            } else {
                nearby::supply(self, support, height, depth, slots)
            };
            for slot in 0..slots {
                if slot > 0 && r.random::<f32>() > program.clustering {
                    stock = Stock::choose(&program, height, &mut r);
                }
                let use_of_slot = match supply {
                    Some((at, kind)) if slot == at => Stock::Supply(kind),
                    _ => stock,
                };
                let Some((kind, size, variant)) = use_of_slot.product(depth, &mut r) else {
                    continue;
                };
                let mut o = self.candidate(kind, Vec3::ZERO, size, 0., &mut r);
                if matches!(kind, Books | Dishware) {
                    o.variant = variant;
                }
                o.solid = false;
                o.support = Some(id);
                if ledge.fit(self, structure, use_of_slot, &mut o, &mut r) {
                    self.objects.push(o);
                }
                if ledge.gaps.is_empty() {
                    break;
                }
            }
        }
    }
}

struct Ledge {
    support_id: usize,
    depth: (f32, f32),
    gaps: Vec<(f32, f32)>,
    alignment: f32,
    first_prop: usize,
}

impl Ledge {
    // Some runs are bought as a set. Match the size and finish only when
    // both containers have the same construction. Their closure, wear and
    // individual placement still come from their own seeds.
    fn companion(&self, room: &IndoorManifest, o: &mut IndoorObject) -> Option<(f32, f32)> {
        if room.objects.len() == self.first_prop {
            return None;
        }
        let previous = room.objects.last()?;
        let support = &room.objects[self.support_id];
        if support.kind == ObjectKind::WallShelf
            && working::tableware(o.kind)
            && working::tableware(previous.kind)
            && room.generator_version >= working::VERSION
        {
            let z =
                (previous.position - support.position).dot(support.transform().rotation * Vec3::Z);
            return Some((previous.yaw - support.yaw, z));
        }
        if o.kind != ObjectKind::StorageBox {
            return None;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BoxPairs"));
        if previous.kind != o.kind || r.random::<f32>() > 0.32 + self.alignment * 0.60 {
            return None;
        }
        let product = |b: &IndoorObject| {
            std::mem::discriminant(&boxes::construction(b, room.generator_version))
        };
        if product(o) != product(previous) {
            return None;
        }
        o.size = previous.size;
        o.finish_seed = Some(previous.finish_seed.unwrap_or(previous.seed));
        let z = (previous.position - support.position).dot(support.transform().rotation * Vec3::Z);
        Some((previous.yaw - support.yaw, z))
    }

    /// Keep the sampled product fixed while trying at most four sites.
    fn fit(
        &mut self,
        room: &IndoorManifest,
        structure: &PlacementStructure,
        stock: Stock,
        o: &mut IndoorObject,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let support = &room.objects[self.support_id];
        let paired = self.companion(room, o);
        let facing = if matches!(stock, Stock::Stack | Stock::Supply(ObjectKind::Notebook)) {
            std::f32::consts::FRAC_PI_2
        } else {
            0.
        };
        let scatter = 0.025 + (1. - self.alignment) * 0.25;
        for attempt in 0..4 {
            let yaw = match (attempt, paired) {
                (0 | 1, Some((direction, _))) => direction + r.random_range(-0.024..0.024),
                (3, _) => facing,
                _ => facing + r.random_range(-scatter..scatter),
            };
            let half = rotated_half(o.size.xz(), yaw);
            let min = self.depth.0 + EDGE + half.y;
            let spare = self.depth.1 - self.depth.0 - 2. * (half.y + EDGE);
            if spare < 0. {
                continue;
            }
            let adjacent = if attempt < 2 && paired.is_some() && working::tableware(o.kind) {
                self.beside_last(room, half.x, r)
            } else {
                None
            };
            let Some(x) = adjacent.or_else(|| site(&self.gaps, half.x, r)) else {
                continue;
            };
            let z = match (attempt, paired) {
                (0 | 1, Some((_, z))) => {
                    (z + r.random_range(-0.012..0.012)).clamp(min, min + spare)
                }
                _ => min + spare * r.random_range(0.06..0.95),
            };
            o.position = support
                .transform()
                .transform_point(Vec3::new(x, support.size.y, z));
            o.yaw = support.yaw + yaw;
            if !self.clear(room, structure, o) {
                continue;
            }
            reserve(&mut self.gaps, x, half.x + EDGE);
            return true;
        }
        false
    }

    fn clear(
        &self,
        room: &IndoorManifest,
        structure: &PlacementStructure,
        o: &IndoorObject,
    ) -> bool {
        let (a, b) = o.bounds();
        let overlaps =
            |(min, max): (Vec3, Vec3)| a.cmplt(max + EDGE).all() && b.cmpgt(min - EDGE).all();
        !room
            .humans
            .iter()
            .any(|h| !h.neighbor && overlaps(h.bounds()))
            && !structure
                .get_or_init(|| room.camera_obstacles())
                .iter()
                .copied()
                .any(overlaps)
            && room.ornament_clear(o, &room.objects[self.support_id])
    }
}

fn reserve(gaps: &mut Vec<(f32, f32)>, x: f32, half: f32) {
    // Split in place. Even the smallest vessel is wider than 6 cm.
    for i in (0..gaps.len()).rev() {
        let (lo, hi) = gaps[i];
        if x - half < hi && x + half > lo {
            gaps[i].1 = x - half;
            if hi - (x + half) > 0.06 {
                gaps.push((x + half, hi));
            }
        }
    }
    gaps.retain(|&(lo, hi)| hi - lo > 0.06);
}

fn site(gaps: &[(f32, f32)], half: f32, r: &mut ChaCha8Rng) -> Option<f32> {
    // Weight by available travel so a small leftover gap isn't as likely
    // as a whole vacant bay, and a front row needn't start at the left end.
    let mut u = r.random::<f32>()
        * gaps
            .iter()
            .map(|&(a, b)| (b - a - half * 2.).max(0.))
            .sum::<f32>();
    for &(a, b) in gaps {
        let slack = (b - a - half * 2.).max(0.);
        if u < slack {
            return Some(a + half + u);
        }
        u -= slack;
    }
    None
}
