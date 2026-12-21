//! Small works on sideboards, ledges and tables. Top geometry and clearance
//! use the same checks as elevated botany.
use super::*;
use crate::scene::procedural_indoor::{
    layout::equipment::services,
    objects::{self, presentation::artwork::stand},
    placement::rotated_half,
};
use rand::seq::SliceRandom;
pub(in crate::scene::procedural_indoor::layout) fn top_bounds(
    support: &IndoorObject,
    version: u32,
) -> (Vec2, Vec2) {
    let mut half = support.size.xz() * 0.5;
    if support.kind == ObjectKind::KitchenCounter {
        return objects::kitchen::counter_top_bounds(support);
    }
    if support.kind == ObjectKind::Bookcase
        && version >= objects::storage::bookcase::shelf_set::VERSION
    {
        return objects::storage::bookcase::parameters_at(support, version)
            .top_bounds(support.size);
    }
    if support.kind == ObjectKind::Cabinet
        && version < objects::storage::bookcase::shelf_set::VERSION
    {
        // Older proposals reserved swing room even on the full-width cap.
        let p = objects::storage::parameters(support);
        half.y -= support.size.x / p.columns as f32 * p.opening_radians.sin();
    }
    (-half, half)
}

impl IndoorManifest {
    /// Keep these optional, independently of the presentation program.
    /// Give every eligible top a turn without always filling the first shelf.
    pub(in crate::scene::procedural_indoor::layout) fn furnish_small_works(
        &mut self,
        structure: &[(Vec3, Vec3)],
    ) {
        use ObjectKind::*;
        let mut r = stream(self.seed, u64::from_le_bytes(*b"Curios  "));
        if self.density == 0. || !r.random_bool(f64::from(0.28 + 0.22 * self.density)) {
            return;
        }
        let mut remaining = 1 + usize::from(r.random_bool(0.34));
        let mut proposals = 0;
        // Starting at a random object in the manifest favoured the shelf
        // after a long run of unrelated hardware. Shuffle the hosts alone.
        let mut candidates = Vec::new();
        for support in &self.objects {
            let chance = match support.kind {
                WallShelf | Cabinet | Bookcase => 0.69,
                SideTable | DrawerUnit => 0.49,
                CoffeeTable => 0.35,
                Desk if !self.is_lecture_desk(support) => 0.13,
                _ => continue,
            };
            let too_high = if self.generator_version
                >= objects::storage::bookcase::shelf_set::VERSION
                && matches!(support.kind, WallShelf | Cabinet | Bookcase | DrawerUnit)
            {
                // The viewer sees a frame from the aisle. An elevated deck
                // can still hold a picture or a small sculpture, with fewer
                // such displays as the viewing angle becomes steeper.
                self.access_height(support)
                    > stream(support.seed, u64::from_le_bytes(*b"ViewWork"))
                        .random_range(1.60..2.22)
            } else {
                support.position.y + support.size.y > 1.77
            };
            if support.neighbor
                || too_high
                || !self.permits_table_item(support, WallArt)
                || self.reserved_landing(support)
            {
                continue;
            }
            candidates.push((support.id, chance));
        }
        candidates.shuffle(&mut r);
        for (id, chance) in candidates {
            let support = &self.objects[id];
            let mut rng = stream(support.seed, u64::from_le_bytes(*b"TrayArt "));
            if !rng.random_bool(chance) {
                continue;
            }
            proposals += 1;
            if let Some(piece) = self.small_work(support, structure, &mut rng) {
                self.objects.push(piece);
                remaining -= 1;
            }
            if remaining == 0 || proposals >= 4 {
                break;
            }
        }
    }

    fn small_work(
        &self,
        support: &IndoorObject,
        structure: &[(Vec3, Vec3)],
        rng: &mut ChaCha8Rng,
    ) -> Option<IndoorObject> {
        use ObjectKind::*;
        let (min, max) = top_bounds(support, self.generator_version);
        let desk = support.kind == Desk;
        let open = matches!(support.kind, CoffeeTable | SideTable);
        let span = max - min;
        // Keep the work surface of a desk clear. Face a personal picture
        // toward the operator instead of uniformly facing the room centre.
        let viewer = if desk {
            Some(
                self.objects
                    .iter()
                    .find(|o| o.kind == Chair && o.interaction_target == Some(support.id))?
                    .position,
            )
        } else {
            None
        };
        let top = support.position.y + support.size.y;
        let sculpture = !desk
            && span.x > 0.24
            && span.y > 0.18
            && rng.random_bool(if open { 0.68 } else { 0.49 });
        // Low bronzes and ceramics suit a conversation table particularly
        // well. Keep the proportion choice through every placement attempt
        // so that a tight top cannot keep resampling it towards tall pieces.
        let low = sculpture
            && stream(support.seed, u64::from_le_bytes(*b"LowCast ")).random_bool(if open {
                0.53
            } else {
                0.29
            });
        for _ in 0..6 {
            let size = if sculpture {
                // A small ledge can carry a fired figurine even when it
                // cannot take the footprint of a coffee-table sculpture.
                // Size the whole piece from its base before rotating it.
                let depth = rng.random_range(0.105..(span.y - 0.055).min(0.39));
                let width = depth * rng.random_range(if low { 1.15..2.12 } else { 0.82..1.78 });
                if !(0.12..0.54).contains(&width) {
                    continue;
                }
                let height = if low {
                    width * rng.random_range(0.46..1.01)
                } else {
                    (depth * width).sqrt() * rng.random_range(0.92..2.45)
                };
                let min_height = if low { 0.11 } else { 0.14 };
                if !(min_height..0.62).contains(&height) {
                    continue;
                }
                Vec3::new(width, height, depth)
            } else {
                let height = rng.random_range(0.15..if desk { 0.29 } else { 0.43 });
                let width = height * rng.random_range(0.62..1.71);
                if !(0.13..0.52).contains(&width) {
                    continue;
                }
                Vec3::new(width, height, height * rng.random_range(0.33..0.56))
            };
            if top + size.y > self.room_size.y - 0.11 {
                continue;
            }
            let yaw = if open {
                rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)
            } else {
                rng.random_range(-0.48..0.48)
            };
            let inset = rotated_half(size.xz(), yaw) + Vec2::splat(0.021);
            if span.cmple(2. * inset).any() {
                continue;
            }
            let mut uv = Vec2::new(rng.random(), rng.random());
            if desk {
                uv.x = if uv.x > 0.5 {
                    0.77 + 0.23 * uv.x
                } else {
                    0.23 * uv.x
                };
            }
            let xy = min + inset + (span - 2. * inset) * uv;
            let at = support
                .transform()
                .transform_point(Vec3::new(xy.x, support.size.y, xy.y));
            let facing = if let Some(eye) = viewer {
                let delta = eye - at;
                yaw * 0.45 + delta.x.atan2(delta.z)
            } else {
                yaw + support.yaw
            };
            let kind = if sculpture { Sculpture } else { WallArt };
            let mut item = self.candidate(kind, at, size, facing, rng);
            if !sculpture {
                item.variant += stand::FIRST;
            }
            item.solid = false;
            item.support = Some(support.id);
            if !self.ornament_clear(&item, support) {
                continue;
            }
            let (lo, hi) = item.bounds();
            if !structure.iter().any(|&(a, b)| {
                lo.cmplt(b + Vec3::splat(0.025)).all() && hi.cmpgt(a - Vec3::splat(0.025)).all()
            }) {
                return Some(item);
            }
        }
        None
    }

    pub(in crate::scene::procedural_indoor::layout) fn ornament_clear(
        &self,
        item: &IndoorObject,
        support: &IndoorObject,
    ) -> bool {
        if !self.prop_clear(item, support, 0.012)
            || !super::workstations::operator_clear(self, support, item)
            || self.hides_installed_work(item)
            || self.blocked_front(item)
        {
            return false;
        }
        let (lo, hi) = item.bounds();
        // Tall items must also miss unrelated upper cabinets and items on
        // adjacent supports, which the same-top clutter test does not cover.
        !self
            .objects
            .iter()
            .filter(|o| o.id != support.id && o.id != item.id && o.neighbor == item.neighbor)
            .any(|o| {
                if services::reserves_access(o) {
                    return !services::clears_installation(self, o, (lo, hi));
                }
                o.obstacle_bounds().into_iter().any(|(a, b)| {
                    lo.cmplt(b + Vec3::splat(0.012)).all() && hi.cmpgt(a - Vec3::splat(0.012)).all()
                })
            })
    }
}
