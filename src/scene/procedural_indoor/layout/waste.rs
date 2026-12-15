//! Optional, clearance-tested commercial waste/recycling pairs. Sampling is
//! local to the existing bin, so unsuccessful stations do not resample furniture.
use super::super::objects::containers::bins;
use super::*;

impl IndoorManifest {
    fn furnish_tray_side_bins(&mut self) {
        if self.generator_version < bins::CONTENTS_VERSION
            || !matches!(
                self.layout,
                IndoorLayout::Cafeteria | IndoorLayout::PublicSuite
            )
        {
            return;
        }
        for index in 0..self.functional_programs().len() {
            let zone = &self.functional_programs()[index];
            if zone.activity != IndoorLayout::Cafeteria {
                continue;
            }
            let Some(tray) = zone
                .members
                .iter()
                .map(|&id| &self.objects[id])
                .find(|o| o.kind == ObjectKind::TrayReturn)
            else {
                continue;
            };
            let mut rng = stream(tray.seed, u64::from_le_bytes(*b"Tray Bin"));
            if !rng.random_bool(0.72) {
                continue;
            }
            let size = Vec3::new(
                rng.random_range(0.32..0.50),
                rng.random_range(0.54..0.83),
                rng.random_range(0.29..0.49),
            );
            let mut bin = self.candidate(
                ObjectKind::TrashCan,
                Vec3::ZERO,
                size,
                tray.yaw + rng.random_range(-0.09..0.09),
                &mut rng,
            );
            bin.variant = bins::TRAY_SIDE | bins::WASTE_STATION;
            let first = if rng.random_bool(0.5) { 1. } else { -1. };
            let space = 0.5 * (size.x + tray.size.x) + rng.random_range(0.105..0.245);
            let structure = PlacementStructure::new();
            let align = 0.5 * (tray.size.z - size.z);
            let stagger = rng.random_range(-0.11..0.16);
            for (side, z) in [
                (first, stagger),
                (-first, stagger),
                (first, 0.),
                (-first, 0.),
            ] {
                let pos = tray
                    .transform()
                    .transform_point(Vec3::new(side * space, 0., align + z));
                bin.position = pos.with_y(self.floor_height(pos.xz()));
                let (lo, hi) = programs::access::bounds(&bin);
                if lo.xz().cmpge(zone.min).all()
                    && hi.xz().cmple(zone.max).all()
                    && self.placement_clear_with_structure(&bin, 0.035, false, &structure)
                {
                    self.assembly_diagnostics.programs[index]
                        .members
                        .push(bin.id);
                    self.objects.push(bin);
                    break;
                }
            }
        }
    }

    pub(super) fn furnish_waste_stations(&mut self) {
        self.furnish_tray_side_bins();
        let bins: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::TrashCan && !o.neighbor)
            .cloned()
            .collect();
        for original in bins.into_iter().take(3) {
            let mut r = stream(original.seed, 0x5741535445504149);
            let probability = if self.layout.is_public()
                || matches!(
                    self.layout,
                    IndoorLayout::OpenOffice
                        | IndoorLayout::Conference
                        | IndoorLayout::Breakroom
                        | IndoorLayout::Coworking
                        | IndoorLayout::Kitchen
                        | IndoorLayout::Kitchenette
                ) {
                0.62
            } else {
                0.28
            };
            if !r.random_bool(probability) {
                continue;
            }
            let first_side = if r.random_bool(0.5) { 1. } else { -1. };
            // The sampled product and spacing stay fixed across admission
            // attempts. Only its side/location changes; no shrink-to-fit bias.
            let gap = r.random_range(0.065..0.18);
            let stagger = r.random_range(-0.10..0.10) * original.size.z;
            let installation = original.variant & bins::TRAY_SIDE;
            let zone = if installation != 0 {
                self.functional_programs()
                    .iter()
                    .position(|z| z.members.contains(&original.id))
            } else {
                None
            };
            for side in [first_side, -first_side] {
                let offset = original.transform().rotation
                    * Vec3::new(side * (original.size.x + gap), 0., stagger);
                let mut partner = original.clone();
                partner.id = self.objects.len();
                partner.position += offset;
                partner.variant = installation | bins::WASTE_STATION | bins::RECYCLING;
                partner.interaction_target = Some(original.id);
                if let Some(index) = zone {
                    let z = &self.functional_programs()[index];
                    let (lo, hi) = programs::access::bounds(&partner);
                    if !lo.xz().cmpge(z.min).all() || !hi.xz().cmple(z.max).all() {
                        continue;
                    }
                }
                if self.placement_clear(&partner, 0.03)
                    && self.floor_support_clear(partner.bounds().0, partner.bounds().1)
                {
                    // Shared product geometry/finish, distinct role and aperture.
                    self.objects[original.id].variant = installation | bins::WASTE_STATION;
                    if let Some(index) = zone {
                        self.assembly_diagnostics.programs[index]
                            .members
                            .push(partner.id);
                    }
                    self.objects.push(partner);
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::validation;

    #[test]
    fn cafeteria_bins_share_the_return_front_and_preserve_clear_aisles_and_capacity() {
        let mut line_orders = [0; 2];
        let mut left = 0;
        let mut right = 0;
        let mut pairs = 0;
        let mut without = 0;
        for seed in 8040..8168 {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Cafeteria, 0.65, 0, 0.30)
                    .unwrap();
            validation::validate_layout(&room).unwrap();
            let zone = room
                .functional_programs()
                .iter()
                .find(|z| z.activity == IndoorLayout::Cafeteria)
                .unwrap();
            let tray = zone
                .members
                .iter()
                .map(|id| &room.objects[*id])
                .find(|o| o.kind == ObjectKind::TrayReturn)
                .unwrap();
            let counter = zone
                .members
                .iter()
                .map(|id| &room.objects[*id])
                .find(|o| o.kind == ObjectKind::ServiceCounter)
                .unwrap();
            let offset =
                counter.transform().rotation.inverse() * (tray.position - counter.position);
            line_orders[usize::from(offset.x > 0.)] += 1;
            let bins: Vec<_> = zone
                .members
                .iter()
                .map(|id| &room.objects[*id])
                .filter(|o| o.kind == ObjectKind::TrashCan && o.variant & bins::TRAY_SIDE != 0)
                .collect();
            assert!(bins.len() <= 2);
            if bins.is_empty() {
                without += 1;
                continue;
            }
            let seats = zone
                .members
                .iter()
                .map(|id| &room.objects[*id])
                .filter(|o| {
                    matches!(
                        o.kind,
                        ObjectKind::Chair | ObjectKind::Banquette | ObjectKind::BeamSeating
                    )
                })
                .count();
            assert_eq!(zone.realized_capacity(&room.objects), seats);
            let main = bins
                .iter()
                .copied()
                .find(|o| o.variant & bins::RECYCLING == 0)
                .unwrap();
            let local = tray
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(main.position);
            let side_gap = local.x.abs() - 0.5 * (main.size.x + tray.size.x);
            assert!((0.10..0.25).contains(&side_gap));
            if local.x < 0. {
                left += 1
            } else {
                right += 1
            }
            for bin in bins {
                let (lo, hi) = programs::access::bounds(bin);
                assert!(lo.xz().cmpge(zone.min).all() && hi.xz().cmple(zone.max).all());
                assert!(zone.reservations.iter().all(|r| !r.overlaps(lo, hi)));
                assert!(room.placement_clear(bin, 0.) && !room.entry_approach_overlaps(lo, hi));
                if bin.variant & bins::RECYCLING != 0 {
                    assert_eq!(bin.interaction_target, Some(main.id));
                    pairs += 1;
                }
            }
        }
        assert!(line_orders.iter().all(|&n| n >= 30), "{line_orders:?}");
        assert!(
            left > 2 && right > 2 && pairs > 2 && without > 12,
            "{left}/{right}/{pairs}/{without}"
        );
        eprintln!("128 cafeteria rooms: return before/after counter={line_orders:?}, left/right tray-end bins={left}/{right}, pairs={pairs}, without={without}");
    }
}
