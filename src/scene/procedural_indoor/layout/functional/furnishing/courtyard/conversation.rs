//! Small groups of lounge chairs or loveseats around a weatherproof low
//! table. Guests can approach from the free end without crossing a bed.
use super::*;
use crate::scene::procedural_indoor::objects::tables::garden;

pub(super) fn capacity(s: &IndoorManifest, roof: CourtyardRoof, rng: &mut ChaCha8Rng) -> usize {
    if s.generator_version < OPEN_EDGE_VERSION {
        return (s.density * 3.2 + rng.random_range(1.3..3.4)).round() as usize;
    }
    // Wider galleries also take furniture, with less room than the open
    // plaza. Keep quiet and busy lots at each scale.
    let usable = s.room_size.xz().element_product() * 0.65 + roof.open_area_m2() * 0.35;
    let service = rng.random_range(0.33..1.74);
    // A building entrance or a planted passage can be busy without seats.
    // Keep this choice independent of the nursery and seating catalogues.
    if stream(s.seed, u64::from_le_bytes(*b"FreeWalk")).random::<f32>() < 0.17 - 0.11 * s.density {
        return 0;
    }
    let target = 0.67 + (1.19 + 3.78 * s.density) * service * (usable / 147.).sqrt();
    target.round().clamp(1., 12.) as usize
}

impl IndoorManifest {
    pub(super) fn conversation_groups(
        &mut self,
        available: usize,
        structure: &PlacementStructure,
    ) -> usize {
        if self.generator_version < OPEN_EDGE_VERSION || available < 2 {
            return 0;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"DeckClub"));
        if !r.random_bool(0.57) {
            return 0;
        }
        let lot = r.random();
        let depth = r.random_range(0.61..0.76);
        let height = r.random_range(0.76..0.94);
        let groups = 1 + usize::from(available >= 5 && r.random_bool(0.54));
        let mut placed = 0;
        for _ in 0..groups {
            let want = (available - placed).min(if r.random_bool(0.62) { 3 } else { 2 });
            if want < 2 {
                break;
            }
            let size = Vec3::new(
                r.random_range(0.76..1.43),
                r.random_range(0.335..0.464),
                r.random_range(0.48..0.77),
            );
            let extent = (self.room_size.xz() * 0.5 - 2.02).max(Vec2::ZERO);
            for _ in 0..12 {
                let site = extent * Vec2::new(r.random_range(-1.0..1.0), r.random_range(-1.0..1.0));
                let yaw = r.random_range(-PI..PI);
                let proposal = FloorProposal {
                    kind: ObjectKind::CoffeeTable,
                    position: site.extend(0.).xzy(),
                    size,
                    yaw,
                };
                let Some(id) = self.public_fit_at_offsets(
                    0,
                    proposal,
                    &mut r,
                    structure,
                    &[Vec2::ZERO],
                    |o| {
                        o.variant = garden::LOW_TABLE;
                        o.finish_seed = Some(lot);
                        true
                    },
                ) else {
                    continue;
                };
                let table = self.objects[id].clone();
                // Include facing pairs, right-angle arrangements and three
                // sides. The other short end stays open for an approach.
                let end = if r.random_bool(0.5) { 1. } else { -1. };
                let mut sides = [0., PI, end * 0.5 * PI];
                if r.random_bool(0.5) {
                    sides.swap(0, 1);
                }
                if r.random_bool(0.46) {
                    sides.swap(1, 2);
                }
                let mut accepted = 0;
                for side in sides.into_iter().take(want) {
                    let bank = if side.abs() != PI * 0.5 && r.random_bool(0.59) {
                        r.random_range(1.36..2.18)
                    } else {
                        r.random_range(0.856..1.04)
                    };
                    let angle = side + r.random_range(-0.225..0.225);
                    let (s, c) = angle.sin_cos();
                    let reach = 0.5 * (size.x * s.abs() + size.z * c.abs() + depth);
                    let shift = r.random_range(-0.20..0.20);
                    let offset = Quat::from_rotation_y(angle)
                        * Vec3::new(shift, 0., -reach - r.random_range(0.45..0.76));
                    let proposal = FloorProposal {
                        kind: ObjectKind::Bench,
                        position: table.transform().transform_point(offset),
                        size: Vec3::new(bank, height, depth),
                        yaw: yaw + angle,
                    };
                    if self
                        .public_fit_at_offsets(0, proposal, &mut r, structure, &[Vec2::ZERO], |o| {
                            o.variant = bench::CLUB;
                            o.finish_seed = Some(lot);
                            o.interaction_target = Some(id);
                            bench::terrace::paired(o, &table)
                        })
                        .is_some()
                    {
                        accepted += 1;
                    }
                }
                if accepted >= 2 {
                    let free = [true, false]
                        .map(|side| dining::end_access(&table, side))
                        .into_iter()
                        .find(|apron| {
                            self.clear_front(
                                &self.functional_programs()[0],
                                apron,
                                table.position.y,
                                structure.get_or_init(|| self.columns()),
                            )
                        });
                    if let Some(apron) = free {
                        self.assembly_diagnostics.programs[0]
                            .reservations
                            .push(apron);
                        self.courtyard_table_items(&table, accepted);
                        placed += accepted;
                        break;
                    }
                }
                self.objects.truncate(id);
            }
        }
        placed
    }
}

pub(super) fn seating_valid<'a>(
    scene: &IndoorManifest,
    p: &ProgramAssembly,
    aprons: &mut impl Iterator<Item = &'a Reservation>,
) -> bool {
    let members = || p.members.iter().map(|&id| &scene.objects[id]);
    for o in members() {
        if garden::low_table(o) {
            let entry = aprons.next();
            if scene.generator_version < OPEN_EDGE_VERSION
                || ![true, false]
                    .into_iter()
                    .any(|end| entry == Some(&dining::end_access(o, end)))
                || members()
                    .filter(|b| bench::terrace::paired(b, o))
                    .take(2)
                    .count()
                    != 2
            {
                return false;
            }
        } else if o.kind == ObjectKind::Bench && o.variant == bench::CLUB {
            let valid = o
                .interaction_target
                .and_then(|id| scene.objects.get(id))
                .is_some_and(|table| {
                    p.members.contains(&table.id) && bench::terrace::paired(o, table)
                });
            if !valid {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests;
