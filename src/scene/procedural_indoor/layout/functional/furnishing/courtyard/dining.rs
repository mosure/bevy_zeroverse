//! A table and its freestanding benches are installed as one purchase, with
//! separate instance IDs. Leave one end free for standing or pulling up a seat.
use super::*;
use crate::scene::procedural_indoor::objects::tables::garden;

pub(super) fn end_access(table: &IndoorObject, positive: bool) -> Reservation {
    let (lo, hi) = table.bounds();
    let axis = usize::from(table.yaw.sin().abs() > table.yaw.cos().abs());
    let across = 1 - axis;
    let mut min = table.position.xz();
    let mut max = min;
    if positive {
        min[axis] = hi.xz()[axis] + 0.055;
        max[axis] = min[axis] + 0.78;
    } else {
        max[axis] = lo.xz()[axis] - 0.055;
        min[axis] = max[axis] - 0.78;
    }
    min[across] -= 0.42;
    max[across] += 0.42;
    Reservation {
        role: ReservationRole::SeatingAccess,
        min,
        max,
    }
}

/// Replay the physical relationships from archived transforms and instance IDs.
pub(in crate::scene::procedural_indoor::layout::functional) fn seating_valid(
    scene: &IndoorManifest,
    program: &ProgramAssembly,
    walk: &[Reservation],
) -> bool {
    let Some(mut aprons) = program.reservations.strip_prefix(walk).map(|r| r.iter()) else {
        return false;
    };
    let members = || program.members.iter().map(|&id| &scene.objects[id]);
    for object in members().filter(|o| o.variant == garden::VARIANT) {
        if object.kind == ObjectKind::Bench {
            let Some(table) = object
                .interaction_target
                .and_then(|id| scene.objects.get(id))
            else {
                return false;
            };
            if !program.members.contains(&table.id)
                || !garden::GardenFurniture::paired(object, table)
            {
                return false;
            }
        } else if object.kind == ObjectKind::Table {
            let access = aprons.next();
            if ![false, true]
                .into_iter()
                .any(|end| access == Some(&end_access(object, end)))
                || !members().any(|b| {
                    b.kind == ObjectKind::Bench
                        && b.variant == garden::VARIANT
                        && b.interaction_target == Some(object.id)
                })
            {
                return false;
            }
        }
    }
    if !bistro::seating_valid(scene, program, &mut aprons)
        || !conversation::seating_valid(scene, program, &mut aprons)
    {
        return false;
    }
    aprons.next().is_none()
}

impl IndoorManifest {
    pub(super) fn courtyard_dining(
        &mut self,
        roof: CourtyardRoof,
        stations: usize,
        probability: f64,
        structure: &PlacementStructure,
    ) -> usize {
        if self.generator_version < garden::INTRODUCED {
            return 0;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"YardCafe"));
        if !r.random_bool(probability) {
            return 0;
        }
        let product = r.random::<u64>();
        let orders = 1 + usize::from(stations >= 4 && r.random_bool(0.41));
        let half = self.room_size.xz() * 0.5;
        let mut seated = 0;
        for _ in 0..orders {
            let size = Vec3::new(
                r.random_range(1.26..2.78),
                r.random_range(0.715..0.805),
                r.random_range(0.70..0.98),
            );
            let seat = Vec3::new(
                size.x * r.random_range(0.72..0.99),
                r.random_range(0.421..0.480),
                r.random_range(0.34..0.49),
            );
            let two_sides = stations - seated >= 2 && r.random_bool(0.77);
            let in_garden = r.random_bool(0.31);
            for _ in 0..8 {
                let side = r.random_range(0..4);
                let normal = side / 2;
                let along = 1 - normal;
                let sign = if side % 2 == 0 { -1. } else { 1. };
                let edge = if sign < 0. {
                    roof.min[normal]
                } else {
                    roof.max[normal]
                };
                let mut pos = Vec2::ZERO;
                pos[along] = r.random_range(roof.min[along]..roof.max[along]);
                pos[normal] = if in_garden {
                    edge - sign * r.random_range(0.55..1.65)
                } else {
                    edge + (sign * half[normal] - edge) * r.random_range(0.36..0.71)
                };
                let yaw = (if normal == 0 { FRAC_PI_2 } else { 0. })
                    + r.random_range(-0.24..0.24)
                    + if r.random_bool(0.5) { PI } else { 0. };
                let proposal = FloorProposal {
                    kind: ObjectKind::Table,
                    position: Vec3::new(pos.x, 0., pos.y),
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
                        o.variant = garden::VARIANT;
                        o.finish_seed = Some(product);
                        true
                    },
                ) else {
                    continue;
                };
                let table = self.objects[id].clone();
                let first_side = if r.random_bool(0.5) { -1. } else { 1. };
                let mut n = 0;
                for side in [first_side, -first_side] {
                    // Some benches have been pulled out and turned. Leave knee
                    // room even at the near end of a skewed seat.
                    let turn: f32 = if r.random_bool(0.31) {
                        r.random_range(-0.165..0.165)
                    } else {
                        r.random_range(-0.055..0.055)
                    };
                    let along = (size.x - seat.x) * 0.36 + 0.09;
                    let gap = if self.generator_version
                        >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION
                    {
                        // A freestanding bench can sit further out than a
                        // fixed picnic set. Leave space to swing a leg past
                        // the trestle and retain some close-in installations.
                        r.random_range(0.14..0.302)
                    } else {
                        r.random_range(0.135..0.235)
                    } + turn.sin().abs() * seat.x * 0.22;
                    let offset = Vec3::new(
                        r.random_range(-along..along),
                        0.,
                        side * ((size.z + seat.z) * 0.5 + gap),
                    );
                    let proposal = FloorProposal {
                        kind: ObjectKind::Bench,
                        position: table.transform().transform_point(offset),
                        size: seat,
                        yaw: yaw + if side > 0. { PI } else { 0. } + turn,
                    };
                    if self
                        .public_fit_at_offsets(0, proposal, &mut r, structure, &[Vec2::ZERO], |o| {
                            o.variant = garden::VARIANT;
                            o.finish_seed = Some(product);
                            o.interaction_target = Some(id);
                            garden::GardenFurniture::paired(o, &table)
                        })
                        .is_some()
                    {
                        n += 1;
                        if !two_sides {
                            break;
                        }
                    }
                }
                let positive = r.random_bool(0.5);
                let access = [positive, !positive]
                    .map(|end| end_access(&table, end))
                    .into_iter()
                    .find(|a| {
                        self.clear_front(
                            &self.functional_programs()[0],
                            a,
                            table.position.y,
                            structure.get_or_init(|| self.columns()),
                        )
                    });
                if let Some(access) = access.filter(|_| n != 0) {
                    self.assembly_diagnostics.programs[0]
                        .reservations
                        .push(access);
                    self.courtyard_table_items(&table, n);
                    seated += n;
                    break;
                }
                // These two kinds have no admission side effects. Until a bench
                // and an approach fit, none of this order belongs to the program.
                self.objects.truncate(id);
            }
            if seated == stations {
                break;
            }
        }
        seated
    }

    pub(super) fn courtyard_table_items(&mut self, table: &IndoorObject, seats: usize) {
        // Assignment is per table in the common clutter policy. Each item
        // also needs a physical footprint and a free place near its user.
        let mut r = stream(table.seed, u64::from_le_bytes(*b"YardMeal"));
        let footprint = table.size;
        let count = (self.clutter.sample(table.seed) * (footprint.x * 1.8)).round() as usize;
        for i in 0..count {
            let (kind, size) = match r.random_range(0..5) {
                0 => (ObjectKind::Notebook, Vec3::new(0.18, 0.016, 0.24)),
                1 => (ObjectKind::Phone, Vec3::new(0.077, 0.009, 0.151)),
                2 => (ObjectKind::WaterBottle, Vec3::new(0.082, 0.235, 0.082)),
                3 => (ObjectKind::CoffeeCup, Vec3::new(0.091, 0.124, 0.091)),
                _ => (ObjectKind::Mug, Vec3::new(0.122, 0.098, 0.091)),
            };
            let scale = r.random_range(0.86..1.15);
            let seat = &self.objects[table.id + 1 + i % seats];
            let local = table.transform().rotation.inverse() * (seat.position - table.position);
            let offset = if table.variant == garden::VARIANT {
                Vec3::new(
                    footprint.x * r.random_range(-0.36..0.36),
                    0.,
                    local.z.signum() * footprint.z * r.random_range(0.04..0.31),
                )
            } else {
                // Drink or book beside a particular seat, clear of the parasol.
                let axis = local.xz().normalize_or_zero();
                let reach =
                    axis * r.random_range(0.19..0.32) + axis.perp() * r.random_range(-0.14..0.14);
                Vec3::new(reach.x * footprint.x, 0., reach.y * footprint.z)
            };
            let yaw = r.random_range(-PI..PI);
            self.program_prop(table, kind, offset, size * scale, yaw, &mut r);
        }
    }
}
