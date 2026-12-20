//! Seating for small cafés where the queue leaves room on just one
//! side of a table. Keep both guests clear of the service routes.
use super::*;

impl IndoorManifest {
    pub(in super::super) fn recover_shared_table(
        &mut self,
        index: usize,
        first: usize,
        rng: &mut ChaCha8Rng,
    ) {
        let program = &self.assembly_diagnostics.programs[index];
        let mut seats = self.objects[first..]
            .iter()
            .filter(|o| program.counts_toward_capacity(o));
        // Only replace a trailing, incomplete table group with no dependents.
        let start = if let Some(seat) = seats.next() {
            let Some(table) = seat.interaction_target else {
                return;
            };
            if seats.next().is_some()
                || seat.kind != ObjectKind::Chair
                || seat.id + 1 != self.objects.len()
                || table < first
                || table + 1 != seat.id
                || self.objects[table].kind != ObjectKind::Table
            {
                return;
            }
            table
        } else {
            self.objects.len()
        };
        // Cut out individual reservations. The bounding rectangle of all
        // service equipment can hide useful space alongside a queue barrier.
        let mut free = vec![Rect::from_corners(program.min, program.max)];
        for route in &program.reservations {
            bays::subtract(&mut free, route.min, route.max);
        }
        let before = self.objects.split_off(start);
        let stock = variation::Collection::sample(self.seed, index);
        let chair = stock.chair(rng);
        let top = stock.table(0.96, rng);
        let linens = self.dining_linens(index);
        let structure = PlacementStructure::new();
        for bay in free.into_iter().take(8) {
            let center = Vec3::new(bay.center().x, 0., bay.center().y);
            for yaw in [PI * 0.5, -PI * 0.5, PI, 0.] {
                let rotation = Quat::from_rotation_y(yaw);
                // Slide the top along its edge to miss queue hardware,
                // leaving the chairs centred together in the bay.
                for shift in [0., -0.11, 0.11, -0.22, 0.22] {
                    let position = center - rotation * Vec3::new(shift, 0., (chair.z + 0.06) * 0.5);
                    let Some(id) = self.public_fit_at_offsets(
                        index,
                        FloorProposal {
                            kind: ObjectKind::Table,
                            position,
                            size: top,
                            yaw,
                        },
                        rng,
                        &structure,
                        &[Vec2::ZERO],
                        |_| true,
                    ) else {
                        continue;
                    };
                    if let Some(service) = &linens {
                        service.lay(&mut self.objects[id]);
                    }
                    let table = self.objects[id].clone();
                    let pair = [-1., 1.].into_iter().all(|side| {
                        let local = Vec3::new(
                            shift + side * (chair.x + 0.052) * 0.5,
                            0.,
                            (top.z + chair.z) * 0.5 + 0.06,
                        );
                        let position = table.transform().transform_point(local);
                        self.public_fit_at_offsets(
                            index,
                            FloorProposal {
                                kind: ObjectKind::Chair,
                                position,
                                size: chair,
                                yaw,
                            },
                            rng,
                            &structure,
                            &[Vec2::ZERO],
                            |o| {
                                o.variant = 3;
                                o.interaction_target = Some(id);
                                station_clear(&table, o, local.xz())
                            },
                        )
                        .is_some()
                    });
                    if pair {
                        return;
                    }
                    self.objects.truncate(start);
                }
            }
        }
        self.objects.extend(before);
    }
}
