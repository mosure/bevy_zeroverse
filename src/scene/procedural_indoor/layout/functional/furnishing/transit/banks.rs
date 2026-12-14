//! Fit complete lift cores to the free edges of a landing. Each car keeps its
//! own dimensions. Coplanar banks share the masonry face, not the box centre.
use super::*;
use rand::seq::SliceRandom;

#[derive(Clone, Copy)]
struct Line {
    // Point on the facade, centred along the usable edge.
    centre: Vec2,
    forward: Vec2,
    half_width: f32,
}

impl Line {
    fn on_edge(min: Vec2, max: Vec2, forward: Vec2, depth: f32, inset: f32) -> Self {
        let half = (max - min) * 0.5;
        let centre = (min + max) * 0.5 - forward * (half.dot(forward.abs()) - 0.98 * depth - inset);
        Self {
            centre,
            forward,
            half_width: half.dot(forward.perp().abs()),
        }
    }

    fn proposal(self, size: Vec3, along: f32) -> Option<FloorProposal> {
        if along.abs() + size.x * 0.5 + 0.01 > self.half_width {
            return None;
        }
        let pos = self.centre + along * self.forward.perp() - self.forward * (0.48 * size.z);
        Some(FloorProposal {
            kind: ObjectKind::Elevator,
            position: Vec3::new(pos.x, 0., pos.y),
            size,
            yaw: self.forward.x.atan2(self.forward.y),
        })
    }
}

/// Occupied range along one installed row. Each opposing row has its own
/// product widths, so offsets measured from the opposite bank are not pitches.
struct Extent {
    left: f32,
    right: f32,
}

impl Extent {
    fn occupied(centre: f32, width: f32) -> Self {
        Self {
            left: centre - width * 0.5,
            right: centre + width * 0.5,
        }
    }

    fn extend(&mut self, width: f32, gap: f32, mut try_slot: impl FnMut(f32) -> bool) -> bool {
        let before = self.left - gap - width * 0.5;
        let after = self.right + gap + width * 0.5;
        let order = if self.left + self.right >= 0. {
            [before, after]
        } else {
            [after, before]
        };
        if let Some(x) = order.into_iter().find(|&x| try_slot(x)) {
            self.left = self.left.min(x - width * 0.5);
            self.right = self.right.max(x + width * 0.5);
            return true;
        }
        false
    }
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout::functional::furnishing) fn install_lift_bank(
        &mut self,
        index: usize,
        first: Vec3,
    ) -> bool {
        let program = &mut self.assembly_diagnostics.programs[index];
        let (min, max) = (program.min, program.max);
        let mut plan = stream(
            self.seed,
            u64::from_le_bytes(*b"LiftBank") ^ program.zone as u64,
        );
        let mut stock = stream(
            self.seed,
            u64::from_le_bytes(*b"LiftCars") ^ program.zone as u64,
        );
        let mut edges = [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y];
        edges.shuffle(&mut plan);
        let mut cars = [first; 4];
        let count = 1
            + usize::from(plan.random_bool(0.75))
            + usize::from(plan.random_bool(0.38 + 0.28 * f64::from(self.density)))
            + usize::from((max - min).element_product() > 74. && plan.random_bool(0.18));
        program.requested_capacity = count;
        let mut depth = first.z;
        for size in &mut cars[1..count] {
            *size = geometry::dimensions(ObjectKind::Elevator, plan.random());
            depth = depth.max(size.z);
        }
        // A narrow movement joint between piers, or a usable gap between
        // independent shafts. Avoid person-sized slots too narrow to enter.
        let pitch = if stream(self.seed, u64::from_le_bytes(*b"LiftGaps") ^ index as u64)
            .random_bool(0.12)
        {
            plan.random_range(0.90..1.48)
        } else {
            plan.random_range(0.0015..0.0045)
        };
        let inset = plan.random_range(0.04..0.23);
        let prefer_pair = count > 1 && plan.random_bool(0.32);
        let hand = if plan.random_bool(0.5) { 1. } else { -1. };
        let structure = PlacementStructure::new();
        let mut place = |scene: &mut Self, row: Line, size, along| {
            row.proposal(size, along).is_some_and(|site| {
                scene
                    .public_fit_at_offsets(
                        index,
                        site,
                        &mut stock,
                        &structure,
                        &[Vec2::ZERO],
                        |_| true,
                    )
                    .is_some()
            })
        };
        for forward in edges {
            let row = Line::on_edge(min, max, forward, depth, inset);
            let half = row.half_width - first.x * 0.5 - 0.025;
            if half < 0. {
                continue;
            }
            // Leave room at either end for the next independently sized core.
            let fraction = if count == 1 || prefer_pair {
                plan.random_range(0.0..0.94)
            } else {
                plan.random_range(0.48..0.96)
            };
            let start = hand * half * fraction;
            let Some(origin) = [start, -start, 0., hand * half, -hand * half]
                .into_iter()
                .find(|&along| place(self, row, first, along))
            else {
                continue;
            };
            let facing = Line::on_edge(min, max, -forward, depth, inset);
            // Keep a shared aisle between the facing doorways even where their
            // individual door reservations would otherwise both fit.
            let paired = (facing.centre - row.centre).dot(forward) >= 2.3;
            let mut primary = Extent::occupied(origin, first.x);
            let mut opposite: Option<Extent> = None;
            for (i, &size) in cars[1..count].iter().enumerate() {
                let favour_opposite = prefer_pair && paired && i == 0;
                if !favour_opposite && primary.extend(size.x, pitch, |x| place(self, row, size, x))
                {
                    continue;
                }
                if !paired {
                    continue;
                }
                if let Some(span) = &mut opposite {
                    span.extend(size.x, pitch, |x| place(self, facing, size, x));
                } else if place(self, facing, size, -origin) {
                    opposite = Some(Extent::occupied(-origin, size.x));
                } else if favour_opposite {
                    primary.extend(size.x, pitch, |x| place(self, row, size, x));
                }
            }
            return true;
        }
        // Uniform retries mostly land on the same aisle or low beam. Sample
        // *free centre regions* first. Use the smallest admissible height in
        // this broad phase. The ordinary fit still tries a full shaft, then
        // checks the actual compact roof, access and obstructions.
        let minimum = Vec3::new(
            geometry::elevator::MIN_FOOTPRINT.x,
            geometry::elevator::MIN_CORE_HEIGHT,
            geometry::elevator::MIN_FOOTPRINT.y,
        );
        for fraction in [0., 0.35, 0.70, 1.] {
            let size = first.max(minimum).lerp(minimum, fraction).max(minimum);
            for forward in edges {
                let yaw = forward.x.atan2(forward.y);
                let points =
                    recovery::anchor_points(self, index, size.with_y(minimum.y), yaw, &mut plan);
                for point in points {
                    let site = FloorProposal {
                        kind: ObjectKind::Elevator,
                        position: Vec3::new(point.x, 0., point.y),
                        size,
                        yaw,
                    };
                    let found = if fraction == 0. {
                        // Sample the interior and immediate neighbourhood of
                        // the bay before considering a smaller product.
                        self.public_fit_with_structure(index, site, &mut stock, &structure, |_| {
                            true
                        })
                    } else {
                        self.public_fit_at_offsets(
                            index,
                            site,
                            &mut stock,
                            &structure,
                            &[Vec2::ZERO],
                            |_| true,
                        )
                    };
                    if found.is_some() {
                        return true;
                    }
                }
            }
        }
        // The existing bounded full-height, compact and alternative-aisle
        // searches remain available for constrained required installations.
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::validation::validate_layout;

    #[test]
    fn lift_banks_vary_the_edge_and_car_but_fit_every_entrance_and_station() {
        let mut sides = [0; 4];
        let (mut singles, mut aligned, mut opposed, mut widened) = (0, 0, 0, 0);
        for i in 0..96 {
            let seed = 472000 + i as u64;
            let density = [0.2, 0.45, 0.7, 1.][(i + i / 11) % 4];
            let s = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::ElevatorLanding,
                density,
                0,
                0.,
            )
            .unwrap();
            validate_layout(&s).unwrap();
            let p = &s.functional_programs()[0];
            let cars = p
                .members
                .iter()
                .map(|&id| &s.objects[id])
                .filter(|o| o.kind == ObjectKind::Elevator)
                .collect::<Vec<_>>();
            assert!((1..=4).contains(&cars.len()) && cars.len() <= p.requested_capacity);
            singles += usize::from(cars.len() == 1);
            let mut routes = p
                .reservations
                .iter()
                .filter(|r| r.role == ReservationRole::DoorApproach);
            for (j, &car) in cars.iter().enumerate() {
                let front = car.transform().rotation * Vec3::Z;
                sides[((car.yaw / FRAC_PI_2).round() as i32).rem_euclid(4) as usize] += 1;
                let route = routes.next().unwrap();
                let entrance = geometry::elevator::parameters(car);
                let station = geometry::elevator::Station::for_object(car);
                widened += usize::from(door_approach(car, BANK_VERSION - 1) != *route);
                for x in [
                    (entrance.portal_left * 0.84 - 0.016) * car.size.x,
                    (entrance.portal_right * 0.84 + 0.016) * car.size.x,
                    station.plate_center_m.x - station.plate_size_m.x * 0.5,
                    station.plate_center_m.x + station.plate_size_m.x * 0.5,
                ] {
                    for extra in [0.04, 1.04] {
                        let point = car
                            .transform()
                            .transform_point(Vec3::new(x, 0., car.size.z * 0.5 + extra))
                            .xz();
                        assert!(
                            point.cmpge(route.min).all() && point.cmple(route.max).all(),
                            "seed {seed}"
                        );
                    }
                }
                for &other in &cars[..j] {
                    let relative = (other.position - car.position).dot(front);
                    if front.dot(other.transform().rotation * Vec3::Z) < -0.99 {
                        assert!(relative - 0.48 * (car.size.z + other.size.z) > 2.299);
                        opposed += 1;
                    } else {
                        assert!((relative + 0.48 * (other.size.z - car.size.z)).abs() < 0.00001);
                        if (car.size.z - other.size.z).abs() > 0.10
                            && (car.size.x - other.size.x).abs() > 0.10
                        {
                            aligned += 1;
                        }
                    }
                }
            }
            assert!(routes.next().is_none());
        }
        assert!(sides.into_iter().all(|count| count >= 8));
        assert!(singles >= 10 && aligned >= 12 && opposed >= 10 && widened >= 30);
    }

    #[test]
    fn a_pair_of_opposed_rows_has_joints_or_a_usable_passage_and_no_intersection() {
        for seed in [472009, 472024, 472041, 472080, 472123] {
            let i = seed - 472000;
            let density = [0.2, 0.45, 0.7, 1.][((i + i / 11) % 4) as usize];
            let scene = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::ElevatorLanding,
                density,
                0,
                0.,
            )
            .unwrap();
            let cars: Vec<_> = scene
                .objects
                .iter()
                .filter(|car| car.kind == ObjectKind::Elevator && !car.neighbor)
                .collect();
            for (j, &a) in cars.iter().enumerate() {
                for &b in &cars[..j] {
                    if geometry::elevator::shared_facade(a, b) {
                        let gap = (a.position - b.position)
                            .dot(a.transform().rotation * Vec3::X)
                            .abs()
                            - 0.5 * (a.size.x + b.size.x);
                        assert!(
                            (0.001..0.005).contains(&gap) || gap >= 0.89,
                            "seed {seed}, gap {gap}"
                        );
                        assert!(scene.placement_clear(a, 0.));
                        let mut intruder = b.clone();
                        intruder.position = a.position;
                        assert!(!scene.placement_clear(&intruder, 0.));
                    }
                }
            }
        }
    }

    #[test]
    fn directory_does_not_take_the_cooler_approach_and_lost_lift_access_is_rejected() {
        let mut s =
            IndoorManifest::generate_with_humans(472321, IndoorLayout::ElevatorLanding, 0.7, 0, 0.)
                .unwrap();
        validate_layout(&s).unwrap();
        for kind in [ObjectKind::WaterCooler, ObjectKind::InformationStand] {
            assert!(s.objects.iter().any(|o| o.kind == kind && !o.neighbor));
        }
        let p = &mut s.assembly_diagnostics.programs[0];
        let route = p
            .reservations
            .iter_mut()
            .find(|r| r.role == ReservationRole::DoorApproach)
            .unwrap();
        route.min.x += 0.01;
        assert!(s
            .validate_public_programs()
            .unwrap_err()
            .contains("lift approach"));
    }
}
