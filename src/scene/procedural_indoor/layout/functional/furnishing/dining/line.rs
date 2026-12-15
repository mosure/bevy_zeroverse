//! Service is laid out as a single installation. The local +Z edge is the
//! customer face regardless of which bank or wall accepted the fixtures.
use super::*;

pub(in super::super::super) const SERVICE_VERSION: u32 = 482;
pub(in super::super) const COUNTER_APRON_M: f32 = 1.04;

#[derive(Clone, Copy)]
pub(in super::super) struct Front {
    pub depth: usize,
    pub along: usize,
    pub sign: f32,
}

impl Front {
    pub(in super::super) fn of(o: &IndoorObject) -> Self {
        let (s, c) = o.yaw.sin_cos();
        let depth = usize::from(c.abs() >= s.abs());
        Self {
            depth,
            along: 1 - depth,
            sign: [s, c][depth].signum(),
        }
    }

    fn apron(self, o: &IndoorObject, distance: f32) -> Reservation {
        let (lo, hi) = o.bounds();
        let (mut min, mut max) = (lo.xz(), hi.xz());
        if self.sign > 0. {
            min[self.depth] = max[self.depth];
            max[self.depth] += distance;
        } else {
            max[self.depth] = min[self.depth];
            min[self.depth] -= distance;
        }
        Reservation {
            role: ReservationRole::Browsing,
            min,
            max,
        }
    }
}

/// Reserve the full working width even for venues without a formal queue.
/// Display cases in shops and exhibit halls have their own access rules.
pub(in super::super) fn guest_access(
    activity: IndoorLayout,
    o: &IndoorObject,
) -> Option<Reservation> {
    let depth = match (activity, o.kind) {
        (IndoorLayout::Cafe | IndoorLayout::Cafeteria, ObjectKind::ServiceCounter) => {
            COUNTER_APRON_M
        }
        (IndoorLayout::Restaurant, ObjectKind::ServiceCounter) => 0.88,
        (IndoorLayout::Cafe, ObjectKind::DisplayCase)
        | (IndoorLayout::Cafeteria, ObjectKind::TrayReturn) => 0.92,
        _ => return None,
    };
    Some(Front::of(o).apron(o, depth))
}

impl IndoorManifest {
    /// A narrow service bay can accommodate a shorter bar and pastry
    /// case even when a freestanding placement has stranded one of them.
    /// This last attempt is transactional. Reuse the paired installation
    /// checks, including rear doors, guest frontage and the staff turn.
    pub(in super::super) fn recover_cafe_pair(
        &mut self,
        index: usize,
        first: usize,
        fixed_routes: usize,
        sizes: &[Vec3],
        rng: &mut ChaCha8Rng,
    ) {
        let [counter, case] = sizes else { return };
        let bay = &self.functional_programs()[index];
        let span = (bay.max - bay.min).min_element();
        // Leave room for the widest sampled join and both end margins.
        let run = span - STAFF_TURN_M - 0.35 - 0.14;
        let minimum = Vec2::new(1.45, 0.80);
        let stock = Vec2::new(counter.x, case.x);
        let spare = run - minimum.element_sum();
        let adjustable = (stock - minimum).element_sum();
        if spare < 0. || adjustable <= 0. {
            return;
        }
        let fraction = (spare / adjustable).min(0.84);
        let widths = minimum.lerp(stock, fraction);
        let proposal = [counter.with_x(widths.x), case.with_x(widths.y)];
        let old = self.objects.split_off(first);
        let routes = self.assembly_diagnostics.programs[index]
            .reservations
            .split_off(fixed_routes);
        // The recipe records the sampled stock. Only the placed objects
        // record fitted dimensions, as for the other compact layouts.
        if !self.install_service_line(index, &proposal, rng) {
            self.objects.extend(old);
            self.assembly_diagnostics.programs[index]
                .reservations
                .extend(routes);
        }
    }

    /// Fit the sampled sizes unchanged. Test both orders on all four edges,
    /// moving the pair together. A failed attempt leaves no partial objects or
    /// reservations for the next position. Small suite bays can still recover
    /// the fixtures separately through the usual admission path.
    pub(in super::super) fn install_service_line(
        &mut self,
        index: usize,
        sizes: &[Vec3],
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let p = &self.functional_programs()[index];
        let [counter, companion] = sizes else {
            return false;
        };
        let activity = p.activity;
        let partner = match activity {
            IndoorLayout::Cafe => ObjectKind::DisplayCase,
            IndoorLayout::Cafeteria => ObjectKind::TrayReturn,
            _ => return false,
        };
        let (center, half) = ((p.min + p.max) * 0.5, (p.max - p.min) * 0.5);
        let mut line = stream(self.seed, u64::from_le_bytes(*b"ServeRow") ^ p.zone as u64);
        let mut inward = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y];
        inward.shuffle(&mut line);
        let mut first_side = if line.random_bool(0.5) { 1. } else { -1. };
        let (gap, reveal) = if partner == ObjectKind::TrayReturn {
            // The return needs a separate drop-off, sometimes with bins beside it.
            (
                line.random_range(0.23..0.87),
                line.random_range(-0.68..0.14),
            )
        } else {
            // A pastry display can be flush with the bar or set a little behind it.
            (
                line.random_range(0.065..0.35),
                line.random_range(-0.29..0.09),
            )
        };
        let length = counter.x + gap + companion.x;
        // Keep the random wall order among equally viable options. A bay
        // which can only take the fixtures wall-to-wall is the last resort.
        inward.sort_by_key(|n| 2. * n.perp().abs().dot(half) < length + STAFF_TURN_M + 0.11);
        let start = self.objects.len();
        let routes = p.reservations.len();
        let structure = PlacementStructure::new();
        for normal in inward {
            let right = Vec2::new(normal.y, -normal.x);
            let slack = right.abs().dot(half) - length * 0.5 - 0.055;
            if slack < 0. {
                continue;
            }
            let yaw = normal.x.atan2(normal.y);
            let wall = center - normal * normal.abs().dot(half);
            let off = line.random_range(-0.96..0.96);
            let inset = line.random_range(1.115..1.64);
            for (shift, setback) in [(off, inset), (-off, inset), (-0.98, 1.06), (0.98, 1.06)] {
                // A recessed pastry case may extend farther back than the
                // counter. Move the pair inward together to keep the sampled
                // reveal, order and product sizes while clearing its doors.
                let depth = if needs_staff_access(partner, activity, self.generator_version) {
                    (setback + counter.z)
                        .max(companion.z + station::staff_depth(partner) + 0.005 - reveal)
                } else {
                    setback + counter.z
                };
                let mid = wall + normal * depth + right * (slack * shift);
                // Where both orders fit, keep a way around the counter's
                // exposed end rather than trapping staff against the wall.
                for side in [first_side, -first_side] {
                    if slack * 2. >= STAFF_TURN_M
                        && slack * (1. + side * shift) + 0.055 < STAFF_TURN_M
                    {
                        continue;
                    }
                    let front = mid - right * (side * (gap + companion.x) * 0.5);
                    let next = mid + right * (side * (gap + counter.x) * 0.5) + normal * reveal;
                    // Candidate recovery must not reroll the product, the
                    // furniture collection, or subsequent seating choices.
                    let mut stock = rng.clone();
                    let ok = [
                        (ObjectKind::ServiceCounter, *counter, front),
                        (partner, *companion, next),
                    ]
                    .into_iter()
                    .all(|(kind, size, face)| {
                        let point = face - normal * (size.z * 0.5);
                        let proposal = FloorProposal {
                            kind,
                            position: Vec3::new(point.x, 0., point.y),
                            size,
                            yaw,
                        };
                        self.public_fit_at_offsets(
                            index,
                            proposal,
                            &mut stock,
                            &structure,
                            &[Vec2::ZERO],
                            |_| true,
                        )
                        .is_some()
                    });
                    if ok
                        && self
                            .staff_turn(
                                index,
                                &self.objects[start],
                                structure.get_or_init(|| self.columns()),
                            )
                            .is_some()
                    {
                        *rng = stock;
                        self.assembly_diagnostics.programs[index].focus =
                            Vec3::new(front.x, counter.y + 0.18, front.y);
                        return true;
                    }
                    self.objects.truncate(start);
                    self.assembly_diagnostics.programs[index]
                        .reservations
                        .truncate(routes);
                }
                first_side = -first_side;
            }
        }
        false
    }
}

/// A serialized station needs both its staff side and its guest side. The
/// admission gate already checked the floor, the headroom and solid fixtures.
pub(in super::super::super) fn validate(
    scene: &IndoorManifest,
    p: &ProgramAssembly,
) -> Result<(), &'static str> {
    // Replay can recompute a rotated bound on another platform. Compare
    // both ends to within one millimetre, with the same access role.
    let reserved = |r: &Reservation| {
        r.min.cmpge(p.min - 0.001).all()
            && r.max.cmple(p.max + 0.001).all()
            && p.reservations.iter().any(|a| {
                a.role == r.role
                    && a.min.abs_diff_eq(r.min, 0.001)
                    && a.max.abs_diff_eq(r.max, 0.001)
            })
    };
    let mut counter = None;
    for &id in &p.members {
        let o = &scene.objects[id];
        let Some(apron) = guest_access(p.activity, o) else {
            continue;
        };
        if !reserved(&apron) {
            return Err("dining fixture missing its guest approach");
        }
        if needs_staff_access(o.kind, p.activity, scene.generator_version)
            && !reserved(&staff_access(o))
        {
            return Err("service fixture missing its staff approach");
        }
        if o.kind == ObjectKind::ServiceCounter {
            counter = Some(apron);
        }
    }
    for lane in p
        .reservations
        .iter()
        .filter(|r| r.role == ReservationRole::Queue)
    {
        if !counter.as_ref().is_some_and(|front| {
            lane.min.cmpge(front.min - 0.001).all() && lane.max.cmple(front.max + 0.001).all()
        }) {
            return Err("service queue detached from the counter face");
        }
    }
    Ok(())
}
