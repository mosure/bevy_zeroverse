//! Service queues follow the actual admitted counter, before dining placement.
use super::*;

impl IndoorManifest {
    pub(super) fn serving_queue(&mut self, index: usize, r: &mut ChaCha8Rng) {
        let p = &self.assembly_diagnostics.programs[index];
        if p.activity == IndoorLayout::Cafe && !r.random_bool(0.55) {
            return;
        }
        if self.generator_version >= dining::SERVICE_VERSION {
            self.queue_at_counter(index);
            return;
        }
        let p = p.clone();
        let center = (p.min.x + p.max.x) * 0.5;
        let aisle = p.parameters.aisle_metres * 0.5 + 0.06;
        let counters: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                o.kind == ObjectKind::ServiceCounter
                    && o.position.x >= p.min.x
                    && o.position.x <= p.max.x
                    && o.position.z >= p.min.y
                    && o.position.z <= p.max.y
            })
            .cloned()
            .collect();
        for counter in counters {
            let front = counter.bounds().1.z;
            let bands = if counter.position.x < center {
                [(p.min.x, center - aisle), (center + aisle, p.max.x)]
            } else {
                [(center + aisle, p.max.x), (p.min.x, center - aisle)]
            };
            for (lo, hi) in bands {
                let length = (counter.size.x * r.random_range(0.70..1.05))
                    .min(hi - lo - 0.10)
                    .min(2.5);
                if length < 0.90 {
                    continue;
                }
                let x = counter
                    .position
                    .x
                    .clamp(lo + length * 0.5 + 0.04, hi - length * 0.5 - 0.04);
                let min = Vec2::new(x - length * 0.5, front + r.random_range(0.12..0.24));
                let max = min + Vec2::new(length, r.random_range(0.85..1.15));
                let queue = Reservation {
                    role: ReservationRole::Queue,
                    min,
                    max,
                };
                if !min.cmpge(p.min).all()
                    || !max.cmple(p.max).all()
                    || p.reservations
                        .iter()
                        .any(|v| v.min.cmplt(max).all() && v.max.cmpgt(min).all())
                    || self.objects.iter().filter(|o| o.solid).any(|o| {
                        let (a, b) = o.bounds();
                        queue.overlaps(a, b)
                    })
                {
                    continue;
                }
                self.assembly_diagnostics.programs[index]
                    .reservations
                    .push(queue);
                let mut size = geometry::dimensions(ObjectKind::QueueBarrier, r.random());
                size.x = length * r.random_range(0.76..0.96);
                let admitted = self.public_fit(
                    index,
                    ObjectKind::QueueBarrier,
                    Vec3::new(x, 0., max.y + size.z * 0.5 + 0.045),
                    size,
                    0.,
                    r,
                );
                if let Some(id) = admitted {
                    if self.generator_version >= geometry::barrier::FITTED_VERSION {
                        self.align_queue_barrier(index, id, min, max);
                    }
                }
                break;
            }
        }
    }

    /// A queue occupies a usable part of the service frontage. Clip it to
    /// the actual approaches, including a lateral entry or a suite cross aisle.
    /// Omit a stanchion when the public path needs that floor space.
    fn queue_at_counter(&mut self, index: usize) {
        let p = &self.functional_programs()[index];
        let Some(counter) = self.objects.iter().rev().find(|o| {
            o.kind == ObjectKind::ServiceCounter
                && !o.neighbor
                && o.position.xz().cmpge(p.min).all()
                && o.position.xz().cmple(p.max).all()
        }) else {
            return;
        };
        let mut r = stream(counter.seed, u64::from_le_bytes(*b"QueueFit"));
        let yaw = counter.yaw;
        let dining::Front { depth, along, sign } = dining::Front::of(counter);
        let Some(mut lane) = dining::guest_access(p.activity, counter) else {
            return;
        };
        lane.role = ReservationRole::Queue;
        let face = if sign > 0. {
            lane.min[depth]
        } else {
            lane.max[depth]
        };
        let lip = r.random_range(0.025..0.09);
        let front = face + sign * r.random_range(0.94..dining::COUNTER_APRON_M);
        lane.min[depth] = (face + sign * lip).min(front);
        lane.max[depth] = (face + sign * lip).max(front);
        for route in &p.reservations {
            if route.role == ReservationRole::Browsing
                || route.min.cmpge(lane.max).any()
                || route.max.cmple(lane.min).any()
            {
                continue;
            }
            let left = route.min[along] - lane.min[along];
            let right = lane.max[along] - route.max[along];
            if left > right {
                lane.max[along] = route.min[along] - 0.04;
            } else {
                lane.min[along] = route.max[along] + 0.04;
            }
        }
        let available = lane.max[along] - lane.min[along];
        if available < 0.92 {
            return;
        }
        let width = (counter.size.x * r.random_range(0.65..1.0)).min(available);
        let start = lane.min[along] + (available - width) * r.random_range(0.02..0.98);
        lane.min[along] = start;
        lane.max[along] = start + width;
        self.assembly_diagnostics.programs[index]
            .reservations
            .push(lane);
        let mut size = geometry::dimensions(ObjectKind::QueueBarrier, r.random());
        size.x = width * r.random_range(0.73..0.94);
        let angle = if r.random_bool(0.20) {
            0.
        } else {
            (r.random::<f32>() - r.random::<f32>()) * 0.32
        };
        let slide = r.random_range(0.04..0.96);
        let gap = r.random_range(0.025..0.12);
        let structure = PlacementStructure::new();
        for turn in [angle, 0.] {
            let yaw = yaw + turn;
            let half = crate::scene::procedural_indoor::placement::rotated_half(size.xz(), yaw);
            let slack = width - 2. * half[along];
            if slack < 0. {
                continue;
            }
            let mut at = Vec2::ZERO;
            at[along] = start + half[along] + slack * slide;
            at[depth] = face + sign * (dining::COUNTER_APRON_M + half[depth] + gap);
            let proposal = FloorProposal {
                kind: ObjectKind::QueueBarrier,
                size,
                yaw,
                position: Vec3::new(at.x, 0., at.y),
            };
            if self
                .public_fit_at_offsets(index, proposal, &mut r, &structure, &[Vec2::ZERO], |_| true)
                .is_some()
                || angle == 0.
            {
                break;
            }
        }
    }

    fn align_queue_barrier(&mut self, zone: usize, id: usize, lane_min: Vec2, lane_max: Vec2) {
        let original = &self.objects[id];
        let mut rng = stream(original.seed, u64::from_le_bytes(*b"QueueYaw"));
        // Deliberately straight installations coexist with hand-set stanchions.
        if rng.random_bool(0.16) {
            return;
        }
        let angle = (rng.random::<f32>() - rng.random::<f32>()) * 0.32;
        let slide =
            (lane_max.x - lane_min.x - original.size.x).max(0.) * rng.random_range(-0.46..0.46);
        let gap = rng.random_range(0.018..0.090);
        let domain = &self.assembly_diagnostics.programs[zone];
        let mut candidate = original.clone();
        for fraction in [1., 0.45] {
            candidate.yaw = fraction * angle;
            let half = crate::scene::procedural_indoor::placement::rotated_half(
                candidate.size.xz(),
                candidate.yaw,
            );
            let (left, right) = (lane_min.x + half.x, lane_max.x - half.x);
            if right < left {
                continue;
            }
            candidate.position.x = (original.position.x + fraction * slide).clamp(left, right);
            candidate.position.z = original.position.z.max(lane_max.y + half.y + gap);
            candidate.position.y = self.floor_height(candidate.position.xz());
            let (lo, hi) = candidate.bounds();
            if lo.xz().cmpge(domain.min).all()
                && hi.xz().cmple(domain.max).all()
                && self.placement_clear(&candidate, 0.035)
            {
                self.objects[id] = candidate;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_queues_admit_multiple_barrier_constructions_before_seating() {
        let mut count = 0;
        let mut styles = std::collections::BTreeSet::new();
        let mut angles = [0; 3];
        for seed in 0..32 {
            let s =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Cafeteria, 0.65, 0, 0.)
                    .unwrap();
            crate::scene::procedural_indoor::validation::validate_layout(&s).unwrap();
            for o in s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::QueueBarrier)
            {
                count += 1;
                let counter = s
                    .objects
                    .iter()
                    .find(|c| c.kind == ObjectKind::ServiceCounter && !c.neighbor)
                    .unwrap();
                let relative = o.yaw - counter.yaw;
                angles[if relative < -0.02 {
                    0
                } else if relative > 0.02 {
                    2
                } else {
                    1
                }] += 1;
                let (lo, hi) = o.bounds();
                let dining::Front { depth, along, sign } = dining::Front::of(counter);
                assert!(
                    s.functional_programs()
                        .iter()
                        .flat_map(|p| &p.reservations)
                        .any(|q| q.role == ReservationRole::Queue
                            && lo.xz()[along] >= q.min[along] - 1e-5
                            && hi.xz()[along] <= q.max[along] + 1e-5
                            && if sign > 0. {
                                lo.xz()[depth] >= q.max[depth]
                            } else {
                                hi.xz()[depth] <= q.min[depth]
                            }),
                    "barrier outside its lane for {seed}"
                );
                styles.insert(geometry::barrier::parameters(o).construction);
                let mesh = crate::scene::procedural_indoor::objects::build_object(o);
                crate::scene::procedural_indoor::objects::audit::check(o, &mesh).unwrap();
                assert!(s.functional_programs().iter().any(|p| p
                    .reservations
                    .iter()
                    .any(|v| v.role == ReservationRole::Queue)));
            }
        }
        assert!(
            count >= 8,
            "only {count}/32 service layouts admitted a queue barrier"
        );
        assert!(styles.len() >= 3, "{styles:?}");
        assert!(angles.iter().all(|&n| n >= 2), "{angles:?}");
    }
}
