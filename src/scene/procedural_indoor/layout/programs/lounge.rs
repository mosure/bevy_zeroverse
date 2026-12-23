//! Seat groups follow the shape and orientation of the installed tables.
use super::*;
use std::f32::consts::PI;

/// Loose seating is usually upholstered or a dining shell. Keep occasional
/// pulled-over stools and office chairs, especially in mixed-use bays.
fn seat_family(r: &mut ChaCha8Rng) -> u32 {
    match r.random_range(0..100) {
        0..=57 => 8,
        58..=88 => r.random_range(2..=4),
        89..=94 => r.random_range(6..=7),
        _ => r.random_range(0..=1),
    }
}

impl IndoorManifest {
    /// Orient a small group around an actual low top. Use the same subject
    /// links as sofa groups, so these seats do not become desk operators.
    pub(super) fn conversation_group(
        &mut self,
        position: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let Some(id) = self.add(ObjectKind::CoffeeTable, position, size, yaw, rng) else {
            return false;
        };
        let table = &self.objects[id];
        // In a mixed bay a low table can instead accompany a single
        // pulled-over chair aligned with the workstation or teaching rows.
        // Let the same continuous local activity mixture choose the use.
        let primary = self.program.as_ref().and_then(|program| {
            program.zones[program.containing_zone(position.xz())?]
                .composition
                .as_ref()
        });
        if primary.is_some_and(|mix| {
            matches!(
                mix.choose(&mut stream(table.seed, u64::from_le_bytes(*b"LowChair"))),
                IndoorLayout::OpenOffice | IndoorLayout::Training
            )
        }) {
            if self.fit_front_chair(id, position, rng).is_some() {
                return true;
            }
            self.objects.pop();
            return false;
        }
        self.seats_around_low_table(id);
        if self.objects.len() == id + 1 {
            self.objects.pop();
            return false;
        }
        true
    }

    fn seats_around_low_table(&mut self, id: usize) {
        let table = &self.objects[id];
        let mut r = stream(table.seed, u64::from_le_bytes(*b"LowSeats"));
        let size = table.size;
        let yaw = table.yaw;
        let tf = table.transform();
        let stock = seat_family(&mut r);
        let finish = table.seed;
        let coherence = r.random_range(0.38..0.95);
        let gap = if stock == 8 {
            r.random_range(0.62..0.81)
        } else {
            r.random_range(0.49..0.70)
        };
        let ring = assemblies::SeatPath::new(table, gap);
        let count = match r.random_range(0..10) {
            0..=1 => 1,
            2..=6 => 2,
            7..=8 => 3,
            _ => 4,
        };
        let phase = r.random_range(0.0..1.0);
        let mut first: Option<Vec2> = None;
        // Pairs may sit on adjoining sides for conversation or sharing a view.
        let step = if count == 2 && r.random_bool(0.43) {
            r.random_range(0.22..0.37)
        } else {
            1. / count as f32
        };
        // A constrained bay gets two alternative places, including a compact
        // side chair on the last attempt. Keep successful partial groups.
        for i in 0..count + 2 {
            if self.objects.len() == id + 1 + count {
                break;
            }
            // Once one seat fits, use the two spare attempts to complete
            // the pair. Try across the table and then an adjoining edge.
            let partner = first.filter(|_| i >= count && self.objects.len() == id + 2);
            let (offset, normal) = if let Some(origin) = partner {
                let across = usize::from(origin.y.abs() > origin.x.abs());
                let axis = if i == count { across } else { 1 - across };
                let side = -origin[axis].signum();
                let along = (0.4 * origin[1 - axis] + r.random_range(-0.17..0.17))
                    .clamp(-0.36 * size.xz()[1 - axis], 0.36 * size.xz()[1 - axis]);
                let Some(pair) = ring.on_side(axis, side, along) else {
                    continue;
                };
                pair
            } else {
                let slot = if i < count {
                    step * i as f32
                } else {
                    r.random_range(0.0..1.0)
                };
                ring.sample(phase + slot + r.random_range(-0.04..0.04))
            };
            let p = tf.transform_point(Vec3::new(offset.x, 0., offset.y));
            let toward = offset
                .normalize_or_zero()
                .lerp(Vec2::new(normal.sin(), normal.cos()), 0.32);
            let heading = yaw + toward.x.atan2(toward.y);
            let family = if i == count + 1 {
                r.random_range(2..=4)
            } else if r.random_bool(coherence) {
                stock
            } else {
                seat_family(&mut r)
            };
            let before = self.objects.len();
            self.chair_in_family_at_surface(p, heading, Some(family), Some(id), &mut r);
            if let Some(o) = self.objects.get_mut(before) {
                first.get_or_insert(offset);
                o.finish_seed = r.random_bool(coherence).then_some(finish);
            }
        }
    }

    /// A loose sofa may get a low table in front of its cushions. A failed
    /// table leaves the sofa usable and does not retry the occupied footprint.
    pub(super) fn sofa_table(&mut self, id: usize, mut size: Vec3, rng: &mut ChaCha8Rng) {
        let sofa = &self.objects[id];
        let mut r = stream(sofa.seed, u64::from_le_bytes(*b"LowTable"));
        size.x = size.x.min(sofa.size.x * 0.82);
        let offset = r.random_range(-0.38..0.38) * (sofa.size.x - size.x);
        let gap = r.random_range(0.42..0.65);
        let p = sofa.transform().transform_point(Vec3::new(
            offset,
            0.,
            -(sofa.size.z + size.z) * 0.5 - gap,
        ));
        let yaw = sofa.yaw + PI + r.random_range(-0.18..0.18);
        if let Some(table) = self.add(ObjectKind::CoffeeTable, p.with_y(0.), size, yaw, rng) {
            if (self.objects[id].position.y - self.objects[table].position.y).abs() > 0.05 {
                self.objects.pop();
            }
        }
    }

    pub(super) fn furnish_lounge(
        &mut self,
        tf: Transform,
        extent: Vec2,
        zone: usize,
        primary: IndoorLayout,
    ) {
        let mut r = stream(self.seed, 0x4c4f_554e_4745_0000 + zone as u64);
        let chaise_chance = if extent.min_element() > 3.7 { 0.45 } else { 0. };
        let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
        let social = self.generator_version >= SOCIAL_SPACE_VERSION;
        // A portal, column or pantry can take out one side of the group.
        // Try each edge at most once, sizing the stock to the actual run.
        let mut sides = [0, 1, 2, 3];
        if social {
            use rand::seq::SliceRandom;
            // In a mixed work bay, prefer the same alignment as adjacent desks.
            // A dedicated seating bay can face any edge from the outset.
            if matches!(primary, IndoorLayout::Lounge | IndoorLayout::Breakroom) {
                sides.shuffle(&mut r);
            } else {
                sides[1..].shuffle(&mut stream(
                    self.seed,
                    u64::from_le_bytes(*b"SeatEdge") ^ zone as u64,
                ));
            }
        }
        let mut sides = sides.into_iter().take(if social { 4 } else { 1 });
        let Some((sofa_id, width)) = sides.find_map(|side| {
            let angle = side as f32 * (PI * 0.5);
            let (w, d) = if side % 2 == 0 {
                (extent.x, extent.y)
            } else {
                (extent.y, extent.x)
            };
            let size = crate::scene::procedural_indoor::objects::seating::dimensions_for_bay(
                &mut r,
                w * 0.83,
                chaise_chance,
            );
            let local = Vec3::new(
                r.random_range(-0.65..0.65) * ((w - size.x) * 0.5 - 0.15).max(0.),
                0.,
                -d * 0.5 + size.z * 0.5 + r.random_range(0.12..0.46),
            );
            self.add(
                ObjectKind::Sofa,
                tf.transform_point(Quat::from_rotation_y(angle) * local),
                size,
                yaw + PI + angle + r.random_range(-0.09..0.09),
                &mut r,
            )
            .map(|id| (id, w))
        }) else {
            return;
        };
        let sofa = self.objects[sofa_id].clone();
        let size = sofa.size;
        let table_size = Vec3::new(
            (size.x * r.random_range(0.45..0.72)).clamp(0.72, 1.7),
            r.random_range(0.32..0.48),
            r.random_range(0.43..0.80),
        );
        let table_position = sofa.transform().transform_point(Vec3::new(
            r.random_range(-0.36..0.36) * (size.x - table_size.x),
            0.,
            -(size.z + table_size.z) * 0.5 - r.random_range(0.32..0.60),
        ));
        let table_yaw = sofa.yaw + PI + r.random_range(-0.23..0.23);
        let Some(table_id) = self.add(
            ObjectKind::CoffeeTable,
            table_position,
            table_size,
            table_yaw,
            &mut r,
        ) else {
            return;
        };
        if social && (sofa.position.y - self.objects[table_id].position.y).abs() > 0.05 {
            self.objects.pop();
            return;
        }

        // Some rooms really do contain matched, symmetrically arranged seats.
        // Otherwise vary occupancy, azimuth, setback and finish independently.
        let symmetric = r.random_bool(0.18);
        let seats = if symmetric {
            2
        } else if width > 4.7 && r.random_bool(0.32) {
            3
        } else {
            r.random_range(1..=2)
        };
        let spread = r.random_range(0.62..1.45);
        let skew = r.random_range(-0.28..0.28);
        let shared_gap = r.random_range(0.52..0.78);
        let finish = if r.random_bool(0.58) {
            Some(sofa.seed)
        } else {
            None
        };
        let stock = social.then(|| seat_family(&mut r));
        for i in 0..seats {
            let t = if seats == 1 {
                r.random_range(-0.9..0.9)
            } else {
                i as f32 / (seats - 1) as f32 * 2. - 1.
            };
            let angle = t * spread
                + if symmetric {
                    0.
                } else {
                    skew + r.random_range(-0.22..0.22)
                };
            let gap = if symmetric {
                shared_gap
            } else {
                r.random_range(0.48..0.91)
            };
            let offset = Vec3::new(
                angle.sin() * (table_size.x * 0.5 + gap),
                0.,
                angle.cos() * (table_size.z * 0.5 + gap),
            );
            let position = table_position + Quat::from_rotation_y(table_yaw) * offset;
            let before = self.objects.len();
            let family = stock.map(|s| {
                if r.random_bool(0.74) {
                    s
                } else {
                    seat_family(&mut r)
                }
            });
            self.chair_in_family_at_surface(
                position,
                table_yaw + angle,
                family,
                Some(table_id),
                &mut r,
            );
            if let Some(chair) = self.objects.get_mut(before) {
                chair.finish_seed = finish;
            }
        }
    }
}
