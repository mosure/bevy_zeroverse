//! Activity tables assemble by their long edges; each actual seat owns a work
//! position on one half. Fit complete groups before replacing conventional rows.
use super::teaching::{Bay, Classroom};
use super::*;
use crate::scene::procedural_indoor::{items::sizing, objects::tables};
use rand::seq::SliceRandom;

/// A classroom can set out fewer chairs than its tables could accommodate.
struct SeatOrder {
    single: usize,
    paired: [usize; 2],
}

impl SeatOrder {
    fn sample(density: f32, r: &mut ChaCha8Rng) -> Self {
        let probability = f64::from(0.12 + 0.82 * density);
        let mut additional = || usize::from(r.random_bool(probability));
        let single = 2 + additional() + additional();
        let mut paired = [2 + additional(), 1 + additional() + additional()];
        paired.shuffle(r);
        Self { single, paired }
    }
}

struct Group<'a> {
    room: &'a Classroom,
    bay: Bay,
    size: Vec3,
    product: u64,
    order: SeatOrder,
}

impl Group<'_> {
    fn fit(
        &self,
        scene: &mut IndoorManifest,
        heading: f32,
        prefer_pair: bool,
        r: &mut ChaCha8Rng,
    ) -> Option<usize> {
        let span = self.bay.span();
        let mid = (self.bay.max + self.bay.min) * 0.5;
        let align = if span.x > span.y { 0. } else { PI * 0.5 };
        let turn = if heading.cos() < 0. { PI } else { 0. };
        let straight = align + turn + r.random_range(-0.13..0.13);
        // A narrow side may support only two seats along the long edges.
        // For those placements turn the short axis across the room.
        let options = [
            (prefer_pair, heading),
            (prefer_pair, straight),
            (prefer_pair, straight + PI * 0.5),
            (false, heading + 1.20),
            (false, straight),
            (false, straight + PI * 0.5),
        ];
        for (i, (paired, yaw)) in options.into_iter().enumerate() {
            let margin = if paired { 1.30 } else { 1.08 };
            let slack = (span * 0.5 - Vec2::splat(margin)).max(Vec2::splat(0.025));
            let shift = Vec2::new(r.random_range(-0.82..0.82), r.random_range(-0.82..0.82));
            let c = mid + slack * shift * if i == 0 || i == 3 { 1. } else { 0.43 };
            if self.place(scene, Vec3::new(c.x, 0., c.y), yaw, paired, r) {
                return Some(if paired {
                    self.order.paired.iter().sum()
                } else {
                    self.order.single
                });
            }
        }
        None
    }

    fn place(
        &self,
        s: &mut IndoorManifest,
        center: Vec3,
        yaw: f32,
        paired: bool,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let first = s.objects.len();
        let halves = if paired { 2 } else { 1 };
        let offset = if paired {
            (self.size.z + r.random_range(0.005..0.022)) * 0.5
        } else {
            0.
        };
        let mut seats = [0; 2];
        // Both supporting objects must exist before judging the seats: the
        // second half still obstructs a chair associated with the first half.
        for half in 0..halves {
            let heading = yaw + half as f32 * PI;
            let mut table = s.floor_candidate(
                ObjectKind::Table,
                center + Quat::from_rotation_y(heading) * Vec3::Z * offset,
                self.size,
                heading,
                r,
            );
            table.variant = tables::CLASSROOM_VARIANT;
            table.finish_seed = Some(self.product);
            if self.room.admit(s, self.bay, table).is_none() {
                s.objects.truncate(first);
                return false;
            }
        }
        for (half, count) in seats.iter_mut().enumerate().take(halves) {
            let table = s.objects[first + half].clone();
            let corners = tables::classroom_table(&table)
                .unwrap()
                .corners(table.size.xz() * 0.5);
            let mut edges = [0, 1, 2, 3];
            edges.shuffle(r);
            let quota = if paired {
                self.order.paired[half]
            } else {
                self.order.single
            };
            for edge in edges {
                if *count == quota {
                    break;
                }
                if paired && edge == 0 {
                    continue;
                }
                let a = corners[edge];
                let b = corners[(edge + 1) % 4];
                let outward = -(b - a).normalize().perp();
                let size = self.room.stock.chair(r);
                let target = a.lerp(b, r.random_range(0.39..0.61));
                let local = target + outward * (size.z * 0.5 + r.random_range(0.075..0.17));
                let pos = table
                    .transform()
                    .transform_point(Vec3::new(local.x, 0., local.y))
                    .with_y(0.);
                let heading = table.yaw + outward.x.atan2(outward.y) + r.random_range(-0.19..0.19);
                let mut chair = s.floor_candidate(ObjectKind::Chair, pos, size, heading, r);
                chair.variant = self.room.chair_family(chair.seed);
                chair.finish_seed = Some(self.product);
                chair.interaction_target = Some(table.id);
                *count += usize::from(self.room.admit(s, self.bay, chair).is_some());
            }
        }
        let enough = if paired {
            seats[0] > 0 && seats[1] > 0 && seats[0] + seats[1] >= 3
        } else {
            seats[0] >= 2
        };
        if !enough {
            s.objects.truncate(first);
        }
        enough
    }
}

impl IndoorManifest {
    /// Try complete islands in both dimensions. A blocked island gives back
    /// only its own floor. If a side has no usable group, return the whole
    /// side so that conventional rows can span the cell boundaries.
    pub(super) fn classroom_groups(
        &mut self,
        room: &Classroom,
        banks: [Bay; 2],
    ) -> (usize, Vec<(u64, Bay)>) {
        let zone = room.zone;
        let p = &self.assembly_diagnostics.programs[zone];
        let mut r = stream(
            self.seed,
            u64::from_le_bytes(*b"ClassPod").wrapping_add(zone as u64),
        );
        let fraction = p.parameters.collaborative_fraction;
        if self.generator_version < tables::CLASSROOM_VERSION
            || !r.random_bool((0.22 + 0.66 * fraction) as f64)
        {
            return (0, vec![(0, banks[0]), (1, banks[1])]);
        }
        let product = r.random();
        let width = r.random_range(1.18..1.66);
        let size = Vec3::new(
            width,
            r.random_range(0.69..0.79),
            width * r.random_range(0.43..0.53),
        );
        let pair_probability = r.random_range(0.44..0.91);
        let hybrid = r
            .random_bool((0.52 - 0.27 * fraction) as f64)
            .then(|| r.random_range(0..2));

        let mut requested = 0;
        let mut free = Vec::new();
        for (side, bay) in banks.into_iter().enumerate() {
            let slot = side as u64;
            let span = bay.span();
            if hybrid == Some(side) || span.min_element() < 1.98 {
                free.push((slot, bay));
                continue;
            }
            let pitch = width + r.random_range(1.43..1.89) + 0.84 * (1. - self.density);
            let divide = |d: f32| {
                (d / pitch)
                    .round()
                    .min((d / (width + 1.05)).floor())
                    .clamp(1., 6.) as usize
            };
            let grid = [divide(span.x), divide(span.y)];
            let start = free.len();
            let before = requested;
            // A freshly set room can have square islands. Other classes
            // reorient them to work across the aisle or face a presentation.
            let base_angle = r.random_range(-0.50..0.50);
            let spread = r.random_range(0.07..1.52);
            for row in 0..grid[1] {
                for column in 0..grid[0] {
                    let section = bay.cell(grid, column, row);
                    let site = 2 + (row * 16 + column * 2) as u64 + slot;
                    let mut loc = stream(product, 0x434c4153_53454154 + site);
                    let group = Group {
                        room,
                        bay: section,
                        size,
                        product,
                        order: SeatOrder::sample(self.density, &mut loc),
                    };
                    let prefer_pair = loc.random_bool(pair_probability);
                    let heading = base_angle
                        + loc.random_range(-spread..spread)
                        + if loc.random_bool(0.5) { PI } else { 0. };
                    if let Some(capacity) = group.fit(self, heading, prefer_pair, &mut loc) {
                        requested += capacity;
                    } else {
                        free.push((site, section));
                    }
                }
            }
            if requested == before {
                free.truncate(start);
                free.push((slot, bay));
            }
        }
        (requested, free)
    }

    pub(super) fn dress_classroom_table(&mut self, table: &IndoorObject, r: &mut ChaCha8Rng) {
        let clutter = self.clutter.sample(table.seed);
        if clutter <= 0. {
            return;
        }
        let rotation = Quat::from_rotation_y(-table.yaw);
        let seats: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
            .map(|o| {
                (
                    o.id,
                    (rotation * (o.position - table.position)).xz(),
                    o.yaw - table.yaw,
                )
            })
            .collect();
        for (seat, position, yaw) in seats {
            if self.generator_version
                >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION
                && r.random_bool((0.08 + 0.18 * clutter) as f64)
                && self.place_study_laptop(table, seat, table.size.x * table.size.z, r)
            {
                continue;
            }
            let outward = Vec2::new(yaw.sin(), yaw.cos());
            let work = position - outward * r.random_range(0.64..0.78);
            let right = Vec2::new(yaw.cos(), -yaw.sin());
            let handedness = if r.random_bool(0.76) { 1. } else { -1. };
            let book = if r.random_bool(0.46) {
                ObjectKind::Notebook
            } else {
                ObjectKind::Notepad
            };
            let personal = if r.random_bool(0.62) {
                ObjectKind::WaterBottle
            } else {
                ObjectKind::Phone
            };
            for (kind, offset, inset, probability) in [
                (book, -0.032, 0., 0.40 + 0.58 * clutter),
                (ObjectKind::Pencil, 0.115, 0., 0.18 + 0.67 * clutter),
                (personal, -0.16, 0.09, 0.10 + 0.30 * clutter),
            ] {
                if !r.random_bool(probability as f64) {
                    continue;
                }
                let size = sizing::loose(kind, r).unwrap();
                let at = work - outward * inset
                    + right * (handedness * offset + r.random_range(-0.023..0.023));
                let heading = yaw + r.random_range(-0.38..0.38);
                self.program_prop(table, kind, Vec3::new(at.x, 0., at.y), size, heading, r);
            }
        }
    }
}
