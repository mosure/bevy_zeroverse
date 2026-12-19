//! Front-facing places in a full bank or a gap between activity islands.
//! A writing tablet needs less room than a chair plus an independent desk.
//! A pair shares a continuous top, with one working edge per student.
use super::*;
use crate::scene::procedural_indoor::{
    objects::tables::SHARED_ROW_VARIANT, placement::rotated_half,
};

pub(super) struct Rows {
    seed: u64,
    extent: Vec2,
    pitch: Vec2,
    focus: Vec2,
    convergence: f32,
    disorder: f32,
    tablet_share: f64,
    shared: f64,
    occupancy: f64,
    arc: f32,
}

impl Rows {
    pub(super) fn sample(scene: &IndoorManifest, room: &Classroom, depth: f32) -> Self {
        let p = &scene.functional_programs()[room.zone];
        let params = &p.parameters;
        let mut r = stream(
            scene.seed,
            u64::from_le_bytes(*b"DeskRows").wrapping_add(room.zone as u64),
        );
        let tablet_share = match r.random_range(0..10) {
            0 => 1.,
            1..=3 => 0.,
            _ => r.random_range(0.07..0.56),
        };
        let (seat, desk) = room.stock.writing_set();
        // A long shallow bank can fit a row of writing tablets even
        // when a separate desk would leave no room to sit down.
        // When a cross aisle cuts the back of a lecture-style room,
        // two rows of tablet chairs can use the same depth as a single
        // desk row. Keep the full tables in collaborative classrooms.
        let short_rows = scene.generator_version >= 510
            && depth < params.row_pitch_metres + seat.y + 0.27
            && p.max.y - p.min.y - CLASSROOM_FRONT_M - depth > 0.8
            && params.collaborative_fraction < 0.36;
        let tablet_share =
            if scene.generator_version >= 510 && (depth < seat.y + desk.y + 0.14 || short_rows) {
                1.
            } else {
                tablet_share
            };
        let extent = if tablet_share == 1. {
            seat
        } else {
            Vec2::new(desk.x.max(seat.x), seat.y + desk.y + 0.14)
        };
        // Allow generous teaching studios as well as compact exam rows.
        let gap = r.random_range(0.04..0.34) + (1. - scene.density) * 0.29;
        let aisle = Vec2::new(
            params.seat_pitch_metres - 0.79,
            params.row_pitch_metres - 1.08,
        );
        let mut pitch = extent + aisle + Vec2::splat(gap);
        if short_rows {
            // Equal cells leave half a row of depth before and after
            // the two centre lines. Allow at least a metre per chair.
            pitch.y = pitch.y.min((depth - extent.y - 0.001).max(1.0));
        }
        Self {
            seed: r.random(),
            extent,
            pitch,
            focus: p.focus.xz(),
            convergence: r.random_range(0.0..0.68),
            disorder: r.random_range(0.015..0.19),
            tablet_share,
            shared: r.random_range(0.0..0.78) * f64::from(params.collaborative_fraction),
            occupancy: f64::from(params.occupancy),
            arc: params.row_curvature_metres,
        }
    }

    pub(super) fn place(
        &self,
        scene: &mut IndoorManifest,
        room: &Classroom,
        bay: Bay,
        slot: u64,
    ) -> usize {
        let span = bay.span();
        if span.min_element() < 0.60 {
            return 0;
        }
        let mut r = stream(self.seed, slot);
        // The last station needs its furniture depth but no additional pitch.
        let fit = ((span - self.extent) / self.pitch + Vec2::ONE)
            .floor()
            .clamp(Vec2::ONE, Vec2::splat(9.));
        let (cols, rows) = (fit.x as usize, fit.y as usize);
        let anchor = r.random_range(0..cols * rows);
        let mut planned = 0;
        for row in 0..rows {
            let offset = r.random_range(-self.disorder..self.disorder);
            let turn = r.random_range(-self.disorder..self.disorder);
            let mut col = 0;
            while col < cols {
                // Local fit failure cannot resample the rest of the class.
                let mut kit = stream(self.seed, (slot << 16) | ((row * 16 + col + 256) as u64));
                let tablet = kit.random_bool(self.tablet_share)
                    || span.y < self.extent.y
                    || span.x < self.extent.x;
                let double = !tablet && col + 1 < cols && kit.random_bool(self.shared);
                let places = 1 + usize::from(double);
                let mut cell = bay.cell([cols, rows], col, row);
                if double {
                    cell.max.x = bay.cell([cols, rows], col + 1, row).max.x;
                }
                let index = row * cols + col;
                col += places;
                planned += places;
                if !(index..index + places).contains(&anchor) && !kit.random_bool(self.occupancy) {
                    continue;
                }
                let plan = Station::sample(&room.stock, tablet, double, &mut kit);
                let d = (cell.min + cell.max) * 0.5 - self.focus;
                let aim = d.x.atan2(d.y).clamp(-0.90, 0.90) * self.convergence;
                let yaw = (aim + turn + kit.random_range(-self.disorder..self.disorder))
                    .clamp(-0.68, 0.68);
                let arc = self.arc * (d.x / span.x.max(1.)).clamp(-1., 1.).powi(2);
                let shift = Vec2::new(offset, -arc)
                    + Vec2::new(
                        kit.random_range(-self.disorder..self.disorder),
                        kit.random_range(-self.disorder..self.disorder),
                    );
                // Locally retry the same kit closer to square if a pillar,
                // wall or adjacent row obstructs the more informal pose.
                for (angle, delta) in [(yaw, shift), (yaw * 0.34, shift * -0.61), (0., Vec2::ZERO)]
                {
                    if plan.install(scene, room, cell, angle, delta, &mut kit) {
                        break;
                    }
                }
            }
        }
        planned
    }
}

#[derive(Clone, Copy)]
struct Seat {
    size: Vec3,
    turn: f32,
    lateral: f32,
    setback: f32,
}

struct Station {
    desk: Option<Vec3>,
    seats: [Seat; 2],
    count: usize,
}

impl Station {
    fn sample(stock: &variation::Collection, tablet: bool, pair: bool, r: &mut ChaCha8Rng) -> Self {
        let desk = (!tablet).then(|| {
            let mut size = stock.desk(r);
            if pair {
                size.x *= r.random_range(1.84..2.03);
            }
            size
        });
        let mut sample = |side: f32| {
            let turn = r.random_range(-0.17..0.17);
            let size = stock.chair(r);
            let depth = rotated_half(size.xz(), turn).y;
            Seat {
                size,
                turn,
                lateral: desk.map_or(0., |d| side * d.x * 0.25 + r.random_range(-0.045..0.045)),
                setback: desk.map_or(0., |d| d.z * 0.5 + depth + r.random_range(0.085..0.155)),
            }
        };
        let first = sample(if pair { -1. } else { 0. });
        Self {
            desk,
            seats: [first, if pair { sample(1.) } else { first }],
            count: 1 + usize::from(pair),
        }
    }

    fn install(
        &self,
        s: &mut IndoorManifest,
        room: &Classroom,
        bay: Bay,
        angle: f32,
        shift: Vec2,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let rot = Quat::from_rotation_y(angle);
        let mut high = self
            .desk
            .map_or(Vec2::ZERO, |d| rotated_half(d.xz(), angle));
        let mut low = -high;
        let offsets = self
            .seats
            .map(|seat| rot * Vec3::new(seat.lateral, 0., seat.setback));
        let seats = self.seats[..self.count].iter().zip(offsets);
        for (seat, center) in seats.clone() {
            let half = rotated_half(seat.size.xz(), angle + seat.turn);
            low = low.min(center.xz() - half);
            high = high.max(center.xz() + half);
        }
        let slack = (bay.span() - (high - low)) * 0.5;
        if slack.min_element() < 0. {
            return false;
        }
        let at = bay.min - low + slack + shift.clamp(-slack, slack) * 0.84;
        let origin = Vec3::new(at.x, 0., at.y);
        let start = s.objects.len();
        let table = if let Some(size) = self.desk {
            let mut top = s.floor_candidate(ObjectKind::Desk, origin, size, angle, r);
            top.finish_seed = Some(room.lot);
            top.variant = SHARED_ROW_VARIANT;
            let Some(id) = room.admit(s, bay, top) else {
                return false;
            };
            Some(id)
        } else {
            None
        };
        for (seat, offset) in seats {
            let mut chair = s.floor_candidate(
                ObjectKind::Chair,
                origin + offset,
                seat.size,
                angle + seat.turn,
                r,
            );
            chair.finish_seed = Some(room.lot);
            chair.variant = if table.is_some() {
                room.chair_family(chair.seed)
            } else {
                10
            };
            chair.interaction_target = table;
            if table.is_some_and(|id| (s.objects[id].position.y - chair.position.y).abs() > 0.001)
                || room.admit(s, bay, chair).is_none()
            {
                s.objects.truncate(start);
                return false;
            }
        }
        true
    }
}
