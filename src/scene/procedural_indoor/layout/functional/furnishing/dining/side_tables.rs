//! Smaller tables beside a bank of communal dining rows. Choose the seating
//! axis from usable space, so narrow window bays can still take facing pairs.
use super::*;

pub(in super::super) const MIXED_SEATING_VERSION: u32 = 561;

// Two pulled-out chairs, a small tabletop and a little room for the seat rake.
// The geometric fit below uses the actual drawn furniture, including stools.
const DEPTH: f32 = 2.55;
const WIDTH: f32 = 1.45;
const MAX_GROUPS: usize = 5;

#[derive(Clone, Copy)]
pub(super) struct Opposed {
    cell: Rect,
    pub seats: usize,
}

impl Opposed {
    pub(super) fn contains(self, o: &IndoorObject) -> bool {
        let (min, max) = o.bounds();
        min.xz().cmpge(self.cell.min + 0.045).all() && max.xz().cmple(self.cell.max - 0.045).all()
    }

    pub(super) fn station(
        self,
        path: &SeatPath,
        width: f32,
        index: usize,
        r: &mut ChaCha8Rng,
    ) -> Option<(Vec2, f32)> {
        // Alternate sides. For three settings the half-turn of the table
        // determines which side has two places.
        let sign = if index.is_multiple_of(2) { 1. } else { -1. };
        let paired = index >= 2 || index + 2 < self.seats;
        let along = if paired {
            let direction = if index < 2 { -1. } else { 1. };
            direction * width * r.random_range(0.253..0.307)
        } else {
            width * r.random_range(-0.105..0.105)
        };
        path.on_side(1, sign, along)
    }
}

pub(super) fn both_edges(table: &IndoorObject, chairs: &[IndoorObject]) -> bool {
    let axis = Quat::from_rotation_y(table.yaw) * Vec3::Z;
    [-1., 1.].into_iter().all(|side| {
        chairs
            .iter()
            .any(|seat| side * axis.dot(seat.position - table.position) > table.size.z * 0.25)
    })
}

impl IndoorManifest {
    pub(in super::super) fn cafeteria_side_tables(
        &mut self,
        index: usize,
        mut gaps: Vec<Rect>,
        rows: usize,
    ) {
        let p = &self.assembly_diagnostics.programs[index];
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"MealNook") ^ p.zone as u64);
        let density = ((p.parameters.occupancy - 0.60) / 0.40).clamp(0., 1.);
        let chance = if rows == 1 { 0.51 } else { 0.16 } + density * 0.51;
        if !rng.random_bool(f64::from(chance.min(0.98))) {
            return;
        }
        // Service bays already exclude the main routes. Honour small local
        // reservations too, e.g. the end access around a self-service line.
        for route in &p.reservations {
            subtract(&mut gaps, route.min, route.max);
        }
        let mut sites = Vec::new();
        let pitch = rng.random_range(2.13..2.78) - 0.22 * density;
        for gap in gaps {
            cells(&mut sites, gap, pitch, &mut rng);
        }
        sites.shuffle(&mut rng);
        let fill = rng.random_range(0.36..0.74) + 0.31 * density;
        let target = ((sites.len() as f32 * fill).round() as usize).clamp(1, MAX_GROUPS);
        let alignment = p.parameters.group_rotation_radians * rng.random_range(0.1..0.8);
        let mut fitted = 0;
        for (cell, axis) in sites.into_iter().take(2 * MAX_GROUPS) {
            let before = self.objects.len();
            let capacity = self.assembly_diagnostics.programs[index].requested_capacity;
            let center = cell.center();
            let span = cell.size()[axis];
            let depth = cell.size()[1 - axis];
            let wide = span >= 1.97 && rng.random_bool(0.60);
            let seats = if wide { rng.random_range(3..=4) } else { 2 };
            // If the first product doesn't fit, try a more compact pair.
            // Attempts never create extra seats in the capacity receipt.
            for count in [seats, 2] {
                let width = if count > 2 {
                    rng.random_range(1.42..1.74)
                } else {
                    rng.random_range(0.78..1.17)
                };
                let yaw = if axis == 1 { FRAC_PI_2 } else { 0. }
                    + if rng.random_bool(0.5) { PI } else { 0. }
                    + alignment
                    + rng.random_range(-0.12..0.12);
                let mut at = center;
                at[axis] += rng.random_range(-0.28..0.28) * (span - width).min(0.99);
                at[1 - axis] += rng.random_range(-0.25..0.25) * (depth - DEPTH).min(0.94);
                self.fit_dining_group(
                    index,
                    bays::TableSite {
                        position: Vec3::new(at.x, 0., at.y),
                        width,
                        yaw,
                    },
                    None,
                    Some(Opposed { cell, seats: count }),
                    &mut rng,
                );
                if self.objects.len() > before {
                    fitted += 1;
                    break;
                }
                self.assembly_diagnostics.programs[index].requested_capacity = capacity;
            }
            if fitted >= target {
                break;
            }
        }
    }
}

/// Divide each free rectangle once. An entire bank can face parallel to
/// the aisle or across it. The short edge must still fit the actual tabletop.
fn cells(sites: &mut Vec<(Rect, usize)>, gap: Rect, pitch: f32, r: &mut ChaCha8Rng) {
    let size = gap.size();
    if size.min_element() < WIDTH || size.max_element() < DEPTH {
        return;
    }
    let short = usize::from(size.y < size.x);
    let axis = if size[short] >= DEPTH && r.random_bool(0.36) {
        1 - short
    } else {
        short
    };
    let mut counts = [1; 2];
    counts[axis] = ((size[axis] / pitch).round() as usize).clamp(1, 4);
    counts[1 - axis] = ((size[1 - axis] / r.random_range(3.05..3.62)) as usize).clamp(1, 4);
    let step = size / Vec2::new(counts[0] as f32, counts[1] as f32);
    for i in 0..counts[0] {
        for j in 0..counts[1] {
            let min = gap.min + Vec2::new(i as f32, j as f32) * step;
            sites.push((
                Rect {
                    min,
                    max: min + step,
                },
                axis,
            ));
        }
    }
}
