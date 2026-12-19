//! Split the student floor at the actual aisle. A class can have activity
//! islands, front-facing workstations, or a mixture of both.
use super::*;

use crate::scene::procedural_indoor::{domain::seed_unit, objects::chairs::ENSEMBLE_CHAIR};
use rand::seq::SliceRandom;
mod stations;

#[derive(Clone, Copy)]
pub(super) struct Bay {
    pub min: Vec2,
    pub max: Vec2,
}

impl Bay {
    fn banks(p: &ProgramAssembly, rear: f32) -> [Self; 2] {
        let aisle = &p.reservations[0];
        [(p.min.x, aisle.min.x), (aisle.max.x, p.max.x)].map(|(left, right)| Self {
            min: Vec2::new(left + 0.04, p.min.y + CLASSROOM_FRONT_M),
            max: Vec2::new(right - 0.04, rear - 0.04),
        })
    }

    pub(super) fn span(self) -> Vec2 {
        self.max - self.min
    }

    pub(super) fn cell(self, grid: [usize; 2], x: usize, z: usize) -> Self {
        let pitch = self.span() / Vec2::new(grid[0] as f32, grid[1] as f32);
        let corner = self.min + pitch * Vec2::new(x as f32, z as f32);
        Self {
            min: corner,
            max: (corner + pitch).min(self.max),
        }
    }
}

/// Furniture in one order shares a family and the room's fixed structure.
/// Live floor reservations and the newly admitted objects are checked for
/// every candidate, including the second half of a table.
pub(super) struct Classroom {
    pub zone: usize,
    pub stock: variation::Collection,
    lot: u64,
    frames: [u32; 2],
    spares: f64,
    structure: PlacementStructure,
}

impl Classroom {
    // A delivery usually matches, but a classroom can inherit spares from
    // a second set. These four fixed frames work at ordinary writing height.
    pub(super) fn chair_family(&self, seed: u64) -> u32 {
        let spare = seed_unit(seed ^ u64::from_le_bytes(*b"ClsSpare")) < self.spares;
        self.frames[usize::from(spare)]
    }

    pub(super) fn admit(&self, s: &mut IndoorManifest, bay: Bay, o: IndoorObject) -> Option<usize> {
        let (lo, hi) = o.bounds();
        if !lo.xz().cmpge(bay.min).all()
            || !hi.xz().cmple(bay.max).all()
            || !s.placement_clear_with_structure(&o, 0.035, false, &self.structure)
        {
            s.assembly_diagnostics.programs[self.zone].rejected_candidates += 1;
            return None;
        }
        let id = o.id;
        s.objects.push(o);
        Some(id)
    }
}

impl IndoorManifest {
    pub(super) fn teaching_program(&mut self, index: usize, r: &mut ChaCha8Rng) {
        let p = &self.assembly_diagnostics.programs[index];
        if p.activity == IndoorLayout::LectureHall {
            self.lecture_program(index, r);
            return;
        }
        // A cross aisle sometimes occupies the whole back wall. Counting
        // it as writing space puts the last row inside a reserved passage.
        let rear = if self.generator_version >= 510 {
            p.reservations
                .iter()
                .filter(|a| {
                    a.role == ReservationRole::Circulation
                        && a.min.x <= p.min.x
                        && a.max.x >= p.max.x
                        && a.max.y >= p.max.y
                })
                .map(|a| a.min.y)
                .fold(p.max.y, f32::min)
        } else {
            p.max.y
        };
        let banks = Bay::banks(p, rear);
        let mut stock = stream(self.seed, u64::from_le_bytes(*b"ClsFrame") ^ index as u64);
        let mut frames = [2, 3, 4, ENSEMBLE_CHAIR];
        frames.shuffle(&mut stock);
        let room = Classroom {
            frames: [frames[0], frames[1]],
            spares: if stock.random_bool(0.5) {
                stock.random_range(0.06..0.36)
            } else {
                0.
            },
            zone: index,
            lot: self.program_finish_lot(index),
            stock: variation::Collection::sample(self.seed, index),
            structure: PlacementStructure::new(),
        };
        let depth = banks[0].span().y;
        let rows = stations::Rows::sample(self, &room, depth);
        // Some classrooms are fitted around storage, others add it wherever
        // the students leave space. Reserve both sides of an island before
        // laying out desks in the first case. Small rooms put seating first.
        let size = geometry::dimensions(ObjectKind::Locker, r.random());
        let storage_first = (p.max - p.min).min_element() >= 4.5
            && (rear == p.max.y || depth >= 1.85)
            && r.random_bool(0.7);
        if storage_first {
            self.fit_locker_bank(index, size, index as u64, &room.structure, r);
        }
        let (mut requested, remaining) = self.classroom_groups(&room, banks);
        for (slot, bay) in remaining {
            requested += rows.place(self, &room, bay, slot);
        }
        // The common small-program recovery can still install two tablet seats.
        self.assembly_diagnostics.programs[index].requested_capacity = requested.max(2);
        if !storage_first {
            self.fit_locker_bank(index, size, index as u64, &room.structure, r);
        }
    }
}
