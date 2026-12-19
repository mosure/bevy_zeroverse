//! A freestanding outdoor dining collection. Individual members keep their
//! own cuts of the purchased stock, including the drainage joints.
use super::*;

pub(crate) const VARIANT: u32 = 0x0c42;
pub(crate) const LOW_TABLE: u32 = 0x0c45;
pub(crate) const INTRODUCED: u32 = 342;

pub(crate) fn low_table(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::CoffeeTable && o.variant == LOW_TABLE
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GardenBase {
    TimberTrestle,
    SteelRunner,
    CastPier,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct GardenFurniture {
    pub base: GardenBase,
    pub deck: Surface,
    pub frame: Surface,
    pub slats: usize,
    pub gap_m: f32,
    pub thickness_m: f32,
    pub section_m: f32,
    pub end_inset_fraction: f32,
    pub foot_fraction: f32,
    pub stations: usize,
}

#[derive(Clone, Copy)]
struct FrameRow {
    first: Vec3,
    pitch: f32,
    count: usize,
    size: Vec3,
    grain: GrainAxis,
}

impl FrameRow {
    fn centers(self) -> impl ExactSizeIterator<Item = Vec3> {
        (0..self.count).map(move |i| self.first + Vec3::X * (i as f32 * self.pitch))
    }
}

impl GardenFurniture {
    pub(super) fn applies(o: &IndoorObject) -> bool {
        low_table(o)
            || o.variant == VARIANT && matches!(o.kind, ObjectKind::Table | ObjectKind::Bench)
    }

    pub fn for_object(o: &IndoorObject) -> Option<Self> {
        if !Self::applies(o) {
            return None;
        }
        Some(Self::stock(o.finish_seed.unwrap_or(o.seed), o.size))
    }

    pub(crate) fn stock(seed: u64, size: Vec3) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"YardDeck"));
        let base = match r.random_range(0..10) {
            0..=3 => GardenBase::TimberTrestle,
            4..=7 => GardenBase::SteelRunner,
            _ => GardenBase::CastPier,
        };
        let frame = match base {
            GardenBase::TimberTrestle => Surface::Wood,
            GardenBase::SteelRunner => Surface::Metal,
            GardenBase::CastPier => Surface::Concrete,
        };
        let deck = match r.random_range(0..10) {
            0..=1 if base != GardenBase::TimberTrestle => Surface::Plastic,
            2..=3 if base == GardenBase::SteelRunner => Surface::Metal,
            _ => Surface::Wood,
        };
        let pitch = r.random_range(0.073..0.158);
        let end_inset_fraction = r.random_range(0.115..0.205);
        let span = size.x * (1. - 2. * end_inset_fraction);
        Self {
            base,
            deck,
            frame,
            slats: ((size.z / pitch).round() as usize).clamp(2, 16),
            gap_m: r.random_range(0.005..0.011),
            thickness_m: if deck == Surface::Metal {
                r.random_range(0.024..0.035)
            } else {
                r.random_range(0.030..0.047)
            },
            section_m: if base == GardenBase::SteelRunner {
                r.random_range(0.036..0.059)
            } else {
                r.random_range(0.053..0.082)
            },
            end_inset_fraction,
            foot_fraction: r.random_range(0.64..0.81),
            stations: if span > r.random_range(1.35..1.74) {
                3
            } else {
                2
            },
        }
    }

    pub(crate) fn paired(bench: &IndoorObject, table: &IndoorObject) -> bool {
        if bench.kind != ObjectKind::Bench
            || table.kind != ObjectKind::Table
            || bench.variant != VARIANT
            || table.variant != VARIANT
            || bench.interaction_target != Some(table.id)
            || bench.finish_seed != table.finish_seed
            || bench.support.is_some()
            || table.support.is_some()
        {
            return false;
        }
        let delta = table.transform().rotation.inverse() * (bench.position - table.position);
        let gap = delta.z.abs() - (bench.size.z + table.size.z) * 0.5;
        let (sin, cos) = (bench.yaw - table.yaw).sin_cos();
        let near_gap = delta.z.abs()
            - (table.size.z + sin.abs() * bench.size.x + cos.abs() * bench.size.z) * 0.5;
        delta.x.abs() <= (table.size.x - bench.size.x).max(0.) * 0.5 + 0.16
            && delta.y.abs() < 0.002
            && (0.10..0.39).contains(&gap)
            && near_gap > 0.035
            && cos * delta.z.signum() < -0.975
    }

    /// The centre of load must lie between actual bearing points. A broad
    /// cup may bridge a drainage joint; a narrow foot inside it has no support.
    pub(crate) fn bears(self, size: Vec3, from: f32, to: f32) -> bool {
        let (lo, hi) = (from.min(to), from.max(to));
        let center = (lo + hi) * 0.5;
        let half = self.slat_size(size).z * 0.5;
        let mut bearing = (f32::INFINITY, f32::NEG_INFINITY);
        for slat in self.slat_centers(size) {
            let low = lo.max(slat.z - half + 0.0025);
            let high = hi.min(slat.z + half - 0.0025);
            if low < high {
                bearing = (bearing.0.min(low), bearing.1.max(high));
            }
        }
        bearing.0 < center && bearing.1 > center
    }

    fn slat_size(self, s: Vec3) -> Vec3 {
        Vec3::new(
            s.x,
            self.thickness_m,
            (s.z - (self.slats - 1) as f32 * self.gap_m) / self.slats as f32,
        )
    }

    fn slat_centers(self, s: Vec3) -> impl ExactSizeIterator<Item = Vec3> {
        let width = self.slat_size(s).z;
        (0..self.slats).map(move |i| {
            Vec3::new(
                0.,
                s.y - self.thickness_m * 0.5,
                -s.z * 0.5 + width * 0.5 + i as f32 * (width + self.gap_m),
            )
        })
    }

    /// Bolsters span every slat. Rails join the trestles at their uprights.
    /// All heights are measured from the ground to a bearing face.
    fn frame_rows(self, s: Vec3, mut emit: impl FnMut(FrameRow)) {
        let q = self.section_m;
        let bearing = s.y - self.thickness_m;
        let cap_bottom = bearing - q;
        let half_run = s.x * (0.5 - self.end_inset_fraction);
        let pitch = 2. * half_run / (self.stations - 1) as f32;
        let foot = s.z * self.foot_fraction;
        let mut row = |z, bottom, height, width, depth, grain| {
            emit(FrameRow {
                first: Vec3::new(-half_run, bottom + height * 0.5, z),
                pitch,
                count: self.stations,
                size: Vec3::new(width, height, depth),
                grain,
            });
        };
        row(0., cap_bottom, q, q, s.z * 0.985, GrainAxis::Z);
        match self.base {
            GardenBase::CastPier => row(0., 0., cap_bottom, q * 2.25, foot * 0.76, GrainAxis::Y),
            GardenBase::TimberTrestle => {
                row(0., 0., q, q * 1.4, foot, GrainAxis::Z);
                row(0., q, cap_bottom - q, q * 1.35, foot * 0.31, GrainAxis::Y);
                // Tenoned stretches between the posts, including the
                // intermediate trestle of a longer table.
                emit(FrameRow {
                    first: Vec3::new(-half_run + pitch * 0.5, bearing * 0.33, 0.),
                    pitch,
                    count: self.stations - 1,
                    size: Vec3::new(pitch - q * 1.35, q, q * 0.83),
                    grain: GrainAxis::X,
                });
            }
            GardenBase::SteelRunner => {
                row(0., 0., q, q, foot, GrainAxis::Z);
                for side in [-1., 1.] {
                    row(
                        side * (foot - q) * 0.5,
                        q,
                        cap_bottom - q,
                        q,
                        q,
                        GrainAxis::Y,
                    );
                }
            }
        }
    }

    pub(crate) fn view_boxes(self, size: Vec3, mut emit: impl FnMut(Vec3, Vec3)) {
        let half = self.slat_size(size) * 0.5;
        for center in self.slat_centers(size) {
            emit(center, half);
        }
        self.frame_boxes(size, emit);
    }

    pub(super) fn frame_boxes(self, size: Vec3, mut emit: impl FnMut(Vec3, Vec3)) {
        self.frame_rows(size, |row| {
            for center in row.centers() {
                emit(center, row.size * 0.5);
            }
        });
    }

    #[cfg(test)]
    pub(super) fn frame(self, a: &mut impl StructureSink, o: &IndoorObject) {
        let mut cuts = TimberCuts::new(o.seed, 1);
        self.frame_rows(o.size, |row| {
            for center in row.centers() {
                a.cut_board(
                    &mut cuts,
                    (self.frame, o.kind.class_name()),
                    center,
                    row.size,
                    0.003,
                    row.grain,
                );
            }
        });
    }

    pub(in crate::scene::procedural_indoor::objects) fn build(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
    ) {
        let size = self.slat_size(o.size);
        TimberCuts::new(o.seed, 0).repeated_boards(
            a.part(self.deck, o.kind.class_name()),
            self.deck,
            size,
            0.0025,
            GrainAxis::X,
            self.slat_centers(o.size),
        );
        let frame = a.part(self.frame, o.kind.class_name());
        let mut cuts = TimberCuts::new(o.seed, 1);
        self.frame_rows(o.size, |row| {
            if row.count == 1 {
                cuts.cuboid(
                    frame,
                    self.frame,
                    row.size,
                    0.003,
                    Transform::from_translation(row.first),
                    row.grain,
                );
            } else {
                cuts.repeated_boards(frame, self.frame, row.size, 0.003, row.grain, row.centers());
            }
        });
    }
}

#[cfg(test)]
mod tests;
