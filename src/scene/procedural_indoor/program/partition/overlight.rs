//! Fixed glazed transoms above swing doors. The moving leaf, its head and the circulation
//! opening keep their installed dimensions. All elevations are measured from the floor.
use super::{Partition, JAMB_CUT};
use crate::scene::procedural_indoor::{
    architecture::{
        doors::{DoorMechanism, FRAME_WIDTH_M},
        interior_glazing::InteriorGlazing,
    },
    geometry::stock::{GrainAxis, TimberCuts},
    layout::{stream, IndoorLayout, IndoorManifest},
    materials::{glass::SheetGauge, Surface},
    objects::Assembly,
};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

const VERSION: u32 = 338;
const HEAD_MARGIN: f32 = 0.085;

/// Vertical pane divisions within a fixed transom.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlightDivision {
    Single,
    /// Divider centerlines, measured as fractions between the inside jamb faces.
    Pair(f32),
    Triple([f32; 2]),
}

impl OverlightDivision {
    fn cuts(&self) -> &[f32] {
        match self {
            Self::Single => &[],
            Self::Pair(c) => std::slice::from_ref(c),
            Self::Triple(c) => c,
        }
    }
    /// Number of separate glass sheets in the frame.
    pub fn panes(&self) -> usize {
        self.cuts().len() + 1
    }
}

/// Measured fixed glazing above a partition door, stored in the room manifest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DoorOverlight {
    /// Outside edges of the window frame.
    pub bottom_m: f32,
    pub top_m: f32,
    pub frame_width_m: f32,
    pub frame_depth_m: f32,
    /// Signed offset from the partition center toward its positive normal.
    pub frame_offset_m: f32,
    pub glass_gauge: SheetGauge,
    pub division: OverlightDivision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Plaster,
    Frame,
    Gasket,
    Pane,
}

impl Part {
    fn label(self) -> &'static str {
        match self {
            Self::Plaster => "wall",
            Self::Frame | Self::Gasket => "door_frame",
            Self::Pane => "window",
        }
    }
}

fn eligible(w: &Partition) -> bool {
    w.arch_rise == 0.
        && w.door
            .as_ref()
            .is_some_and(|d| matches!(d.mechanism, DoorMechanism::Hinged | DoorMechanism::Paired))
}

fn head_limit(scene: &IndoorManifest, w: &Partition) -> f32 {
    let half = w.size(w.door_width + 2. * JAMB_CUT, 0., w.thickness) * 0.5;
    let center = w.position(w.door_center, 0.);
    let (lo, hi) = ((center - half).xz(), (center + half).xz());
    if scene
        .envelope
        .as_ref()
        .and_then(|e| e.mezzanine.as_ref())
        .is_some_and(|m| {
            m.deck.overlaps(lo, hi) || (lo.cmplt(m.stair_max).all() && hi.cmpgt(m.stair_min).all())
        })
    {
        return w.door_height;
    }
    let mut top = scene.minimum_ceiling_height(lo, hi).min(scene.room_size.y);
    if let Some(ceiling) = &scene.ceiling_installation {
        for (a, b) in ceiling.obstacles() {
            if lo.cmplt(b.xz()).all() && hi.cmpgt(a.xz()).all() {
                top = top.min(a.y);
            }
        }
    }
    top - HEAD_MARGIN
}

fn private_frontage(scene: &IndoorManifest, w: &Partition) -> bool {
    scene.layout == IndoorLayout::LockerRoom
        || scene.program.as_ref().is_some_and(|p| {
            p.zones.iter().any(|z| {
                z.activity == IndoorLayout::LockerRoom
                    && ((z.min[w.axis] - w.coordinate).abs() < 0.002
                        || (z.max[w.axis] - w.coordinate).abs() < 0.002)
                    && (z.min[1 - w.axis]..=z.max[1 - w.axis]).contains(&w.door_center)
            })
        })
}

pub(crate) fn install_overlights(scene: &mut IndoorManifest) {
    let Some(program) = &scene.program else {
        return;
    };
    if scene.generator_version < VERSION || program.partitions.is_empty() {
        return;
    }
    let count = program.partitions.len();
    let line = stream(scene.seed, u64::from_le_bytes(*b"FanLight")).random_range(0.72_f64..1.25);
    for i in 0..count {
        let w = &scene.program.as_ref().unwrap().partitions[i];
        if !eligible(w) || private_frontage(scene, w) {
            continue;
        }
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"DoorLite") ^ i as u64);
        let frequency = if scene.layout == IndoorLayout::Hallway {
            0.63
        } else if w.glazing_fraction > 0. {
            0.49
        } else {
            0.31
        };
        if !r.random_bool(line * frequency) {
            continue;
        }
        let limit = head_limit(scene, w);
        let base = w.door_height + FRAME_WIDTH_M * 0.5;
        if limit - base < 0.25 {
            continue;
        }
        let gap = if r.random_bool(0.69) {
            0.
        } else {
            r.random_range(0.035_f32..0.18).min(limit - base - 0.25)
        };
        let bottom = base + gap;
        let height = r.random_range(0.26_f32..0.81).min(limit - bottom);
        let depth = r.random_range(0.050_f32..0.099).min(w.thickness - 0.008);
        let width = r.random_range(0.027_f32..0.056).min(height * 0.15);
        let division = match r.random_range(0..100) {
            0..=19 if w.door_width >= 1.24 => {
                OverlightDivision::Triple([r.random_range(0.25..0.36), r.random_range(0.64..0.75)])
            }
            0..=52 => OverlightDivision::Pair(r.random_range(0.36..0.64)),
            _ => OverlightDivision::Single,
        };
        let light = DoorOverlight {
            bottom_m: bottom,
            top_m: bottom + height,
            frame_width_m: width,
            frame_depth_m: depth,
            frame_offset_m: (w.thickness - depth) * r.random_range(-0.44..0.44),
            glass_gauge: if r.random_bool(0.7) {
                SheetGauge::Six
            } else {
                SheetGauge::Eight
            },
            division,
        };
        scene.program.as_mut().unwrap().partitions[i].door_overlight = Some(light);
    }
}

impl DoorOverlight {
    pub(in crate::scene::procedural_indoor::program) fn valid_in(
        self,
        scene: &IndoorManifest,
        w: &Partition,
    ) -> bool {
        if !eligible(w)
            || private_frontage(scene, w)
            || self.bottom_m < w.door_height + FRAME_WIDTH_M * 0.5 - 1e-4
            || !(0.24..=0.82).contains(&(self.top_m - self.bottom_m))
            || self.top_m > head_limit(scene, w) + 1e-4
            || !(0.025..=0.060).contains(&self.frame_width_m)
            || !(0.04..=0.10).contains(&self.frame_depth_m)
            || !self.frame_offset_m.is_finite()
            || self.frame_offset_m.abs() * 2. + self.frame_depth_m > w.thickness
            || !matches!(self.glass_gauge, SheetGauge::Six | SheetGauge::Eight)
        {
            return false;
        }
        let inner = w.door_width + 2. * JAMB_CUT - 2. * self.frame_width_m;
        let mut prev = 0.;
        self.division.cuts().iter().copied().chain([1.]).all(|cut| {
            let width = (cut - prev) * inner - self.frame_width_m;
            prev = cut;
            width >= 0.18
        })
    }

    /// Calls back with disjoint rectangles in the plane of the wall. Edges butt
    /// against the next piece. The glass, beads, and joinery have different depths.
    fn pieces(self, w: &Partition, height: f32, mut part: impl FnMut(Part, Vec3, Vec3)) {
        let x = w.door_center;
        let half = w.door_width * 0.5 + JAMB_CUT;
        let (left, right) = (x - half, x + half);
        let (bottom, top) = (self.bottom_m, self.top_m);
        let rail = self.frame_width_m;
        let bead = rail * 0.115;
        let inner_left = left + rail;
        let inner_right = right - rail;
        let mut rect = |kind, l: f32, r: f32, b: f32, t: f32| {
            if r <= l || t <= b {
                return;
            }
            let (offset, depth) = match kind {
                Part::Plaster => (0., w.thickness),
                Part::Frame => (self.frame_offset_m, self.frame_depth_m),
                Part::Gasket => (self.frame_offset_m, self.glass_gauge.metres() + 0.009),
                Part::Pane => (self.frame_offset_m, self.glass_gauge.metres()),
            };
            let n = if w.axis == 0 { Vec3::X } else { Vec3::Z };
            part(
                kind,
                w.position((l + r) * 0.5, (b + t) * 0.5) + n * offset,
                w.size(r - l, t - b, depth),
            );
        };
        rect(
            Part::Plaster,
            left,
            right,
            w.door_height + FRAME_WIDTH_M * 0.5,
            bottom,
        );
        rect(Part::Plaster, left, right, top, height);
        rect(Part::Frame, left, right, bottom, bottom + rail);
        rect(Part::Frame, left, right, top - rail, top);
        let (low, high) = (bottom + rail, top - rail);
        rect(Part::Frame, left, inner_left, low, high);
        rect(Part::Frame, inner_right, right, low, high);
        let mut start = inner_left;
        for cut in self.division.cuts().iter().copied().map(Some).chain([None]) {
            let end = cut.map_or(inner_right, |f| {
                inner_left + f * (inner_right - inner_left) - rail * 0.5
            });
            rect(Part::Gasket, start, end, low, low + bead);
            rect(Part::Gasket, start, end, high - bead, high);
            rect(Part::Gasket, start, start + bead, low + bead, high - bead);
            rect(Part::Gasket, end - bead, end, low + bead, high - bead);
            rect(
                Part::Pane,
                start + bead,
                end - bead,
                low + bead,
                high - bead,
            );
            if cut.is_some() {
                rect(Part::Frame, end, end + rail, low, high);
            }
            start = end + rail;
        }
    }

    pub(crate) fn optical_parts(
        self,
        w: &Partition,
        height: f32,
        mut emit: impl FnMut(Vec3, Vec3, &'static str),
    ) {
        self.pieces(w, height, |part, c, s| {
            emit(c - s * 0.5, c + s * 0.5, part.label())
        });
    }

    pub(super) fn build(
        self,
        w: &Partition,
        height: f32,
        a: &mut Assembly,
        glazing: Option<&InteriorGlazing>,
        version: u32,
    ) {
        let (frame, frame_label) = glazing.map_or_else(
            || (Surface::Metal, "door_frame".into()),
            |g| {
                (
                    g.frame,
                    format!("door_frame#finish{}", g.joinery.frame_finish_slot),
                )
            },
        );
        let mut timber = frame.is_cut_timber().then(|| {
            // Distinct saw cuts from a single finish, stable in an archived installation.
            let seed = (u64::from(self.frame_width_m.to_bits()) << 32)
                | u64::from(self.frame_offset_m.to_bits());
            TimberCuts::new(seed, u64::from_le_bytes(*b"OverHead"))
        });
        let glass_label = format!("window#finish{}", self.glass_gauge.slot());
        self.pieces(w, height, |part, center, size| {
            let (stock, label) = match part {
                Part::Plaster => (Surface::Paint, part.label()),
                Part::Frame => (frame, frame_label.as_str()),
                Part::Gasket => (Surface::Rubber, part.label()),
                Part::Pane => (Surface::GlassInterior, glass_label.as_str()),
            };
            if let Some(cuts) = timber.as_mut().filter(|_| part == Part::Frame) {
                let grain = if size.y >= size.x.max(size.z) {
                    GrainAxis::Y
                } else if w.axis == 0 {
                    GrainAxis::Z
                } else {
                    GrainAxis::X
                };
                cuts.cuboid(
                    a.part(stock, label),
                    stock,
                    size,
                    0.,
                    Transform::from_translation(center),
                    grain,
                );
            } else if part == Part::Pane {
                w.framed_glass(
                    a.part(stock, label),
                    center,
                    size,
                    version >= super::frontage::PROFILED,
                );
            } else {
                a.box_part(stock, label, center, size, 0.);
            }
        });
    }
}

#[cfg(test)]
mod tests;
