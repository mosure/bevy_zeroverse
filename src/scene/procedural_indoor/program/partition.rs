//! Partition construction consumes the same room-wide joinery as its neighbors.
pub(super) mod access;
pub(super) mod overlight;
#[cfg(test)]
mod tests;
use super::Partition;
use crate::scene::procedural_indoor::{
    architecture::{details::FinishParameters, trim},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;

/// Clearance cut on both side spans around the installed jambs.
pub(super) const JAMB_CUT: f32 = 0.022;
pub(super) const PANE_THICKNESS_M: f32 = 0.010;

impl Partition {
    pub(super) fn sample_frontage(
        r: &mut impl rand::Rng,
        axis: usize,
        coordinate: f32,
        span: (f32, f32),
        thickness: f32,
        sill: f32,
        glazing_fraction: f32,
    ) -> Self {
        let (start, end) = span;
        let width = super::super::architecture::doors::partition_width(r);
        let margin = width * 0.5 + 0.51;
        Self {
            access: super::PartitionAccess::Doorway,
            axis,
            coordinate,
            start,
            end,
            door_center: r.random_range(start + margin..end - margin),
            door_width: width,
            door_height: super::super::architecture::doors::passage_height(r),
            arch_rise: 0.,
            door: None,
            thickness,
            sill,
            glazing_fraction,
            mullion_pitch: r.random_range(0.79..1.94),
            transom_fraction: r.random_bool(0.36).then(|| r.random_range(0.38..0.79)),
            door_overlight: None,
        }
    }

    /// Branches stop at the receiving wall's face. Apply the same cuts to
    /// plaster, glazing and the fittings mounted on their finished surfaces.
    pub(crate) fn fitted_to_junctions(&self, partitions: &[Self]) -> Self {
        let mut fitted = self.clone();
        for other in partitions {
            if other.axis == self.axis
                || self.coordinate < other.start
                || self.coordinate > other.end
            {
                continue;
            }
            if (self.start - other.coordinate).abs() < 0.001 {
                fitted.start += other.thickness * 0.5;
            }
            if (self.end - other.coordinate).abs() < 0.001 {
                fitted.end -= other.thickness * 0.5;
            }
        }
        fitted
    }
    /// Side walls stop at the construction reveals around the installed jambs.
    pub(crate) fn spans_beside_jambs(&self) -> [(f32, f32); 2] {
        if !self.has_portal() {
            return self.spans();
        }
        let [(start, left), (right, end)] = self.spans();
        [(start, left - JAMB_CUT), (right + JAMB_CUT, end)]
    }
    /// Finished panels run from the jamb reveals to the 6 mm end gaskets.
    pub(crate) fn panel_spans(&self) -> [(f32, f32); 2] {
        if !self.has_portal() {
            return [(self.start + 0.006, self.end - 0.006), (self.end, self.end)];
        }
        let [(start, left), (right, end)] = self.spans_beside_jambs();
        [(start + 0.006, left), (right, end - 0.006)]
    }

    /// The local X axis runs along the finished wall. Local +Z faces
    /// the occupied space, on either side of the partition.
    pub(crate) fn face_at(&self, along: f32, sign: f32) -> Transform {
        let normal = if self.axis == 0 { Vec3::X } else { Vec3::Z };
        let yaw = if self.axis == 0 {
            std::f32::consts::FRAC_PI_2
        } else {
            0.
        } + if sign < 0. { std::f32::consts::PI } else { 0. };
        Transform::from_translation(self.position(along, 0.) + normal * sign * self.thickness * 0.5)
            .with_rotation(Quat::from_rotation_y(yaw))
    }

    pub fn build(&self, height: f32, a: &mut Assembly) {
        self.build_with_finishes(
            height,
            a,
            None,
            super::super::layout::GENERATOR_VERSION,
            None,
        );
    }

    pub(crate) fn spandrel_finish(
        version: u32,
        seed: u64,
        walls: &[Self],
        height: f32,
    ) -> Option<String> {
        use super::super::{layout::stream, materials::polymer};
        use rand::Rng;
        if version < polymer::VERSION
            || !walls
                .iter()
                .any(|p| p.sill >= 0.43 && p.glazing_height(height) > 0.01)
        {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"Spandrel"));
        if !r.random_bool(0.53) {
            return None;
        }
        let slot = polymer::product_slot(Surface::Accent, r.random())?;
        Some(format!("wall#finish{slot}"))
    }

    pub(crate) fn build_with_finishes(
        &self,
        height: f32,
        a: &mut Assembly,
        finishes: Option<&FinishParameters>,
        generator_version: u32,
        spandrel: Option<&str>,
    ) {
        let glazing = finishes.and_then(|f| f.interior_glazing.as_ref());
        let fw = glazing.map_or(0.035, |p| p.frame_width_m);
        let frame = glazing.map_or(Surface::Metal, |p| p.frame);
        let frame_label = glazing.map_or_else(
            || "window".into(),
            |p| format!("window#finish{}", p.joinery.frame_finish_slot),
        );
        let depth = glazing.map_or(self.thickness, |p| {
            self.thickness * p.joinery.mullion_depth_fraction
        });

        // A narrow opaque gasket closes the construction reveal at each wall
        // junction. Adjacent caps meet with opposite normals and no shared area.
        for along in [self.start + 0.003, self.end - 0.003] {
            a.box_part(
                Surface::Rubber,
                "wall",
                self.position(along, height * 0.5),
                self.size(0.006, height, self.thickness),
                0.0,
            );
        }
        for (lo, hi) in self.panel_spans() {
            if hi <= lo {
                continue;
            }
            // Window posts must terminate beside the door jamb, not occupy the
            // same volume. A 4.5 mm construction reveal separates their side faces.
            let length = hi - lo;
            let center = (lo + hi) * 0.5;
            let glazed = self.glazing_height(height);
            let top = self.sill + glazed;
            // Metal rails replace this strip of plaster. Identical thickness
            // plus overlapping extents made both surfaces compete in depth.
            let has_pane = glazed > 0.01;
            let rail_half = if has_pane { fw * 0.5 } else { 0.0 };
            // Sampling a nominal sill does not imply a window. Two bevelled
            // blocks used to leave a 6 mm groove across plain plaster. Match
            // the uninterrupted slab used by camera coverage on both faces.
            let plaster = if has_pane || generator_version < 496 {
                [(0.0, self.sill - rail_half), (top + rail_half, height)]
            } else {
                [(0.0, height), (height, height)]
            };
            for (bottom, upper) in plaster {
                if upper - bottom > 0.002 {
                    let (surface, label) = spandrel
                        .filter(|_| has_pane && self.sill >= 0.43 && bottom == 0.)
                        .map_or((Surface::Paint, "wall"), |finish| {
                            (Surface::Plastic, finish)
                        });
                    a.box_part(
                        surface,
                        label,
                        self.position(center, (bottom + upper) * 0.5),
                        self.size(length, upper - bottom, self.thickness),
                        0.003,
                    );
                }
            }
            if has_pane {
                a.box_part(
                    Surface::GlassInterior,
                    "window",
                    self.position(center, self.sill + glazed * 0.5),
                    self.size(
                        (length - 2. * fw - 0.004).max(0.001),
                        (glazed - fw - 0.004).max(0.001),
                        PANE_THICKNESS_M,
                    ),
                    0.001,
                );
                let bays = (length / self.mullion_pitch).ceil().max(1.0) as u32;
                for i in 0..=bays {
                    a.box_part(
                        frame,
                        &frame_label,
                        self.position(
                            if i == 0 {
                                lo + fw * 0.5
                            } else if i == bays {
                                hi - fw * 0.5
                            } else {
                                lo + length * i as f32 / bays as f32
                            },
                            self.sill + glazed * 0.5,
                        ),
                        self.size(fw, (glazed - fw).max(0.005), depth),
                        0.002,
                    );
                }
                for y in [self.sill, top] {
                    a.box_part(
                        frame,
                        &frame_label,
                        self.position(center, y),
                        self.size(length, fw, self.thickness),
                        0.002,
                    );
                }
                if let Some(fraction) = self.transom_fraction {
                    for bay in 0..bays {
                        let lo = lo + length * bay as f32 / bays as f32 + fw + 0.003;
                        let hi = lo + length / bays as f32 - 2. * (fw + 0.003);
                        if hi > lo {
                            a.box_part(
                                frame,
                                &frame_label,
                                self.position((lo + hi) * 0.5, self.sill + glazed * fraction),
                                self.size(hi - lo, fw * 0.77, depth),
                                0.002,
                            );
                        }
                    }
                }
            }
            if let Some(trim) = finishes.and_then(|f| f.trim.as_ref()) {
                if let Some(base) = &trim.base {
                    let mut base = base.clone();
                    // Keep the existing conservative obstacle envelope. A thin
                    // applied skirting is plausible on a demountable partition.
                    base.depth_m = base.depth_m.min(0.022);
                    for sign in [-1., 1.] {
                        let tf = self.face_at(center, sign);
                        // A low glazed sill leaves trim only on its solid backing.
                        let mut base = base.clone();
                        if glazed > 0.01 {
                            base.height_m = base
                                .height_m
                                .min(self.sill - fw * 0.5 - trim.joint_m - 0.002);
                        }
                        if base.height_m > 0.008 {
                            trim::build(
                                a,
                                tf,
                                Vec2::new(-length * 0.5, length * 0.5),
                                Vec2::splat(trim.joint_m),
                                &base,
                                &[],
                                false,
                            );
                        }
                    }
                }
            } else {
                a.box_part(
                    Surface::WoodEdge,
                    "wall",
                    self.position(center, 0.05),
                    self.size(length, 0.10, self.thickness + 0.035),
                    0.002,
                );
            }
        }
        if !self.has_portal() {
            return;
        }
        if self.arch_rise > 0. {
            super::super::envelope::construction::arched_portal(self, height, a);
            return;
        }
        if let Some(light) = self.door_overlight {
            light.build(self, height, a, glazing);
        } else {
            a.box_part(
                Surface::Paint,
                "wall",
                self.position(self.door_center, (height + self.door_height) * 0.5),
                self.size(self.door_width, height - self.door_height, self.thickness),
                0.003,
            );
        }
        if self.door.is_none() {
            for along in [
                self.door_center - self.door_width * 0.5,
                self.door_center + self.door_width * 0.5,
            ] {
                a.box_part(
                    Surface::WoodEdge,
                    "door_frame",
                    self.position(along, (self.door_height - 0.0175) * 0.5),
                    self.size(0.035, self.door_height - 0.0175, self.thickness + 0.02),
                    0.002,
                );
            }
            a.box_part(
                Surface::WoodEdge,
                "door_frame",
                self.position(self.door_center, self.door_height),
                self.size(self.door_width + 0.035, 0.035, self.thickness + 0.02),
                0.002,
            );
        }
    }
}
