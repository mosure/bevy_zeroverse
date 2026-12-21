//! Partition construction consumes the same room-wide joinery as its neighbors.
pub(super) mod access;
pub(super) mod arch;
pub(super) mod frontage;
pub(super) mod junctions;
pub(super) mod overlight;
#[cfg(test)]
mod tests;
use super::Partition;
use crate::scene::procedural_indoor::{
    architecture::{details::FinishParameters, doors::FRAME_WIDTH_M, trim},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use junctions::Junctions;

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
            &Junctions::standalone(super::super::layout::GENERATOR_VERSION),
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

    fn end_seals(&self, height: f32) -> [(Vec3, Vec3); 2] {
        [self.start + 0.003, self.end - 0.003].map(|along| {
            (
                self.position(along, height * 0.5),
                self.size(0.006, height, self.thickness),
            )
        })
    }

    fn plaster(&self, height: f32, rail_half: f32) -> [(f32, f32); 2] {
        [
            (0., self.sill - rail_half),
            (self.sill + self.glazing_height(height) + rail_half, height),
        ]
    }

    fn lintel(&self, height: f32) -> (Vec3, Vec3) {
        let bottom = self.door_height + FRAME_WIDTH_M * 0.5;
        (
            self.position(self.door_center, (height + bottom) * 0.5),
            self.size(
                self.door_width + 2. * JAMB_CUT,
                height - bottom,
                self.thickness,
            ),
        )
    }

    fn casing(&self) -> [(Vec3, Vec3); 3] {
        let jamb = self.door_height - FRAME_WIDTH_M * 0.5;
        let depth = self.thickness + 0.02;
        let post = |side: f32| {
            (
                self.position(self.door_center + side * self.door_width * 0.5, jamb * 0.5),
                self.size(FRAME_WIDTH_M, jamb, depth),
            )
        };
        [
            post(-1.),
            post(1.),
            (
                self.position(self.door_center, self.door_height),
                self.size(self.door_width + FRAME_WIDTH_M, FRAME_WIDTH_M, depth),
            ),
        ]
    }

    pub(crate) fn build_with_finishes(
        &self,
        height: f32,
        a: &mut Assembly,
        finishes: Option<&FinishParameters>,
        joints: &Junctions,
        spandrel: Option<&str>,
    ) {
        let generator_version = joints.version;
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

        let glazed = self.glazing_height(height);
        let has_pane = glazed > 0.01;
        let taped = !has_pane && glazing.is_some_and(|g| joints.taped(g.joinery.identity));
        let spans = if taped {
            self.spans_beside_jambs()
        } else {
            // Each side of a demountable joint contributes half the seal.
            for (at, size) in self.end_seals(height) {
                a.box_part(Surface::Rubber, "wall", at, size, 0.0);
            }
            self.panel_spans()
        };
        for (lo, hi) in spans {
            if hi <= lo {
                continue;
            }
            // Window posts must terminate beside the door jamb, not occupy the
            // same volume. A 4.5 mm construction reveal separates their side faces.
            let length = hi - lo;
            let center = (lo + hi) * 0.5;
            let top = self.sill + glazed;
            // Metal rails replace this strip of plaster. Identical thickness
            // plus overlapping extents made both surfaces compete in depth.
            let band = (has_pane && generator_version >= frontage::INTRODUCED)
                .then(|| frontage::Band::fit(self, (lo, hi), height, glazing, joints));
            let rail_half = if let Some(b) = &band {
                b.frame * 0.5
            } else if has_pane {
                fw * 0.5
            } else {
                0.
            };
            // Sampling a nominal sill does not imply a window. Two bevelled
            // blocks used to leave a 6 mm groove across plain plaster. Match
            // the uninterrupted slab used by camera coverage on both faces.
            let plaster = if has_pane || generator_version < 496 {
                self.plaster(height, rail_half)
            } else {
                [(0.0, height), (height, height)]
            };
            let square = taped || joints.supports_return(lo, hi);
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
                        if square { 0. } else { 0.003 },
                    );
                }
            }
            if let Some(band) = band {
                band.build(self, a, glazing, &frame_label);
            } else if has_pane {
                // Archived partitions used a single pane behind all the posts.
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
                        // A low glazed sill leaves trim only on its solid backing.
                        let mut base = base.clone();
                        if glazed > 0.01 {
                            base.height_m = base
                                .height_m
                                .min(self.sill - rail_half - trim.joint_m - 0.002);
                        }
                        if base.height_m > 0.008 {
                            joints.base_runs(
                                self,
                                sign,
                                Vec2::new(lo, hi),
                                base.depth_m,
                                |left, right| {
                                    let half = (right - left) * 0.5;
                                    trim::build(
                                        a,
                                        self.face_at((left + right) * 0.5, sign),
                                        Vec2::new(-half, half),
                                        Vec2::splat(trim.joint_m),
                                        &base,
                                        &[],
                                        false,
                                    );
                                },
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
        if self.arch_rise > 0. && generator_version >= arch::INTRODUCED {
            arch::Arch::fitted(self, glazing).build(self, height, a);
            return;
        }
        if generator_version >= frontage::INTRODUCED {
            frontage::reveals(self, height, |surface, center, size| {
                a.box_part(surface, "wall", center, size, 0.)
            });
        }
        if self.arch_rise > 0. {
            super::super::envelope::construction::arched_portal(self, height, a);
            return;
        }
        if let Some(light) = self.door_overlight {
            light.build(self, height, a, glazing, generator_version);
        } else {
            let (center, size, bevel) = if generator_version >= frontage::INTRODUCED {
                let (center, size) = self.lintel(height);
                (center, size, 0.)
            } else {
                (
                    self.position(self.door_center, (height + self.door_height) * 0.5),
                    self.size(self.door_width, height - self.door_height, self.thickness),
                    0.003,
                )
            };
            a.box_part(Surface::Paint, "wall", center, size, bevel);
        }
        if self.door.is_none() {
            for (center, size) in self.casing() {
                a.box_part(Surface::WoodEdge, "door_frame", center, size, 0.002);
            }
        }
    }
}
