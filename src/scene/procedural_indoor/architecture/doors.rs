//! One metric door program drives rendering, clearance, annotations and audits.
//! Programs describe rest states; optional room motion supplies kinematic joints.
mod construction;
mod facing;
mod fields;
mod louver;
pub use fields::{PanelDivision, PanelProfile, PanelStock};
pub use louver::DoorLouver;
pub(crate) use louver::FittedLouver;
mod passage;
pub use facing::{
    DoorVeneer, FittedDoorPlate, FittedKickPlate, KickPlateStock, ProtectedFaces, VeneerMatch,
};
pub use passage::{PassageSet, PullForm};
mod series;
mod sliding;
mod swing;
mod vision;
pub use swing::SwingHanging;
pub use vision::{VisionLight, VisionShape};
#[cfg(test)]
mod tests;
use super::{Assembly, IndoorManifest, Surface};
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub(crate) const ENTRY_APPROACH_DEPTH_M: f32 = 1.35;
/// Width of the square stock centered on each entry jamb and head.
pub(crate) const FRAME_WIDTH_M: f32 = 0.035;
/// Distance from the revolving axis to the inner end of each wing.
const ROTOR_HEEL_RADIUS_M: f32 = 0.052;
const LEAF_WIDTH_ALLOWANCE: f32 = 0.044;
const LEAF_HEIGHT_ALLOWANCE: f32 = 0.035;
const FLOOR_GAP: f32 = 0.012;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoorMechanism {
    Hinged,
    Paired,
    Sliding,
    Telescoping,
    Revolving,
}
impl DoorMechanism {
    pub const ALL: [Self; 5] = [
        Self::Hinged,
        Self::Paired,
        Self::Sliding,
        Self::Telescoping,
        Self::Revolving,
    ];
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoorPanel {
    Flush,
    Recessed,
    Glazed,
    VisionLite,
    Louvered,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoorHandle {
    Lever,
    Knob,
    Pull,
    PanicBar,
    Recessed,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoorProgram {
    pub mechanism: DoorMechanism,
    pub panel: DoorPanel,
    pub handle: DoorHandle,
    /// 0 = shut, 1 = fully open (hinged: 90 degrees). Revolving uses rotor_phase.
    pub opening: f32,
    pub rotor_phase: f32,
    pub handedness: f32,
    pub swing_side: f32,
    pub thickness: f32,
    pub stile: f32,
    pub handle_height: f32,
    pub finish: Surface,
    pub frame_finish: Surface,
    pub hardware_finish: Surface,
    pub finish_variant: u8,
    /// Fitted swing frame and hinge stock. Absent on older captured programs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swing_hanging: Option<SwingHanging>,
    /// Shaped vision glazing. An absent specification uses the original rectangular cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_light: Option<VisionLight>,
    /// Fitted vent and blade stock. Absent on historic full-field louvered leaves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub louver_stock: Option<DoorLouver>,
    /// Cut of the face veneer. Absence preserves the original leaf coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub veneer: Option<DoorVeneer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kick_plate: Option<KickPlateStock>,
    /// Push-side hand plate and opposite pull, fitted to a single-acting swing leaf.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push_pull: Option<PassageSet>,
    /// Clear distance from the jamb to the near edge of the sliding leaf's
    /// finger cup when closed. Older doors used the centre of the edge stile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_grip_clearance_m: Option<f32>,
    /// Solid panel layout and relief. Absence replays the original horizontal bays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub panel_stock: Option<PanelStock>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoorInstallation {
    pub id: usize,
    pub center: Vec3,
    pub yaw: f32,
    /// Width between jamb centre lines. Subtract the lining stock and any
    /// projecting swing stops to obtain the clear width between the fixed faces.
    pub width: f32,
    pub height: f32,
    pub wall_depth: f32,
    pub program: DoorProgram,
}
#[derive(Clone, Copy)]
pub(crate) struct Leaf {
    pub transform: Transform,
    pub size: Vec3,
}
impl Leaf {
    pub fn bounds(self, padding: f32) -> (Vec3, Vec3) {
        let r = Mat3::from_quat(self.transform.rotation).abs()
            * (self.size * 0.5 + Vec3::splat(padding));
        (
            self.transform.translation - r,
            self.transform.translation + r,
        )
    }
}
impl DoorProgram {
    pub fn sample(seed: u64, mechanism: DoorMechanism) -> Self {
        Self::sample_at(seed, mechanism, bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    fn sample_at(seed: u64, mechanism: DoorMechanism, version: u32) -> Self {
        Self::from_order(seed, mechanism, version, None)
    }

    fn from_order(
        seed: u64,
        mechanism: DoorMechanism,
        version: u32,
        order: Option<&series::Order>,
    ) -> Self {
        let mut r = stream(seed, 9200);
        let opening = match r.random_range(0..10) {
            0..=2 => 0.,
            3..=6 => r.random_range(0.10..0.83),
            _ => r.random_range(0.88..1.0),
        };
        let panel = if mechanism == DoorMechanism::Revolving {
            DoorPanel::Glazed
        } else {
            [
                DoorPanel::Flush,
                DoorPanel::Recessed,
                DoorPanel::Glazed,
                DoorPanel::VisionLite,
                DoorPanel::Louvered,
            ][r.random_range(0..5)]
        };
        let handle = match mechanism {
            DoorMechanism::Sliding | DoorMechanism::Telescoping => {
                if r.random_bool(0.5) {
                    DoorHandle::Pull
                } else {
                    DoorHandle::Recessed
                }
            }
            DoorMechanism::Revolving => DoorHandle::PanicBar,
            _ => [
                DoorHandle::Lever,
                DoorHandle::Knob,
                DoorHandle::Pull,
                DoorHandle::PanicBar,
            ][r.random_range(0..4)],
        };
        let mut program = Self {
            mechanism,
            panel,
            handle,
            opening: if mechanism == DoorMechanism::Revolving {
                0.
            } else {
                opening
            },
            rotor_phase: r.random_range(0.0..TAU),
            handedness: if r.random_bool(0.5) { -1. } else { 1. },
            swing_side: if r.random_bool(0.5) { -1. } else { 1. },
            thickness: r.random_range(0.033..0.054),
            stile: r.random_range(0.045..0.095),
            handle_height: r.random_range(0.91..1.09),
            finish: series::FINISHES[r.random_range(0..series::FINISHES.len())],
            frame_finish: series::FRAMES[r.random_range(0..series::FRAMES.len())],
            hardware_finish: series::FITTINGS[r.random_range(0..series::FITTINGS.len())],
            finish_variant: r.random_range(0..super::super::materials::variants::COUNT) as u8,
            swing_hanging: SwingHanging::sample(seed, mechanism),
            vision_light: None,
            louver_stock: None,
            veneer: None,
            kick_plate: None,
            push_pull: None,
            sliding_grip_clearance_m: sliding::grip_clearance(seed, mechanism, version),
            panel_stock: None,
        };
        let pattern = order.map_or(seed, |o| o.fit(seed, &mut program));
        program.sample_faces(seed, pattern, version);
        if version >= passage::INTRODUCED {
            program.push_pull = PassageSet::sample(seed, &program);
        }
        program
    }
    /// Record the handle on the operating leaf once its parking side is
    /// known. A wallward leading leaf has to pass through the stack, so a
    /// projecting pull ordered for the room becomes a flush cup here.
    fn installed(mut self) -> Self {
        if sliding::follower(&self, 1) {
            self.handle = DoorHandle::Recessed;
        }
        self
    }
    fn sample_faces(&mut self, seed: u64, pattern: u64, version: u32) {
        self.vision_light = VisionLight::sample(pattern, self.panel);
        self.louver_stock = DoorLouver::sample(pattern, self.panel, version);
        self.veneer = DoorVeneer::sample(seed, self);
        self.kick_plate = KickPlateStock::sample(seed, self);
        self.panel_stock = PanelStock::sample(pattern, self, version);
    }
    pub fn validate(&self) -> bool {
        [
            self.opening,
            self.rotor_phase,
            self.handedness,
            self.swing_side,
            self.thickness,
            self.stile,
            self.handle_height,
        ]
        .into_iter()
        .all(f32::is_finite)
            && (0.0..=1.).contains(&self.opening)
            && self.handedness.abs() == 1.
            && self.swing_side.abs() == 1.
            && (0.025..=0.065).contains(&self.thickness)
            && (0.03..=0.12).contains(&self.stile)
            && (0.85..=1.2).contains(&self.handle_height)
            && (self.finish_variant as usize) < super::super::materials::variants::COUNT
            && self
                .louver_stock
                .is_none_or(|l| self.panel == DoorPanel::Louvered && l.valid())
            && self.veneer.is_none_or(|v| v.valid(self))
            && self.kick_plate.is_none_or(|k| k.valid(self))
            && self.push_pull.is_none_or(|s| s.valid(self))
            && self
                .panel_stock
                .is_none_or(|s| self.panel == DoorPanel::Recessed && s.valid())
            && self.sliding_grip_clearance_m.is_none_or(|clearance| {
                matches!(
                    self.mechanism,
                    DoorMechanism::Sliding | DoorMechanism::Telescoping
                ) && (0.01..=0.07).contains(&clearance)
            })
            && self
                .vision_light
                .is_none_or(|v| self.panel == DoorPanel::VisionLite && v.valid())
            && self.swing_hanging.is_none_or(|h| {
                matches!(
                    self.mechanism,
                    DoorMechanism::Hinged | DoorMechanism::Paired
                ) && h.valid()
            })
    }
}
impl DoorInstallation {
    pub fn transform(&self) -> Transform {
        let tf =
            Transform::from_translation(self.center).with_rotation(Quat::from_rotation_y(self.yaw));
        match self.program.swing_hanging {
            Some(h) => tf.with_translation(tf.transform_point(Vec3::Z * h.lining_offset_m)),
            None => tf,
        }
    }
    pub fn build(&self, a: &mut Assembly, frame: bool) {
        self.build_for(a, frame, bevy_zeroverse_capture::GENERATOR_VERSION);
    }

    pub(crate) fn build_for(&self, a: &mut Assembly, frame: bool, version: u32) {
        construction::build(self, a, frame, version);
    }
    pub(crate) fn leaves(&self) -> Vec<Leaf> {
        let p = &self.program;
        if let Some(hanging) = p.swing_hanging {
            return (0..hanging.leaf_count(p))
                .map(|i| hanging.fit(self, i).leaf(self))
                .collect();
        }
        let width = self.width - LEAF_WIDTH_ALLOWANCE;
        let height = if matches!(
            p.mechanism,
            DoorMechanism::Sliding | DoorMechanism::Telescoping
        ) {
            // The head of an overlay leaf laps the frame. An inset leaf fits below it.
            self.height
        } else {
            self.height - LEAF_HEIGHT_ALLOWANCE
        };
        let mut leaves = Vec::with_capacity(4);
        let mut leaf = |center: Vec3, rotation: Quat, w: f32| {
            let tf = self.transform();
            leaves.push(Leaf {
                transform: Transform::from_translation(tf.transform_point(center))
                    .with_rotation(tf.rotation * rotation),
                size: Vec3::new(w, height, p.thickness),
            });
        };
        match p.mechanism {
            DoorMechanism::Hinged | DoorMechanism::Paired => {
                let count = if p.mechanism == DoorMechanism::Paired {
                    2
                } else {
                    1
                };
                let w = width / count as f32;
                for i in 0..count {
                    let side = if count == 1 {
                        p.handedness
                    } else if i == 0 {
                        -1.
                    } else {
                        1.
                    };
                    let rotation =
                        Quat::from_rotation_y(side * p.swing_side * p.opening * FRAC_PI_2);
                    // Pivot on the opening face; the heel cannot enter the wall.
                    let hinge = Vec3::new(
                        side * width * 0.5,
                        height * 0.5 + FLOOR_GAP,
                        p.swing_side * (self.wall_depth * 0.5 + p.thickness * 0.5 + 0.008),
                    );
                    leaf(
                        hinge + rotation * Vec3::new(-side * w * 0.5, 0., 0.),
                        rotation,
                        w - 0.004,
                    );
                }
            }
            DoorMechanism::Sliding | DoorMechanism::Telescoping => {
                for lane in sliding::lanes(self) {
                    leaf(
                        Vec3::new(
                            lane.x_at(p.opening),
                            height * 0.5 + FLOOR_GAP,
                            p.swing_side * lane.depth,
                        ),
                        Quat::IDENTITY,
                        lane.leaf_width,
                    );
                }
            }
            DoorMechanism::Revolving => {
                let r = width * 0.5 - 0.04;
                for i in 0..4 {
                    let rotation = Quat::from_rotation_y(p.rotor_phase + i as f32 * FRAC_PI_2);
                    leaf(
                        rotation * Vec3::X * ((r + ROTOR_HEEL_RADIUS_M) * 0.5)
                            + Vec3::Y * (height * 0.5 + FLOOR_GAP),
                        rotation,
                        r - ROTOR_HEEL_RADIUS_M,
                    );
                }
            }
        }
        leaves
    }
    /// Conservative static collision volumes, split along the leaf to avoid one
    /// huge diagonal AABB blocking an otherwise usable passage. No mesh build.
    pub fn obstacles(&self) -> Vec<(Vec3, Vec3)> {
        self.obstacles_for(bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    pub(crate) fn obstacles_for(&self, generator_version: u32) -> Vec<(Vec3, Vec3)> {
        // The 0.76 archives used leaf, track and rotor reserves. Separate jamb
        // and head reserves were introduced after its last generator (327).
        let mut result = Vec::with_capacity(20);
        let tf = self.transform();
        if generator_version > 327 {
            let frame_axes = Mat3::from_quat(tf.rotation).abs();
            let stop = self
                .program
                .swing_hanging
                .map_or(0., |h| h.stop_projection_m);
            result.extend(
                self.frame_members(generator_version)
                    .map(|(center, size, _)| {
                        // Enclose the fixed lining and its stop on the opening side. Keep
                        // each jamb separate so an open door retains its clear passage.
                        let inward = if center.x == 0. {
                            Vec3::NEG_Y
                        } else {
                            -center.x.signum() * Vec3::X
                        };
                        let center = tf.transform_point(center + inward * (stop * 0.5));
                        let extent = frame_axes * ((size + inward.abs() * stop) * 0.5);
                        (center - extent, center + extent)
                    }),
            );
        }
        for leaf in self.leaves() {
            let section = Vec3::new(leaf.size.x / 4., leaf.size.y, leaf.size.z);
            let extent = Mat3::from_quat(leaf.transform.rotation).abs()
                * (section * 0.5 + Vec3::splat(0.085));
            for i in 0..4 {
                let center = leaf
                    .transform
                    .transform_point(Vec3::X * leaf.size.x * ((i as f32 + 0.5) / 4. - 0.5));
                result.push((center - extent, center + extent));
            }
        }
        if let Some(track) = sliding::Track::for_program(&self.program) {
            result.push(track.overhead_bounds(self));
        } else if self.program.mechanism == DoorMechanism::Revolving {
            // No dynamic door-opening controller: reserve the rotor drum for
            // walking/camera paths, rather than send a person through a blade.
            result.push(
                Leaf {
                    transform: Transform::from_translation(
                        tf.transform_point(Vec3::Y * self.height * 0.5),
                    )
                    .with_rotation(tf.rotation),
                    size: Vec3::new(self.width, self.height, self.width),
                }
                .bounds(0.025),
            );
        }
        result
    }
    pub fn reservation(&self) -> (Vec3, Vec3) {
        let depth = if self.program.mechanism == DoorMechanism::Revolving {
            self.width * 0.5 + 0.30
        } else {
            self.width.min(1.7) + 0.25
        };
        let span = if matches!(
            self.program.mechanism,
            DoorMechanism::Sliding | DoorMechanism::Telescoping
        ) {
            sliding::parking_span(self)
        } else {
            let half = self.width * 0.5 + 0.15;
            Vec2::new(-half, half)
        };
        let tf = self.transform();
        Leaf {
            transform: tf.with_translation(tf.transform_point(Vec3::X * ((span.x + span.y) * 0.5))),
            size: Vec3::new(span.y - span.x, 0., 2. * depth),
        }
        .bounds(0.)
    }
}
impl IndoorManifest {
    pub fn validate_doors(&self) -> Result<(), String> {
        if let Some(d) = &self.entry_door {
            if d.id != 0
                || !d.center.is_finite()
                || !d.yaw.is_finite()
                || d.yaw != 0.
                || d.center.y != 0.
                || (d.center.x - self.door_x).abs() > 1e-5
                || (d.center.z - self.room_size.z * 0.5).abs() > 1e-5
                || !(0.9..=3.0).contains(&d.width)
                || !(2.0..=2.6).contains(&d.height)
                || !(0.1..=0.3).contains(&d.wall_depth)
                || !d.program.validate()
                || d.center.x.abs() + d.width * 0.5 > self.room_size.x * 0.5 - 0.15
            {
                return Err("invalid entry door construction".into());
            }
        }
        if self.program.as_ref().is_some_and(|p| {
            p.partitions.iter().any(|wall| {
                wall.door.as_ref().is_some_and(|d| {
                    !d.validate() || wall.arch_rise > 0. || d.mechanism == DoorMechanism::Revolving
                })
            })
        }) {
            return Err("invalid partition door construction".into());
        }
        Ok(())
    }
    pub fn door_installations(&self) -> Vec<DoorInstallation> {
        self.entry_door
            .iter()
            .cloned()
            .chain(
                self.program
                    .iter()
                    .flat_map(|p| p.partitions.iter().enumerate())
                    .filter_map(|(i, p)| {
                        p.door.as_ref().map(|door| DoorInstallation {
                            id: i + 1,
                            center: p.position(p.door_center, 0.),
                            yaw: if p.axis == 0 { -FRAC_PI_2 } else { 0. },
                            width: p.door_width,
                            height: p.door_height,
                            wall_depth: p.thickness,
                            program: door.clone(),
                        })
                    }),
            )
            .collect()
    }
    pub fn entry_width(&self) -> f32 {
        self.entry_door.as_ref().map_or(1.1, |d| d.width)
    }
    pub fn entry_height(&self) -> f32 {
        self.entry_door.as_ref().map_or(2.27, |d| d.height)
    }
    pub fn entry_approach(&self) -> (Vec3, Vec3) {
        let half = self.entry_width() * 0.5 + 0.15;
        let depth = self.entry_door.as_ref().map_or(1.45, |d| {
            if d.program.mechanism == DoorMechanism::Revolving {
                d.width * 0.5 + 0.30
            } else {
                ENTRY_APPROACH_DEPTH_M
            }
        });
        (
            Vec3::new(self.door_x - half, 0., self.room_size.z * 0.5 - depth),
            Vec3::new(self.door_x + half, 0., self.room_size.z * 0.5 + depth),
        )
    }
    pub fn entry_approach_overlaps(&self, lo: Vec3, hi: Vec3) -> bool {
        let (a, b) = self.entry_approach();
        if lo.x < b.x && hi.x > a.x && lo.z < b.z && hi.z > a.z {
            return true;
        }
        // Sliding travel is on the neighboring side. Reserving it across both
        // rooms removed valid primary-room furniture along an unrelated wall.
        self.entry_door.as_ref().is_some_and(|d| {
            let (a, b) = d.reservation();
            let a = a.with_z(a.z.max(d.center.z));
            lo.x < b.x && hi.x > a.x && lo.z < b.z && hi.z > a.z
        })
    }
}
/// Opening between jamb centrelines. Allow broad apertures for paired leaves
/// and sliding panels while keeping ordinary passages near stock door widths.
pub(crate) fn partition_width(r: &mut impl Rng) -> f32 {
    super::super::domain::metric_quantiles(r, [0.925, 0.95, 1.035, 1.48, 1.57])
}

pub(crate) fn passage_height(r: &mut impl Rng) -> f32 {
    super::super::domain::metric_quantiles(r, [2.065, 2.095, 2.16, 2.31, 2.36])
}

pub(crate) fn sample_entry(scene: &mut IndoorManifest) -> Result<(), String> {
    let mut r = stream(scene.seed, 9210);
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let lobby = matches!(
        scene.layout,
        IndoorLayout::ElevatorLanding
            | IndoorLayout::Reception
            | IndoorLayout::Showroom
            | IndoorLayout::Gallery
            | IndoorLayout::PublicSuite
    );
    let mechanism = if scene.layout == IndoorLayout::LockerRoom {
        match r.random_range(0..100) {
            0..=76 => DoorMechanism::Hinged,
            77..=90 => DoorMechanism::Sliding,
            _ => DoorMechanism::Paired,
        }
    } else if lobby && r.random_bool(0.16) {
        DoorMechanism::Revolving
    } else {
        DoorMechanism::ALL[r.random_range(0..4)]
    };
    let mut width = match mechanism {
        DoorMechanism::Revolving => r.random_range(2.35..2.80),
        DoorMechanism::Paired => r.random_range(1.55..2.20),
        DoorMechanism::Hinged => {
            super::super::domain::metric_quantiles(&mut r, [0.915, 0.945, 1.015, 1.20, 1.255])
        }
        _ => r.random_range(0.96..1.35),
    };
    let mut program = DoorProgram::sample_at(scene.seed, mechanism, scene.generator_version);
    if scene.layout == IndoorLayout::LockerRoom
        && matches!(program.panel, DoorPanel::Glazed | DoorPanel::VisionLite)
    {
        program.panel = if r.random_bool(0.6) {
            DoorPanel::Flush
        } else {
            DoorPanel::Recessed
        };
        program.sample_faces(scene.seed, scene.seed, scene.generator_version);
    }
    if scene.layout == IndoorLayout::LockerRoom && r.random_bool(0.72) {
        program.opening = 0.;
    }
    // The exterior face is the neighboring volume. This keeps entry hardware
    // away from nearby ceiling details and primary-room circulation.
    program.swing_side = 1.;
    let spans_for = |p: &DoorProgram, width: f32| {
        let sliding = matches!(
            p.mechanism,
            DoorMechanism::Sliding | DoorMechanism::Telescoping
        );
        let margin = width * 0.5 + 0.65;
        let lo = -scene.room_size.x * 0.5
            + margin
            + if sliding && p.handedness < 0. {
                width
            } else {
                0.
            };
        let hi = scene.room_size.x * 0.5
            - margin
            - if sliding && p.handedness > 0. {
                width
            } else {
                0.
            };
        let (lo, hi) = if scene.layout == IndoorLayout::Hallway {
            let hall = &scene.program.as_ref().unwrap().zones[0];
            // The shared-wall entry must lead into the passage. Its sliding
            // track also needs real parking space between the adjoining jambs.
            (
                lo.max(
                    hall.min.x
                        + margin
                        + if sliding && p.handedness < 0. {
                            width
                        } else {
                            0.
                        },
                ),
                hi.min(
                    hall.max.x
                        - margin
                        - if sliding && p.handedness > 0. {
                            width
                        } else {
                            0.
                        },
                ),
            )
        } else {
            (lo, hi)
        };
        let mut spans = if hi - lo > 0.02 {
            vec![(lo, hi)]
        } else {
            vec![]
        };
        if let Some(walls) = &scene.program {
            for wall in walls
                .partitions
                .iter()
                .filter(|p| p.axis == 0 && p.end >= scene.room_size.z * 0.5 - 0.1)
            {
                let pad = width * 0.5 + wall.thickness * 0.5 + 0.20;
                spans = spans
                    .into_iter()
                    .flat_map(|(lo, hi)| {
                        let a = wall.coordinate - pad;
                        let b = wall.coordinate + pad;
                        if hi <= a || lo >= b {
                            vec![(lo, hi)]
                        } else {
                            [(lo, hi.min(a)), (lo.max(b), hi)]
                                .into_iter()
                                .filter(|(a, b)| b - a > 0.02)
                                .collect()
                        }
                    })
                    .collect();
            }
        }
        spans
    };
    let mut spans = spans_for(&program, width);
    if spans.is_empty() {
        program =
            DoorProgram::sample_at(scene.seed, DoorMechanism::Hinged, scene.generator_version);
        program.swing_side = 1.;
        width = r.random_range(0.96..1.15);
        spans = spans_for(&program, width);
    }
    scene.door_x = sample_entry_center(&spans, &mut r)
        .ok_or_else(|| "rear partitions leave no valid entrance interval".to_owned())?;
    let wall_depth = entry_lining(&mut program);
    scene.entry_door = Some(DoorInstallation {
        id: 0,
        center: Vec3::new(scene.door_x, 0., scene.room_size.z * 0.5),
        yaw: 0.,
        width,
        height: (if program.mechanism == DoorMechanism::Hinged {
            passage_height(&mut r)
        } else {
            r.random_range(2.10_f32..2.34)
        })
        .min(scene.room_size.y - 0.25),
        wall_depth,
        program: program.installed(),
    });
    Ok(())
}

/// Sample uniformly per metre of feasible wall, including shorter runs either
/// side of a partition. The intervals have already paid for jambs and parking.
fn sample_entry_center(spans: &[(f32, f32)], rng: &mut impl Rng) -> Option<f32> {
    let (&(last_lo, last_hi), preceding) = spans.split_last()?;
    if preceding.is_empty() {
        return Some(rng.random_range(last_lo..last_hi));
    }
    let total: f32 = spans.iter().map(|(lo, hi)| hi - lo).sum();
    let mut offset = rng.random_range(0.0..total);
    for &(lo, hi) in preceding {
        let width = hi - lo;
        if offset < width {
            return Some(lo + offset);
        }
        offset -= width;
    }
    Some((last_lo + offset).min(last_hi))
}

fn entry_lining(p: &mut DoorProgram) -> f32 {
    if let Some(h) = &mut p.swing_hanging {
        let depth = super::super::envelope::construction::SHARED_WALL_THICKNESS_M;
        h.lining_offset_m = depth * 0.5;
        depth
    } else {
        0.20
    }
}
pub(crate) fn sample_partitions(scene: &mut IndoorManifest) {
    let Some(program) = &mut scene.program else {
        return;
    };
    let order = (scene.generator_version >= series::INTRODUCED && !program.partitions.is_empty())
        .then(|| series::Order::sample(scene.seed));
    let teaching_divider = program.has_teaching_suite_divider(scene.layout);
    let paired_entrances = program.two_door_divider();
    for (i, p) in program.partitions.iter_mut().enumerate() {
        if p.access != super::super::program::PartitionAccess::Doorway {
            continue;
        }
        let mut r = stream(scene.seed, 9220 + i as u64);
        let hall_normal = (scene.layout
            == crate::scene::procedural_indoor::layout::IndoorLayout::Hallway)
            .then(|| super::super::program::hallway::front_normal(&program.zones[0], p))
            .flatten();
        if p.arch_rise > 0.
            || (r.random_bool(0.12)
                && hall_normal.is_none()
                && !teaching_divider
                && !paired_entrances)
        {
            continue;
        }
        let available = [
            p.door_center - p.door_width * 0.5 - p.start,
            p.end - p.door_center - p.door_width * 0.5,
        ];
        let proposed = if teaching_divider && r.random_bool(0.74) {
            DoorMechanism::Hinged
        } else {
            DoorMechanism::ALL[r.random_range(0..4)]
        };
        let slides = matches!(
            proposed,
            DoorMechanism::Sliding | DoorMechanism::Telescoping
        );
        let mechanism = if slides && available[0].max(available[1]) >= p.door_width + 0.15 {
            proposed
        } else if p.door_width >= 1.30 {
            DoorMechanism::Paired
        } else {
            DoorMechanism::Hinged
        };
        let stock_seed = series::partition_seed(scene.seed, i, scene.generator_version);
        let mut door = DoorProgram::from_order(
            stock_seed,
            mechanism,
            scene.generator_version,
            order.as_ref(),
        );
        if matches!(
            mechanism,
            DoorMechanism::Sliding | DoorMechanism::Telescoping
        ) {
            door.handedness = if available[0] > available[1] { -1. } else { 1. };
        }
        if let Some(inward) = hall_normal {
            // The leaf and any sliding track belong to the side room.
            door.swing_side = if p.axis == 0 { inward } else { -inward };
        }
        p.door = Some(door.installed());
    }
}

/// Raised floors are authored before doors. Retain a collision-free static state
/// rather than let a wide swung leaf cut into a seating tier or raised landing.
pub(crate) fn fit_floor_states(scene: &mut IndoorManifest) {
    let fits = |d: &DoorInstallation| {
        d.leaves().iter().all(|leaf| {
            (0..=16).all(|i| {
                let p = leaf.transform.transform_point(Vec3::new(
                    leaf.size.x * (i as f32 / 16. - 0.5),
                    -leaf.size.y * 0.5,
                    0.,
                ));
                scene.floor_height(p.xz()) <= p.y + 0.001
            })
        })
    };
    let repairs: Vec<_> = scene
        .door_installations()
        .into_iter()
        .filter(|d| !fits(d))
        .map(|mut d| {
            if d.program.mechanism == DoorMechanism::Revolving {
                d.program.mechanism = DoorMechanism::Paired;
                d.program.swing_hanging = SwingHanging::sample(scene.seed, DoorMechanism::Paired);
                d.wall_depth = entry_lining(&mut d.program);
            }
            d.program.opening = 0.;
            d
        })
        .collect();
    for d in repairs {
        if d.id == 0 {
            scene.entry_door = Some(d);
        } else if let Some(p) = scene
            .program
            .as_mut()
            .and_then(|p| p.partitions.get_mut(d.id - 1))
        {
            p.door = Some(d.program);
        }
    }
}
