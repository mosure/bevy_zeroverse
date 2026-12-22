//! AnnyBody adults with support-aware poses and procedural garment shells.
pub mod activity;
mod anatomy;
pub mod appearance;
pub(crate) mod body;
mod clearance;
pub mod complexion;
pub mod expression;
pub(crate) use clearance::supported_prop_clear;
pub(super) use clearance::{drawn_feet_clear_chair, near_furniture};
pub mod contact;
pub mod exercise;
pub mod eyes;
pub mod eyewear;
mod face;
pub mod finishes;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod floor_clearance_tests;
pub mod footwear;
pub mod form;
pub mod garments;
pub mod grooming;
pub mod hair;
pub mod morphology;
pub mod oral;
mod population;
pub mod poses;
mod rig;
mod sight;
mod workstation;
pub(super) use workstation::SeatPoses;
pub(super) mod vertices;
const STANDING_VIEW_VERSION: u32 = 551;
pub(super) use population::arms::settle_task_poses;
pub(super) use population::circulation::orient_pedestrians;
pub(super) use population::conversation::orient_conversations;
pub(super) use population::desk::rim::EdgeReaches;
pub use population::{populate, RoomAttendance};
use std::{
    collections::BTreeMap,
    f32::consts::{PI, TAU},
};

use bevy::{camera::primitives::Aabb, prelude::*};
use rand::Rng;
use serde::{Deserialize, Serialize};

use super::{
    geometry::Geometry,
    layout::{stream, IndoorManifest, ObjectKind, PlacementStructure},
    materials::IndoorMaterials,
};
use crate::{
    annotation::{
        obb::{ObbClass, ObbTracked},
        pose::HumanPose,
    },
    ovoxel::OvoxelTracked,
    render::semantic::SemanticLabel,
};

pub const HUMAN_BONE_NAMES: [&str; 21] = [
    "pelvis",
    "waist",
    "chest",
    "neck",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "left_hand",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "right_hand",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_toe",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_toe",
];
pub const HUMAN_BONE_PARENTS: [i64; 21] = [
    -1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HumanPoseKind {
    SeatedWorking,
    SeatedListening,
    SeatedTalking,
    StandingRelaxed,
    StandingPresenting,
    StandingConversation,
    StandingReading,
    StandingWalking,
    StandingPreparing,
    Cycling,
    StandingStretching,
    CourtPractice,
    TreadmillWalking,
}
impl HumanPoseKind {
    pub fn seated(self) -> bool {
        matches!(
            self,
            Self::SeatedWorking | Self::SeatedListening | Self::SeatedTalking | Self::Cycling
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HumanOutfit {
    Shirt,
    Knitwear,
    Blazer,
    Tee,
    Polo,
    Cardigan,
}
impl HumanOutfit {
    pub(super) fn open_front(self) -> bool {
        matches!(self, Self::Blazer | Self::Cardigan)
    }
    pub(super) fn collared(self) -> bool {
        matches!(self, Self::Shirt | Self::Blazer | Self::Polo)
    }
    pub(super) fn buttoned(self) -> bool {
        self.collared() || self == Self::Cardigan
    }
    pub(crate) fn knitted(self) -> bool {
        matches!(
            self,
            Self::Knitwear | Self::Cardigan | Self::Tee | Self::Polo
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndoorHuman {
    pub id: usize,
    pub seed: u64,
    pub position: Vec3,
    pub yaw: f32,
    /// Nominal standing stature, metres; independent of seated pose height.
    pub stature: f32,
    pub build: f32,
    pub shoulder_width: f32,
    #[serde(default)]
    pub head_yaw: f32,
    pub pose: HumanPoseKind,
    #[serde(default)]
    pub pose_program: Option<poses::PoseProgram>,
    #[serde(default)]
    pub appearance: Option<appearance::Appearance>,
    /// Optional static tabletop support, in person-local metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktop_contact: Option<contact::WorktopContact>,
    /// Installed preparation counter attended by this static standing person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workstation: Option<usize>,
    /// Supporting chair or waiting bank. A shared bank also records its
    /// zero-based physical place in the pose program.
    pub chair: Option<usize>,
    pub neighbor: bool,
    pub outfit: HumanOutfit,
    pub skin_tone: u8,
    pub top_color: u8,
    pub trouser_color: u8,
    pub hair_color: u8,
    pub hairstyle: u8,
    pub shoe_color: u8,
    pub glasses: bool,
    /// Skeleton joint centres in person-local coordinates, in HUMAN_BONE_NAMES order.
    pub joints: Vec<Vec3>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl IndoorHuman {
    /// Change the cut while retaining the wearer. Rebuild style-specific guides
    /// from the person's seed and include the new silhouette in placement bounds.
    pub fn set_hairstyle(&mut self, style: hair::HairStyle) {
        self.hairstyle = style as u8;
        if let Some(a) = &mut self.appearance {
            a.hair_program = hair::HairProgram::sample(self.seed);
            a.hair_program.fit_style(self.seed, style);
        }
        update_bounds(self);
    }

    pub fn exercise_support(&self) -> Option<&exercise::ExerciseSupport> {
        self.pose_program.as_ref()?.exercise.as_ref()
    }
    pub fn waiting_seat(&self) -> Option<poses::WaitingSeat> {
        self.pose_program.as_ref()?.waiting_seat
    }

    /// A desk can support a resting forearm and a compact reply, but does
    /// not create a shared conversation or a gaze target across a monitor.
    pub(crate) fn elbow_gestures(&self, scene: &IndoorManifest) -> bool {
        self.conversation_support(scene).is_some()
            || (scene.generator_version >= population::desk::VERSION
                && self.pose.seated()
                && self.exercise_support().is_none()
                && self
                    .chair
                    .and_then(|id| scene.objects.get(id)?.interaction_target)
                    .and_then(|id| scene.objects.get(id))
                    .is_some_and(|o| o.kind == ObjectKind::Desk))
    }

    pub(super) fn meeting_table<'a>(
        &self,
        scene: &'a IndoorManifest,
    ) -> Option<&'a super::layout::IndoorObject> {
        self.conversation_support(scene)
            .filter(|o| o.kind == ObjectKind::Table)
    }

    /// A low table or a shared sofa supports conversation without supporting
    /// a meal or a keyboard. Keep the latter uses specific to working height.
    fn conversation_support<'a>(
        &self,
        scene: &'a IndoorManifest,
    ) -> Option<&'a super::layout::IndoorObject> {
        if scene.generator_version < poses::table::VERSION
            || !self.pose.seated()
            || self.exercise_support().is_some()
        {
            return None;
        }
        let seat = scene.objects.get(self.chair?)?;
        let casual = scene.generator_version >= super::program::SOCIAL_SPACE_VERSION;
        if casual && seat.kind == ObjectKind::Sofa {
            return Some(seat);
        }
        let table = scene.objects.get(seat.interaction_target?)?;
        (table.kind == ObjectKind::Table || (casual && table.kind == ObjectKind::CoffeeTable))
            .then_some(table)
    }

    pub(crate) fn fitted_pan_height(&self) -> Option<f32> {
        let pose = self.pose_program.as_ref()?;
        pose.chair_seat_height_m
            .or_else(|| pose.waiting_seat.map(|s| s.seat_height_m))
    }

    pub(crate) fn foot_support_height(&self) -> f32 {
        if let Some(support) = self.exercise_support() {
            let [a, b] = support.sole_heights();
            return a.min(b);
        }
        self.pose_program
            .as_ref()
            .and_then(|p| p.stool_support)
            .filter(|s| self.pose.seated() && s.uses_rail(self.stature))
            .map_or(0., |s| s.rail_top_m)
    }

    pub(crate) fn arm_lengths(&self) -> [f32; 2] {
        self.pose_program
            .as_ref()
            .map(|p| p.limb_proportions)
            .unwrap_or_default()
            .arm_lengths(self.stature / 1.75)
    }
    /// Haircuts with visible skin through the crown have their own
    /// density chart. The edge of a full groom uses the face atlas.
    pub(crate) fn has_forehead_roots(&self) -> bool {
        self.face_pigment().is_some()
            && self.appearance.as_ref().is_some_and(|a| {
                a.hair_program.root_fade_m.is_some() && a.hair_program.scalp_cut.is_some()
            })
            && self.hairstyle != hair::HairStyle::Bald as u8
            && self.hairstyle != hair::HairStyle::Buzz as u8
            && self.worn_clipper().is_none()
            && self.worn_scalp_coverage().is_none()
    }

    pub(super) fn has_parted_crown(&self) -> bool {
        self.portrait_detail().is_some()
            && self.worn_scalp_coverage().is_none()
            && self.appearance.as_ref().is_some_and(|a| {
                hair::HairStyle::from_id(self.hairstyle)
                    .is_some_and(|style| a.hair_program.has_parting(style))
            })
    }

    /// A clipper taper already shades the hairline on the hair itself.
    /// A part above that taper exposes skin between the two banks of hair.
    pub(crate) fn has_root_chart(&self) -> bool {
        self.has_forehead_roots()
            || (self.worn_clipper().is_some()
                && self.has_parted_crown()
                && self.face_pigment().is_some())
    }
    pub(crate) fn coiled_fibre_style(&self) -> Option<hair::HairStyle> {
        let style = hair::HairStyle::from_id(self.hairstyle)?;
        match style {
            hair::HairStyle::TightCurls | hair::HairStyle::Afro => Some(style),
            hair::HairStyle::Locs if self.appearance.as_ref()?.hair_program.loc_relief > 0. => {
                Some(style)
            }
            _ => None,
        }
    }
    pub(crate) fn worn_curl_groups(&self) -> Option<hair::CoilGroups> {
        let cut = self.appearance.as_ref()?.hair_program.coil_groups?;
        matches!(
            self.coiled_fibre_style()?,
            hair::HairStyle::Afro | hair::HairStyle::TightCurls
        )
        .then_some(cut)
    }
    pub(crate) fn worn_scalp_coverage(&self) -> Option<hair::ScalpCoverage> {
        self.appearance
            .as_ref()?
            .hair_program
            .worn_coverage(hair::HairStyle::from_id(self.hairstyle)?)
    }
    pub(crate) fn worn_clipper(&self) -> Option<hair::ClipperTaper> {
        self.appearance
            .as_ref()?
            .hair_program
            .worn_clipper(hair::HairStyle::from_id(self.hairstyle)?)
    }
    pub(crate) fn uses_knit(&self, surface: HumanSurface) -> bool {
        if surface == HumanSurface::Socks {
            return true;
        }
        if surface == HumanSurface::Trousers {
            return self
                .appearance
                .as_ref()
                .and_then(|a| a.garment.legwear)
                .is_some_and(|w| w.cut.knitted());
        }
        // On a closed top the Shirt batch carries the collar, bindings
        // and contrast panels, even when there are no large panels.
        self.outfit.knitted()
            && (matches!(surface, HumanSurface::Top | HumanSurface::Seam)
                || surface == HumanSurface::Shirt && !self.outfit.open_front())
    }
    pub(crate) fn wears_knit(&self) -> bool {
        self.outfit.knitted()
            || self
                .appearance
                .as_ref()
                .and_then(|a| a.garment.legwear)
                .is_some_and(|w| w.cut.knitted() || w.socks.is_some())
    }
    pub(crate) fn eye_optics(&self) -> Option<eyes::EyeOptics> {
        self.appearance.as_ref()?.face.optics
    }
    pub fn transform(&self) -> Transform {
        let root = Transform::from_translation(self.position)
            .with_rotation(Quat::from_rotation_y(self.yaw));
        match self.exercise_support() {
            Some(exercise::ExerciseSupport::Treadmill {
                center_m,
                pitch_radians,
                ..
            }) => root.mul_transform(
                Transform::from_translation(*center_m)
                    .with_rotation(Quat::from_rotation_x(*pitch_radians)),
            ),
            _ => root,
        }
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let tf = self.transform();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for x in [self.bounds_min.x, self.bounds_max.x] {
            for y in [self.bounds_min.y, self.bounds_max.y] {
                for z in [self.bounds_min.z, self.bounds_max.z] {
                    let p = tf.transform_point(Vec3::new(x, y, z));
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        (lo, hi)
    }
    pub fn material_color(&self, surface: HumanSurface) -> Color {
        if let Some((appearance, color)) = self
            .appearance
            .as_ref()
            .and_then(|a| a.color(surface).map(|c| (a, c)))
        {
            if surface == HumanSurface::Hair && self.hairstyle == hair::HairStyle::Buzz as u8 {
                if let (Some(cut), Some(skin)) = (
                    appearance.hair_program.scalp_cut,
                    appearance.color(HumanSurface::Skin),
                ) {
                    return skin
                        .to_linear()
                        .mix(&color.to_linear(), cut.buzz_coverage())
                        .into();
                }
            }
            return color;
        }
        let skin = [
            [0.91, 0.73, 0.60],
            [0.83, 0.61, 0.45],
            [0.73, 0.48, 0.31],
            [0.59, 0.36, 0.23],
            [0.46, 0.27, 0.17],
            [0.34, 0.18, 0.12],
            [0.76, 0.56, 0.43],
            [0.62, 0.43, 0.31],
        ][self.skin_tone as usize];
        let rgb = match surface {
            HumanSurface::Skin => skin,
            HumanSurface::Lip => [skin[0] * 0.79, skin[1] * 0.63, skin[2] * 0.66],
            HumanSurface::Top => [
                [0.18, 0.25, 0.34],
                [0.45, 0.54, 0.60],
                [0.73, 0.75, 0.70],
                [0.32, 0.37, 0.31],
                [0.48, 0.26, 0.23],
                [0.22, 0.21, 0.25],
                [0.60, 0.49, 0.37],
                [0.30, 0.41, 0.48],
                [0.64, 0.57, 0.56],
                [0.15, 0.29, 0.27],
                [0.51, 0.40, 0.51],
                [0.76, 0.72, 0.60],
            ][self.top_color as usize],
            HumanSurface::Trousers => [
                [0.12, 0.15, 0.20],
                [0.24, 0.26, 0.28],
                [0.41, 0.37, 0.29],
                [0.16, 0.18, 0.17],
                [0.32, 0.34, 0.36],
                [0.49, 0.46, 0.41],
                [0.20, 0.24, 0.31],
                [0.10, 0.10, 0.12],
            ][self.trouser_color as usize],
            HumanSurface::Hair | HumanSurface::Brow => [
                [0.075, 0.055, 0.038],
                [0.21, 0.12, 0.065],
                [0.41, 0.27, 0.12],
                [0.63, 0.52, 0.34],
                [0.34, 0.16, 0.09],
                [0.52, 0.51, 0.48],
            ][self.hair_color as usize],
            HumanSurface::Shoes => [[0.07, 0.065, 0.06], [0.23, 0.13, 0.07], [0.67, 0.65, 0.60]]
                [self.shoe_color as usize],
            HumanSurface::Shirt => [0.84, 0.85, 0.81],
            HumanSurface::Eye => [0.79, 0.77, 0.71],
            HumanSurface::Detail => [0.042, 0.037, 0.032],
            HumanSurface::Seam => [0.14, 0.14, 0.14],
            HumanSurface::Socks => [0.26, 0.27, 0.28],
            HumanSurface::Iris => [0.18, 0.12, 0.07],
            HumanSurface::Eyewear => [0.10, 0.075, 0.055],
            HumanSurface::Lens => [0.94, 0.98, 1.0],
            HumanSurface::FacialHair => [skin[0] * 0.65, skin[1] * 0.6, skin[2] * 0.6],
            HumanSurface::Sole | HumanSurface::ShoeDetail => [0.15, 0.14, 0.13],
        };
        Color::srgb(rgb[0], rgb[1], rgb[2])
    }
    pub(crate) fn solid_cloth(&self, surface: HumanSurface) -> bool {
        let Some(a) = &self.appearance else {
            return false;
        };
        if surface == HumanSurface::Shirt && self.outfit.open_front() {
            return a.garment.outer_front.is_some_and(|f| f.plain_underlayer);
        }
        let Some([upper, lower]) = a.layers.as_ref().and_then(|f| f.solid_dyes) else {
            return false;
        };
        match surface {
            HumanSurface::Trousers => lower,
            // Only the open-front undershirt above has its own dye policy.
            HumanSurface::Top | HumanSurface::Seam | HumanSurface::Shirt => upper,
            _ => false,
        }
    }
    pub(crate) fn portrait(&self) -> Option<appearance::PortraitFit> {
        self.appearance.as_ref()?.face.portrait
    }
    pub(crate) fn portrait_detail(&self) -> Option<appearance::PortraitDetail> {
        self.portrait()?.detail
    }
    pub(crate) fn face_pigment(&self) -> Option<complexion::FacePigment> {
        self.appearance.as_ref()?.face.complexion.as_ref()?.pigment
    }
    fn material_key(&self, surface: HumanSurface) -> (u64, MaterialVariant) {
        // A caller can dress two instances of one actor seed differently.
        // Eye and facial pigment charts are installed by instance ID. A worn
        // cut also selects its own fibre template and texture scale.
        let instance_specific = matches!(surface, HumanSurface::Eye | HumanSurface::FacialHair)
            || surface == HumanSurface::Lip
                && self.face_pigment().is_some_and(|p| p.lips.is_some())
            || surface == HumanSurface::Hair && self.appearance.is_some()
            || (matches!(surface, HumanSurface::Skin | HumanSurface::Brow)
                && self.face_pigment().is_some());
        let owner = if instance_specific
            || surface == HumanSurface::Detail && self.appearance.is_some()
            || matches!(
                surface,
                HumanSurface::Shoes | HumanSurface::Sole | HumanSurface::ShoeDetail
            ) && self.exercise_support().is_some()
            || matches!(surface, HumanSurface::Trousers | HumanSurface::Socks)
                && self
                    .appearance
                    .as_ref()
                    .is_some_and(|a| a.garment.legwear.is_some())
        {
            MaterialVariant::Instance(self.id)
        } else if let Some(a) = self.appearance.as_ref().filter(|_| {
            matches!(
                surface,
                HumanSurface::Top
                    | HumanSurface::Shirt
                    | HumanSurface::Seam
                    | HumanSurface::Trousers
            )
        }) {
            // Different cuts can now also have different dyes for a shared seed.
            // Identically dressed copies should still share the same material.
            let c = self.material_color(surface).to_srgba();
            let (scale, angle, roughness) = a.cloth_grain(surface);
            MaterialVariant::Cloth {
                outfit: self.outfit as u8,
                solid: self.solid_cloth(surface),
                dye: [c.red, c.green, c.blue].map(f32::to_bits),
                grain: [scale, angle, roughness].map(f32::to_bits),
                lustre: a.yarn_lustre(surface).map(f32::to_bits),
            }
        } else {
            MaterialVariant::Shared
        };
        if self.appearance.is_some() {
            return (self.seed, owner);
        }
        let key = match surface {
            HumanSurface::Skin | HumanSurface::Lip => self.skin_tone,
            HumanSurface::Top => self.top_color,
            HumanSurface::Trousers => self.trouser_color,
            HumanSurface::Hair | HumanSurface::Brow => self.hair_color,
            HumanSurface::Shoes => self.shoe_color,
            _ => 0,
        };
        (key as u64, owner)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MaterialVariant {
    Shared,
    Instance(usize),
    Cloth {
        outfit: u8,
        solid: bool,
        dye: [u32; 3],
        grain: [u32; 3],
        lustre: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HumanSurface {
    Skin,
    Lip,
    Top,
    Trousers,
    Hair,
    Shoes,
    Shirt,
    Eye,
    Detail,
    Seam,
    Iris,
    Brow,
    Eyewear,
    Lens,
    FacialHair,
    Sole,
    ShoeDetail,
    Socks,
}

impl HumanSurface {
    pub(crate) fn is_cloth(self) -> bool {
        matches!(
            self,
            Self::Top | Self::Trousers | Self::Shirt | Self::Seam | Self::Socks
        )
    }
}

#[derive(Default, Clone)]
pub struct HumanAssembly {
    /// Capture checks project these exact triangle ranges back into the camera.
    #[cfg(test)]
    pub(crate) collar_wings: Vec<(HumanSurface, std::ops::Range<usize>)>,
    skin_mapping: Option<complexion::SkinMapping>,
    /// Temporary source-triangle influences while fitting a moving actor.
    fitted_surfaces: Option<Box<activity::binding::FittedSurfaces>>,
    /// Optional playback binding for a fitted participant, constructed during motion preparation.
    #[doc(hidden)]
    pub activity_skin: Option<activity::SupportedSkin>,
    pub(crate) fast_clip: Option<activity::Clip>,
    pub(crate) facial_rig: Option<Box<activity::facial::Rig>>,
    /// Fitted knuckles only for actors whose procedural gestures can use them.
    pub(crate) hand_rig: Option<Box<[activity::digits::FittedHand; 2]>>,
    pub parts: BTreeMap<HumanSurface, Geometry>,
    pub local_joints: Vec<Vec3>,
    pub local_head_rotation: Quat,
    /// Farthest fitted hand surface point from each wrist, in metres.
    pub(crate) hand_radii: [f32; 2],
    /// Fitted sleeve contact, needed only when a seated arm gesture is shortened.
    tucked_forearms: std::sync::OnceLock<ForearmFit>,
    pub(crate) groom_binding: hair::GroomBinding,
    pub body_measurements: morphology::BodyMeasurements,
    /// Realized skin/clothing contact measurements, before world transformation.
    pub contacts: Vec<contact::ContactReport>,
}

#[derive(Clone, Copy, Debug)]
struct ForearmFit {
    tucked: [bool; 2],
    /// Dressed chest depth relative to the fitted pelvis, in the torso frame.
    front: f32,
    back: f32,
}

impl HumanAssembly {
    fn record_bindings(
        &mut self,
        surface: HumanSurface,
        start: usize,
        bindings: impl IntoIterator<Item = Option<activity::binding::Binding>>,
    ) {
        if let Some(fitted) = &mut self.fitted_surfaces {
            let part = fitted.entry(surface).or_default();
            debug_assert!(part.len() <= start);
            part.resize(start, None);
            part.extend(bindings);
        }
    }
    fn part(&mut self, surface: HumanSurface) -> &mut Geometry {
        self.parts.entry(surface).or_default()
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in self.parts.values().flat_map(|mesh| &mesh.positions) {
            let p = Vec3::from_array(*p);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo, hi)
    }
}

#[derive(Component, Debug)]
pub struct IndoorHumanInstance {
    pub id: usize,
    pub local_joints: Vec<Vec3>,
    pub local_head_rotation: Quat,
}
#[derive(Component, Debug)]
pub struct IndoorHumanSurface(pub HumanSurface);

/// Material variants are deduplicated across every person in this scene and
/// reuse the same generated cloth maps and the shared AnnyBody reference.
pub(crate) fn cloth_finish(
    person: &IndoorHuman,
    surface: HumanSurface,
) -> Option<(super::materials::Surface, usize)> {
    if !surface.is_cloth() || person.uses_knit(surface) {
        return None;
    }
    // The room's neutral cloth already has the woven normal and roughness
    // maps. Don't bake a variant solely to throw away its print. Older
    // solid undershirts keep the relief of the original variant.
    if person.solid_cloth(surface)
        && person
            .appearance
            .as_ref()
            .is_some_and(|a| a.layers.as_ref().is_some_and(|f| f.solid_dyes.is_some()))
    {
        return None;
    }
    let material = if surface == HumanSurface::Trousers {
        super::materials::Surface::FabricAlt
    } else {
        super::materials::Surface::Fabric
    };
    Some((
        material,
        super::materials::variants::slot(person.seed.wrapping_add(material as u64)),
    ))
}
pub(crate) fn person_material(
    person: &IndoorHuman,
    surface: HumanSurface,
    indoor_materials: &IndoorMaterials,
    materials: &impl super::preparation::AssetStore<StandardMaterial>,
) -> StandardMaterial {
    if surface == HumanSurface::Eye {
        if let (Some(optics), Some(image)) = (
            person.eye_optics(),
            indoor_materials.portraits.eyes.get(&person.id),
        ) {
            return StandardMaterial {
                base_color_texture: Some(image.clone()),
                perceptual_roughness: optics.tear_roughness.clamp(0.10, 0.28),
                reflectance: 0.39,
                ..default()
            };
        }
    }
    let cloth = surface.is_cloth();
    let clippered = surface == HumanSurface::Hair && person.worn_clipper().is_some();
    let mut material = if cloth {
        let mut mat = if person.uses_knit(surface) {
            materials.get(&indoor_materials.knit).unwrap().clone()
        } else if let Some(handle) =
            cloth_finish(person, surface).and_then(|key| indoor_materials.variants.get(&key))
        {
            let mut mat = materials.get(handle).unwrap().clone();
            mat.uv_transform *= bevy::math::Affine2::from_scale(Vec2::splat(2.));
            mat
        } else {
            materials.get(&indoor_materials.cloth).unwrap().clone()
        };
        mat.perceptual_roughness = 1.;
        mat
    } else if clippered {
        // A close-cut scalp has its own chart. The UVs, long-fibre normal
        // map and anisotropy of the shared straight-hair material do not fit.
        StandardMaterial::default()
    } else if surface == HumanSurface::Hair {
        let hair = if person.worn_curl_groups().is_some() {
            &indoor_materials.curl_groups
        } else if person.coiled_fibre_style().is_some() {
            &indoor_materials.coiled_hair
        } else {
            &indoor_materials.hair
        };
        materials.get(hair).unwrap().clone()
    } else if matches!(
        surface,
        HumanSurface::Skin | HumanSurface::Lip | HumanSurface::FacialHair
    ) {
        // Close-cropped facial hair follows the skin relief. Long scalp-fibre
        // maps on Anny's face UVs look like broad horizontal painted stripes.
        materials.get(&indoor_materials.skin).unwrap().clone()
    } else if surface == HumanSurface::Shoes {
        let leather = person
            .appearance
            .as_ref()
            .map_or(0.7, |a| a.footwear.leather);
        if leather >= 0.45 {
            materials
                .get(&indoor_materials.get(super::materials::Surface::Leather))
                .unwrap()
                .clone()
        } else {
            let mut m = materials.get(&indoor_materials.cloth).unwrap().clone();
            // Shoe UVs are metres, not Anny's normalized body atlas.
            m.uv_transform *= bevy::math::Affine2::from_scale(Vec2::splat(0.5));
            m
        }
    } else if surface == HumanSurface::ShoeDetail
        && person
            .appearance
            .as_ref()
            .is_some_and(|a| a.footwear.construction.is_some())
    {
        // Braided laces or apron stitching. These are dyed fibres, not outsole rubber.
        materials.get(&indoor_materials.cloth).unwrap().clone()
    } else if matches!(surface, HumanSurface::Sole | HumanSurface::ShoeDetail) {
        materials
            .get(&indoor_materials.get(super::materials::Surface::Rubber))
            .unwrap()
            .clone()
    } else {
        StandardMaterial::default()
    };
    material.base_color = person.material_color(surface);
    if cloth && person.solid_cloth(surface) {
        // A solid dye still inherits the yarn relief and roughness.
        material.base_color_texture = None;
    }
    if surface == HumanSurface::Lens {
        material.base_color = person
            .appearance
            .as_ref()
            .and_then(|a| a.face.eyewear)
            .map_or_else(
                || Color::srgba(0.94, 0.98, 1.0, 0.045),
                |frame| frame.lens_color(),
            );
        material.alpha_mode = AlphaMode::Blend;
        material.perceptual_roughness = 0.045;
        material.reflectance = 0.5;
        material.double_sided = true;
        material.cull_mode = None;
        return material;
    }
    if surface == HumanSurface::Brow {
        if let Some(maps) = indoor_materials.portraits.complexions.get(&person.id) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(maps.color.clone());
        }
        if let Some((appearance, density)) = person
            .appearance
            .as_ref()
            .filter(|a| a.face.portrait.is_some_and(|p| p.detail.is_some()))
            .zip(person.face_pigment().map(|p| p.brow_density))
        {
            // The skin between fibres contributes to the highlight too.
            let fraction = 0.25 + 0.42 * density;
            material.perceptual_roughness = appearance.skin_roughness.lerp(0.88, fraction);
            let skin = appearance
                .face
                .complexion
                .as_ref()
                .and_then(|c| c.reflectance);
            material.reflectance = skin.unwrap_or(0.42).lerp(0.21, fraction);
        } else {
            material.perceptual_roughness = 0.90;
            material.reflectance = 0.15;
        }
        return material;
    }
    material.perceptual_roughness = if cloth {
        1.0
    } else {
        match surface {
            HumanSurface::Skin | HumanSurface::Lip => 0.58,
            HumanSurface::Eye => 0.20,
            HumanSurface::Iris => 0.23,
            HumanSurface::Hair => 0.60,
            HumanSurface::FacialHair => 0.82,
            HumanSurface::Shoes => 0.52,
            _ => 0.78,
        }
    };
    material.double_sided = false;
    material.cull_mode = Some(bevy::render::render_resource::Face::Back);
    let skin_reflectance = || {
        person
            .appearance
            .as_ref()
            .and_then(|a| a.face.complexion.as_ref())
            .and_then(|c| c.reflectance)
            .unwrap_or(0.42)
    };
    if let Some(appearance) = &person.appearance {
        if cloth {
            // Preserve the spatial roughness map and only modulate it gently.
            let (_, angle, roughness) = appearance.cloth_grain(surface);
            material.perceptual_roughness = 0.72 + roughness * 0.25;
            material.uv_transform *= appearance.weave_uv_transform(surface);
            material.anisotropy_rotation -= angle;
            if let Some(lustre) = appearance.yarn_lustre(surface) {
                // The neutral weave also serves curtains and upholstered
                // furniture. Keep its thread maps but use garment optics.
                let (dull, bright) = if person.uses_knit(surface) {
                    (0.19_f32, 0.33)
                } else {
                    (0.22_f32, 0.39)
                };
                material.reflectance = dull.lerp(bright, lustre);
                material.perceptual_roughness =
                    (0.924 + 0.18 * (roughness - 0.5) - 0.068 * lustre).min(1.);
                material.anisotropy_strength *= 0.35 + 0.65 * lustre;
                material.clearcoat = 0.;
                material.metallic = 0.;
            } else if let Some(wear) = appearance.garment.legwear {
                if matches!(surface, HumanSurface::Trousers | HumanSurface::Socks) {
                    // Opaque dyed yarn. Keep the weave's roughness and normals;
                    // a close stretch knit can carry a softer, broader highlight.
                    let base = if surface == HumanSurface::Socks {
                        0.21
                    } else if wear.cut.knitted() {
                        0.30
                    } else {
                        0.25
                    };
                    material.reflectance = base + (1. - roughness) * 0.12;
                    material.clearcoat = 0.;
                    material.metallic = 0.;
                }
            }
        }
        if matches!(surface, HumanSurface::Skin | HumanSurface::Lip) {
            material.perceptual_roughness = appearance.skin_roughness;
            material.reflectance = skin_reflectance();
            if surface == HumanSurface::Lip {
                if let Some(c) = &appearance.face.complexion {
                    let moisture = if c.reflectance.is_some() { 0.31 } else { 0.44 };
                    material.perceptual_roughness =
                        appearance.skin_roughness * (0.98 - moisture * c.lip_moisture);
                }
            }
        }
        if let (HumanSurface::Detail, Some(finish)) = (surface, appearance.button_finish()) {
            material.perceptual_roughness = finish.roughness;
            material.metallic = if finish.material == garments::ButtonMaterial::Brass {
                0.88
            } else {
                0.
            };
        }
        if surface == HumanSurface::Eyewear {
            material.metallic = appearance.face.frame_metallic;
        }
        if surface == HumanSurface::Shoes {
            material.perceptual_roughness = 0.95 - appearance.footwear.leather * 0.15;
            if appearance.footwear.construction.is_some() && appearance.footwear.leather >= 0.45 {
                material.perceptual_roughness = 0.90 - 0.33 * appearance.footwear.leather;
            }
        }
        if surface == HumanSurface::ShoeDetail && appearance.footwear.construction.is_some() {
            material.perceptual_roughness = 0.88;
        }
    }
    if surface == HumanSurface::Hair {
        hair::finish_material(&mut material, person);
        if let Some(chart) = indoor_materials.portraits.scalps.get(&person.id) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(chart.clone());
            material.uv_transform = bevy::math::Affine2::IDENTITY;
            // Short fibres over visible scalp have a broader, less directional highlight.
            material.perceptual_roughness = material.perceptual_roughness.max(0.83);
            material.anisotropy_strength *= 0.30;
            if clippered {
                material.anisotropy_strength = 0.;
            }
        }
    }
    if surface == HumanSurface::Eyewear {
        material.perceptual_roughness = person
            .appearance
            .as_ref()
            .and_then(|a| a.face.eyewear)
            .map_or(0.27, |frame| frame.frame_roughness);
    }
    if surface == HumanSurface::FacialHair {
        material.perceptual_roughness = 0.88;
        material.reflectance = 0.22;
        material.anisotropy_strength = 0.0;
    }
    if matches!(
        surface,
        HumanSurface::Skin | HumanSurface::Lip | HumanSurface::FacialHair
    ) {
        if let Some(c) = person
            .appearance
            .as_ref()
            .and_then(|a| a.face.complexion.as_ref())
        {
            material.uv_transform = bevy::math::Affine2::from_scale_angle_translation(
                Vec2::splat(c.pore_repeat),
                0.,
                Vec2::from_array(c.pore_phase),
            );
        }
    }
    if surface == HumanSurface::Lip {
        if let (Some(maps), Some(appearance)) = (
            indoor_materials.portraits.mouths.get(&person.id),
            &person.appearance,
        ) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(maps.color.clone());
            material.metallic_roughness_texture = Some(maps.roughness.clone());
            material.perceptual_roughness = appearance.skin_roughness;
            if person.portrait_detail().is_some() {
                // The fitted chart contains absolute roughness so that the
                // recessed lining can diffuse the environment reflection.
                material.perceptual_roughness = 1.;
            }
            material.uv_transform = bevy::math::Affine2::IDENTITY;
        }
    }
    if surface == HumanSurface::Skin {
        if let Some(maps) = indoor_materials.portraits.complexions.get(&person.id) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(maps.color.clone());
            material.uv_transform = bevy::math::Affine2::IDENTITY;
            if person
                .appearance
                .as_ref()
                .and_then(|a| a.form?.profile)
                .is_some()
            {
                material.occlusion_texture = maps.occlusion.clone();
            }
            if let (Some(mask), Some(finish)) = (
                &indoor_materials.portraits.skin_film,
                person
                    .face_pigment()
                    .and_then(|p| p.finish)
                    .filter(|f| f.film_strength > 0.),
            ) {
                material.clearcoat = finish.film_strength;
                material.clearcoat_perceptual_roughness = finish.film_roughness;
                material.clearcoat_texture = Some(mask.clone());
                material.clearcoat_normal_texture = material.normal_map_texture.clone();
            }
        }
    }
    if surface == HumanSurface::FacialHair {
        if let Some(maps) = indoor_materials.portraits.stubble.get(&person.id) {
            material.base_color = Color::WHITE;
            material.base_color_texture = Some(maps.color.clone());
            material.uv_transform = bevy::math::Affine2::IDENTITY;
            if let Some(map) = &maps.roughness {
                material.metallic_roughness_texture = Some(map.clone());
                material.perceptual_roughness = 1.;
                material.reflectance = skin_reflectance();
            } else if let Some(a) = &person.appearance {
                material.perceptual_roughness =
                    a.skin_roughness + (0.84 - a.skin_roughness) * a.face.stubble;
            }
        }
    }
    if matches!(
        surface,
        HumanSurface::Shoes | HumanSurface::Sole | HumanSurface::ShoeDetail
    ) {
        material.metallic = 0.;
        material.clearcoat = 0.;
        material.reflectance = 0.35;
    }
    material
}

pub fn spawn_people(
    scene: &IndoorManifest,
    parent: Entity,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    indoor_materials: &IndoorMaterials,
) {
    let mut bank = BTreeMap::new();
    let mut reuse = vertices::VertexReuse::default();
    for person in &scene.humans {
        let assembly = build_human(person);
        let (lo, hi) = assembly.bounds();
        let root = commands
            .spawn((
                Name::new(format!("person_{}", person.id)),
                person.transform(),
                Visibility::default(),
                ChildOf(parent),
                IndoorHumanInstance {
                    id: person.id,
                    local_joints: assembly.local_joints.clone(),
                    local_head_rotation: assembly.local_head_rotation,
                },
                ObbTracked,
                ObbClass("person".into()),
                SemanticLabel::Person,
                Aabb::from_min_max(lo, hi),
            ))
            .id();
        for (surface, geometry) in assembly.parts {
            if geometry.indices.is_empty() {
                continue;
            }
            let handle = bank
                .entry((surface, person.material_key(surface)))
                .or_insert_with(|| {
                    let material = person_material(person, surface, indoor_materials, materials);
                    materials.add(material)
                })
                .clone();
            let mut mesh = geometry.into_mesh();
            reuse.compact(surface, &mut mesh, None);
            let mut entity = commands.spawn((
                Name::new(format!("person/{surface:?}")),
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(handle),
                SemanticLabel::Person,
                IndoorHumanSurface(surface),
                OvoxelTracked,
                ChildOf(root),
            ));
            if surface == HumanSurface::Lens {
                entity.insert(bevy::light::NotShadowCaster);
            }
        }
    }
}

#[allow(clippy::type_complexity)]
pub fn update_human_poses(
    mut commands: Commands,
    people: Query<
        (Entity, &IndoorHumanInstance, &GlobalTransform),
        Or<(Changed<GlobalTransform>, Changed<IndoorHumanInstance>)>,
    >,
) {
    for (entity, person, global) in &people {
        let affine = global.affine();
        let positions: Vec<Vec3> = person
            .local_joints
            .iter()
            .map(|p| affine.transform_point3(*p))
            .collect();
        let rotations = positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let parent = HUMAN_BONE_PARENTS[i];
                if i == 4 {
                    global.rotation() * person.local_head_rotation
                } else if parent < 0 {
                    global.rotation()
                } else {
                    Quat::from_rotation_arc(
                        Vec3::Y,
                        (*p - positions[parent as usize]).normalize_or(Vec3::Y),
                    )
                }
            })
            .collect();
        commands.entity(entity).insert(HumanPose {
            bone_positions: positions,
            bone_rotations: rotations,
        });
    }
}

fn sample_person(
    seed: u64,
    id: usize,
    position: Vec3,
    yaw: f32,
    pose: HumanPoseKind,
    chair: Option<usize>,
    neighbor: bool,
) -> IndoorHuman {
    let mut rng = stream(seed, 40);
    let stature = super::domain::metric_quantiles(&mut rng, [1.50, 1.55, 1.70, 1.86, 1.95]);
    let build: f32 = rng.random_range(0.82..1.22);
    let shoulder_width = morphology::shoulder_span(stature, build, rng.random_range(0.34..0.40));
    let program = poses::PoseProgram::sample(seed, pose);
    let joints = program.solve(stature, build, shoulder_width, pose.seated());
    let head_yaw = rng.random_range(-1_f32..1.)
        * if pose == HumanPoseKind::SeatedWorking {
            0.35
        } else {
            0.85
        };
    let outfit = [
        HumanOutfit::Shirt,
        HumanOutfit::Knitwear,
        HumanOutfit::Blazer,
        HumanOutfit::Tee,
        HumanOutfit::Polo,
        HumanOutfit::Cardigan,
    ][rng.random_range(0..6)];
    let mut human = IndoorHuman {
        worktop_contact: None,
        workstation: None,
        id,
        seed,
        position,
        yaw,
        stature,
        build,
        shoulder_width,
        head_yaw,
        pose,
        pose_program: Some(program),
        appearance: Some(appearance::Appearance::sample_dressed(seed, outfit)),
        chair,
        neighbor,
        outfit,
        skin_tone: rng.random_range(0..8),
        top_color: rng.random_range(0..12),
        trouser_color: rng.random_range(0..8),
        hair_color: rng.random_range(0..6),
        hairstyle: rng.random_range(0..hair::HairStyle::ALL.len() as u8),
        shoe_color: rng.random_range(0..3),
        glasses: rng.random_bool(0.3),
        joints,
        bounds_min: Vec3::ZERO,
        bounds_max: Vec3::ZERO,
    };
    if let (Some(a), Some(style)) = (
        &mut human.appearance,
        hair::HairStyle::from_id(human.hairstyle),
    ) {
        a.hair_program.fit_style(seed, style);
    }
    update_bounds(&mut human);
    human
}

/// One local skeleton per candidate walker. Trying another point in a room
/// changes the world-space clearance but never the arm or leg proportions.
pub(crate) struct WalkingPose(IndoorHuman);

impl WalkingPose {
    pub(crate) fn new(original: &IndoorHuman, version: u32) -> Self {
        let (mut h, mut program) = walking_template(original);
        // Route playback supplies its own foot contacts. Keep the soles
        // planted in the bind pose, including on the way to a floor pickup.
        h.joints = if version >= population::circulation::VERSION {
            program.free_joints(&h, poses::RestLane::Beside)
        } else {
            program.solve(h.stature, h.build, h.shoulder_width, false)
        };
        h.pose_program = Some(program);
        Self(h)
    }

    pub(crate) fn at(&mut self, position: Vec3, yaw: f32, neighbor: bool) -> &IndoorHuman {
        let h = &mut self.0;
        h.neighbor = neighbor;
        h.position = position;
        h.yaw = yaw;
        update_bounds(h);
        h
    }
}

#[cfg(test)]
pub(crate) fn standing_at(
    h: &IndoorHuman,
    position: Vec3,
    yaw: f32,
    neighbor: bool,
) -> IndoorHuman {
    WalkingPose::new(h, bevy_zeroverse_capture::GENERATOR_VERSION)
        .at(position, yaw, neighbor)
        .clone()
}

fn walking_template(h: &IndoorHuman) -> (IndoorHuman, poses::PoseProgram) {
    let mut h = h.clone();
    h.pose = HumanPoseKind::StandingWalking;
    h.worktop_contact = None;
    h.workstation = None;
    h.chair = None;
    let mut program = poses::PoseProgram::sample(h.seed, h.pose);
    if let Some(previous) = &h.pose_program {
        program.limb_proportions = previous.limb_proportions;
    } else {
        // Before limb proportions were stored, conversion sampled the segment
        // split from the actor seed and used the reference total lengths.
        program.limb_proportions.arm_length_offset_m = 0.;
        program.limb_proportions.leg_length_offset_m = 0.;
    }
    (h, program)
}

fn update_bounds(human: &mut IndoorHuman) {
    bounds_from_capsules(human, &collision_capsules(human));
}
fn bounds_from_capsules(human: &mut IndoorHuman, body: &[(Vec3, Vec3, f32)]) {
    let (lo, hi) = clearance::capsule_bounds(body);
    human.bounds_min = lo.with_y(human.foot_support_height()) - Vec3::new(0.055, 0.0, 0.055);
    human.bounds_max = hi + Vec3::splat(0.055);
}

pub(super) const WORKTOP_POSE_ATTEMPTS: u64 = 6;
pub(super) const FITTED_LISTENER_POSES: u64 = 3;

/// A final floor-supported posture for a tight knee bay. This free-hand
/// proposal depends on the worktop's height and stays valid as the chair slides.
pub(super) fn drawn_feet_at_worktop(
    person: &IndoorHuman,
    table: &super::layout::IndoorObject,
    version: u32,
) -> Option<IndoorHuman> {
    let mut h = person.clone();
    let pose = h.pose_program.as_mut()?;
    pose.chair_seat_height_m?;
    let scale = h.stature / 1.75;
    let shin = pose.limb_proportions.leg_lengths(scale)[1];
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"FootBack"));
    // This exceptional tucked stance is tested against the complete
    // chair by drawn_feet_clear_chair, including the wheel openings.
    if let Some(fit) = pose.pan_posture.as_mut() {
        fit.min_ankle_reach_m = None;
    }
    pose.seated_ankle_setback_m = Some(shin * rng.random_range(0.08..0.29));
    pose.stance = pose.stance.min(scale * rng.random_range(0.145..0.19));
    fit_worktop(&mut h, table, WORKTOP_POSE_ATTEMPTS, version);
    Some(h)
}

/// Keep a working person's wrists above the actual top while retaining sampled
/// torso, limb lengths and handed asymmetry. Reach is solved by the same IK as
/// ordinary poses; infeasible or obstructed results still fail placement.
pub(super) fn fit_worktop(
    h: &mut IndoorHuman,
    table: &super::layout::IndoorObject,
    proposal: u64,
    version: u32,
) {
    fit_worktop_at(h, table, proposal, version, None);
}

fn fit_worktop_at(
    h: &mut IndoorHuman,
    table: &super::layout::IndoorObject,
    proposal: u64,
    version: u32,
    fit: Option<&super::layout::SeatFit>,
) {
    if worktop_pose(h, table, proposal, version) {
        contact::plan(
            h,
            table,
            proposal,
            fit.and_then(|f| f.worktop(table, version)),
        );
    }
    if h.pose.seated() && h.pose_program.is_some() {
        update_bounds(h);
    }
}

/// Solve in chair space. Only a supported wrist needs a second solve
/// against a particular horizontal placement of the table.
fn worktop_pose(
    h: &mut IndoorHuman,
    table: &super::layout::IndoorObject,
    proposal: u64,
    version: u32,
) -> bool {
    let reception = table.kind == super::layout::ObjectKind::ReceptionDesk;
    let working_height = if reception {
        super::objects::public::reception::Counter::sample(table).worktop_m
    } else {
        table.size.y
    };
    let top = table.position.y + working_height;
    h.worktop_contact = None;
    let Some(pose) = h.pose_program.as_mut().filter(|_| h.pose.seated()) else {
        return false;
    };
    let mut rng = stream(h.seed, 907 + proposal);
    // Feet adopt a compact but continuously varied stance in a worktop's knee
    // bay. This retains anatomical segment lengths and avoids splayed shoes
    // intersecting end panels or supports while the seat itself fits.
    pose.stance = pose.stance.min(rng.random_range(0.20..0.26));
    pose.stride = pose.stride.min(rng.random_range(0.0..0.03));
    if h.pose == HumanPoseKind::SeatedListening && proposal > 1 {
        pose.lean.y = rng.random_range(0.015..0.075);
        pose.torso_twist *= 0.65;
    }
    let torso = pose.torso_rotation();
    if h.pose == HumanPoseKind::SeatedListening && proposal > 0 {
        // A listener can rest their hands over their thighs, or sit back
        // with the forearms closer to their abdomen when a table edge is
        // tight. Try these only if the original gesture did not clear.
        if let Some(pan) = pose.chair_seat_height_m {
            let s = h.stature / 1.75;
            for (i, base) in [5, 9].into_iter().enumerate() {
                let (lift, reach) = if proposal == 1 {
                    (rng.random_range(0.15..0.21), rng.random_range(0.16..0.25))
                } else {
                    (rng.random_range(0.27..0.35), rng.random_range(0.10..0.18))
                };
                let side = if i == 0 { -1. } else { 1. };
                let goal = Vec3::new(
                    side * rng.random_range(0.13..0.22) * s,
                    pan + lift * s,
                    -reach * s,
                );
                pose.aim_wrist(i, torso.inverse() * (goal - h.joints[base]), h.stature);
            }
        }
    }
    if h.pose == HumanPoseKind::SeatedWorking {
        let active = rng.random_range(0..2);
        let both = rng.random_bool(0.70);
        for (i, base) in [5, 9].into_iter().enumerate() {
            if i != active && !both {
                let resting = poses::PoseProgram::sample(h.seed, HumanPoseKind::SeatedListening);
                pose.arm_elevation[i] = resting.arm_elevation[i];
                pose.arm_reach[i] = resting.arm_reach[i];
                pose.arm_sweep[i] = resting.arm_sweep[i];
                continue;
            }
            let low_work_surface = version >= poses::table::VERSION
                && table.kind == super::layout::ObjectKind::Table
                && proposal < 4;
            let goal = Vec3::new(
                (if i == 0 { -1. } else { 1. }) * rng.random_range(0.18..0.32) * h.stature / 1.75,
                top - h.position.y
                    + if low_work_surface {
                        rng.random_range(0.05..0.135) * h.stature / 1.75
                    } else {
                        rng.random_range(0.14..0.26)
                    },
                -rng.random_range(0.26..0.40) * h.stature / 1.75,
            );
            let delta = torso.inverse() * (goal - h.joints[base]);
            pose.aim_wrist(i, delta, h.stature);
        }
    }
    if h.pose == HumanPoseKind::SeatedTalking && proposal > 0 {
        // A conversational gesture near a table needs a free hand above its
        // edge. Keep the same activity and anatomy, but try a bounded wrist
        // goal rather than forcing the original below-top gesture into it.
        for (i, base) in [5, 9].into_iter().enumerate() {
            let goal = Vec3::new(
                (if i == 0 { -1. } else { 1. }) * rng.random_range(0.20..0.35),
                top - h.position.y + rng.random_range(0.14..0.30),
                -rng.random_range(0.18..0.36),
            );
            let delta = torso.inverse() * (goal - h.joints[base]);
            pose.aim_wrist(i, delta, h.stature);
        }
    }
    if version >= poses::table::VERSION && table.kind == super::layout::ObjectKind::Table {
        poses::table::rest_hands(h, proposal, version);
    }
    h.joints = h
        .pose_program
        .as_ref()
        .unwrap()
        .solve(h.stature, h.build, h.shoulder_width, true);
    // A mixture of contact and free gestures, independent of body morphology.
    // The generic contact solver models one continuous tabletop. At a split-level
    // reception desk the free wrist targets above already use the lower staff plane.
    h.pose == HumanPoseKind::SeatedWorking && proposal < 4 && !reception
}

pub(crate) fn collision_capsules(human: &IndoorHuman) -> Vec<(Vec3, Vec3, f32)> {
    collision_capsules_inner(human, false)
}
fn collision_capsules_inner(human: &IndoorHuman, support: bool) -> Vec<(Vec3, Vec3, f32)> {
    // Anatomical arm roots shrink with stature; circulation and seated-person
    // reservations must still allow elbows/clothing and small pose changes.
    // Otherwise correcting short bodies unexpectedly packs occupied rooms more
    // densely and eliminates feasible multi-view camera paths.
    let planning_joints = human
        .pose_program
        .as_ref()
        .filter(|_| human.worktop_contact.is_none())
        .map(|pose| {
            let span = human.shoulder_width.max(0.44 * human.build.sqrt());
            pose.solve(human.stature, human.build, span, human.pose.seated())
        });
    let p = planning_joints.as_deref().unwrap_or(&human.joints);
    let planning_shoulder = human.shoulder_width.max(0.44 * human.build.sqrt());
    let s = human.stature / 1.75;
    let leg_ease = human.appearance.as_ref().map_or(0., |a| {
        0.035 * a.garment.leg_straightness + a.garment.trouser_ease
    });
    let mut result = vec![
        (p[0], p[1], 0.15 * human.build),
        (p[1], p[2], planning_shoulder * 0.49),
        (p[3], p[4] + Vec3::Y * 0.03 * s, 0.155 * s),
    ];
    if hair::HairStyle::from_id(human.hairstyle).is_some_and(hair::HairStyle::falls) {
        let program = human
            .appearance
            .as_ref()
            .map_or_else(hair::HairProgram::default, |a| a.hair_program.clone());
        let torso_up = (p[2] - p[0]).normalize_or(Vec3::Y);
        let right = (p[9] - p[5]).normalize_or(Vec3::X);
        let back = right.cross(torso_up).normalize_or(Vec3::Z);
        let bob = matches!(
            hair::HairStyle::from_id(human.hairstyle),
            Some(hair::HairStyle::Bob | hair::HairStyle::AsymmetricBob)
        );
        let drop = if bob { 0.10 } else { program.drop_m + 0.13 };
        // The curtain builder offsets waves with (1 + cos): curly locks can
        // project three curl radii beyond the supported torso profile. Reserve
        // that excursion before pushing an occupied chair under a worktop.
        let curl_excursion = match hair::HairStyle::from_id(human.hairstyle) {
            Some(hair::HairStyle::CurlyLong) => 3. * program.curl_radius_m,
            Some(hair::HairStyle::WavyLong) => 1.6 * program.curl_radius_m,
            _ => 0.,
        };
        result.push((
            p[4] + back * 0.075 * s,
            p[3] - torso_up * drop * s + back * 0.11 * s,
            planning_shoulder * 0.58 + 0.04 + curl_excursion * s,
        ));
    }
    if human.hairstyle == hair::HairStyle::Afro as u8 {
        result.push((p[4], p[4] + Vec3::Y * 0.025 * s, 0.25 * s));
    }
    for base in [5, 9] {
        if support
            && human
                .worktop_contact
                .as_ref()
                .is_some_and(|c| c.palms[(base - 5) / 4])
        {
            continue;
        }
        let arm = (base - 5) / 4;
        let lap = if poses::lap::palm_down(human, p, arm)
            || poses::lap::palm_down(human, &human.joints, arm)
        {
            poses::LAP_FIT_TRAVEL_M
        } else {
            0.
        };
        result.extend([
            (p[base], p[base + 1], 0.095 * human.build + lap),
            (p[base + 1], p[base + 2], 0.065 * human.build + lap),
            (
                p[base + 3],
                p[base + 3] + (p[base + 3] - p[base + 2]).normalize() * 0.075 * s,
                0.055 * s + lap,
            ),
        ]);
        // Solving again with broad shoulders loses the elbow swivel that
        // cleared the wearer's shirt or armrest. Keep the circulation reserve
        // and include the real upper arm and forearm on that side. Worktop
        // checks already include both fitted arms in worktop_capsules.
        if !support && planning_joints.is_some() && human.pose.seated() {
            let j = &human.joints;
            let planned = p[base + 1] - p[base];
            let fitted = j[base + 1] - j[base];
            if planned.distance_squared(fitted) > 0.0001_f32.powi(2) {
                result.extend([
                    (j[base], j[base + 1], 0.095 * human.build + lap),
                    (j[base + 1], j[base + 2], 0.065 * human.build + lap),
                ]);
            }
        }
    }
    for base in [13, 17] {
        result.extend([
            // Thighs need trouser ease too, especially when bent under a desk.
            (
                p[base],
                p[base + 1],
                0.105 * human.build * s
                    + human
                        .appearance
                        .as_ref()
                        .map_or(0., |a| a.garment.trouser_ease),
            ),
            (p[base + 1], p[base + 2], 0.075 * human.build + leg_ease),
            (
                p[base + 2].with_y(human.exercise_support().map_or_else(
                    || {
                        if human
                            .pose_program
                            .as_ref()
                            .is_some_and(|p| p.pan_posture.is_some())
                        {
                            p[base + 2].y - 0.055
                        } else {
                            0.05
                        }
                    },
                    |v| v.sole_heights()[(base - 13) / 4] + 0.05,
                )),
                p[base + 3],
                0.083 * s,
            ),
        ]);
    }
    if human.pose == HumanPoseKind::Cycling {
        for (_, _, radius) in &mut result {
            *radius += poses::SADDLE_JOINT_SWEEP_M;
        }
    } else if human.waiting_seat().is_some() {
        // Final meshing settles this body against the fitted seat. Reserve
        // its entire adjustment before admitting people, props and cameras.
        for (_, _, radius) in &mut result {
            *radius += poses::SEAT_FIT_TRAVEL_M;
        }
    } else if !support
        && human
            .pose_program
            .as_ref()
            .is_some_and(|p| p.chair_seat_height_m.is_some())
    {
        let first_leg = result.len() - 6;
        clearance::reserve_seat_fit(&mut result, first_leg);
    }
    result
}

fn box_hit(a: Vec3, b: Vec3, r: f32, lo: Vec3, hi: Vec3) -> bool {
    super::layout::segment_hits_box(a, b, lo - Vec3::splat(r), hi + Vec3::splat(r))
}

/// Body capsule against an object's bottom-centred box, in object coordinates.
pub(super) fn local_box_hit(a: Vec3, b: Vec3, r: f32, size: Vec3) -> bool {
    box_hit(
        a,
        b,
        r,
        Vec3::new(-size.x * 0.5, 0., -size.z * 0.5),
        Vec3::new(size.x * 0.5, size.y, size.z * 0.5),
    )
}

/// The original padded, mesh-containing envelope in the chair's own axes.
fn seated_footprint(h: &IndoorHuman) -> super::footprint::Footprint {
    let center = (h.bounds_min + h.bounds_max) * 0.5;
    super::footprint::Footprint::oriented(
        h.transform().transform_point(center).xz(),
        (h.bounds_max - h.bounds_min).xz(),
        h.yaw,
    )
}

pub fn placement_clear(scene: &IndoorManifest, person: &IndoorHuman) -> bool {
    placement_clear_with_columns(scene, person, &PlacementStructure::new())
}

pub(crate) fn placement_clear_with_columns(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    columns: &PlacementStructure,
) -> bool {
    placement_clear_at_seat(scene, person, columns, None)
}

pub(super) fn placement_clear_at_seat(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    columns: &PlacementStructure,
    fit: Option<&super::layout::SeatFit>,
) -> bool {
    placement_clear_for_pose(scene, person, columns, fit, None)
}

fn placement_clear_for_pose(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    columns: &PlacementStructure,
    fit: Option<&super::layout::SeatFit>,
    shape: Option<&workstation::Shape>,
) -> bool {
    let (lo, hi) = person.bounds();
    if !person.neighbor
        && scene.envelope.as_ref().is_some_and(|e| {
            !super::envelope::polygon::box_inside(&e.footprint, lo.xz(), hi.xz(), 0.30)
                || !scene.floor_support_clear(lo.with_y(person.position.y), hi)
                || [
                    lo.xz(),
                    hi.xz(),
                    Vec2::new(lo.x, hi.z),
                    Vec2::new(hi.x, lo.z),
                ]
                .into_iter()
                .any(|p| hi.y > scene.ceiling_height(p) - 0.15)
        })
    {
        return false;
    }
    let half = scene.room_size * 0.5;
    let in_room = if person.neighbor {
        scene
            .adjoining_space()
            .contains_bounds(scene.room_size, lo.xz(), hi.xz(), 0.30)
            && hi.y <= scene.minimum_ceiling_height(lo.xz(), hi.xz()) - 0.15
    } else {
        lo.x >= -half.x + 0.30
            && hi.x <= half.x - 0.30
            && lo.z >= -half.z + 0.30
            && hi.z <= half.z - 0.30
    };
    if !in_room || hi.y > scene.room_size.y - 0.40 {
        return false;
    }
    if !person.neighbor
        && scene
            .program
            .as_ref()
            .is_some_and(|p| !p.portal_clear(lo, hi))
    {
        return false;
    }
    if scene.entry_approach_overlaps(lo, hi) {
        return false;
    }
    let person_footprint = std::cell::OnceCell::new();
    if scene
        .humans
        .iter()
        .filter(|other| other.id != person.id)
        .any(|other| {
            let Some((a, b)) = clearance::person_near(other, (lo, hi)) else {
                return false;
            };
            lo.cmplt(b).all()
                && hi.cmpgt(a).all()
                && (scene.generator_version < population::ATTENDANCE_VERSION
                    || person.chair.is_none()
                    || other.chair.is_none()
                    || person_footprint
                        .get_or_init(|| seated_footprint(person))
                        .overlaps(seated_footprint(other), 0.002))
        })
    {
        return false;
    }
    let tf = person.transform();
    let map = |(a, b, r)| (tf.transform_point(a), tf.transform_point(b), r);
    let mut capsules: Vec<_> = match shape {
        Some(local) => {
            let mut world = Vec::with_capacity(
                local.body.len() + 2 * usize::from(person.worktop_contact.is_some()),
            );
            world.extend(local.body.iter().copied().map(map));
            world
        }
        None => collision_capsules(person).into_iter().map(map).collect(),
    };
    // Keep the supported-hand reserve out of the torso/leg layout used
    // by worktop_capsules. Only the supporting top may touch these hands.
    clearance::reserve_thumbs(scene.generator_version, person, tf, &mut capsules);
    // Most placement trials have no worktop inside the broad-phase bounds.
    // Solve the wider seated skeleton only on the first furniture item that
    // needs it, and reuse it for the remaining items in this trial.
    let table_capsules = std::cell::OnceCell::new();
    let s = person.stature / 1.75;
    let ground = Vec3::Y * (0.025 * s);
    let columns = columns.get_or_init(|| scene.columns());
    if clearance::intersects_columns(&capsules, columns) {
        return false;
    }
    let station = person.exercise_support().map(|s| s.station());
    for object in super::layout::SeatFit::visit(&scene.objects, fit) {
        if object.neighbor != person.neighbor
            || person.chair == Some(object.id)
            || station == Some(object.id)
        {
            continue;
        }
        if matches!(object.kind, ObjectKind::FloorOutlet | ObjectKind::Rug) {
            let outlet = object.kind == ObjectKind::FloorOutlet;
            if scene.generator_version >= 498
                && (outlet || super::objects::floor::rug::entry::Stock::of(object).is_some())
            {
                if !super::layout::floor::clear_of_person(object, object.bounds(), (lo, hi), || {
                    capsules.iter().copied()
                }) {
                    return false;
                }
                continue;
            }
            if !outlet {
                continue;
            }
        }
        if super::layout::equipment::services::reserves_access(object) {
            // The complete rotor disk stays clear even when the sampled fan
            // is static. Raised hands cannot enter between stationary blades.
            // Wall-service admission also reserves the whole person envelope.
            // Match that contract in both directions (lecture hall seed 62),
            // before the smaller capsule broad-phase margin can skip a fixture.
            if !super::layout::equipment::services::clears_installation(scene, object, (lo, hi)) {
                return false;
            }
            continue;
        }
        let Some((ol, oh)) = clearance::fixture_near(object, (lo, hi)) else {
            continue;
        };
        // Shelf and seat belongings reserve space for the dressed occupant.
        // Keep that same clearance if a conversation or a late arm fit
        // changes the envelope after the shelf was stocked.
        if scene.generator_version >= 494
            && lo.cmplt(oh).all()
            && hi.cmpgt(ol).all()
            && matches!(
                scene.support_plane(object),
                Some(super::layout::SupportPlane::LowerShelf | super::layout::SupportPlane::Seat)
            )
        {
            return false;
        }
        if object.kind == ObjectKind::Cable {
            let Some(path) = &object.cable_path else {
                return false;
            };
            let transform = object.transform();
            let jacket = super::objects::equipment::wires::bound_radius(object);
            if let Some(plug) = super::objects::equipment::wires::MainsPlug::world(object) {
                let (p, q) = plug.bounds();
                if capsules
                    .iter()
                    .any(|&(a, b, r)| super::layout::segment_hits_box(a, b, p - r, q + r))
                {
                    return false;
                }
            }
            if path.windows(2).any(|pair| {
                capsules.iter().any(|&(a, b, r)| {
                    super::objects::equipment::wires::segment_distance_squared(
                        a,
                        b,
                        transform.transform_point(pair[0]),
                        transform.transform_point(pair[1]),
                    ) <= ((r + jacket) as f64).powi(2)
                })
            }) {
                return false;
            }
            continue;
        }
        let inverse = object.transform().compute_affine().inverse();
        let scratch = std::cell::OnceCell::new();
        let table = matches!(
            object.kind,
            ObjectKind::Table | ObjectKind::Desk | ObjectKind::CoffeeTable
        )
        .then(|| {
            fit.and_then(|f| f.worktop(object, scene.generator_version))
                .unwrap_or_else(|| {
                    scratch.get_or_init(|| {
                        super::objects::tables::Clearance::at_version(
                            object,
                            scene.generator_version,
                        )
                    })
                })
        });
        if person.pose.seated() && scene.generator_version >= footwear::SOLE_CLEARANCE_VERSION {
            if let Some(table) = table {
                let local = inverse * tf.compute_affine();
                if footwear::seated_soles(person).into_iter().any(|(a, b, r)| {
                    table.hits_capsule(local.transform_point3(a), local.transform_point3(b), r)
                }) {
                    return false;
                }
            }
        }
        let supported = person
            .worktop_contact
            .as_ref()
            .is_some_and(|c| c.table == object.id);
        // The support constraint only allows the selected palms/forearms to
        // touch this top. Their full envelopes still clear every structural
        // support and all other objects; upper arms remain above the slab.
        if supported {
            let c = person.worktop_contact.as_ref().unwrap();
            let table = table.expect("worktop contact names a table");
            for (arm, &supported) in c.palms.iter().enumerate() {
                if !supported {
                    continue;
                }
                let base = 5 + arm * 4;
                let p = &person.joints;
                let local = |v| inverse.transform_point3(tf.transform_point(v));
                let tip = p[base + 3] + (p[base + 3] - p[base + 2]);
                for (a, b, r) in [
                    (p[base], p[base + 1], 0.095 * person.build),
                    (p[base + 1], p[base + 2], 0.085 * person.build),
                    (p[base + 2], tip, 0.08 * s),
                ] {
                    if table.hits_structure_capsule(local(a - ground), local(b - ground), r + 0.008)
                    {
                        return false;
                    }
                }
                if table.hits_capsule(
                    local(p[base] - ground),
                    local(p[base + 1] - ground),
                    0.065 * person.build,
                ) {
                    return false;
                }
            }
        }
        let worktop = (clearance::at_workstation(person, object)
            || table.is_some() && (person.worktop_contact.is_none() || supported))
            .then(|| table_capsules.get_or_init(|| clearance::worktop_capsules(person, tf, shape)));
        let parts = worktop.map_or(&capsules, |w| &w.parts);
        for (i, &(a, b, r)) in parts.iter().enumerate() {
            let aa = inverse.transform_point3(a);
            let bb = inverse.transform_point3(b);
            let hit = if let Some(table) = table {
                let radius = r + 0.008;
                table.hits_capsule(aa, bb, radius)
                    && !(scene.generator_version >= 535
                        && person.chair.is_some_and(|chair| {
                            scene
                                .objects
                                .get(chair)
                                .is_some_and(|o| o.interaction_target == Some(object.id))
                        })
                        && worktop.is_some_and(|w| w.fits_under_top(i, aa, bb, radius, table)))
            } else {
                clearance::hits_prop(scene, person, object, aa, bb, r)
            };
            if hit {
                return false;
            }
        }
    }
    true
}

pub fn validate(scene: &IndoorManifest) -> Result<(), String> {
    let columns = PlacementStructure::new();
    if !scene.human_density.is_finite() || !(0.0..=1.0).contains(&scene.human_density) {
        return Err("invalid human density".into());
    }
    if scene.attendance.is_some_and(|a| {
        a.requested_seated > a.seated_positions || a.requested_standing > a.standing_positions
    }) {
        return Err("room attendance exceeds offered places".into());
    }
    for (index, human) in scene.humans.iter().enumerate() {
        if let Some(program) = &human.pose_program {
            if program.push_off_rad.is_some_and(|v| {
                human.pose != HumanPoseKind::StandingWalking || !(0.0..=0.4).contains(&v)
            }) {
                return Err("invalid trailing heel lift for walking posture".into());
            }
            if program.ready_drop_m.is_some() != (human.pose == HumanPoseKind::CourtPractice)
                || program
                    .ready_drop_m
                    .is_some_and(|d| !(0.06..=0.14).contains(&d))
            {
                return Err("invalid knee bend for court practice".into());
            }
            if let Some(setback) = program.seated_ankle_setback_m {
                let shin = program.limb_proportions.leg_lengths(human.stature / 1.75)[1];
                if program.chair_seat_height_m.is_none()
                    || !(0.0..=0.29 * shin).contains(&setback)
                    || !human
                        .chair
                        .and_then(|id| scene.objects.get(id))
                        .is_some_and(|chair| {
                            drawn_feet_clear_chair(human, chair, scene.generator_version)
                        })
                {
                    return Err("seated ankle setback lacks clear floor support".into());
                }
            }
            if let Some(arm) = program.tablet_arm {
                if program.chair_seat_height_m.is_none() || !arm.matches_seat(scene, human) {
                    return Err("seated writing arm lacks a matching tablet".into());
                }
            }
            if let Some(fit) = program.pan_posture {
                if !fit.valid()
                    || program.chair_seat_height_m.is_none()
                    || !human
                        .chair
                        .and_then(|id| scene.objects.get(id))
                        .and_then(|chair| {
                            super::objects::chairs::occupied_pan(chair, scene.generator_version)
                        })
                        .is_some_and(|pan| fit.front_m == pan.front)
                {
                    return Err("invalid upright chair posture or seat front".into());
                }
            }
            if let Some(height) = program.chair_seat_height_m {
                let installed =
                    human
                        .chair
                        .and_then(|id| scene.objects.get(id))
                        .and_then(|chair| {
                            super::objects::chairs::installed_seat_height(
                                chair,
                                scene.generator_version,
                            )
                        });
                if !human.pose.seated()
                    || installed != Some(height)
                    || program.waiting_seat.is_some()
                    || program.stool_support.is_some()
                {
                    return Err("seated pose and installed chair height disagree".into());
                }
            }
            if let Some(support) = program.stool_support {
                let chair = human
                    .chair
                    .and_then(|id| scene.objects.get(id))
                    .filter(|o| {
                        human.pose.seated()
                            && o.kind == ObjectKind::Chair
                            && matches!(o.variant, 6 | 7)
                    })
                    .ok_or("stool pose lacks its support")?;
                let actual =
                    super::objects::chairs::stool::parameters_at(chair, scene.generator_version)
                        .support_at(chair, scene.generator_version);
                if !support.matches(actual) {
                    return Err("seated pose and stool support dimensions disagree".into());
                }
            }
            if program.expression.is_some_and(|e| !e.valid()) {
                return Err("invalid resting facial expression".into());
            }
            if program.hand_fixation.is_some_and(|f| !f.valid()) {
                return Err("invalid hand fixation".into());
            }
            if program.seated_focus_m.is_some_and(|distance| {
                !(0.30..=5.0).contains(&distance)
                    || program.hand_fixation.is_some()
                    || !human.pose.seated()
                    || program.exercise.is_some()
            }) {
                return Err("invalid seated fixation".into());
            }
            if program.study_target_m.is_some_and(|target| {
                let unsupported = if human.pose == HumanPoseKind::StandingReading {
                    scene.generator_version < STANDING_VIEW_VERSION
                        || human.chair.is_some()
                        || human.workstation.is_some()
                        || human.worktop_contact.is_some()
                } else {
                    human.chair.is_none()
                };
                scene.generator_version < super::program::STUDY_PLACES_VERSION
                    || unsupported
                    || program.hand_fixation.is_some()
                    || program.seated_focus_m.is_some()
                    || program.exercise.is_some()
                    || human
                        .joints
                        .get(4)
                        .is_none_or(|&head| !target.fits(human.pose, head))
            }) {
                return Err("invalid study fixation".into());
            }
            if !program.limb_proportions.valid() {
                return Err("invalid skeletal limb proportions".into());
            }
            if !program.head_pitch.is_finite()
                || program.head_pitch.abs() > 0.5
                || !program.head_roll.is_finite()
                || program.head_roll.abs() > 0.3
                || program
                    .finger_curl
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=0.85).contains(v))
                || program
                    .index_extension
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                || program
                    .finger_cascade
                    .is_some_and(|v| v.iter().any(|x| !(0.0..=0.4).contains(x)))
                || program
                    .free_hands
                    .is_some_and(|v| v.iter().any(|h| !h.valid()))
                || program
                    .palm_pose
                    .is_some_and(|v| v.iter().any(|p| !p.valid()))
                || program
                    .resting_spread
                    .is_some_and(|v| v.iter().any(|f| !(0.0..=1.).contains(f)))
            {
                return Err(format!(
                    "invalid head/hand pose program for human {}",
                    human.id
                ));
            }
        }
        if let Some(contact) = &human.worktop_contact {
            contact.validate(human, scene)?;
        }
        if human.id != scene.objects.len() + index
            || !human.position.is_finite()
            || !human.yaw.is_finite()
            || !human.head_yaw.is_finite()
            || !(0.82..=1.22).contains(&human.build)
            || !human.shoulder_width.is_finite()
            || !(0.26..=0.55).contains(&human.shoulder_width)
            || !human.bounds_min.is_finite()
            || !human.bounds_max.is_finite()
            || !human.bounds_min.cmplt(human.bounds_max).all()
            || human.joints.len() != HUMAN_BONE_NAMES.len()
            || human.joints.iter().any(|joint| !joint.is_finite())
            || !placement_clear_with_columns(scene, human, &columns)
        {
            return Err(format!("invalid human {} placement or skeleton", human.id));
        }
        if human.exercise_support().is_some()
            || matches!(
                human.pose,
                HumanPoseKind::Cycling
                    | HumanPoseKind::StandingStretching
                    | HumanPoseKind::TreadmillWalking
            )
        {
            if !exercise::valid(scene, human) {
                return Err(format!(
                    "invalid exercise station contact for actor {}",
                    human.id
                ));
            }
        } else if human.pose.seated() {
            let chair = human
                .chair
                .and_then(|id| scene.objects.get(id))
                .ok_or("seated human missing chair")?;
            if let Some(place) = human.waiting_seat() {
                if !population::waiting::valid(scene, chair, human, place)
                    || scene.humans[..index].iter().any(|other| {
                        other.chair == human.chair
                            && other.waiting_seat().is_some_and(|p| p.bay == place.bay)
                    })
                {
                    return Err("invalid occupied waiting seat".into());
                }
            } else if chair.kind != ObjectKind::Chair
                || chair.neighbor != human.neighbor
                || chair.position.distance(human.position) > 0.001
                || (chair.yaw - human.yaw).abs() > 0.001
            {
                return Err("invalid seated support relationship".into());
            }
        } else if human.chair.is_some() || human.waiting_seat().is_some() {
            return Err("standing human has a chair support".into());
        }
        if !population::workstation::valid_relationship(scene, human) {
            return Err(format!(
                "invalid preparation counter for human {}",
                human.id
            ));
        }
        if !(1.50..=1.95).contains(&human.stature)
            || human.skin_tone >= 8
            || human.top_color >= 12
            || human.trouser_color >= 8
            || human.hair_color >= 6
            || hair::HairStyle::from_id(human.hairstyle).is_none()
            || human.shoe_color >= 3
        {
            return Err("invalid human morphology or material palette".into());
        }
        if let Some(appearance) = &human.appearance {
            if appearance.garment.buttons.is_some_and(|b| !b.valid()) {
                return Err("invalid garment button finish".into());
            }
            if appearance.form.is_some_and(|form| !form.valid()) {
                return Err("invalid fitted face or torso dimensions".into());
            }
            if appearance
                .garment
                .front_suspension
                .is_some_and(|v| !(0.0..=1.).contains(&v))
                || appearance
                    .garment
                    .front_fall
                    .is_some_and(|v| !(0.0..=1.55).contains(&v))
                || appearance
                    .garment
                    .panel_tension
                    .is_some_and(|v| !(0.0..=1.).contains(&v))
                || !(0.0..=0.035).contains(&appearance.garment.torso_ease_m)
                || !(0.75..=1.15).contains(&appearance.garment.waist_taper)
            {
                return Err("invalid sewn torso ease or taper".into());
            }
            if appearance.garment.outer_front.is_some_and(|f| !f.valid())
                || appearance.garment.collar.is_some_and(|c| {
                    !c.valid() || !matches!(human.outfit, HumanOutfit::Shirt | HumanOutfit::Polo)
                })
                || appearance.garment.tuck.is_some_and(|t| !t.valid())
                || appearance.garment.sleeves.is_some_and(|s| {
                    !s.valid()
                        || !(0.0..=1.0).contains(&appearance.sleeve_coverage)
                        || (s.turnup_m > 0.
                            && (appearance.garment.binding_width_m.is_some()
                                || appearance.garment.upper_panels.is_some()))
                })
                || appearance.garment.upper_panels.is_some_and(|p| !p.valid())
                || appearance.face.groom.is_some_and(|g| !g.valid())
                || appearance.garment.pocket_cut.is_some_and(|p| !p.valid())
                || appearance.garment.hem.is_some_and(|h| !h.valid())
                || appearance
                    .garment
                    .binding_width_m
                    .is_some_and(|w| !(0.002..=0.030).contains(&w))
                || appearance
                    .garment
                    .stitch_width_m
                    .is_some_and(|w| !(0.0008..=0.005).contains(&w))
                || appearance
                    .garment
                    .waist_slack_m
                    .is_some_and(|v| !(0.0..=0.008).contains(&v))
                || appearance
                    .garment
                    .facing_depth_m
                    .is_some_and(|v| !(0.012..=0.085).contains(&v))
                || appearance.garment.neck_binding_width_m.is_some_and(|w| {
                    !matches!(human.outfit, HumanOutfit::Tee | HumanOutfit::Knitwear)
                        || !(0.004..=0.028).contains(&w)
                })
            {
                return Err("invalid facial groom or garment cut dimensions".into());
            }
            appearance.footwear.validate()?;
            if appearance
                .face
                .complexion
                .as_ref()
                .is_some_and(|c| !c.valid())
                || appearance.layers.as_ref().is_some_and(|f| !f.valid())
            {
                return Err("invalid complexion or clothing finish".into());
            }
            if appearance.face.portrait.is_some_and(|p| !p.valid()) {
                return Err("invalid eyelid or lip fit".into());
            }
            if appearance.face.eyewear.is_some_and(|frame| !frame.valid()) {
                return Err("invalid fitted eyewear dimensions or finish".into());
            }
            appearance.hair_program.validate()?;
            if let Some(program) = &appearance.body_program {
                program.validate()?;
            }
            if !(0.0..=1.).contains(&appearance.hair_grey)
                || appearance.silver_hair.is_some_and(|s| !s.valid())
            {
                return Err("invalid hair pigmentation".into());
            }
            if appearance
                .brow_value
                .is_some_and(|v| !(0.0..=1.).contains(&v))
            {
                return Err("invalid eyebrow pigmentation".into());
            }
            if appearance
                .face
                .brow_rise_m
                .is_some_and(|v| !(0.009..=0.030).contains(&v))
            {
                return Err("invalid eyebrow height".into());
            }
            if appearance
                .body_gender
                .is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                return Err("invalid Anny gender anchor".into());
            }
            if appearance.garment.legwear.is_some_and(|w| !w.valid())
                || !(-0.60..=1.0).contains(&appearance.garment.trouser_coverage)
                || (appearance.garment.trouser_coverage < 0.
                    && appearance.garment.legwear.is_none())
                || !appearance.garment.leg_straightness.is_finite()
                || !(0.0..=1.).contains(&appearance.garment.leg_straightness)
                || !appearance.garment.hem_width.is_finite()
                || !(0.6..=1.7).contains(&appearance.garment.hem_width)
            {
                return Err("invalid trouser cut parameters".into());
            }
        }
    }
    Ok(())
}

// Geometry implementation follows below; each material retains its own mesh.

pub fn build_human(h: &IndoorHuman) -> HumanAssembly {
    body::build(h)
}
