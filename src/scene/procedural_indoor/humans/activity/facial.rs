//! Seekable facial actions on the procedural body clock. Facial bones share
//! the fitted skin palette with the body and keep the 21 public landmarks intact.
use super::*;

pub(crate) const VERSION: u32 = 436;
pub(crate) const TAKE_VERSION: u32 = 461;
const FREE_TAKE_VERSION: u32 = 462;
const PHRASE_VERSION: u32 = 497;
pub(super) mod exchange;
mod phrase;
mod timeline;
pub(super) use timeline::Timeline;
pub(crate) const ATTENTION_VERSION: u32 = 457;
pub(crate) const START: usize = digits::BODY_BONES + 2 * digits::HAND_BONES;
pub(crate) const COUNT: usize = 14;
pub(crate) type Matrices = [Mat4; COUNT];
const JAW: usize = 0;
const UPPER_LID: usize = 1;
const LOWER_LID: usize = 3;
const UPPER_CORNER: usize = 5;
const LOWER_CORNER: usize = 7;
const BROW: usize = 9;
const UPPER_LIP: usize = 11;
const LOWER_LIP: usize = 12;
const TONGUE: usize = 13;
pub(crate) const MANDIBLE: u8 = (START + JAW) as u8;
pub(crate) const TONGUE_BLADE: u8 = (START + TONGUE) as u8;

pub(in crate::scene::procedural_indoor::humans) fn lid_index(side: usize, upper: bool) -> u8 {
    (START + if upper { UPPER_LID } else { LOWER_LID } + side) as u8
}

pub(super) fn lid_bone(bone: u8, side: usize) -> bool {
    let i = usize::from(bone);
    i == START + UPPER_LID + side || i == START + LOWER_LID + side
}

pub(super) fn source_bone(name: &str) -> Option<u8> {
    let name_has_side = name.ends_with(".L") || name.ends_with(".R");
    let (name, side) = name
        .split_once('.')
        .map_or((name, 0), |(n, s)| (n, usize::from(s == "R")));
    let bone = match name {
        "jaw" => JAW,
        "oris01" | "oris02" => LOWER_LIP,
        "oris05" | "oris06" if !name_has_side => UPPER_LIP,
        "orbicularis03" => UPPER_LID + side,
        "orbicularis04" => LOWER_LID + side,
        "oculi01" | "oculi02" => BROW + side,
        "oris03" | "oris04" | "levator05" | "risorius03" => UPPER_CORNER + side,
        // The unpaired oris06 is attached to the upper lip; the two lateral
        // oris06/07 chains descend from the mandible.
        "oris06" | "oris07" if name_has_side => LOWER_CORNER + side,
        _ => return None,
    };
    Some((START + bone) as u8)
}

/// A recorded source clock and an independent random stream for this wearer.
/// Resting expression and facial proportions stay on the wearer's pose and body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacialMotion {
    pub seed: u64,
    /// Source duration of a free or exercise take. Seated gestures store
    /// their period here. Fast facial playback uses the full take length.
    pub seconds: f32,
    /// Permit speech articulation between pauses. All roles can blink and react.
    pub speaking: bool,
    /// Sample successive mouth shapes on the source clock.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub articulated: bool,
}

impl FacialMotion {
    pub(crate) fn sample(
        h: &IndoorHuman,
        scene: &IndoorManifest,
        seconds: f32,
        conversational: bool,
    ) -> Option<Self> {
        if scene.generator_version < VERSION {
            return None;
        }
        let mut r = stream(
            h.seed ^ scene.seed.rotate_left(9),
            u64::from_le_bytes(*b"FaceTake"),
        );
        Some(Self {
            seed: r.random(),
            seconds,
            articulated: scene.generator_version >= super::super::oral::VERSION,
            speaking: conversational
                || matches!(
                    h.pose,
                    HumanPoseKind::SeatedTalking
                        | HumanPoseKind::StandingConversation
                        | HumanPoseKind::StandingPresenting
                )
                || (h.pose == HumanPoseKind::SeatedListening && r.random_bool(0.16)),
        })
    }
    pub(super) fn valid(self) -> bool {
        self.seconds.is_finite()
            && self.seconds > 0.
            && self.seconds
                <= crate::human_motion::MAX_CLIP_FRAMES as f32 / crate::human_motion::POSE_HZ
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Action {
    pub blink: f32,
    pub jaw: f32,
    pub smile: f32,
    /// Relax one corner relative to the other without increasing travel.
    pub smile_skew: f32,
    /// Sustained narrowing from the cheeks, independent of lip shapes.
    pub squint: f32,
    pub rounding: f32,
    pub upper_lip_lift: f32,
    pub tongue: f32,
    pub brow: [f32; 2],
}

#[derive(Clone, Copy)]
struct Accent {
    start: f32,
    duration: f32,
    opening: f32,
    pace: f32,
    phase: f32,
    smile: f32,
    squint: f32,
    rounding: f32,
    brow: [f32; 2],
    delivery: Delivery,
}

#[derive(Clone, Copy)]
enum Delivery {
    Original(Option<[MouthShape; 6]>),
    Phrase(phrase::Phrase),
}

/// Jaw aperture, lip rounding, upper-lip lift and tongue-blade lift. These
/// are visible speech shapes, without an implied transcript or audio track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MouthShape {
    Open,
    Spread,
    Rounded,
    Tip,
    Closed,
}
impl MouthShape {
    fn sample(r: &mut impl rand::Rng) -> Self {
        match r.random_range(0..20) {
            0..=5 => Self::Open,
            6..=9 => Self::Spread,
            10..=13 => Self::Rounded,
            14..=16 => Self::Tip,
            _ => Self::Closed,
        }
    }
    fn target(self) -> Vec4 {
        match self {
            Self::Open => Vec4::new(1., 0.10, 0.32, 0.05),
            Self::Spread => Vec4::new(0.50, 0., 1., 0.16),
            Self::Rounded => Vec4::new(0.67, 1., 0.04, 0.08),
            Self::Tip => Vec4::new(0.46, 0.04, 0.41, 1.),
            Self::Closed => Vec4::ZERO,
        }
    }
}
#[cfg_attr(test, derive(Clone))]
struct Blink {
    start: f32,
    close: f32,
    hold: f32,
    open: f32,
    depth: f32,
}

/// Sample an ongoing performance without storing any out-of-take body keys.
/// Keep the recording duration distinct from the padded event horizon.
pub(super) fn pre_roll(seed: u64) -> f32 {
    stream(seed, u64::from_le_bytes(*b"FaceLead")).random_range(2.5..6.5)
}

#[cfg_attr(test, derive(Clone))]
pub(crate) struct Track {
    seconds: f32,
    lead: f32,
    blinks: Vec<Blink>,
    accents: Vec<Accent>,
}

impl Track {
    #[cfg(test)]
    fn new(program: FacialMotion) -> Self {
        Self::build(program, 0., bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    #[cfg(test)]
    fn ongoing(program: FacialMotion) -> Self {
        Self::build(
            program,
            pre_roll(program.seed),
            bevy_zeroverse_capture::GENERATOR_VERSION,
        )
    }

    fn build(program: FacialMotion, lead: f32, version: u32) -> Self {
        // Allow the longest phrase to finish beyond the final exposure.
        let seconds = if lead > 0. {
            lead + program.seconds + 3.
        } else {
            program.seconds
        };
        let mut r = stream(program.seed, u64::from_le_bytes(*b"Blinks01"));
        let mut blinks = Vec::new();
        let mut t = r.random_range(0.18..3.9);
        while t < seconds {
            let b = Blink {
                start: t,
                close: r.random_range(0.065..0.105),
                hold: r.random_range(0.040..0.076),
                open: r.random_range(0.112..0.175),
                depth: if r.random_bool(0.13) {
                    r.random_range(0.60..0.82)
                } else {
                    r.random_range(0.95..1.)
                },
            };
            let end = t + b.close + b.hold + b.open;
            if end < seconds {
                blinks.push(b);
            }
            t = end
                + if r.random_bool(0.10) {
                    r.random_range(0.13..0.32)
                } else {
                    r.random_range(1.65..6.2)
                };
        }
        let mut r = stream(program.seed, u64::from_le_bytes(*b"FaceBeat"));
        let mut mouth = stream(program.seed, u64::from_le_bytes(*b"OralBeat"));
        let mut warmth = stream(program.seed, u64::from_le_bytes(*b"EyeSmile"));
        let mut accents = Vec::new();
        t = r.random_range(0.02..0.36) * seconds.min(2.);
        while t < seconds {
            let duration = r.random_range(0.65_f32..2.8).min(seconds - t);
            if duration < 0.12 {
                break;
            }
            let lift: f32 = r.random_range(-0.50..1.0);
            let different = r.random_range(-0.45..0.45);
            accents.push(Accent {
                start: t,
                duration,
                opening: if program.speaking {
                    r.random_range(0.38..1.)
                } else {
                    0.
                },
                pace: r.random_range(2.1..4.4),
                phase: r.random_range(0.0..TAU),
                smile: r.random_range(-0.32..0.85),
                squint: warmth.random_range(-0.24..1_f32).max(0.),
                rounding: r.random_range(0.0..1.),
                brow: [
                    (lift + different).clamp(-0.75, 1.),
                    (lift - different).clamp(-0.75, 1.),
                ],
                delivery: if program.articulated && version >= PHRASE_VERSION {
                    Delivery::Phrase(phrase::Phrase::sample(&mut mouth, program.speaking))
                } else {
                    Delivery::Original(
                        (program.articulated && program.speaking)
                            .then(|| std::array::from_fn(|_| MouthShape::sample(&mut mouth))),
                    )
                },
            });
            t += duration
                + if program.speaking {
                    r.random_range(0.16..1.3)
                } else {
                    r.random_range(0.6..2.7)
                };
        }
        Self {
            seconds: program.seconds,
            lead,
            blinks,
            accents,
        }
    }
    pub(crate) fn at(&self, phase: f32) -> Action {
        self.at_seconds(self.lead + phase * self.seconds)
    }
    fn at_seconds(&self, t: f32) -> Action {
        let ease = |u: f32| {
            let u = u.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let mut a = Action::default();
        if let Some(i) = self.blinks.partition_point(|b| b.start < t).checked_sub(1) {
            let b = &self.blinks[i];
            let s = t - b.start;
            a.blink = b.depth * ease(s / b.close) * (1. - ease((s - b.close - b.hold) / b.open));
        }
        if let Some(i) = self.accents.partition_point(|b| b.start < t).checked_sub(1) {
            let b = &self.accents[i];
            let s = t - b.start;
            if s < b.duration {
                let u = s / b.duration;
                let envelope = ease(u / 0.19) * ease((1. - u) / 0.26);
                let syllable = TAU * b.pace * s + 0.58 * (s * 4.1 + b.phase).sin() + b.phase;
                a.smile = envelope * b.smile;
                // A social smile may move only the mouth. When the eyes
                // join in, follow the phrase, never each spoken vowel.
                a.squint = envelope * b.squint * ease((b.smile - 0.09) / 0.72);
                a.brow = b.brow.map(|v| v * envelope);
                match &b.delivery {
                    Delivery::Phrase(phrase) => phrase.apply(b, u, envelope, syllable, &mut a),
                    Delivery::Original(None) => {
                        a.jaw = envelope * b.opening * (0.5 - 0.5 * syllable.cos()).powi(2);
                        // Coarticulation: lip rounding can lead the jaw opening and
                        // change between syllables, even within a single remark.
                        a.rounding = envelope
                            * b.opening
                            * b.rounding
                            * (0.5 + 0.5 * (0.56 * syllable + b.phase).sin());
                    }
                    Delivery::Original(Some(shapes)) => {
                        let beat = (syllable / TAU).rem_euclid(shapes.len() as f32);
                        let i = beat.floor() as usize % shapes.len();
                        let next = shapes[(i + 1) % shapes.len()].target();
                        let shape = shapes[i]
                            .target()
                            .lerp(next, ease((beat.fract() - 0.45) / 0.55));
                        let gain = envelope * b.opening;
                        a.jaw = gain * shape.x * (0.76 - 0.24 * syllable.cos());
                        a.rounding = gain * shape.y;
                        a.upper_lip_lift = gain * shape.z;
                        a.tongue = gain * shape.w;
                        a.smile += 0.27 * a.upper_lip_lift * (1. - a.smile);
                    }
                }
            }
        }
        a
    }
}

/// The cue for small eye movements and when to steady them against a
/// head turn. Distance alone cannot separate a speaker from a monitor.
#[derive(Clone, Copy)]
pub(crate) enum WorkFocus {
    Hands,
    Display,
    Page,
}

/// Rest points are in the fitted actor frame after inclination, facial
/// morphology, orbital spacing and floor anchoring have been applied.
#[derive(Clone)]
pub(crate) struct Rig {
    pub eyes: [Vec3; 2],
    /// Fitted head-local target in metres and the original optical chart.
    pub optics: Option<(eyes::EyeOptics, Vec3)>,
    pub work_focus: Option<WorkFocus>,
    /// Replay the room's expression and attention rules, including legacy takes.
    pub generator_version: u32,
    /// Duration of the fast take, independent of each station's cycle.
    pub take_seconds: Option<f32>,
    pub jaw: Vec3,
    pub head: Quat,
    pub closure: [[f32; 2]; 2],
    /// The resting skin has fitted lip and eyelid margins.
    pub fitted_closure: bool,
    pub scale: f32,
}
impl Rig {
    pub(super) fn attention(&self) -> bool {
        self.generator_version >= ATTENTION_VERSION
    }

    pub(super) fn ongoing_attention(&self) -> bool {
        self.generator_version >= FREE_TAKE_VERSION && self.take_seconds.is_some()
    }

    fn lid_clearance_m(&self) -> f32 {
        if self.fitted_closure {
            0.0012 * self.scale
        } else {
            0.
        }
    }

    pub(crate) fn matrices(&self, mut a: Action, parent: Mat4) -> Matrices {
        if self.fitted_closure {
            // Upper corners pull harder than lower ones. Give a downturn
            // or a pursed lip a little mandibular clearance as speech closes,
            // and carry the centre of the upper lip through a broad smile.
            // These are floors, so open vowels keep their requested travel.
            a.jaw = a.jaw.max(0.30 * (-a.smile).max(0.) + 0.16 * a.rounding);
            a.upper_lip_lift = a.upper_lip_lift.max(0.125 * a.smile);
        }
        let axis = self.head * Vec3::X;
        let rotate =
            |centre, angle| pose::around(Quat::from_axis_angle(axis, angle), centre, centre);
        let jaw = rotate(self.jaw, -0.105 * a.jaw);
        let mut m = [parent; COUNT];
        m[JAW] = parent * jaw;
        let protrusion =
            Mat4::from_translation(self.head * Vec3::NEG_Z * (0.0038 * self.scale * a.rounding));
        let lift =
            Mat4::from_translation(self.head * Vec3::Y * (0.0028 * self.scale * a.upper_lip_lift));
        m[UPPER_LIP] = parent * lift * protrusion;
        m[LOWER_LIP] = parent * protrusion * jaw;
        // Lift and retract the blade towards the palate, behind the incisors.
        m[TONGUE] = m[JAW]
            * Mat4::from_translation(
                self.head * Vec3::new(0., 0.0032, 0.0006) * (self.scale * a.tongue),
            );
        // Preserve partial blinks. Ease a complete blink into contact
        // over the last part of the stroke, without overshooting at its peak.
        let mut blink = a.blink;
        if self.fitted_closure && blink > 0.8 {
            let t = ((blink - 0.8) / 0.16).min(1.);
            blink = 0.8 + t * (0.16 + t * (0.28 - 0.24 * t));
        }
        // Raise the lower margin as the cheek rises. Already lowered
        // glances need room under the pupil. Use only the remaining
        // travel, so a blink always lands at the same fitted seam.
        let squint = if self.fitted_closure {
            a.squint * (1. - blink)
        } else {
            0.
        };
        let mut upper_travel = blink;
        let mut lower_travel = blink;
        if squint > 0. {
            let down = self.optics.map_or(0., |(_, target)| {
                (-target.y / target.length().max(1e-5)).max(0.)
            });
            upper_travel += 0.045 * squint;
            lower_travel += 0.55 * squint * (1. - eyes::smoothstep(0.10, 0.40, down));
        }
        let mut upper_parent = parent;
        if self.fitted_closure && upper_travel > 0. {
            upper_parent *= Mat4::from_translation(
                self.head * Vec3::NEG_Z * (self.lid_clearance_m() * upper_travel),
            );
        }
        for side in 0..2 {
            let [upper, lower] = self.closure[side];
            m[UPPER_LID + side] = upper_parent * rotate(self.eyes[side], -upper * upper_travel);
            m[LOWER_LID + side] = parent * rotate(self.eyes[side], lower * lower_travel);
            let sign = if side == 0 { -1. } else { 1. };
            let smile = a.smile * (1. - (sign * a.smile_skew).max(0.));
            let lift = self.head * Vec3::new(sign * 0.0028, 0.004, 0.0005) * self.scale * smile;
            let gather =
                self.head * Vec3::new(-sign * 0.0035, 0., -0.0018) * self.scale * a.rounding;
            let corner = parent * Mat4::from_translation(lift + gather);
            m[UPPER_CORNER + side] = corner;
            m[LOWER_CORNER + side] = corner * jaw;
            m[BROW + side] = parent
                * Mat4::from_translation(
                    self.head * Vec3::new(0., 0.0038, 0.00015) * self.scale * a.brow[side],
                );
        }
        m
    }
}

impl FacialMotion {
    pub(super) fn animate(self, clip: &mut Clip, body: &HumanAssembly, speaker: Option<Speaker>) {
        let Some(rig) = &body.facial_rig else { return };
        if !self.valid() {
            return;
        }
        let lead = if rig.ongoing_attention() {
            pre_roll(self.seed)
        } else {
            0.
        };
        let track = Track::build(self, lead, rig.generator_version);
        if let Some(speaker) = speaker.filter(|_| rig.generator_version >= 458 && self.speaking) {
            speaker.inflect(clip, &track, self.seed);
        }
        let count = clip.0.len() - 1;
        let edge = usize::from(track.lead == 0.);
        for (i, f) in clip.0[edge..=count - edge].iter_mut().enumerate() {
            let a = track.at((i + edge) as f32 / count as f32);
            if a != Action::default() {
                f.face = Some(Box::new(rig.matrices(a, f.bones[4])));
            }
        }
    }
}

/// A speaker can mark a phrase with a dip, upward beat or sideways
/// inclination. Run on the recorded speech clock before skin admission, so
/// facial matrices, hair, landmarks and swept clothing see the same fitted turn.
pub(super) struct Speaker {
    pub amplitude: f32,
    pub neck: Vec3,
}

impl Speaker {
    fn inflect(&self, clip: &mut Clip, track: &Track, seed: u64) {
        let mut rng = stream(seed, u64::from_le_bytes(*b"TalkBeat"));
        let last = clip.0.len() - 1;
        let hz = last as f32 / track.seconds;
        for phrase in &track.accents {
            if phrase.duration < 0.46 || !rng.random_bool(0.81) {
                continue;
            }
            // A phrase can contain several mouth shapes. Emphasize one part
            // of the remark and leave the head free between accents.
            let duration = phrase.duration.min(rng.random_range(0.58..1.12));
            let start = phrase.start + rng.random_range(0.0..1.0) * (phrase.duration - duration)
                - track.lead;
            let side = rng.random_range(-1.0..1.0);
            let angles = match rng.random_range(0..5) {
                0 => Vec3::new(0.04 * side, rng.random_range(0.044..0.096), 0.025 * side),
                1 => Vec3::new(0.095 * side, -0.033, 0.079 * side),
                _ => Vec3::new(0.051 * side, rng.random_range(-0.132..-0.058), 0.036 * side),
            } * self.amplitude;
            let peak = rng.random_range(0.34..0.54);
            // An in-flight phrase can include either endpoint. Preserve the
            // original phase when only part of its head beat is in the clip.
            let edge = usize::from(track.lead == 0.);
            let from = ((start * hz).ceil() as usize).max(edge);
            let to = (((start + duration) * hz).ceil() as usize).min(last + 1 - edge);
            for (i, f) in clip.0.iter_mut().enumerate().take(to).skip(from) {
                let u = ((i as f32 / hz - start) / duration).clamp(0., 1.);
                let w = if u < peak {
                    u / peak
                } else {
                    (1. - u) / (1. - peak)
                };
                let v = angles * (w * w * (3. - 2. * w));
                let pivot = f.bones[4].transform_point3(self.neck);
                let q = f.head * Quat::from_euler(EulerRot::YXZ, v.x, v.y, v.z);
                let turn = pose::around(q * f.head.inverse(), pivot, pivot);
                f.bones[4] = turn * f.bones[4];
                f.joints[4] = turn.transform_point3(f.joints[4]);
                f.head = q;
            }
        }
    }
}

#[cfg(test)]
mod tests;
