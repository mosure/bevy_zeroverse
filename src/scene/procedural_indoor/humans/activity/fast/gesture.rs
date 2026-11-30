//! Timed upper-body strokes in seconds on the same clock as the room.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeKind {
    Beat,
    OfferPalm,
    OpenHands,
    WristWave,
    ForearmWave,
    Reach,
}

impl StrokeKind {
    fn fits(self, action: Action) -> bool {
        matches!(
            (action, self),
            (
                Action::Converse,
                Self::Beat | Self::OfferPalm | Self::OpenHands
            ) | (Action::Wave, Self::WristWave | Self::ForearmWave)
                | (Action::Reach, Self::Reach)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    pub kind: StrokeKind,
    pub start_s: f32,
    pub duration_s: f32,
    /// Fractions of the stroke used to arrive at and then hold its target.
    pub peak_fraction: f32,
    pub hold_fraction: f32,
    pub right_lead: bool,
    /// Horizontal sweep and shoulder-relative elevation of the hand target.
    pub width: f32,
    pub height: f32,
    pub other_hand: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Listener {
    pub actor_id: usize,
    pub head_local_m: Vec3,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GestureSequence {
    /// Fallback sightline relative to the fitted chest, in radians.
    pub gaze_yaw_pitch: Vec2,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listener: Option<Listener>,
    pub strokes: Vec<Stroke>,
}

impl GestureSequence {
    pub(super) fn sample(take: &Take, seed: u64, frames: usize) -> Option<Self> {
        if !matches!(take.action, Action::Converse | Action::Wave | Action::Reach) {
            return None;
        }
        let mut rng = stream(seed, u64::from_le_bytes(*b"HandTalk"));
        let gaze_yaw_pitch =
            Vec2::new(rng.random_range(-0.49..0.49), rng.random_range(-0.16..0.12));
        let period = take.frequency_hz.recip().clamp(1.7, 4.7);
        let mut start_s = rng.random_range(-0.75..0.55);
        let mut strokes = Vec::new();
        while start_s <= (frames - 1) as f32 / 20. {
            let duration_s = (period * rng.random_range(0.52..0.94)).clamp(1.16, 3.4);
            let kind = match take.action {
                Action::Converse => match rng.random_range(0..10) {
                    0..4 => StrokeKind::Beat,
                    4..8 => StrokeKind::OfferPalm,
                    _ => StrokeKind::OpenHands,
                },
                Action::Wave if rng.random_bool(0.55) => StrokeKind::WristWave,
                Action::Wave => StrokeKind::ForearmWave,
                _ => StrokeKind::Reach,
            };
            let other_hand = match kind {
                StrokeKind::OpenHands => rng.random_range(0.7..1.0),
                StrokeKind::Beat | StrokeKind::OfferPalm => rng.random_range(0.06..0.46),
                _ => rng.random_range(0.0..0.12),
            };
            strokes.push(Stroke {
                kind,
                start_s,
                duration_s,
                peak_fraction: rng.random_range(0.33..0.51),
                hold_fraction: match kind {
                    StrokeKind::Beat => rng.random_range(0.07..0.15),
                    StrokeKind::WristWave | StrokeKind::ForearmWave => rng.random_range(0.22..0.33),
                    _ => rng.random_range(0.12..0.29),
                },
                right_lead: (take.lead > 0.)
                    ^ (take.action != Action::Wave && rng.random_bool(0.25)),
                width: rng.random(),
                height: rng.random(),
                other_hand,
            });
            start_s += duration_s + (period * rng.random_range(0.16..0.73)).clamp(0.32, 2.5);
        }
        Some(Self {
            gaze_yaw_pitch,
            listener: None,
            strokes,
        })
    }

    pub(super) fn valid(&self, take: &Take, frames: usize, scene: &IndoorManifest) -> bool {
        self.gaze_yaw_pitch.is_finite()
            && self.gaze_yaw_pitch.abs().cmple(Vec2::new(1., 0.55)).all()
            && self.listener.is_none_or(|l| {
                matches!(take.action, Action::Wave | Action::Converse)
                    && l.head_local_m.is_finite()
                    && l.actor_id != take.actor_id
                    && scene.humans.iter().any(|h| h.id == l.actor_id)
            })
            && (1..=48).contains(&self.strokes.len())
            && self.strokes.iter().all(|s| {
                s.kind.fits(take.action)
                    && (-1.0..=(frames - 1) as f32 / 20.).contains(&s.start_s)
                    && (1.0..=3.5).contains(&s.duration_s)
                    && (0.30..=0.55).contains(&s.peak_fraction)
                    && (0.06..=0.35).contains(&s.hold_fraction)
                    && s.peak_fraction + s.hold_fraction <= 0.86
                    && [s.width, s.height, s.other_hand]
                        .into_iter()
                        .all(|v| (0.0..=1.).contains(&v))
            })
            && self
                .strokes
                .windows(2)
                .all(|w| w[0].start_s + w[0].duration_s <= w[1].start_s)
    }

    pub(super) fn at(&self, t: f32) -> Option<(&Stroke, f32)> {
        let i = self
            .strokes
            .partition_point(|s| s.start_s <= t)
            .checked_sub(1)?;
        let s = &self.strokes[i];
        let progress = (t - s.start_s) / s.duration_s;
        (progress < 1.).then_some((s, progress))
    }
}

/// A fixed gaze target must remain at its station. Exclude moving rigs, seats
/// that can roll and walking routes. Ray tests are only needed for close peers
/// within neck range, once per take, before constructing the clips.
pub(super) fn assign_listeners(scene: &IndoorManifest, takes: &mut [Take]) {
    if !takes
        .iter()
        .any(|t| matches!(t.action, Action::Converse | Action::Wave))
    {
        return;
    }
    let mut audience = Audience::new(takes);
    for take in takes {
        if let Some(g) = take
            .gestures
            .as_mut()
            .filter(|_| matches!(take.action, Action::Converse | Action::Wave))
        {
            if let Some(h) = scene.humans.iter().find(|p| p.id == take.actor_id) {
                g.listener = audience.listener(scene, h);
            }
        }
    }
}

type SightBlocker = (Option<usize>, (Vec3, Vec3));

pub(crate) struct Audience {
    changing_position: Vec<usize>,
    blockers: Option<Vec<SightBlocker>>,
}

impl Audience {
    pub(crate) fn new(takes: &[Take]) -> Self {
        Self {
            changing_position: takes
                .iter()
                .filter(|t| {
                    matches!(
                        t.action,
                        Action::Walk | Action::PickUp | Action::FloorReach | Action::Bend
                    )
                })
                .map(|t| t.actor_id)
                .collect(),
            blockers: None,
        }
    }

    pub(crate) fn listener(&mut self, scene: &IndoorManifest, h: &IndoorHuman) -> Option<Listener> {
        let tf = h.transform();
        let head = h.joints[4];
        let eye = tf.transform_point(head);
        let chest = super::super::super::rig::cranial_rotation(&h.joints, 0.);
        let mut rng = stream(h.seed ^ scene.seed, u64::from_le_bytes(*b"Audience"));
        let mut weight = 0.;
        let mut listener = None;
        for peer in &scene.humans {
            let mobile_seat = scene.indoor_motion.is_some()
                && peer.chair.is_some()
                && peer.waiting_seat().is_none()
                && peer.worktop_contact.is_none();
            if peer.id == h.id
                || peer.neighbor != h.neighbor
                || mobile_seat
                || peer.exercise_support().is_some()
                || self.changing_position.contains(&peer.id)
            {
                continue;
            }
            let world = peer.transform().transform_point(peer.joints[4]);
            let local = tf.rotation.inverse() * (world - tf.translation);
            let d = chest.inverse() * (local - head);
            let distance = d.length_squared();
            if !(0.75_f32.powi(2)..=4.5_f32.powi(2)).contains(&distance)
                || -d.z < 0.
                || d.x.abs() > -d.z * 1.06
                || d.y.abs() > d.xz().length() * 0.47
            {
                continue;
            }
            if !h.neighbor
                && scene.envelope.as_ref().is_some_and(|e| {
                    !crate::scene::procedural_indoor::envelope::polygon::segment_inside(
                        &e.footprint,
                        eye.xz(),
                        world.xz(),
                        0.,
                    )
                })
            {
                continue;
            }
            let blockers = self.blockers.get_or_insert_with(|| {
                scene
                    .camera_obstacles()
                    .into_iter()
                    .map(|b| (None, b))
                    .chain(scene.objects.iter().map(|o| (None, o.bounds())))
                    .chain(scene.humans.iter().map(|p| (Some(p.id), p.bounds())))
                    .collect()
            });
            if blockers.iter().any(|&(id, (lo, hi))| {
                id != Some(h.id)
                    && id != Some(peer.id)
                    && crate::scene::procedural_indoor::layout::segment_hits_box(eye, world, lo, hi)
            }) {
                continue;
            }
            let priority = 1. / distance;
            weight += priority;
            if rng.random_range(0.0..weight) < priority {
                listener = Some(Listener {
                    actor_id: peer.id,
                    head_local_m: local,
                });
            }
        }
        listener
    }
}
