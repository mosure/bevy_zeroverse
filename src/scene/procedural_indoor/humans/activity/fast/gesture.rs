//! Timed upper-body strokes in seconds on the same clock as the room.
use super::*;
mod encounter;
mod passing;
mod phrasing;
pub use passing::PassingGreeting;
pub(super) use phrasing::vary_waves;
pub use phrasing::{WaveArc, WaveRhythm};

pub(super) fn smooth(t: f32, from: f32, to: f32) -> f32 {
    let x = ((t - from) / (to - from)).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeKind {
    Beat,
    OfferPalm,
    OpenHands,
    WristWave,
    ForearmWave,
    Reach,
    /// Carry the hand across the field of view to indicate a direction.
    Sweep,
    /// Both hands describe the width of something.
    Measure,
    /// Keep the elbow raised through several side-to-side greeting strokes.
    Greeting,
    /// Extend the index while the remaining fingers curl back towards the palm.
    Point,
    /// Name successive items by extending the index, middle and optionally ring finger.
    Count,
    /// Describe a small oval in front of the body with the index.
    TraceLoop,
    /// Lift a hand and hold it up to ask for attention.
    RaiseHand,
    /// Draw the fingers toward the palm to invite someone closer.
    Beckon,
    /// Lift a hand into view and flex the fingers while turning the wrist.
    HandStretch,
}

impl StrokeKind {
    fn fits(self, action: Action) -> bool {
        matches!(
            (action, self),
            (
                Action::Converse,
                Self::Beat
                    | Self::OfferPalm
                    | Self::OpenHands
                    | Self::Sweep
                    | Self::Measure
                    | Self::Point
                    | Self::Count
                    | Self::TraceLoop
                    | Self::Beckon
            ) | (
                Action::Wave,
                Self::WristWave
                    | Self::ForearmWave
                    | Self::Greeting
                    | Self::RaiseHand
                    | Self::Beckon
            ) | (
                Action::Walk,
                Self::Beat
                    | Self::HandStretch
                    | Self::OfferPalm
                    | Self::Sweep
                    | Self::Greeting
                    | Self::Point
                    | Self::WristWave
                    | Self::ForearmWave
                    | Self::Measure
                    | Self::Count
                    | Self::TraceLoop
                    | Self::Beckon
            ) | (
                Action::Reach,
                Self::Reach | Self::Point | Self::TraceLoop | Self::HandStretch
            )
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave_arc: Option<WaveArc>,
    /// Keep the active hand in gesture space during the transition to the next stroke.
    #[serde(default, skip_serializing_if = "steady")]
    pub carry_into_next: f32,
}

impl Stroke {
    pub(super) fn valid_shape(&self) -> bool {
        self.wave_arc
            .is_none_or(|a| self.kind.is_wave() && a.valid())
            && (0.0..=0.85).contains(&self.carry_into_next)
            && (1.0..=3.5).contains(&self.duration_s)
            && (0.30..=0.55).contains(&self.peak_fraction)
            && (0.06..=0.35).contains(&self.hold_fraction)
            && self.peak_fraction + self.hold_fraction <= 0.86
            && [self.width, self.height, self.other_hand]
                .into_iter()
                .all(|v| (0.0..=1.).contains(&v))
    }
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
    /// One travelling gesture addressed to a visible person along the route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passing_greeting: Option<PassingGreeting>,
    /// Strength of digit articulation relative to this actor's fitted resting hand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finger_expression: Option<f32>,
    pub strokes: Vec<Stroke>,
}

/// At the default gesture/locomotion weights, just under half of walkers
/// have occasional upper-body phrases. A locomotion-only policy has none.
pub(super) fn walking_gestures(seed: u64, h: &IndoorHuman, gesture: f32, locomotion: f32) -> bool {
    gesture > 0.
        && stream(
            seed ^ h.seed.rotate_left(31),
            u64::from_le_bytes(*b"WalkTalk"),
        )
        .random_bool(f64::from(gesture / (gesture + 0.30 * locomotion)))
}

/// Centre the active part of a travelling phrase on distance actually
/// covered. A long wait at a waypoint must not attract most of the gestures.
fn walk_start(
    route: &[RouteKey],
    earliest: f32,
    end: f32,
    duration: f32,
    rng: &mut impl Rng,
) -> Option<f32> {
    let latest = end - duration;
    if route.len() < 2 || earliest > latest {
        return None;
    }
    let hz = crate::human_motion::POSE_HZ;
    let from = gait::at(route, earliest * hz, |k| k.frame as f32).2;
    let to = gait::at(route, end * hz, |k| k.frame as f32).2;
    if to - from < 0.10 {
        return None;
    }
    let distance = from + (to - from).min(2.8) * rng.random_range(0.12..0.96);
    let i = route
        .partition_point(|k| k.distance_m < distance)
        .clamp(1, route.len() - 1);
    let (a, b) = (route[i - 1], route[i]);
    let u = (distance - a.distance_m) / (b.distance_m - a.distance_m);
    let middle = (a.frame as f32 + u * (b.frame - a.frame) as f32) / hz;
    Some((middle - 0.5 * duration).clamp(earliest, latest))
}

impl Take {
    /// Keep the gesture and idle controls independent. A blocked path can
    /// prompt a conversation with a real bystander, a glance around the room,
    /// or a quiet hand movement. No second route search is needed.
    pub(crate) fn wait_in_place(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        frames: usize,
        listener: Option<Listener>,
        allowed: &[Action],
    ) {
        self.route.clear();
        self.gaze_lead_seconds = 0.;
        self.walking_form = None;
        self.gestures = None;
        if listener.is_some() || !allowed.contains(&Action::Reach) {
            self.action = Action::Converse;
            self.amplitude *= 0.60;
            if scene.generator_version >= 376 {
                self.sample_gestures(scene.seed, h, frames, scene.generator_version);
                if let Some(g) = &mut self.gestures {
                    g.listener = listener;
                }
            }
            return;
        }
        let mut rng = stream(
            scene.seed ^ h.seed.rotate_left(31),
            u64::from_le_bytes(*b"WaitHere"),
        );
        if allowed.contains(&Action::Look) && rng.random_bool(0.58) {
            // Keep the shoulders involved. A further, neck-only clearance
            // attempt remains available in very tight spaces.
            self.action = Action::Look;
        } else {
            self.action = Action::Reach;
            self.amplitude = rng.random_range(0.84..0.99);
            self.gestures = Some(GestureSequence::hand_stretch(frames, self.lead, &mut rng));
        }
    }
}

impl GestureSequence {
    fn hand_stretch(frames: usize, lead: f32, rng: &mut impl Rng) -> Self {
        let end = (frames - 1) as f32 / crate::human_motion::POSE_HZ;
        let mut right_lead = lead > 0.;
        let mut strokes = Vec::new();
        let mut start_s = rng.random_range(0.0..0.85) * (end - 1.90).clamp(0., 1.40);
        while start_s + 1.85 <= end {
            let duration_s = rng.random_range(2.05..3.35_f32).min(end - start_s);
            strokes.push(Stroke {
                kind: StrokeKind::HandStretch,
                start_s,
                duration_s,
                peak_fraction: rng.random_range(0.36..0.43),
                hold_fraction: rng.random_range(0.26..0.34),
                right_lead,
                width: rng.random(),
                height: rng.random(),
                other_hand: 0.,
                wave_arc: None,
                carry_into_next: 0.,
            });
            right_lead ^= rng.random_bool(0.73);
            start_s += duration_s + rng.random_range(1.10..3.75);
        }
        Self {
            gaze_yaw_pitch: Vec2::ZERO,
            listener: None,
            passing_greeting: None,
            finger_expression: Some(rng.random_range(0.82..1.)),
            strokes,
        }
    }

    pub(super) fn sample(take: &Take, seed: u64, frames: usize, version: u32) -> Option<Self> {
        let expressive = version >= 398;
        let walking = take.action == Action::Walk && expressive;
        if !walking && !matches!(take.action, Action::Converse | Action::Wave | Action::Reach) {
            return None;
        }
        let mut rng = stream(seed, u64::from_le_bytes(*b"HandTalk"));
        let gaze_yaw_pitch =
            Vec2::new(rng.random_range(-0.49..0.49), rng.random_range(-0.16..0.12));
        let period = take.frequency_hz.recip().clamp(1.7, 4.7);
        let end = (frames - 1) as f32 / crate::human_motion::POSE_HZ;
        let mut start_s = if walking {
            0.
        } else {
            rng.random_range(-0.75..0.55)
        };
        let mut strokes = Vec::new();
        while start_s <= end {
            let duration_s = (period * rng.random_range(0.52..0.94)).clamp(1.16, 3.4);
            let kind = match take.action {
                Action::Walk => match rng.random_range(0..10) {
                    0..3 => StrokeKind::Greeting,
                    3..6 => StrokeKind::Beat,
                    6..8 => StrokeKind::OfferPalm,
                    _ => StrokeKind::Sweep,
                },
                Action::Converse if expressive => match rng.random_range(0..12) {
                    0..3 => StrokeKind::Beat,
                    3..6 => StrokeKind::OfferPalm,
                    6..8 => StrokeKind::OpenHands,
                    8..10 => StrokeKind::Sweep,
                    _ => StrokeKind::Measure,
                },
                Action::Converse => match rng.random_range(0..10) {
                    0..4 => StrokeKind::Beat,
                    4..8 => StrokeKind::OfferPalm,
                    _ => StrokeKind::OpenHands,
                },
                Action::Wave if expressive && rng.random_bool(0.42) => StrokeKind::Greeting,
                Action::Wave if rng.random_bool(0.55) => StrokeKind::WristWave,
                Action::Wave => StrokeKind::ForearmWave,
                _ => StrokeKind::Reach,
            };
            // Allow time to raise and lower an entire arm around the
            // repeated wrist strokes, including for quick speakers.
            let duration_s = if kind == StrokeKind::Greeting {
                duration_s.max(1.95)
            } else {
                duration_s
            };
            let duration_s = if walking {
                let duration = duration_s.min(end);
                let Some(start) = walk_start(&take.route, start_s, end, duration, &mut rng) else {
                    break;
                };
                start_s = start;
                duration
            } else {
                duration_s
            };
            let other_hand = match kind {
                StrokeKind::OpenHands | StrokeKind::Measure => rng.random_range(0.7..1.0),
                _ if walking => 0.,
                StrokeKind::Beat | StrokeKind::OfferPalm => rng.random_range(0.06..0.46),
                _ => rng.random_range(0.0..0.12),
            };
            strokes.push(Stroke {
                kind,
                start_s,
                duration_s,
                peak_fraction: if kind == StrokeKind::Greeting {
                    rng.random_range(0.36..0.39)
                } else {
                    rng.random_range(0.33..0.51)
                },
                hold_fraction: match kind {
                    StrokeKind::Beat => rng.random_range(0.07..0.15),
                    StrokeKind::Greeting => rng.random_range(0.30..0.35),
                    StrokeKind::WristWave | StrokeKind::ForearmWave => rng.random_range(0.22..0.33),
                    _ => rng.random_range(0.12..0.29),
                },
                right_lead: (take.lead > 0.)
                    ^ (take.action != Action::Wave && rng.random_bool(0.25)),
                width: rng.random(),
                height: rng.random(),
                other_hand,
                wave_arc: None,
                carry_into_next: 0.,
            });
            start_s += duration_s + (period * rng.random_range(0.16..0.73)).clamp(0.32, 2.5);
            if walking {
                start_s += rng.random_range(1.4..4.0);
            }
        }
        let finger_expression = (version >= 399 && !strokes.is_empty()).then(|| {
            let mut hands = stream(seed, u64::from_le_bytes(*b"HandForm"));
            for s in &mut strokes {
                let point = match s.kind {
                    StrokeKind::Sweep | StrokeKind::Reach => hands.random_bool(0.36),
                    StrokeKind::Beat => hands.random_bool(0.18),
                    _ => false,
                };
                if point {
                    s.kind = StrokeKind::Point;
                }
            }
            hands.random_range(0.68..1.)
        });
        if version >= 400 {
            phrasing::arrange(
                take.action,
                &mut strokes,
                &mut stream(seed, u64::from_le_bytes(*b"Phrasing")),
            );
        }
        if version >= 401 {
            let mut calls = stream(seed, u64::from_le_bytes(*b"CallHand"));
            for s in &mut strokes {
                if (s.kind.is_wave() && calls.random_bool(0.18))
                    || (s.kind == StrokeKind::OfferPalm && calls.random_bool(0.15))
                {
                    s.kind = StrokeKind::Beckon;
                    s.wave_arc = None;
                    s.hold_fraction = calls.random_range(0.26..0.34);
                } else if take.action == Action::Wave
                    && s.kind == StrokeKind::ForearmWave
                    && calls.random_bool(0.28)
                {
                    s.kind = StrokeKind::RaiseHand;
                    s.wave_arc = None;
                    s.hold_fraction = calls.random_range(0.25..0.34);
                }
            }
        }
        if version >= 402 {
            vary_waves(&mut strokes, seed);
        }
        (!strokes.is_empty()).then_some(Self {
            gaze_yaw_pitch,
            listener: None,
            passing_greeting: None,
            finger_expression,
            strokes,
        })
    }

    pub(super) fn valid(&self, take: &Take, frames: usize, scene: &IndoorManifest) -> bool {
        let hand_stretch_version = if take.action == Action::Walk {
            460
        } else {
            459
        };
        self.gaze_yaw_pitch.is_finite()
            && self
                .finger_expression
                .is_none_or(|a| (0.0..=1.).contains(&a))
            && (take.action != Action::Walk
                || take.walking_form.is_some_and(|w| w.carriage.is_some()))
            && self.gaze_yaw_pitch.abs().cmple(Vec2::new(1., 0.55)).all()
            && self.listener.is_none_or(|l| {
                matches!(take.action, Action::Wave | Action::Converse)
                    && l.head_local_m.is_finite()
                    && l.actor_id != take.actor_id
                    && scene.humans.iter().any(|h| h.id == l.actor_id)
            })
            && self
                .passing_greeting
                .is_none_or(|g| g.valid(self, take, scene))
            && (1..=48).contains(&self.strokes.len())
            && self.strokes.iter().all(|s| {
                s.kind.fits(take.action)
                    && (s.kind != StrokeKind::HandStretch
                        || (scene.generator_version >= hand_stretch_version && s.other_hand == 0.))
                    && (!matches!(
                        s.kind,
                        StrokeKind::Point
                            | StrokeKind::Count
                            | StrokeKind::TraceLoop
                            | StrokeKind::Beckon
                            | StrokeKind::HandStretch
                    ) || self.finger_expression.is_some())
                    && s.valid_shape()
                    && (s.carry_into_next == 0. || take.action == Action::Converse)
                    && (-1.0..=(frames - 1) as f32 / 20.).contains(&s.start_s)
            })
            && self.strokes.windows(2).all(|w| {
                let end = w[0].start_s + w[0].duration_s;
                end <= w[1].start_s && (w[0].carry_into_next == 0. || w[1].start_s - end <= 1.40)
            })
            && self.strokes.last().is_some_and(|s| s.carry_into_next == 0.)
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
    let passing = scene.generator_version >= 402;
    if !takes.iter().any(|t| {
        t.gestures.is_some()
            && (matches!(t.action, Action::Converse | Action::Wave)
                || (passing && t.action == Action::Walk))
    }) {
        return;
    }
    let mut audience = Audience::new(takes);
    for take in takes {
        let Some(g) = &mut take.gestures else {
            continue;
        };
        let Some(h) = scene.humans.iter().find(|p| p.id == take.actor_id) else {
            continue;
        };
        match take.action {
            Action::Converse | Action::Wave => g.listener = audience.listener(scene, h),
            Action::Walk if passing => audience.greet_in_passing(scene, h, &take.route, g),
            _ => {}
        }
    }
}

pub(crate) struct Audience {
    changing_position: Vec<usize>,
    sight: sight::Sightlines,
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
            sight: default(),
        }
    }

    /// Earlier rejected walks can leave a settled, fitted speaker. Never
    /// address a person whose route has not been decided yet.
    pub(crate) fn settled(&mut self, id: usize) {
        self.changing_position.retain(|&moving| moving != id);
    }

    fn available(&self, scene: &IndoorManifest, h: &IndoorHuman, peer: &IndoorHuman) -> bool {
        let mobile_seat = scene.indoor_motion.is_some()
            && peer.chair.is_some()
            && peer.waiting_seat().is_none()
            && peer.worktop_contact.is_none();
        peer.id != h.id
            && peer.neighbor == h.neighbor
            && !mobile_seat
            && peer.exercise_support().is_none()
            && !self.changing_position.contains(&peer.id)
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
            if !self.available(scene, h, peer) {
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
            if !self.sight.visible(scene, h, peer.id, eye, world) {
                continue;
            }
            // Prefer a peer already looking this way, including a newly
            // fitted conversation partner. A greeting can still call out to
            // someone who has not yet turned around.
            let priority = if scene.generator_version >= 458 {
                let attention = sight::facing(peer, eye).max(0.);
                (0.10 + attention.powi(4)) / distance
            } else {
                1. / distance
            };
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
