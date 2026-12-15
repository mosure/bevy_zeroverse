use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveArc {
    /// Signed frequency in cycles/second. The sign sets the initial sweep direction.
    pub frequency_hz: f32,
    /// Inclination of the side-to-side gesture in the actor's frontal plane.
    pub incline_rad: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rhythm: Option<WaveRhythm>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveRhythm {
    /// Positive starts quicker and slows down. The integrated cycle count is constant.
    pub initial_rate_bias: f32,
    /// Positive starts with a smaller sweep, negative diminishes the final sweep.
    pub amplitude_change: f32,
    /// Strength of a finger wave. The sign chooses which end of the hand leads.
    #[serde(default, skip_serializing_if = "steady")]
    pub finger_roll: f32,
}

impl WaveRhythm {
    pub(super) fn sample(rng: &mut impl Rng) -> Self {
        Self {
            initial_rate_bias: rng.random_range(-0.38..0.42),
            amplitude_change: rng.random_range(-0.48..0.33),
            finger_roll: 0.,
        }
    }
}

impl WaveArc {
    pub(super) fn valid(self) -> bool {
        (0.85..=2.25).contains(&self.frequency_hz.abs())
            && self.incline_rad.abs() <= 0.75
            && self.rhythm.is_none_or(|r| {
                r.initial_rate_bias.abs() <= 0.45
                    && r.amplitude_change.abs() <= 0.50
                    && r.finger_roll.abs() <= 0.90
            })
    }

    pub(super) fn in_passing(rng: &mut impl Rng) -> Self {
        let frequency_hz =
            rng.random_range(1.18..1.88) * if rng.random_bool(0.5) { -1. } else { 1. };
        let incline_rad = rng.random_range(-0.52..0.52);
        let mut rhythm = WaveRhythm::sample(rng);
        rhythm.finger_roll = StrokeKind::WristWave.sample_finger_roll(rng);
        Self {
            frequency_hz,
            incline_rad,
            rhythm: Some(rhythm),
        }
    }

    pub(in super::super) fn sweep(self, seconds: f32, span: f32) -> f32 {
        let u = (seconds / span).clamp(0., 1.);
        let phase = self.elapsed(seconds, span, u);
        let mut gain = 1.;
        if let Some(r) = self.rhythm {
            gain -= r.amplitude_change.max(0.) * (1. - u) + (-r.amplitude_change).max(0.) * u;
        }
        (TAU * self.frequency_hz * phase).sin() * gain
    }

    fn elapsed(self, seconds: f32, span: f32, u: f32) -> f32 {
        self.rhythm.map_or(seconds, |r| {
            seconds + span * r.initial_rate_bias * u * (1. - u)
        })
    }

    pub(in super::super) fn finger_curls(
        self,
        seconds: f32,
        span: f32,
        envelope: f32,
    ) -> Option<[f32; 4]> {
        let roll = self.rhythm?.finger_roll;
        if roll == 0. || envelope == 0. {
            return None;
        }
        let cycles =
            self.frequency_hz.abs() * self.elapsed(seconds, span, (seconds / span).clamp(0., 1.));
        Some(std::array::from_fn(|i| {
            let order = if roll > 0. { i } else { 3 - i };
            let phase = TAU * (cycles - 0.085 * order as f32);
            0.5 * roll.abs() * envelope * (1. - phase.cos())
        }))
    }
}

pub(in super::super) fn vary_waves(strokes: &mut [Stroke], seed: u64) {
    let mut rng = stream(seed, u64::from_le_bytes(*b"WavePace"));
    let mut fingers = stream(seed, u64::from_le_bytes(*b"WaveHand"));
    for s in strokes {
        if let Some(arc) = &mut s.wave_arc {
            let mut rhythm = WaveRhythm::sample(&mut rng);
            rhythm.finger_roll = s.kind.sample_finger_roll(&mut fingers);
            arc.rhythm = Some(rhythm);
        }
    }
}
impl StrokeKind {
    fn sample_finger_roll(self, rng: &mut impl Rng) -> f32 {
        let probability = match self {
            Self::WristWave => 0.48,
            Self::ForearmWave => 0.22,
            Self::Greeting => 0.14,
            _ => return 0.,
        };
        if rng.random_bool(probability) {
            let strength = rng.random_range(0.50..0.84);
            if rng.random_bool(0.5) {
                strength
            } else {
                -strength
            }
        } else {
            0.
        }
    }

    pub(in super::super) fn is_wave(self) -> bool {
        matches!(self, Self::Greeting | Self::ForearmWave | Self::WristWave)
    }
}

/// Add phrasing on a separate stream after choosing the original stroke times.
/// A seek or an unrelated camera draw never advances a gesture RNG.
pub(super) fn arrange(action: Action, strokes: &mut [Stroke], rng: &mut impl Rng) {
    for s in &mut *strokes {
        let walking = action == Action::Walk;
        s.kind = match s.kind {
            StrokeKind::Greeting if walking && rng.random_bool(0.37) => {
                if rng.random_bool(0.5) {
                    StrokeKind::WristWave
                } else {
                    StrokeKind::ForearmWave
                }
            }
            StrokeKind::Beat | StrokeKind::OfferPalm
                if s.duration_s >= 1.70 && rng.random_bool(0.33) =>
            {
                StrokeKind::Count
            }
            StrokeKind::Sweep | StrokeKind::Point
                if s.duration_s >= 1.55 && rng.random_bool(0.38) =>
            {
                StrokeKind::TraceLoop
            }
            StrokeKind::OfferPalm if walking && rng.random_bool(0.33) => StrokeKind::Measure,
            kind => kind,
        };
        if s.kind.is_wave() {
            let hz = rng.random_range(0.95..2.12);
            s.wave_arc = Some(WaveArc {
                frequency_hz: if rng.random_bool(0.5) { hz } else { -hz },
                incline_rad: rng.random_range(-0.64..0.64),
                rhythm: None,
            });
        }
        if matches!(s.kind, StrokeKind::Count | StrokeKind::TraceLoop) {
            s.peak_fraction = rng.random_range(0.30..0.36);
            s.hold_fraction = rng.random_range(0.29..0.35);
        }
        if walking && s.kind == StrokeKind::Measure {
            s.other_hand = rng.random_range(0.72..0.96);
        } else if walking && !s.kind.is_wave() && rng.random_bool(0.28) {
            s.other_hand = rng.random_range(0.24..0.55);
        }
    }
    if action == Action::Converse {
        for i in 1..strokes.len() {
            let next = strokes[i].start_s;
            let previous = &mut strokes[i - 1];
            if next - (previous.start_s + previous.duration_s) <= 1.4 && rng.random_bool(0.74) {
                previous.carry_into_next = rng.random_range(0.53..0.83);
            }
        }
    }
}

impl GestureSequence {
    /// A lift can finish on a ready hand or pass to the opposite hand. Interpolate
    /// shoulder-relative goals before IK so the arm segments keep their lengths.
    pub(in super::super) fn standing_at(&self, t: f32) -> (Option<(&Stroke, f32)>, [f32; 2]) {
        let Some(i) = self
            .strokes
            .partition_point(|s| s.start_s <= t)
            .checked_sub(1)
        else {
            return (None, [0.; 2]);
        };
        let s = &self.strokes[i];
        let u = (t - s.start_s) / s.duration_s;
        let active = (u < 1.).then_some((s, u));
        let pair = if u < 0.49 {
            i.checked_sub(1).map(|j| (&self.strokes[j], s))
        } else {
            self.strokes.get(i + 1).map(|next| (s, next))
        };
        let Some((from, to)) = pair.filter(|(a, _)| a.carry_into_next > 0.) else {
            return (active, [0.; 2]);
        };
        let end = from.start_s + from.duration_s;
        let rise = smoothstep((t - end) / (0.45 * from.duration_s) + 1.);
        let fall = 1. - smoothstep((t - to.start_s) / (0.48 * to.duration_s));
        let across = smoothstep((t - end) / (to.start_s - end).max(0.001));
        let readiness = |s: &Stroke, i| {
            if usize::from(s.right_lead) == i {
                1.
            } else {
                s.other_hand
            }
        };
        (
            active,
            std::array::from_fn(|i| {
                let a = readiness(from, i);
                from.carry_into_next * rise * fall * (a + (readiness(to, i) - a) * across)
            }),
        )
    }
}

fn smoothstep(u: f32) -> f32 {
    let x = u.clamp(0., 1.);
    x * x * (3. - 2. * x)
}
