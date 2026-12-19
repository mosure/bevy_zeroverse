//! Seekable speech and listener reactions. An accent lasts at most 2.8 s at
//! 4.4 beats/s. Include the phase offset and a following target for blending.
//! The arrays are generated once, and lookup has no playback state.
use super::*;

const BEATS: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct Phrase {
    sounds: Option<[MouthShape; BEATS]>,
    pub(super) stress: f32,
    emphasis: f32,
    skew: f32,
    anticipation: f32,
    follow: f32,
    hold: f32,
}

impl Phrase {
    pub(super) fn sample(r: &mut impl Rng, speaking: bool) -> Self {
        let sounds = speaking.then(|| {
            use MouthShape::*;
            let mut previous = None;
            std::array::from_fn(|_| {
                let mut next = MouthShape::sample(r);
                // A closure releases into a vowel. Avoid long runs of
                // identical targets without a rejection loop or transcript.
                if matches!(previous, Some(Closed | Tip)) {
                    next = [Open, Spread, Rounded][r.random_range(0..3)];
                } else if previous == Some(next) {
                    next = match r.random_range(0..4) {
                        0 => Tip,
                        1 => Closed,
                        2 if next != Spread => Spread,
                        2 => Open,
                        _ if next != Rounded => Rounded,
                        _ => Open,
                    };
                }
                previous = Some(next);
                next
            })
        });
        Self {
            sounds,
            stress: r.random_range(0.24..0.77),
            emphasis: r.random_range(0.26..0.74),
            skew: r.random_range(-0.31..0.31),
            anticipation: r.random_range(0.065..0.22),
            follow: r.random_range(-0.043..0.043),
            hold: r.random_range(0.24..0.47),
        }
    }

    pub(super) fn apply(&self, b: &Accent, u: f32, envelope: f32, syllable: f32, a: &mut Action) {
        let ease = |x| eyes::smoothstep(0., 1., x);
        let swell = |t: f32| {
            let dt = t - self.stress;
            1. - ease(dt.abs() / if dt < 0. { 0.28 } else { 0.41 })
        };
        // Eyes join the smile over a whole phrase. Brows can anticipate
        // the strongest syllable, with slightly different left/right timing.
        a.smile *= 0.77 + 0.23 * swell(u - 0.055);
        a.smile_skew = self.skew * envelope;
        for (i, sign) in [-1., 1.].into_iter().enumerate() {
            let weight = swell(u + 0.083 + sign * self.follow);
            a.brow[i] *= 1. - self.emphasis * (1. - weight);
        }

        let Some(shapes) = &self.sounds else { return };
        let beat = syllable / TAU;
        let i = beat.floor() as usize;
        debug_assert!(beat >= 0. && i + 1 < BEATS);
        let x = shapes[i].target();
        let y = shapes[i + 1].target();
        let blend = |hold| ease((beat.fract() - hold) / (1. - hold));
        let shape = x.lerp(y, blend(self.hold));
        // Rounding and a tongue lift can start before the next jaw
        // position. Finish at the target so arbitrary seeks are continuous
        // through a beat boundary, including a complete lip closure.
        let early = blend(self.hold - self.anticipation);
        let gain = envelope * b.opening;
        let weight = 1. - 0.32 * self.emphasis * (1. - swell(u));
        a.jaw = gain * shape.x * weight * (0.85 - 0.15 * syllable.cos());
        a.rounding = gain * (x.y + (y.y - x.y) * early);
        a.upper_lip_lift = gain * shape.z;
        a.tongue = gain * (x.w + (y.w - x.w) * early);
        // The mouth narrows on rounded vowels and broadens on spread ones.
        a.smile *= 1. - 0.44 * a.rounding;
        a.smile += 0.27 * a.upper_lip_lift * (1. - a.smile);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_remarks_continue_past_six_targets_and_listeners_react_without_articulating() {
        let (mut pairs, mut changes) = (0, 0);
        let mut skew = [0; 2];
        let mut brow_peaks = 0;
        let mut remarks = 0;
        let mut at_rest = 0;
        for seed in 0..128 {
            for speaking in [false, true] {
                let motion = FacialMotion {
                    seed,
                    seconds: 20.,
                    speaking,
                    articulated: true,
                };
                let track = Track::ongoing(motion);
                let prior = Track::build(motion, track.lead, PHRASE_VERSION - 1);
                assert_eq!(prior.accents.len(), track.accents.len());
                for (b, old) in track.accents.iter().zip(&prior.accents) {
                    assert_eq!(
                        (b.start, b.duration, b.pace, b.phase),
                        (old.start, old.duration, old.pace, old.phase)
                    );
                    let Delivery::Phrase(p) = b.delivery else {
                        panic!("missing phrase")
                    };
                    assert!(matches!(old.delivery, Delivery::Original(_)));
                    assert_eq!(p.sounds.is_some(), speaking);
                    let at = |u| track.at_seconds(b.start + b.duration * u);
                    if b.brow[0].abs() > 0.2 {
                        remarks += 1;
                        let [x, y, z] = [0.25, 0.5, 0.70].map(|u| at(u).brow[0].abs());
                        brow_peaks += usize::from(x.max(y).max(z) - x.min(y).min(z) > 0.04);
                    }
                    let Some(shapes) = p.sounds else { continue };
                    for pair in shapes.windows(2) {
                        assert_ne!(pair[0], pair[1]);
                    }
                    let beat =
                        |t: f32| b.pace * t + (b.phase + 0.58 * (4.1 * t + b.phase).sin()) / TAU;
                    let first = beat(0.).ceil() as usize;
                    let last = beat(b.duration).floor() as usize;
                    assert!(last + 1 < shapes.len());
                    for i in first..last.saturating_sub(5) {
                        pairs += 1;
                        changes += usize::from(shapes[i] != shapes[i + 6]);
                    }
                }
                for frame in (0..=600).rev() {
                    let u = frame as f32 / 600.;
                    let a = track.at(u);
                    assert_eq!(a.blink, prior.at(u).blink);
                    if !speaking {
                        assert_eq!([a.jaw, a.rounding, a.upper_lip_lift, a.tongue], [0.; 4]);
                    }
                    at_rest += usize::from(a == Action::default());
                    if a.smile.abs() > 0.35 && a.smile_skew.abs() > 0.18 {
                        skew[usize::from(a.smile_skew > 0.)] += 1;
                    }
                }
            }
        }
        println!("Spoken targets six beats apart: {changes}/{pairs} different, brow variation {brow_peaks}/{remarks}, left/right emphasis {skew:?}, rest {at_rest}");
        assert!(pairs > 200 && changes * 10 > pairs * 6);
        assert!(brow_peaks * 10 > remarks * 8);
        assert!(skew.iter().all(|&k| k > 1000) && at_rest > 10000);
    }

    #[test]
    fn independent_lip_and_tongue_transitions_remain_continuous_on_rewind() {
        let mut peak = 0.0_f32;
        for seed in 0..32 {
            let track = Track::ongoing(FacialMotion {
                seed,
                seconds: 10.,
                speaking: true,
                articulated: true,
            });
            let channels = |a: Action| {
                [
                    a.jaw,
                    a.rounding,
                    a.tongue,
                    a.upper_lip_lift,
                    a.smile,
                    a.smile_skew,
                    a.brow[0],
                    a.brow[1],
                ]
            };
            let mut prior = channels(track.at(1.));
            for frame in (0..5000).rev() {
                let a = track.at(frame as f32 / 5000.);
                let current = channels(a);
                for (x, y) in prior.into_iter().zip(current) {
                    assert!((-1.0..=1.).contains(&y));
                    peak = peak.max((x - y).abs());
                }
                prior = current;
            }
        }
        println!("Maximum channel step in 2 ms {peak}");
        assert!(peak < 0.056);
    }
}
