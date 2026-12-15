//! A metric exposure schedule. Its RNG is private to the clip and addressed by global sample index.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalClip {
    pub interval_ms: IntervalMs,
    #[serde(default)]
    pub start: ClipStart,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalMs {
    pub uniform: [f64; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipStart {
    #[default]
    UniformValid,
}

/// Stable address in a dataset. An indexed request's sequence is its global sample index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipKey {
    pub dataset_seed: u64,
    pub sequence: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ExposureSchedule {
    start_ms: f64,
    interval_ms: f64,
    duration_ms: f64,
    count: u32,
}

impl ExposureSchedule {
    pub fn interval_ms(self) -> f64 {
        self.interval_ms
    }

    /// Round each independently computed metric instant once to the renderer's clock.
    pub fn positions(self) -> impl ExactSizeIterator<Item = f32> {
        (0..self.count).map(move |i| {
            ((self.start_ms + f64::from(i) * self.interval_ms) / self.duration_ms) as f32
        })
    }
}

impl TemporalClip {
    pub fn validate(&self, count: u32, duration_seconds: f64) -> Result<(), String> {
        let [min, max] = self.interval_ms.uniform;
        let duration_ms = duration_seconds * 1000.;
        if count == 0 || !duration_ms.is_finite() || duration_ms <= 0. {
            return Err(
                "temporal_clip requires positive playback_steps and a positive metric duration"
                    .into(),
            );
        }
        if !min.is_finite() || !max.is_finite() || min <= 0. || max < min {
            return Err(
                "temporal_clip.interval_ms.uniform must be finite, positive and ordered".into(),
            );
        }
        // Allow one binary64 rounding step for multiplication of decimal metric inputs.
        if f64::from(count - 1) * max > duration_ms.next_up() {
            return Err("longest temporal_clip exceeds indoor_camera.duration_seconds".into());
        }
        if count > 1 && min / duration_ms <= f64::from(f32::EPSILON) / 2. {
            return Err(
                "temporal_clip interval is too small for distinct normalized f32 exposure times"
                    .into(),
            );
        }
        Ok(())
    }

    pub fn sample(
        &self,
        key: ClipKey,
        count: u32,
        duration_seconds: f64,
    ) -> Result<ExposureSchedule, String> {
        self.validate(count, duration_seconds)?;
        // SplitMix64 finalizer. Domain and draw coordinates are part of the replay contract.
        fn mix(mut x: u64) -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        }
        let stream = mix(key.dataset_seed ^ 0x74636c69705f7631) ^ mix(key.sequence);
        let draw = |n: u64| {
            (mix(stream.wrapping_add(n.wrapping_mul(0x9e3779b97f4a7c15))) >> 11) as f64
                / 9_007_199_254_740_992.
        };
        let [min, max] = self.interval_ms.uniform;
        let interval_ms = min + (max - min) * draw(1);
        let duration_ms = duration_seconds * 1000.;
        let span_ms = f64::from(count - 1) * interval_ms;
        let available = (duration_ms - span_ms).max(0.);
        Ok(ExposureSchedule {
            start_ms: available * draw(2),
            interval_ms,
            duration_ms,
            count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy(lo: f64, hi: f64) -> TemporalClip {
        TemporalClip {
            interval_ms: IntervalMs { uniform: [lo, hi] },
            start: ClipStart::UniformValid,
        }
    }
    #[test]
    fn replay_is_addressed_and_has_one_cadence_per_clip() {
        let clip = policy(33., 125.);
        let times = |seed, sequence| {
            clip.sample(
                ClipKey {
                    dataset_seed: seed,
                    sequence,
                },
                8,
                4.,
            )
            .unwrap()
            .positions()
            .collect::<Vec<_>>()
        };
        assert_eq!(
            times(42, 19)
                .iter()
                .map(|t| t.to_bits())
                .collect::<Vec<_>>(),
            [
                0x3f5c52a6, 0x3f5f7581, 0x3f62985c, 0x3f65bb38, 0x3f68de13, 0x3f6c00ee, 0x3f6f23c9,
                0x3f7246a4
            ]
        );
        assert_ne!(times(43, 19), times(42, 19));
        let mut bins = [[0; 8]; 2];
        for sequence in (0..4096).rev() {
            let t = times(42, sequence);
            let interval = (t[1] - t[0]) * 4000.;
            let valid = 1. - 7. * interval / 4000.;
            assert!(t[0] >= 0. && t[7] <= 1.);
            assert!((33. - 0.001..=125. + 0.001).contains(&interval));
            for d in t.windows(2) {
                assert!(((d[1] - d[0]) * 4000. - interval).abs() < 0.001);
            }
            bins[0][((interval - 33.) * 8. / 92.) as usize] += 1;
            bins[1][(t[0] / valid * 8.) as usize] += 1;
        }
        for n in bins.into_iter().flatten() {
            assert!((400..620).contains(&n), "{n}");
        }
    }

    #[test]
    fn metric_limits_fixed_step_exact_fit_and_single_exposure() {
        let key = ClipKey {
            dataset_seed: 1234,
            sequence: 8,
        };
        assert_eq!(
            policy(250., 250.)
                .sample(key, 5, 1.)
                .unwrap()
                .positions()
                .collect::<Vec<_>>(),
            [0., 0.25, 0.5, 0.75, 1.]
        );
        let fixed = policy(125., 125.).sample(key, 4, 3.).unwrap();
        assert_eq!(fixed.interval_ms(), 125.);
        let decimal_fit = policy(100., 100.).sample(key, 8, 0.7).unwrap();
        assert_eq!(decimal_fit.positions().next(), Some(0.));
        assert_eq!(decimal_fit.positions().last(), Some(1.));
        let t = fixed.positions().collect::<Vec<_>>();
        assert!(t[0] > 0.);
        for d in t.windows(2) {
            assert!(((d[1] - d[0]) * 3000. - 125.).abs() < 0.001);
        }
        let one = policy(5000., 6000.)
            .sample(key, 1, 1.)
            .unwrap()
            .positions()
            .next()
            .unwrap();
        assert!(one > 0. && one < 1.);
        for (min, max, n, d) in [
            (33., 501., 3, 1.),
            (500., 500.00001, 3, 1.),
            (125., 33., 3, 1.),
            (0., 2., 1, 1.),
            (f64::NAN, 100., 1, 1.),
            (1., f64::INFINITY, 1, 1.),
            (1., 1., 0, 1.),
            (1., 1., 1, 0.),
            (1., 1., 1, f64::NAN),
            (0.0000001, 10., 3, 4.),
        ] {
            assert!(policy(min, max).sample(key, n, d).is_err());
        }
        assert_eq!(
            serde_json::from_str::<TemporalClip>(r#"{"interval_ms":{"uniform":[33,125]}}"#)
                .unwrap(),
            policy(33., 125.)
        );
        for json in [
            r#"{"interval_ms":{"uniform":[33]}}"#,
            r#"{"interval_ms":{"uniform":[33,125]},"start":"loop"}"#,
        ] {
            assert!(serde_json::from_str::<TemporalClip>(json).is_err());
        }
    }
}
