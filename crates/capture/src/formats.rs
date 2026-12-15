//! Native camera formats. Sampling is keyed by room seed and logical camera ID.
//! Pinhole optics preserve vertical FOV. Fisheyes preserve their angular diameter
//! and existing calibrated footprint convention (including a fully contained circular disk).
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraExtent {
    pub width: u32,
    pub height: u32,
}
impl CameraExtent {
    pub fn size(self) -> [u32; 2] {
        [self.width, self.height]
    }
    pub fn aspect(self) -> f32 {
        self.width as f32 / self.height as f32
    }
    pub fn validate(self) -> Result<(), String> {
        if self.size().iter().all(|d| (1..=16384).contains(d)) {
            Ok(())
        } else {
            Err("native camera dimensions must be in 1..=16384".into())
        }
    }
    /// RGBA32F texture-to-buffer rows satisfy WebGPU's 256-byte alignment.
    pub fn padded_width(self) -> u32 {
        self.width.div_ceil(16) * 16
    }
    pub fn plane_bytes(self) -> u64 {
        u64::from(self.padded_width()) * u64::from(self.height) * 16
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightedFormat {
    pub width: u32,
    pub height: u32,
    pub weight: u32,
}
impl WeightedFormat {
    fn extent(&self) -> CameraExtent {
        CameraExtent {
            width: self.width,
            height: self.height,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CameraFormatPolicy {
    Fixed {
        width: u32,
        height: u32,
    },
    Weighted {
        choices: Vec<WeightedFormat>,
    },
    /// Uniform, independent integer dimensions on the lattice anchored at each minimum.
    Range {
        width: [u32; 2],
        height: [u32; 2],
        #[serde(default = "one")]
        step: u32,
    },
    /// Sample a native height, then a uniformly chosen integer width whose
    /// width/height ratio lies inside the closed interval. No rejected draws.
    AspectRange {
        height: [u32; 2],
        aspect_ratio: [f64; 2],
        #[serde(default = "one")]
        step: u32,
    },
    /// An ordered bank for exact replay, indexed by stable logical camera ID.
    PerCamera {
        extents: Vec<CameraExtent>,
    },
}
fn one() -> u32 {
    1
}
impl CameraFormatPolicy {
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Fixed { width, height } => CameraExtent {
                width: *width,
                height: *height,
            }
            .validate(),
            Self::Weighted { choices } => {
                if choices.is_empty() || choices.len() > 256 {
                    return Err("camera format policy requires 1..=256 weighted choices".into());
                }
                for c in choices {
                    c.extent().validate()?;
                    if c.weight == 0 {
                        return Err("camera format weights must be positive".into());
                    }
                }
                Ok(())
            }
            Self::Range {
                width,
                height,
                step,
            } => {
                for r in [width, height] {
                    if r[0] == 0 || r[0] > r[1] || r[1] > 16384 || *step == 0 {
                        return Err("invalid native camera format range or step".into());
                    }
                }
                Ok(())
            }
            Self::AspectRange {
                height,
                aspect_ratio: [lo, hi],
                step,
            } => {
                if height[0] == 0
                    || height[0] > height[1]
                    || height[1] > 16384
                    || *step == 0
                    || !lo.is_finite()
                    || !hi.is_finite()
                    || *lo <= 0.
                    || lo > hi
                {
                    return Err("invalid camera height or aspect ratio interval".into());
                }
                let largest = height[0] + (height[1] - height[0]) / step * step;
                if (f64::from(largest) * hi).floor() > 16384. {
                    return Err("native aspect range exceeds the maximum camera width".into());
                }
                // Wider intervals necessarily contain an integer. Only narrow
                // intervals, including a fixed ratio, need a lattice check.
                for h in (height[0]..=largest)
                    .step_by(*step as usize)
                    .take_while(|&h| f64::from(h) * (hi - lo) < 1.)
                {
                    if (f64::from(h) * lo).ceil() > (f64::from(h) * hi).floor() {
                        return Err(
                            "camera aspect range has no integer width at a sampled height".into(),
                        );
                    }
                }
                Ok(())
            }
            Self::PerCamera { extents } => {
                if extents.is_empty() || extents.len() > 256 {
                    return Err("camera format bank requires 1..=256 extents".into());
                }
                extents.iter().try_for_each(|d| d.validate())
            }
        }
    }
    pub fn resolve(&self, seed: u64, cameras: usize) -> Result<Vec<CameraExtent>, String> {
        self.validate()?;
        if cameras > 256 || matches!(self,Self::PerCamera{extents} if extents.len()!=cameras) {
            return Err("camera format bank size differs from logical camera count".into());
        }
        Ok((0..cameras).map(|id| self.sample(seed, id)).collect())
    }
    fn sample(&self, seed: u64, id: usize) -> CameraExtent {
        let mut state = seed ^ 0x466f_726d_6174_5631 ^ (id as u64).wrapping_mul(0xd1b54a32d192ed03);
        let mut draw = |n: u64| {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((u128::from(z ^ (z >> 31)) * u128::from(n)) >> 64) as u64
        };
        match self {
            Self::Fixed { width, height } => CameraExtent {
                width: *width,
                height: *height,
            },
            Self::PerCamera { extents } => extents[id],
            Self::Weighted { choices } => {
                let mut ticket = draw(choices.iter().map(|c| u64::from(c.weight)).sum());
                for c in choices {
                    if ticket < u64::from(c.weight) {
                        return c.extent();
                    }
                    ticket -= u64::from(c.weight);
                }
                unreachable!("validated weight sum")
            }
            Self::AspectRange {
                height,
                aspect_ratio: [lo, hi],
                step,
            } => {
                let height =
                    height[0] + draw(u64::from((height[1] - height[0]) / step + 1)) as u32 * step;
                let min = (f64::from(height) * lo).ceil() as u32;
                let max = (f64::from(height) * hi).floor() as u32;
                CameraExtent {
                    width: min + draw(u64::from(max - min + 1)) as u32,
                    height,
                }
            }
            Self::Range {
                width,
                height,
                step,
            } => {
                let mut axis =
                    |r: [u32; 2]| r[0] + draw(u64::from((r[1] - r[0]) / step + 1)) as u32 * step;
                CameraExtent {
                    width: axis(*width),
                    height: axis(*height),
                }
            }
        }
    }
    /// Upper bound for one timestep, summing actual declared formats for explicit banks.
    pub fn max_plane_bytes(&self, cameras: usize) -> Result<u64, String> {
        self.validate()?;
        if cameras > 256 {
            return Err("native camera formats support at most 256 cameras".into());
        }
        let bytes = match self {
            Self::Fixed { width, height } => CameraExtent {
                width: *width,
                height: *height,
            }
            .plane_bytes(),
            Self::Weighted { choices } => choices
                .iter()
                .map(|c| c.extent().plane_bytes())
                .max()
                .unwrap(),
            Self::Range {
                width,
                height,
                step,
            } => CameraExtent {
                width: width[0] + (width[1] - width[0]) / step * step,
                height: height[0] + (height[1] - height[0]) / step * step,
            }
            .plane_bytes(),
            Self::AspectRange {
                height,
                aspect_ratio,
                step,
            } => {
                let h = height[0] + (height[1] - height[0]) / step * step;
                CameraExtent {
                    width: (f64::from(h) * aspect_ratio[1]).floor() as u32,
                    height: h,
                }
                .plane_bytes()
            }
            Self::PerCamera { .. } => {
                return Ok(self
                    .resolve(0, cameras)?
                    .iter()
                    .map(|e| e.plane_bytes())
                    .sum());
            }
        };
        bytes
            .checked_mul(cameras as u64)
            .ok_or_else(|| "camera format budget overflow".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_native_bank_is_seeded_by_slot_and_replays_without_a_session() {
        let policy:CameraFormatPolicy=serde_json::from_str(r#"{"mode":"weighted","choices":[{"width":512,"height":384,"weight":1},{"width":384,"height":512,"weight":2},{"width":256,"height":256,"weight":1}]}"#).unwrap();
        let replay: CameraFormatPolicy =
            serde_json::from_value(serde_json::to_value(&policy).unwrap()).unwrap();
        let mut counts = [0; 3];
        let mut mixed = 0;
        for seed in 0..2048 {
            let bank = policy.resolve(seed, 8).unwrap();
            assert_eq!(bank, replay.resolve(seed, 8).unwrap());
            assert_eq!(bank[..3], policy.resolve(seed, 3).unwrap());
            mixed += usize::from(bank.iter().any(|e| *e != bank[0]));
            for e in bank {
                counts[match e.width {
                    512 => 0,
                    384 => 1,
                    256 => 2,
                    _ => panic!(),
                }] += 1;
            }
        }
        assert!(
            mixed > 2000
                && (3800..4400).contains(&counts[0])
                && (7800..8550).contains(&counts[1])
                && (3800..4400).contains(&counts[2]),
            "{counts:?}, mixed {mixed}"
        );
    }
    #[test]
    fn ranges_are_bounded_on_the_declared_lattice_and_charge_row_padding() {
        let p = CameraFormatPolicy::Range {
            width: [32, 85],
            height: [33, 82],
            step: 16,
        };
        let bank = p.resolve(991, 256).unwrap();
        assert!(bank.iter().all(|e| (32..=80).contains(&e.width)
            && (33..=81).contains(&e.height)
            && (e.width - 32) % 16 == 0
            && (e.height - 33) % 16 == 0));
        let ratio = CameraFormatPolicy::AspectRange {
            height: [129, 256],
            aspect_ratio: [0.75, 1.5],
            step: 8,
        };
        for seed in 0..32 {
            for e in ratio.resolve(seed, 8).unwrap() {
                assert!((0.75..=1.5).contains(&e.aspect()));
                assert!((e.height - 129).is_multiple_of(8));
            }
        }
        assert!(CameraFormatPolicy::AspectRange {
            height: [3, 6],
            aspect_ratio: [1.5, 1.5],
            step: 1
        }
        .validate()
        .is_err());
        assert_eq!(p.max_plane_bytes(256).unwrap(), 80 * 81 * 16 * 256);
        assert_eq!(
            CameraExtent {
                width: 257,
                height: 16
            }
            .plane_bytes(),
            272 * 16 * 16
        );
        for json in [
            r#"{"mode":"weighted","choices":[]}"#,
            r#"{"mode":"weighted","choices":[{"width":1,"height":1,"weight":0}]}"#,
            r#"{"mode":"range","width":[3,2],"height":[1,2]}"#,
            r#"{"mode":"fixed","width":0,"height":1}"#,
        ] {
            assert!(serde_json::from_str::<CameraFormatPolicy>(json)
                .unwrap()
                .resolve(1, 1)
                .is_err());
        }
        assert!(CameraFormatPolicy::PerCamera { extents: bank }
            .resolve(991, 3)
            .is_err());
    }
}
