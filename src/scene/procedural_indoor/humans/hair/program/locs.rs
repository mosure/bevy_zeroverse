use super::{stream, Deserialize, Rng, Serialize};

/// Measurements in the fitted body's nominal rest frame. Individual locks vary
/// around one shared cut, so roots, ends and diameters belong to the same wearer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocCut {
    pub diameter_m: f32,
    /// Fraction of the groom's available length below the nape.
    pub length_fraction: f32,
    /// How much shorter the crown and face-framing tiers finish.
    pub layering: f32,
    /// Length of the narrowing tip, in shaft diameters.
    pub tip_diameters: f32,
}

impl LocCut {
    /// Longest fall measured below the nape before the individual layers are cut.
    pub fn nape_length_m(self, available_m: f32) -> f32 {
        self.length_fraction * available_m
    }

    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"LocDress"));
        Self {
            diameter_m: r.random_range(0.008..0.019),
            length_fraction: r.random_range(0.035..1.0),
            layering: r.random_range(0.06..0.66),
            tip_diameters: r.random_range(0.45..2.6),
        }
    }

    pub(super) fn valid(self) -> bool {
        (0.008..=0.019).contains(&self.diameter_m)
            && (0.035..=1.).contains(&self.length_fraction)
            && (0.06..=0.66).contains(&self.layering)
            && (0.45..=2.6).contains(&self.tip_diameters)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HairProgram, HairStyle};
    use super::*;

    #[test]
    fn worn_locs_replay_with_a_range_of_gauges_and_lengths() {
        let mut length_bins = [0; 3];
        let mut diameter_bins = [0; 3];
        for seed in 0..1024 {
            let mut program = HairProgram::sample(seed);
            program.fit_style(seed, HairStyle::Locs);
            let cut = program.loc_cut.unwrap();
            assert_eq!(cut, LocCut::sample(seed));
            program.validate().unwrap();
            let mm = 1000. * cut.nape_length_m(program.drop_m);
            length_bins[usize::from(mm > 90.) + usize::from(mm > 250.)] += 1;
            diameter_bins
                [usize::from(cut.diameter_m > 0.011) + usize::from(cut.diameter_m > 0.016)] += 1;
            if seed < 8 {
                let mut json = serde_json::to_value(&program).unwrap();
                let round: HairProgram = serde_json::from_value(json.clone()).unwrap();
                assert_eq!(round, program);
                json.as_object_mut().unwrap().remove("loc_cut");
                let legacy: HairProgram = serde_json::from_value(json).unwrap();
                assert!(legacy.loc_cut.is_none());
            }
            program.fit_style(seed, HairStyle::LayeredLong);
            assert!(program.loc_cut.is_none());
        }
        assert!(length_bins.into_iter().all(|n| n > 120), "{length_bins:?}");
        assert!(
            diameter_bins.into_iter().all(|n| n > 150),
            "{diameter_bins:?}"
        );
        println!("1,024 loc cuts, nape lengths <=90 / 90–250 / >250 mm {length_bins:?}, diameters <=11 / 11–16 / >16 mm {diameter_bins:?}");
    }

    #[test]
    fn malformed_loc_measurements_are_rejected() {
        let cut = LocCut::sample(12);
        for loc_cut in [
            LocCut {
                diameter_m: f32::NAN,
                ..cut
            },
            LocCut {
                length_fraction: -0.1,
                ..cut
            },
            LocCut {
                layering: 1.1,
                ..cut
            },
            LocCut {
                tip_diameters: 0.,
                ..cut
            },
        ] {
            assert!(HairProgram {
                loc_cut: Some(loc_cut),
                ..HairProgram::default()
            }
            .validate()
            .is_err());
        }
    }
}
