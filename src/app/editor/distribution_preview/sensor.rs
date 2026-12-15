use super::*;
use crate::render::sensor::{SensorArtifactSettings, SensorEffect};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SensorPlot {
    Mix,
    Strength(SensorEffect),
    Focus,
    Aperture,
}

impl SensorPlot {
    fn section(self) -> &'static str {
        match self {
            Self::Mix => "appearance.sensor",
            Self::Focus | Self::Aperture => "appearance.focus",
            Self::Strength(effect) => match effect {
                SensorEffect::Blur => "appearance.blur",
                SensorEffect::Smudge => "appearance.smudge",
                SensorEffect::Flare => "appearance.flare",
                SensorEffect::Noise => "appearance.noise",
            },
        }
    }

    fn preview(self, s: &SensorArtifactSettings) -> ([u32; BINS], String) {
        let d = &s.depth_of_field;
        let plot = |lo, hi, q: &dyn Fn(f32) -> f32, label, precision| {
            (histogram(lo, hi, q), format!("{label}\n10% {low:.precision$}   Median {mid:.precision$}   90% {high:.precision$}",
                low = q(0.1), mid = q(0.5), high = q(0.9)))
        };
        match self {
            Self::Mix => {
                let [clean, frame, focus, both, other] = camera_mix(s).map(|p| p * 100.);
                let mut text = format!("Eligible cameras\n{clean:.1}% clean · {frame:.1}% frame blur · {focus:.1}% depth of field");
                if both > 0. {
                    text.push_str(&format!(" · {both:.1}% both blurs"));
                }
                if other > 0. {
                    text.push_str(&format!(" · {other:.1}% other effects only"));
                }
                ([0; BINS], text)
            }
            Self::Focus => {
                let q = |p| d.focus_quantile(p, false, false);
                let (bins, mut text) = plot(
                    d.focus_distance_m[0],
                    d.focus_distance_m[1],
                    &q,
                    "Room pinhole focus (m)",
                    2,
                );
                text.push_str(&format!(
                    "\nMedian focus · room fisheye {:.2} m · ceiling {:.2} m",
                    d.focus_quantile(0.5, true, false),
                    d.focus_quantile(0.5, true, true)
                ));
                (bins, text)
            }
            Self::Aperture => plot(
                d.f_number[0],
                d.f_number[1],
                &|p| d.aperture_quantile(p),
                "Aperture (f-number)",
                2,
            ),
            Self::Strength(e) => {
                let q = |p| e.strength_quantile(s, p);
                let label = match e {
                    SensorEffect::Blur => "Selected blur radius (px at 512 px short edge)",
                    SensorEffect::Smudge => "Selected smudge mix",
                    SensorEffect::Flare => "Selected flare gain",
                    SensorEffect::Noise => "Selected shot-noise coefficient",
                };
                plot(q(0.), q(1.), &q, label, 3)
            }
        }
    }
}

/// Disjoint camera outcomes before the per-exposure eligibility mask. Smudge,
/// flare and noise can occur together and can also accompany either blur.
fn camera_mix(s: &SensorArtifactSettings) -> [f32; 5] {
    let [b, m, f, n] = SensorEffect::ALL.map(|e| e.probability(s));
    let a = s.probability;
    let d = s.depth_of_field.probability;
    let both = if s.depth_of_field.combine_with_uniform_blur {
        a * d * b
    } else {
        0.
    };
    let frame = a * (1. - d) * b;
    let no_blur = a * (1. - d) * (1. - b);
    let clear_other = (1. - m) * (1. - f) * (1. - n);
    [
        1. - a + no_blur * clear_other,
        frame,
        a * d - both,
        both,
        no_blur * (1. - clear_other),
    ]
}

pub(super) fn synchronize(world: &mut World, state: &EditorState) {
    let plots: Vec<_> = world
        .query::<&DistributionSummary>()
        .iter(world)
        .filter_map(|summary| {
            let Chart::Sensor(plot) = summary.0 else {
                return None;
            };
            navigation::is_open(plot.section(), false, &state.view).then_some(plot)
        })
        .collect();
    if plots.is_empty() {
        return;
    }
    let policy = serde_json::from_value::<SensorArtifactSettings>(
        state.draft["indoor_appearance"]["sensor"].clone(),
    )
    .ok()
    .filter(|p| p.validate().is_ok());
    for plot in plots {
        let (bins, text) = policy.as_ref().map(|s| plot.preview(s)).unwrap_or_else(|| {
            (
                [0; BINS],
                "Set valid sampler ranges to preview the distribution.".into(),
            )
        });
        draw(world, Chart::Sensor(plot), &bins, &text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_rates_match_realized_camera_profiles_including_combined_and_empty_draws() {
        let mut s = SensorArtifactSettings {
            probability: 0.7,
            ..default()
        };
        s.sampling.blur.probability = 0.6;
        s.sampling.flare.probability = 0.2;
        s.sampling.noise.probability = 0.3;
        s.smudge = 0.;
        for combined in [false, true] {
            s.depth_of_field.combine_with_uniform_blur = combined;
            let expected = camera_mix(&s);
            assert!((expected.iter().sum::<f32>() - 1.).abs() < 1e-6);
            let mut counts = [0; 5];
            for seed in 0..8192 {
                let slot = s.profile(seed, 1).map_or(0, |p| {
                    match (p.blur_axes_px512[0] > 0., p.depth_of_field.is_some()) {
                        (true, false) => 1,
                        (false, true) => 2,
                        (true, true) => 3,
                        (false, false) => 4,
                    }
                });
                counts[slot] += 1;
            }
            for (n, p) in counts.into_iter().zip(expected) {
                assert!((n as f32 / 8192. - p).abs() < 0.02);
            }
        }
    }
}
