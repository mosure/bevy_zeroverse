use super::*;

/// Thin ice above the main cloud deck. A broad drifting band and finer
/// filaments share an orientation within the band, independent of the lower wind.
#[derive(Debug)]
pub(crate) struct HighCirrus {
    wind: Vec2,
    stretch: f32,
    frequency: f32,
    curvature: f32,
    offset: Vec2,
    bend: f32,
    threshold: f32,
    peak_opacity: f32,
}

impl HighCirrus {
    pub(super) fn sample(sky: SkyDistribution, lower: &CloudLayer) -> Option<Self> {
        let mut rng = stream(sky.cloud_seed.into(), u64::from_le_bytes(*b"SkyIceHi"));
        let probability = match lower.form {
            CloudForm::Clear => 0.30,
            CloudForm::Cumulus => 0.58 - 0.20 * lower.cover,
            CloudForm::Stratus if lower.cover < 0.68 => 0.15,
            _ => return None,
        };
        if rng.random::<f32>() >= probability {
            return None;
        }
        Some(Self {
            wind: Vec2::from_angle(rng.random_range(0.0..TAU)),
            stretch: rng.random_range(2.6..7.5),
            frequency: rng.random_range(2.3..5.8),
            curvature: rng.random_range(0.55..1.2),
            offset: Vec2::new(rng.random_range(-75.0..75.), rng.random_range(-75.0..75.)),
            bend: rng.random_range(0.55..1.85),
            threshold: rng.random_range(-0.16..0.19),
            peak_opacity: rng.random_range(0.18..0.46),
        })
    }

    pub(super) fn opacity(&self, d: Vec3, noise: &OpenSimplex) -> f32 {
        let h = d.y.max(0.);
        let distance = self.frequency / (h + (h * h + self.curvature).sqrt());
        let xz = d.xz();
        let mut p = self.offset
            + distance * Vec2::new(xz.dot(self.wind) / self.stretch, self.wind.perp_dot(xz));
        let sample = |v: Vec2| noise.get(v.as_dvec2().to_array()) as f32;
        let band = sample(p * Vec2::new(0.69, 0.33));
        p.y += self.bend * band;
        let strand = sample(p);
        let filament = sample(p * Vec2::new(1.17, 2.65) + Vec2::new(5.6, -2.9));
        let density = 0.46 * band + 0.37 * strand + 0.17 * filament;
        let width = 0.17 + 0.14 * (1. - h).powi(3);
        let x = ((density - self.threshold) / (2. * width) + 0.5).clamp(0., 1.);
        self.peak_opacity * x * x * (3. - 2. * x)
    }

    /// A bright direct beam can pass through a gap or a thin part of the veil.
    /// Move the complete field, so the solar area has the same spatial statistics.
    pub(super) fn fit_sun(&mut self, sun: Vec3, noise: &OpenSimplex, max_opacity: f32) -> f32 {
        let origin = self.offset;
        let mut best = (origin, self.opacity(sun, noise));
        for shift in [
            Vec2::new(8.2, 5.3),
            Vec2::new(-6.7, 11.4),
            Vec2::new(3.1, -17.3),
        ] {
            if best.1 <= max_opacity {
                break;
            }
            self.offset = origin + shift;
            let opacity = self.opacity(sun, noise);
            if opacity < best.1 {
                best = (self.offset, opacity);
            }
        }
        self.offset = best.0;
        best.1
    }
}
