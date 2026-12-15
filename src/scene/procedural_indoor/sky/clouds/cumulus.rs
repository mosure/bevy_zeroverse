use super::*;

/// Shape and shading of the smaller lobes at the edge of a cumulus bank.
/// The same density drives its visible outline and the solar opacity check.
#[derive(Debug)]
pub(super) struct Cumulus {
    edge_amplitude: f32,
    lobe_frequency: f32,
    thickness: f32,
}

impl Cumulus {
    pub(super) fn sample(sky: SkyDistribution, cover: f32) -> Self {
        let mut rng = stream(sky.cloud_seed.into(), u64::from_le_bytes(*b"Cumulus3"));
        Self {
            edge_amplitude: rng.random_range(0.09..0.23),
            lobe_frequency: rng.random_range(2.8..4.4),
            thickness: rng.random_range(1.15..2.95) + 0.65 * cover,
        }
    }

    pub(super) fn lobes(&self, p: Vec2, noise: &OpenSimplex, margin: f32, height: f32) -> f32 {
        let edge = (1. - margin.abs() / 0.38).max(0.);
        if edge == 0. || height == 0. {
            return 0.;
        }
        let coord =
            self.lobe_frequency * Vec2::new(0.83 * p.x - 0.56 * p.y, 0.56 * p.x + 0.83 * p.y);
        let detail = noise.get((coord + Vec2::new(6.1, 11.4)).as_dvec2().to_array()) as f32;
        // Perspective compression removes fine lobes first on the far horizon.
        self.edge_amplitude * edge * height * (2. - height) * detail
    }

    pub(super) fn radiance(
        &self,
        depth: f32,
        sunward_depth: f32,
        shoulder: f32,
        ambient: Vec3,
        sun: Vec3,
        alignment: f32,
    ) -> Vec3 {
        let body = (0.18 + 1.65 * depth).clamp(0., 1.);
        let upstream = (0.20 + 1.35 * sunward_depth + 0.35 * body).clamp(0., 1.);
        let path = self.thickness * (0.33 * body + 0.67 * upstream);
        let transmitted = (1. + path * path).recip();
        let diffuse =
            ambient * Vec3::new(0.77, 0.85, 0.99) * (0.92 + 0.21 * transmitted - 0.10 * body);
        let rim = alignment.powi(4) * (1. - body).powi(2);
        diffuse + sun * (0.21 + 1.62 * transmitted * (0.46 + 0.72 * shoulder) + 0.54 * rim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thicker_sunward_paths_give_cooler_darker_bodies_and_edges_fade_at_the_horizon() {
        let mut body_levels = Vec::new();
        for seed in 0..32 {
            let sky = SkyDistribution::sample(seed, 0.8);
            let cloud = Cumulus::sample(sky, 0.5);
            let sun = Vec3::new(1.08, 0.99, 0.83);
            let rim = cloud.radiance(0., -0.25, 0.7, Vec3::ONE, sun, 0.75);
            let body = cloud.radiance(0.4, 0.35, 0.7, Vec3::ONE, sun, 0.75);
            assert!(body.min_element() > 0. && body.y < 0.8 * rim.y);
            assert!(body.z / body.x > rim.z / rim.x);
            body_levels.push(body.y);
            let p = Vec2::new(-2.3, 17.1);
            let noise = OpenSimplex::new(sky.cloud_seed);
            assert_eq!(cloud.lobes(p, &noise, 0., 0.), 0.);
            assert!(cloud.lobes(p, &noise, 0., 1.).abs() <= cloud.edge_amplitude);
        }
        body_levels.sort_unstable_by(f32::total_cmp);
        assert!(body_levels[28] - body_levels[3] > 0.1);
    }
}
