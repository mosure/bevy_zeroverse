//! A building can use one catalogue throughout, or refit individual spaces.
//! Resolve from the plan alone, before furniture, camera selection or grid fitting.
use super::*;

pub(crate) const INSTALLATION_VERSION: u32 = 438;

pub(in super::super) fn zone_at(scene: &IndoorManifest, p: Vec2) -> Option<usize> {
    scene.program.as_ref()?.containing_zone(p)
}

pub(super) fn product_seed(scene: &IndoorManifest, zone: Option<usize>) -> u64 {
    let Some(plan) = &scene.program else {
        return scene.seed;
    };
    if scene.generator_version < INSTALLATION_VERSION {
        return scene.seed;
    }
    let key = if let Some(i) = zone {
        let z = &plan.zones[i];
        let area = (z.max - z.min).element_product();
        // The principal installation is set by the architecture, independently
        // of the primary room eventually selected for the camera rig.
        if !plan
            .zones
            .iter()
            .any(|other| (other.max - other.min).element_product() > area)
        {
            return scene.seed;
        }
        u64::from(z.min.x.to_bits()) | (u64::from(z.min.y.to_bits()) << 32)
    } else {
        u64::from_le_bytes(*b"EntryBay")
    };
    let mut r = stream(scene.seed ^ key, u64::from_le_bytes(*b"LightLot"));
    if r.random_bool(0.56) {
        r.random()
    } else {
        scene.seed
    }
}

pub(in super::super) fn program_at(scene: &IndoorManifest, p: Vec3) -> FixtureProgram {
    FixtureProgram::sample(product_seed(scene, zone_at(scene, p.xz())))
}

pub(in super::super) struct Stock {
    pub(in super::super) program: FixtureProgram,
    pub(in super::super) nominal: Vec3,
    size_spread: f32,
}

impl Stock {
    pub(in super::super) fn for_zone(scene: &IndoorManifest, zone: Option<usize>) -> Self {
        let seed = product_seed(scene, zone);
        let program = FixtureProgram::sample(seed);
        let size_spread =
            if scene.generator_version >= INSTALLATION_VERSION && scene.program.is_some() {
                // A continuous mixture of matched sets and size assortments. The
                // median run is near full spread. The size stream is independent
                // of family, finish, camera count and whether the product is shared.
                let domain = u64::from_le_bytes(*b"LotSizes") + zone.map_or(0, |i| i as u64 + 1);
                let t: f32 = stream(scene.seed, domain).random();
                let broad = t * t;
                0.08 + 1.03 * broad / (broad + 0.012 * (1. - t).powi(2))
            } else {
                0.
            };
        Self {
            size_spread,
            nominal: nominal_size(scene, seed, &program),
            program,
        }
    }
    pub(in super::super) fn at(scene: &IndoorManifest, p: Vec3) -> Self {
        Self::for_zone(scene, zone_at(scene, p.xz()))
    }
    pub(super) fn installed_size(&self, scene: &IndoorManifest, p: Vec3) -> Vec3 {
        super::super::ceiling::CeilingGrid::lamp_at(scene, p)
            .map_or_else(|| self.fitted_size(scene, p), |grid| grid.lamp_size())
    }
    pub(in super::super) fn fitted_size(&self, scene: &IndoorManifest, p: Vec3) -> Vec3 {
        if scene.program.is_none() {
            return self.nominal;
        }
        let key = p.x.to_bits() as u64 | (p.z.to_bits() as u64) << 32;
        let mut r = stream(scene.seed ^ key, 7596);
        if scene.generator_version < INSTALLATION_VERSION {
            let scale = r.random_range(0.58..1.42);
            let aspect = r.random_range(0.80..1.25);
            return self.nominal
                * Vec3::new(scale * aspect, r.random_range(0.70..1.40), scale / aspect);
        }
        // Product identity must not reveal its actual dimensions to a masked
        // reconstruction model. Round fittings have a widely sampled diameter;
        // rectangular members also vary in aspect. Depth is a separate draw.
        let spread = self.size_spread;
        let scale = 1. + spread * r.random_range(-0.52..0.55);
        let aspect = if matches!(
            self.program.shape,
            FixtureShape::Ring | FixtureShape::Drum | FixtureShape::Downlight
        ) {
            1.
        } else {
            1. + spread * r.random_range(-0.18..0.24)
        };
        let depth = 1. + spread * r.random_range(-0.28..0.40);
        let size = self.nominal * Vec3::new(scale * aspect, depth, scale / aspect);
        super::super::fixture_layout::gallery::fit_body(scene, p.xz(), size)
    }
}

pub(in super::super) fn nominal_size(
    scene: &IndoorManifest,
    seed: u64,
    p: &FixtureProgram,
) -> Vec3 {
    if let Some(plan) = &scene.program {
        let mut r = stream(seed, 0x4649585453495a45);
        let footprint = match p.shape {
            FixtureShape::Ring => {
                Vec2::splat((plan.fixture_size.x * r.random_range(0.75..1.35)).clamp(0.42, 1.90))
            }
            FixtureShape::Drum => Vec2::splat(r.random_range(0.28..0.82)),
            FixtureShape::Downlight => Vec2::splat(r.random_range(0.12..0.34)),
            // A separately ordered rectangular product has its own dimensions.
            FixtureShape::Panel | FixtureShape::Louver if seed != scene.seed => {
                Vec2::new(r.random_range(0.46..1.45), r.random_range(0.24..0.64))
            }
            FixtureShape::Tube if seed != scene.seed => {
                Vec2::new(r.random_range(0.55..1.62), r.random_range(0.08..0.32))
            }
            _ => plan.fixture_size,
        };
        return Vec3::new(footprint.x, p.depth_m, footprint.y);
    }
    match scene.lighting_design % 3 {
        0 => Vec3::new(0.60, 0.055, 0.60),
        1 => Vec3::new(1.45, 0.055, 0.17),
        _ => Vec3::new(0.22, 0.055, 0.22),
    }
}
