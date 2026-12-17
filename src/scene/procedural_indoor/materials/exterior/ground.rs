//! Matte outdoor surfacing. Pigment is sampled in scene-linear reflectance;
//! a few shared metric, mip-filtered maps supply aggregate, grass and slab detail.
use super::*;
use std::collections::BTreeMap;
mod courtyard;

pub(crate) const VERSION: u32 = 415;
const FIRST: usize = 2360;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cover {
    Asphalt,
    Slab,
    PaleStone,
    Gravel,
    Earth,
    Lawn,
    DryGrass,
    Brick,
}

impl Cover {
    pub(crate) fn is_paving(self) -> bool {
        matches!(
            self,
            Self::Brick | Self::PaleStone | Self::Slab | Self::Asphalt
        )
    }
    const ALL: [Self; 8] = [
        Self::Asphalt,
        Self::Slab,
        Self::PaleStone,
        Self::Gravel,
        Self::Earth,
        Self::Lawn,
        Self::DryGrass,
        Self::Brick,
    ];
    pub(crate) fn surface(self) -> Surface {
        match self {
            Self::Earth | Self::Gravel | Self::Lawn | Self::DryGrass => Surface::Soil,
            Self::Brick => Surface::Terracotta,
            _ => Surface::Concrete,
        }
    }
    pub(crate) fn label(self, name: &str) -> String {
        format!("{name}#finish{}", FIRST + self as usize)
    }
    pub(crate) fn site(seed: u64, building_fraction: f32) -> Self {
        let mut r = stream(seed, 0x4752_4144_4501);
        let urban = ((building_fraction - 0.25) / 0.63).clamp(0., 1.);
        if r.random_bool((0.15 + 0.55 * urban) as f64) {
            match r.random::<f32>() {
                x if x < 0.44 => Self::Asphalt,
                x if x < 0.73 => Self::Slab,
                x if x < 0.94 => Self::Gravel,
                _ => Self::PaleStone,
            }
        } else {
            match r.random::<f32>() {
                x if x < 0.44 => Self::Lawn,
                x if x < 0.66 => Self::DryGrass,
                x if x < 0.85 => Self::Earth,
                _ => Self::Gravel,
            }
        }
    }
    pub(crate) fn paving(seed: u64, surface: Surface) -> Self {
        if surface == Surface::Terracotta {
            Self::Brick
        } else if stream(seed, 0x5041_5645).random_bool(0.19) {
            Self::PaleStone
        } else {
            Self::Slab
        }
    }
    pub(crate) fn garden(seed: u64) -> Self {
        match stream(seed, 0x4245_4453).random::<f32>() {
            x if x < 0.47 => Self::Earth,
            x if x < 0.74 => Self::Lawn,
            x if x < 0.86 => Self::DryGrass,
            _ => Self::Gravel,
        }
    }

    fn family(self) -> Grain {
        match self {
            Self::Lawn | Self::DryGrass => Grain::Grass,
            Self::Asphalt | Self::Earth | Self::Gravel => Grain::Aggregate,
            _ => Grain::Stone,
        }
    }
    fn pigment(self, seed: u64) -> Vec3 {
        let mut r = stream(seed, 0x5049_4700 + self as u64);
        // Endmembers describe channel ratios. Control luminance independently so a
        // tint change cannot turn a large ground plane into a bright facade finish.
        let (low, high, a, b) = match self {
            Self::Asphalt => (0.027, 0.105, [0.93, 1.0, 1.07], [1.14, 0.99, 0.85]),
            Self::Slab => (0.11, 0.25, [0.92, 1.0, 1.05], [1.18, 1.0, 0.78]),
            Self::PaleStone => (0.26, 0.42, [1.03, 1.0, 0.96], [1.24, 1.0, 0.72]),
            Self::Gravel => (0.075, 0.24, [0.89, 0.98, 1.07], [1.28, 1.0, 0.66]),
            Self::Earth => (0.035, 0.115, [1.23, 0.96, 0.68], [1.65, 0.87, 0.47]),
            Self::Lawn => (0.054, 0.15, [0.34, 1.21, 0.24], [0.81, 1.13, 0.28]),
            Self::DryGrass => (0.095, 0.22, [0.98, 1.07, 0.39], [1.43, 0.98, 0.43]),
            Self::Brick => (0.075, 0.205, [1.43, 0.92, 0.62], [2.22, 0.71, 0.43]),
        };
        let tint = Vec3::from_array(a).lerp(Vec3::from_array(b), r.random());
        let value = r.random_range(low..high);
        tint * (value / tint.dot(Vec3::new(0.2126, 0.7152, 0.0722)))
    }
    fn period(self, seed: u64) -> Vec2 {
        let mut r = stream(seed, 0x5556_0000 + self as u64);
        let range = match self {
            Self::Asphalt => 0.34..0.98,
            Self::Gravel => 0.48..1.35,
            Self::Earth => 0.70..1.85,
            Self::Lawn | Self::DryGrass => 1.45..3.6,
            _ => 0.80..2.15,
        };
        Vec2::new(r.random_range(range.clone()), r.random_range(range))
    }
}

#[derive(Clone, Copy)]
enum Grain {
    Aggregate,
    Stone,
    Grass,
}
impl Grain {
    fn sheet(self, images: &mut impl AssetStore<Image>, seed: u64) -> StandardMaterial {
        let seed = seed ^ (self as u64 * 0x0098_ab41);
        let (fine, relief, rough) = match self {
            Self::Aggregate => ([24, 26], 0.0036, 0.87),
            Self::Stone => ([20, 19], 0.0008, 0.78),
            Self::Grass => ([23, 11], 0.008, 0.92),
        };
        let mut rng = stream(seed, 0x5445_5847);
        let broad = [rng.random_range(2..5), rng.random_range(2..5)];
        let mid = [rng.random_range(6..11), rng.random_range(6..11)];
        sheet::sheet_material::<64>(images, Vec2::ONE, 0., 1., |uv| {
            let noise =
                |u: f32, v: f32, f: [u32; 2], s: u64| periodic_noise(u, v, f[0], f[1], seed ^ s);
            let m = noise(uv.x, uv.y, broad, 35);
            let u = uv.x + 0.095 * m;
            let clump = noise(u, uv.y, mid, 83);
            let grit = noise(u, uv.y + 0.07 * clump, fine, 117);
            let (color, h) = match self {
                Self::Aggregate => {
                    let chip = field::smooth(((grit - 0.42) * 2.5).clamp(0., 1.));
                    (
                        Vec3::splat(0.65 + 0.15 * m + 0.18 * chip),
                        0.22 * clump + 0.78 * chip,
                    )
                }
                Self::Stone => (
                    Vec3::splat(0.79 + 0.12 * m + 0.08 * grit),
                    0.26 * clump + 0.74 * grit,
                ),
                Self::Grass => {
                    let patch = (0.72 * m + 0.28 * clump).clamp(0., 1.);
                    let color =
                        Vec3::new(0.63, 0.80, 0.72).lerp(Vec3::new(0.99, 0.90, 0.77), patch);
                    (color * (0.83 + 0.17 * grit), 0.65 * clump + 0.35 * grit)
                }
            };
            (
                color,
                h * relief,
                (rough + 0.12 * (clump - 0.5)).clamp(0., 1.),
            )
        })
    }
}

pub(crate) fn supports(surface: Surface, slot: usize) -> bool {
    slot.checked_sub(FIRST)
        .and_then(|i| Cover::ALL.get(i))
        .is_some_and(|s| s.surface() == surface)
}

pub(in super::super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if scene.generator_version < VERSION {
        return;
    }
    let seed = scene.material_seed();
    let court = courtyard::surface(scene);
    let mut sheets: [Option<StandardMaterial>; 3] = Default::default();
    for cover in Cover::ALL {
        let key = (cover.surface(), FIRST + cover as usize);
        if selection.is_some_and(|s| !s.finishes.contains(&key)) {
            continue;
        }
        let mut m = if court == Some(cover) {
            courtyard::material(cover, images, seed)
        } else {
            let family = cover.family();
            let mut m = sheets[family as usize]
                .get_or_insert_with(|| family.sheet(images, seed))
                .clone();
            m.uv_transform = bevy::math::Affine2::from_scale(cover.period(seed).recip());
            m
        };
        let c = cover.pigment(seed);
        m.base_color = Color::linear_rgb(c.x, c.y, c.z);
        variants.insert(key, materials.add(m));
    }
}

#[cfg(test)]
mod tests;
