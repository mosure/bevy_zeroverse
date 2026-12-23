//! Overlooked roofs. A raised seam runs down a folded metal panel. Tile
//! courses overlap their downhill neighbours. All relief is filtered into
//! the existing PBR response, including under grazing-angle minification.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests;

const FIRST: usize = 236;
const TINTS: usize = 3;
const SURFACES: [Surface; 3] = [Surface::Metal, Surface::Terracotta, Surface::Concrete];

pub(in super::super) fn supports(surface: Surface, slot: usize) -> bool {
    (FIRST..FIRST + TINTS).contains(&slot) && SURFACES.contains(&surface)
}

pub(crate) fn label(parcel: u64) -> String {
    let slot = stream(parcel, u64::from_le_bytes(*b"RoofTint")).random_range(FIRST..FIRST + TINTS);
    format!("other_structure#finish{slot}")
}

struct Profile {
    metal: bool,
    period: Vec2,
    height: f32,
    width: f32,
    seed: u64,
}

impl Profile {
    fn sample(seed: u64, metal: bool) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"RoofFold") + u64::from(metal));
        if metal {
            Self {
                metal,
                period: Vec2::new(r.random_range(1.6..3.2), r.random_range(0.32..0.60)),
                height: r.random_range(0.019..0.039),
                width: r.random_range(0.019..0.034),
                seed: r.random(),
            }
        } else {
            Self {
                metal,
                period: 4. * Vec2::new(r.random_range(0.23..0.39), r.random_range(0.21..0.36)),
                height: r.random_range(0.009..0.018),
                width: r.random_range(0.006..0.012),
                seed: r.random(),
            }
        }
    }

    fn texel(&self, uv: Vec2) -> (Vec3, f32, f32) {
        if self.metal {
            let cross = (uv.y - 0.5).abs() * self.period.y;
            let rib = (1. - cross / self.width).max(0.);
            // The shallow returns break up grazing reflections without
            // inserting sub-pixel geometry along the standing seam.
            let return_fold = (1. - (cross - self.width).abs() / 0.014).max(0.);
            let light = 0.91 - 0.13 * rib - 0.18 * return_fold;
            (
                Vec3::splat(light),
                self.height * rib,
                0.50 + 0.08 * return_fold,
            )
        } else {
            let mut p = 4. * uv;
            let course = p.x.floor() as u32;
            p.y += 0.5 * (course % 2) as f32;
            let batch = hash(course % 4, p.y.floor() as u32 % 4, self.seed);
            let cell = p.fract();
            // Integrate the dark cut of the lap over one texel. A hard
            // binary mask would often miss the joints at this resolution.
            let edge = cell.min(1. - cell) * (self.period * 0.25);
            let cover = ((edge - self.width * 0.5) * (32. / self.period) + 0.5)
                .clamp(Vec2::ZERO, Vec2::ONE);
            let gap = 1. - cover.x * cover.y;
            let light = (0.76 + 0.22 * batch) * (1. - 0.64 * gap);
            let lift = 1. - cell.x + 0.18 * batch - 0.28 * gap;
            (
                Vec3::splat(light),
                self.height * lift,
                0.65 + 0.13 * gap + 0.09 * batch,
            )
        }
    }
}

pub(super) fn install(
    seed: u64,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    finishes: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    // One painted sheet and one tiled sheet at most, irrespective of
    // wing count. Clay and cement share the same joint and lap profile.
    let mut sheets = [None, None];
    for surface in SURFACES {
        let metal = surface == Surface::Metal;
        for slot in FIRST..FIRST + TINTS {
            let key = (surface, slot);
            if used.is_some_and(|keys| !keys.contains(&key)) {
                continue;
            }
            let mut m = sheets[usize::from(metal)]
                .get_or_insert_with(|| {
                    let profile = Profile::sample(seed, metal);
                    dielectric_sheet::<32>(images, profile.period, |uv| profile.texel(uv))
                })
                .clone();
            let mut r = stream(
                seed,
                u64::from_le_bytes(*b"RoofDyes") ^ (surface as u64) << 16 ^ slot as u64,
            );
            m.base_color = match surface {
                Surface::Metal => Color::hsl(
                    r.random_range(160.0..240.),
                    r.random_range(0.035..0.25),
                    r.random_range(0.30..0.75),
                ),
                Surface::Terracotta => Color::hsl(
                    r.random_range(9.0..29.),
                    r.random_range(0.31..0.64),
                    r.random_range(0.34..0.62),
                ),
                _ => Color::hsl(
                    r.random_range(25.0..215.),
                    r.random_range(0.01..0.10),
                    r.random_range(0.27..0.73),
                ),
            };
            m.uv_transform.translation = Vec2::new(r.random(), r.random());
            finishes.insert(key, materials.add(m));
        }
    }
}
