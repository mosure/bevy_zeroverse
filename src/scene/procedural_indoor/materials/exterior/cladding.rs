//! A distant facade needs bond, bed joints and relief, but individual bricks
//! would cost more than the rest of the building. Share one periodic sheet
//! per installed stock. Each batch has its own tint and course origin.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests;

const FIRST: usize = 233;
const COUNT: usize = 3;
const STOCK: [Surface; 2] = [Surface::Terracotta, Surface::Concrete];

pub(in super::super) fn supports(surface: Surface, slot: usize) -> bool {
    (FIRST..FIRST + COUNT).contains(&slot) && STOCK.contains(&surface)
}

pub(crate) fn facade(surface: Surface, seed: u64) -> String {
    if STOCK.contains(&surface) {
        let mut rng = stream(seed, u64::from_le_bytes(*b"FaceBond"));
        if rng.random_bool(if surface == Surface::Terracotta {
            0.78
        } else {
            0.44
        }) {
            return format!(
                "other_structure#finish{}",
                FIRST + rng.random_range(0..COUNT)
            );
        }
    }
    super::label(surface, "other_structure", seed)
}

struct Bond {
    size: Vec2,
    joint: f32,
    recess: f32,
    offset: f32,
    pigment: Vec3,
    pointing: Vec3,
    contrast: f32,
    salt: u64,
}

impl Bond {
    fn sample(seed: u64, surface: Surface) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"BedJoint") ^ surface as u64);
        let clay = surface == Surface::Terracotta;
        let size = if clay {
            Vec2::new(r.random_range(0.207..0.287), r.random_range(0.068..0.105))
        } else {
            Vec2::new(r.random_range(0.36..0.61), r.random_range(0.171..0.268))
        };
        // The shift must close exactly over an eight-course repeat.
        let offset = match r.random::<f32>() {
            x if !clay && x < 0.27 => 0.,
            x if x > 0.80 => 0.25,
            _ => 0.5,
        };
        let pigment = masonry::pigment(&mut r, clay, false);
        let mortar = masonry::pigment(&mut r, false, true);
        Self {
            size,
            offset,
            pigment,
            pointing: mortar.lerp(pigment, r.random_range(0.12..0.36)),
            joint: r.random_range(0.008..0.015),
            recess: r.random_range(0.002..0.006),
            contrast: if clay {
                r.random_range(0.09..0.235)
            } else {
                r.random_range(0.04..0.15)
            },
            salt: r.random(),
        }
    }

    // Sixteen by eight texels per unit, including its share of the joint.
    // Average the pointing over the footprint of each texel before building
    // the mips. Even a bed joint narrower than a texel must stay continuous.
    fn sample_texel<const SIDE: usize>(&self, uv: Vec2) -> (Vec3, f32, f32) {
        let repeats = Vec2::new((SIDE / 16) as f32, (SIDE / 8) as f32);
        let mut st = uv * repeats;
        let row = st.y as u32 % (SIDE / 8) as u32;
        st.x += row as f32 * self.offset;
        let column = st.x as u32 % (SIDE / 16) as u32;
        let edge = (0.5 - (st.fract() - 0.5).abs()) * self.size;
        let footprint = self.size * repeats / SIDE as f32;
        let frac = ((edge - self.joint * 0.5) / footprint + 0.5).clamp(Vec2::ZERO, Vec2::ONE);
        let body = frac.x * frac.y;
        let batch = hash(column, row, self.salt) * 2. - 1.;
        let cell = (uv.fract() * SIDE as f32).as_uvec2();
        let grit = hash(cell.x, cell.y, self.salt ^ 1) - 0.5;
        let unit = self.pigment * (1. + self.contrast * batch);
        let color = self.pointing.lerp(unit, body) * (0.84 + 0.16 * body + grit * 0.089);
        let height = self.recess * (body - 1.) + 0.0007 * grit;
        let roughness = 0.94 - body * (0.14 + batch * 0.07) + 0.04 * grit;
        (color, height, roughness)
    }

    fn sheet<const SIDE: usize>(&self, images: &mut impl AssetStore<Image>) -> StandardMaterial {
        let period = self.size * Vec2::new((SIDE / 16) as f32, (SIDE / 8) as f32);
        dielectric_sheet::<SIDE>(images, period, |uv| self.sample_texel::<SIDE>(uv))
    }
}

pub(super) fn install(
    seed: u64,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    finishes: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    for surface in STOCK {
        let mut stock = None;
        for slot in FIRST..FIRST + COUNT {
            let key = (surface, slot);
            if used.is_some_and(|keys| !keys.contains(&key)) {
                continue;
            }
            let mut m = stock
                .get_or_insert_with(|| {
                    let bond = Bond::sample(seed, surface);
                    if surface == Surface::Terracotta {
                        bond.sheet::<128>(images)
                    } else {
                        bond.sheet::<64>(images)
                    }
                })
                .clone();
            let mut r = stream(
                seed,
                u64::from_le_bytes(*b"WallTint") ^ slot as u64 ^ (surface as u64) << 16,
            );
            let tint = r.random_range(0.7_f32..0.99);
            let warm = r.random_range(-0.095..0.095);
            m.base_color = Color::srgb((tint + warm).min(1.), tint, (tint - warm).min(1.));
            m.uv_transform.translation = Vec2::new(r.random(), r.random());
            finishes.insert(key, materials.add(m));
        }
    }
}
