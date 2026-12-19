//! Blow-moulded or reusable bottles. Cap knurling is one continuous shell.
use super::*;
mod barrel;
mod interior;
mod legacy;
mod mould;
mod valve;
pub(crate) use mould::Mould;
pub(crate) const WALL_CONTACT: u32 = 502;
pub(crate) const FITTED: u32 = 471;
use crate::scene::procedural_indoor::materials::package_print;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Closure {
    pub flutes: u32,
    pub grip_depth: f32,
    pub cap_height_fraction: f32,
    pub tamper_band: bool,
    pub label_band: Option<Vec2>,
}
impl Closure {
    pub fn sample(o: &IndoorObject, p: &BeverageProgram) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CapStock"));
        let commercial = p.style < 3;
        let flutes = r.random_range(if commercial { 12..=32 } else { 6..=18 });
        Self {
            flutes,
            grip_depth: r.random_range(if commercial {
                0.020..0.052
            } else {
                0.028..0.085
            }),
            cap_height_fraction: r.random_range(if commercial {
                0.038..0.067
            } else {
                0.055..0.092
            }),
            tamper_band: commercial,
            label_band: (p.style < 2).then(|| {
                let lo = r.random_range(0.16..0.31);
                Vec2::new(
                    lo,
                    r.random_range((lo + 0.13)..(p.shoulder_fraction - 0.035)),
                )
            }),
        }
    }
}

fn radius_at(profile: &[(f32, f32)], y: f32) -> f32 {
    let i = profile
        .partition_point(|&(_, h)| h < y)
        .clamp(1, profile.len() - 1);
    let (a, h) = profile[i - 1];
    let (b, k) = profile[i];
    a + (b - a) * ((y - h) / (k - h)).clamp(0., 1.)
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &BeverageProgram, version: u32) {
    let c = Closure::sample(o, p);
    if version < FITTED {
        return legacy::build(a, o, p, &c);
    }
    let mould = Mould::sample_at(o, p, &c, version);
    let outer = mould.profile(p, o.size.y * p.heel_fraction);
    if version >= WALL_CONTACT {
        interior::shell(a, o, p, &mould, outer, version);
    } else {
        legacy::shell(a, o, p, mould.body_m, outer, mould.label_band_m, None);
    }
    mould.close(a, o, &c, version);
}

#[cfg(test)]
mod interface_tests;
#[cfg(test)]
mod tests;
