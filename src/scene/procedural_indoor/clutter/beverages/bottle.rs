//! Blow-moulded or reusable bottles. Cap knurling is one continuous shell.
use super::*;
mod legacy;
mod mould;
pub(crate) use mould::Mould;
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
    let mould = Mould::sample(o, p, &c);
    let outer = mould.profile(p, o.size.y * p.heel_fraction);
    shell(a, o, p, mould.body_m, outer, mould.label_band_m, None);
    mould.close(a, o, &c);
}

/// The label replaces its section of the wall. The inner wall and drink
/// follow the same meridian, even above the start of the shoulder.
fn shell(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &BeverageProgram,
    r: f32,
    outer: Vec<(f32, f32)>,
    label_band: Option<Vec2>,
    exposed_lip: Option<(f32, f32)>,
) {
    let h = o.size.y;
    let thickness = (r * 0.035).min(0.0014);
    let clear = p.style <= 2;
    let surface = if clear {
        Surface::ContainerGlass
    } else if p.style == 3 {
        Surface::Chrome
    } else {
        Surface::Metal
    };
    let label = o.kind.class_name();
    let round = outline(32);
    let g = a.part(surface, label);
    let foot = outer[0].0;
    let rows = 3 + outer.len() + usize::from(clear) * (outer.len() + 4);
    g.reserve_mesh(rows * 33, rows * 32 * 6);
    round.sweep(
        g,
        &[(0., h * 0.010), (r * 0.64, h * 0.006), (foot, 0.)],
        ProfileJoints::Smooth,
        Transform::IDENTITY,
    );
    if clear {
        let floor = h * 0.019;
        let mut inner = Vec::with_capacity(outer.len() + 2);
        inner.extend([(0., floor), (outer[0].0 - thickness, floor)]);
        inner.extend(outer[1..].iter().map(|&(rad, y)| (rad - thickness, y)));
        if !p.empty {
            let level = h * p.fill_fraction;
            let mut liquid = Vec::with_capacity(inner.len() + 2);
            // Sample the same mould stations up to the actual fill line, even when
            // the shoulder is submerged. A submillimetre separation avoids coincident interfaces.
            let gap = (thickness * 0.20).min(0.0003);
            let start = floor + gap;
            liquid.extend([(0., start), (radius_at(&inner[1..], start) - gap, start)]);
            liquid.extend(
                inner[2..]
                    .iter()
                    .copied()
                    .take_while(|&(_, y)| y < level - 1e-5)
                    .map(|(rad, y)| (rad - gap, y)),
            );
            let end = radius_at(&inner[1..], level) - gap;
            liquid.extend([(end, level), (0., level)]);
            let water = a.part(Surface::Liquid, label);
            water.reserve_mesh(33 * (liquid.len() + 2), 32 * 6 * (liquid.len() - 2));
            round.sweep(water, &liquid, ProfileJoints::Smooth, Transform::IDENTITY);
        }
        inner.reverse();
        // The fitted cap closes the bore. Do not leave a glass ring
        // coplanar with its underside.
        if let Some(lip) = exposed_lip {
            inner.insert(0, lip);
        }
        round.sweep(
            a.part(surface, label),
            &inner,
            ProfileJoints::Smooth,
            Transform::IDENTITY,
        );
    }
    wrap::side(
        a,
        (surface, label),
        outer,
        label_band.map(|range| wrap::Wrap::new(o, range)),
        Transform::IDENTITY,
    );
}

#[cfg(test)]
mod tests;
