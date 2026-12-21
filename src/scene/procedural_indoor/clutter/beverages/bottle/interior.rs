//! A wet bottle wall has one glass/water boundary. Reuse its last submerged
//! ring for the free surface and keep one continuous wall normal field.
use super::*;
use crate::scene::procedural_indoor::materials::{flask, glass::tableware};

pub(super) fn shell(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &BeverageProgram,
    m: &Mould,
    mut outer: Vec<(f32, f32)>,
    version: u32,
) {
    let skin = flask::Stock::sample(o, p);
    let (surface, label) = skin.finish();
    let r = m.body_m;
    let h = o.size.y;
    let lining = (surface == Surface::ContainerGlass).then(|| Lining::new(&outer, r, h, p));
    let foot = outer[0].0;
    // Apply the die after taking the bore. The solid heel can thicken
    // below the wall without introducing a new station in the liquid.
    let base = lining
        .as_ref()
        .and_then(|_| standing_ring::Ring::new(o, version));
    let bottom = if let Some(ring) = base {
        outer.insert(1, ring.heel(foot, outer[1]));
        ring.underside(foot, h * FLOOR)
    } else {
        [(0., h * 0.010), (r * 0.64, h * 0.006), (foot, 0.)]
    };
    let round = outline(32);
    let g = a.part(surface, label);
    // Reserve only the dry section here. The wet wall owns a separate
    // material, as does the middle run of each printed bottle.
    let mut rings = 3 + outer.len();
    let mut triangles = 3 + 2 * (outer.len() - 1);
    let seal = m.seal();
    if seal.is_some() {
        rings += 2;
        triangles += 2;
    }
    if let Some(label) = m.label_band_m {
        let covered = outer.partition_point(|&(_, y)| y < label.y)
            - outer.partition_point(|&(_, y)| y < label.x);
        rings = rings + 2 - covered;
        triangles = triangles + 2 - 2 * covered;
    }
    if let Some(liner) = &lining {
        // The floor of an empty bottle ends in a separate flat fan.
        rings += liner.dry + 1 + usize::from(p.empty);
        triangles += liner.dry * 2 - usize::from(p.empty);
    }
    g.reserve_mesh(rings * 33, triangles * 32 * 3);
    let start = g.positions.len();
    if let Some([bottom, top]) = seal {
        // The inward-facing plastic owns the contact patch. Leave the
        // continuous bore intact and only cut the outer glass underneath.
        outer.last_mut().expect("mould neck").1 = bottom;
        round.sweep(
            g,
            &[(m.neck_m, top), (m.neck_m, m.skirt_m)],
            ProfileJoints::Smooth,
            Transform::IDENTITY,
        );
    }
    round.sweep(g, &bottom, ProfileJoints::Smooth, Transform::IDENTITY);
    if let Some(Lining { inner, dry, gauge }) = lining {
        let end = inner.len() - 1;
        round.sweep_range(
            g,
            &inner,
            0..dry,
            ProfileJoints::Smooth,
            Transform::IDENTITY,
        );
        if dry < end {
            let wet = a.part(surface, tableware::IMMERSED);
            wet.reserve_mesh((end - dry + 2) * 33, (2 * (end - dry) - 1) * 32 * 3);
            round.sweep_range(
                wet,
                &inner,
                dry..end,
                ProfileJoints::Smooth,
                Transform::IDENTITY,
            );
            let water = a.part(Surface::Liquid, o.kind.class_name());
            water.reserve_mesh(4 * 33, 32 * 9);
            let edge = meniscus(inner[dry], inner[dry + 1], gauge);
            round.sweep(water, &edge, ProfileJoints::Smooth, Transform::IDENTITY);
        }
    }
    wrap::side(
        a,
        (surface, label),
        outer,
        m.label_band_m.map(|range| {
            let mut sleeve = wrap::Wrap::new(o, range);
            sleeve.print = sleeve.print.at_version(version);
            sleeve
        }),
        Transform::IDENTITY,
    );
    if let flask::Stock::Coated(_) = skin {
        // The finish runs from the base to the cap, even on a narrow neck.
        // No seam decal or second, almost coincident tube.
        let g = a.part(surface, label);
        for (k, (vertex, uv)) in g.positions[start..]
            .iter()
            .zip(&mut g.uvs[start..])
            .enumerate()
        {
            *uv = [1. - (k % 33) as f32 / 32., 1. - vertex[1] / m.skirt_m];
        }
    }
}

const FLOOR: f32 = 0.019;

struct Lining {
    inner: Vec<(f32, f32)>,
    dry: usize,
    gauge: f32,
}

impl Lining {
    fn new(outer: &[(f32, f32)], r: f32, h: f32, p: &BeverageProgram) -> Self {
        let foot = outer[0].0;
        let floor = FLOOR * h;
        let gauge = (r * 0.035).min(0.0014);
        let mut inner = Vec::with_capacity(outer.len() + 2);
        inner.extend([(0., floor), (foot - gauge, floor)]);
        inner.extend(outer[1..].iter().map(|&(rad, y)| (rad - gauge, y)));
        let contact = (!p.empty).then(|| waterline(&mut inner, h * p.fill_fraction));
        inner.reverse();
        let end = inner.len() - 1;
        let dry = contact.map_or(end, |i| end - i);
        Self { inner, dry, gauge }
    }
}

/// Keep the fill height exact. If a nearby shoulder station would create
/// a sliver, move that station along the same facet instead of adding one.
/// The floor and neck always remain outside the sampled fill range.
fn waterline(profile: &mut Vec<(f32, f32)>, level: f32) -> usize {
    let at = profile.partition_point(|&(_, y)| y < level);
    let edge = (radius_at(&profile[1..], level), level);
    const CLOSE: f32 = 0.00006;
    let near = |(r, y): (f32, f32)| (y - level).abs().max((r - edge.0).abs()) < CLOSE;
    if near(profile[at]) {
        profile[at] = edge;
        at
    } else if near(profile[at - 1]) {
        profile[at - 1] = edge;
        at - 1
    } else {
        profile.insert(at, edge);
        at
    }
}

/// The lip lands on the very same cross-section as the side wall. Limit
/// its sag to one facet and let the inset clear inward-sloping ribs.
fn meniscus((r, y): (f32, f32), (below, h): (f32, f32), gauge: f32) -> [(f32, f32); 3] {
    let sag = (gauge * 0.50).min(0.00065).min(0.50 * (y - h));
    let inset = (r - below).max(0.) * sag / (y - h) + (1.80 * sag).max(0.00018);
    [(r, y), (r - inset, y - sag), (0., y - sag)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit;

    #[test]
    fn fill_on_either_side_of_a_mould_station_stays_inside_the_bore() {
        let mut count = 0;
        for seed in 0..160 {
            let mut o = audit::fixture(ObjectKind::WaterBottle, seed);
            let (r, h) = if seed % 2 == 0 {
                (0.045, 0.135)
            } else {
                (0.026, 0.258)
            };
            o.size = Vec3::new(2. * r, h, 2. * r);
            let mut p = parameters(&o);
            p.style %= 3;
            p.empty = false;
            let m = Mould::sample(&o, &p, &Closure::sample(&o, &p));
            let outer = m.profile(&p, h * p.heel_fraction);
            for &(_, knot) in &outer {
                for offset in [0., -0.000079, 0.000079, -0.000021, 0.000021] {
                    p.fill_fraction = (knot + offset) / h;
                    if !(0.32..=0.85).contains(&p.fill_fraction) {
                        continue;
                    }
                    let liner = Lining::new(&outer, m.body_m, h, &p);
                    let at = liner.dry;
                    let inner = &liner.inner;
                    let line = inner[at];
                    assert_eq!(line.1, p.fill_fraction * h);
                    assert!(inner[..inner.len() - 1].windows(2).all(|w| w[0].1 > w[1].1));
                    for &(r, y) in &inner[..inner.len() - 2] {
                        let thickness = radius_at(&outer, y) - r;
                        assert!((thickness - liner.gauge).abs() < 1e-6);
                    }
                    let below = inner[at + 1];
                    let [edge, (inset, y), axis] = meniscus(line, below, liner.gauge);
                    assert_eq!(edge, line);
                    assert!(below.1 < y && y < line.1);
                    let wall = radius_at(&[below, line], y);
                    assert!(inset > 0. && inset < wall && axis == (0., y));
                    count += 1;
                }
            }
        }
        assert!(count > 3000);
    }
}
