//! Woody crowns are built in the space left by the fitted planter.
use super::*;

mod clusters;
mod lamina;
mod legacy;
#[cfg(test)]
mod tests;

pub(crate) const FITTED: u32 = 473;

/// Fractions of the live height above the soil. For a branching plant the
/// limits describe shoot tips. On canes the lower value sets the first node.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Habit {
    pub tallest: f32,
    pub lower: f32,
}
impl Habit {
    pub(crate) fn sample(o: &IndoorObject, g: &Growth) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WoodForm"));
        let youngest = 1. - g.maturity;
        let lower = match o.variant % SPECIES {
            0 => g.crown_base,
            12 => r.random_range(0.16..0.36),
            6 => r.random_range(0.435..0.565),
            _ => r.random_range(0.38..0.515),
        };
        Self {
            tallest: r.random_range(0.773..0.895) - youngest * 0.04,
            lower,
        }
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, g: &Growth, space: Canopy, version: u32) {
    let species = o.variant % SPECIES;
    if version < FITTED {
        match species {
            0 => return legacy::rubber(a, o, g, space.base, space.spread),
            12 => return legacy::umbrella(a, o, g, space.base, space.spread),
            _ => {}
        }
    }
    // During leaf growth only two material keys are needed. Keep them out
    // of the planter map, where a lookup between end keys owns a new string.
    let mut leaves = Assembly::default();
    // Approximate the stalk and branch topology. A two-ring, five-sided
    // stalk uses 26 vertices, a four-ring cane uses 56 (caps included).
    let (count, wood) = match species {
        0 => (g.leader_count * 13, g.leader_count * (56 + 13 * 26)),
        12 => (g.leader_count * 32, g.leader_count * (56 + 5 * 26)),
        _ => {
            let branches = g.count(if species == 13 { 9 } else { 7 });
            (branches * 15, 47 + branches * (56 + 19 * 26))
        }
    };
    let young = if version < FITTED {
        (count as f32 * (0.30 - g.maturity * 0.22)).ceil() as usize
    } else {
        count.div_ceil(if species == 0 { 5 } else { 4 })
    };
    for (surface, n) in [(Surface::Leaf, count - young), (Surface::LeafLight, young)] {
        let estimate = n + n / 5;
        leaves
            .part(surface, "other_prop")
            .reserve_mesh(23 * estimate, 84 * estimate);
    }
    a.part(Surface::Bark, "other_prop")
        .reserve_mesh(wood, 3 * wood);
    match species {
        0 | 12 => clusters::build(a, &mut leaves, o, g, space),
        _ => branching(a, &mut leaves, o, g, space, version),
    }
    for ((s, label), mesh) in leaves.parts {
        if !mesh.indices.is_empty() {
            a.append_part(s, label, mesh);
        }
    }
}

/// Adjacent branches can have almost the same azimuth. Keep their circular
/// order but reserve separate soil sectors. A shoot occupies at most half the
/// angular gap to either neighbour even in a narrow pot.
fn shrub_base(g: &Growth, space: Canopy, index: usize, count: usize, depth: f32) -> (Vec3, f32) {
    let bearing = |i| (g.angle(i) - g.shoot_phase).rem_euclid(TAU);
    let angle = bearing(index);
    // Only 8–10 shoots. Rank them without allocating or changing build order.
    let rank = (0..count)
        .filter(|&k| (bearing(k), k) < (angle, index))
        .count();
    let sector = TAU / count as f32;
    let center = sector * rank as f32;
    let adjusted = center + sector * 0.14 * (angle - center).sin();
    let disk = space.roots.min(space.spread * 0.48);
    let root = space.base + radial(g.shoot_phase + adjusted) * (disk * depth);
    // Centre spacing is at least 0.72 sectors, at a radius of at least 0.30 disks.
    let radius = ((space.base.y + space.height) * 0.005).min(disk * 0.29 * (0.36 * sector).sin());
    (root, radius)
}

fn buried(root: Vec3, radius: f32) -> Vec3 {
    root - Vec3::Y * (radius * 0.4).min(root.y)
}

fn branching(
    a: &mut Assembly,
    foliage: &mut Assembly,
    o: &IndoorObject,
    g: &Growth,
    space: Canopy,
    version: u32,
) {
    let Canopy { base, spread, .. } = space;
    let current = version >= CANOPY_VERSION;
    let mut habit = stream(o.seed, u64::from_le_bytes(*b"ShootFan"));
    let shrub = o.variant % SPECIES == 13;
    let mut r = stream(o.seed, 6451);
    let crown = (version >= FITTED).then(|| Habit::sample(o, g));
    // One independent stream per crown instead of reseeding for each of
    // the dozens of blades. Changes to the surface never move a branch.
    let mut blades = crown
        .as_ref()
        .map(|_| stream(o.seed, u64::from_le_bytes(*b"TwigLeaf")));
    let height = o.size.y - base.y;
    let top = base
        + Vec3::Y * height * (0.55 + g.crown_roundness * 0.15)
        + radial(g.shoot_phase) * spread * g.crown_skew;
    let clear = space.rim + height * 0.035;
    let trunk = if crown.is_some() {
        [buried(base, o.size.y * 0.012), base.with_y(clear), top]
    } else {
        [base, base.lerp(top, 0.40), top]
    };
    if !shrub {
        stem(a, &trunk, o.size.y * 0.012);
    }
    let count = g.count(if shrub { 9 } else { 7 });
    let divergence = if current {
        habit.random_range(0.57..1.21)
    } else {
        0.85
    };
    let first_twig = if current {
        habit.random_range(0.24..0.55)
    } else {
        0.38
    };
    for j in 0..count {
        let t = g.node(j, count - 1);
        let dir = radial(g.angle(j));
        let lift = shrub && crown.is_some();
        let (root, radius) = if lift {
            shrub_base(g, space, j, count, habit.random_range(0.30..0.54))
        } else if shrub {
            let root = if current {
                base + dir * (space.roots * habit.random_range(0.12..0.46)).min(spread * 0.23)
            } else {
                base
            };
            (root, o.size.y * 0.005)
        } else {
            let stem = if crown.is_some() {
                &trunk[1..]
            } else {
                &trunk[..]
            };
            (
                along(stem, g.crown_base + (1. - g.crown_base) * t),
                o.size.y * 0.004,
            )
        };
        let reach = spread * (0.46 + g.shoot_splay * 0.18) * (1. - t * g.crown_roundness * 0.36);
        let elevation = if let Some(shape) = &crown {
            shape.lower + (shape.tallest - shape.lower) * t
        } else if shrub {
            0.47 + t * 0.38
        } else {
            0.55 + t * 0.32
        };
        let end = if shrub {
            base + dir * reach + Vec3::Y * height * elevation
        } else {
            base + dir * reach
                + radial(g.shoot_phase) * spread * g.crown_skew * 0.25
                + Vec3::Y * height * elevation
        };
        // Even a low, spreading shoot needs to clear the inside of a deep
        // planter before fanning out. Attach twigs only on the exposed span.
        let from = if lift { root.with_y(clear) } else { root };
        let branch = [from, from.lerp(end, 0.52) + Vec3::Y * height * 0.025, end];
        if lift {
            stem(a, &[buried(root, radius), from, branch[1], end], radius);
        } else {
            stem(a, &branch, radius);
        }
        let twigs = r.random_range(3..=4);
        for k in 0..twigs {
            let (u, angle) = if current {
                let phase = if k + 1 == twigs {
                    1.
                } else {
                    (k as f32 + habit.random_range(-0.21..0.21)) / (twigs - 1) as f32
                };
                let side = if k % 2 == 0 { divergence } else { -divergence };
                (
                    first_twig + (1. - first_twig) * phase,
                    g.angle(j) + side + habit.random_range(-0.24..0.24),
                )
            } else {
                (
                    0.38 + 0.62 * k as f32 / (twigs - 1) as f32,
                    g.angle(j) + if k % 2 == 0 { 0.85 } else { -0.85 },
                )
            };
            let p = along(&branch, u);
            let d = radial(angle);
            let tip = p
                + d * spread * r.random_range(0.10..0.17)
                + Vec3::Y * height * r.random_range(-0.012..0.025);
            if crown.is_some() {
                petiole(a, p, tip, o.size.y * 0.0018, version);
            } else {
                stem(a, &[p, tip], o.size.y * 0.0018);
            }
            let leaves = r.random_range(3..=5);
            let rotation = if current {
                habit.random_range(-0.82..0.82)
            } else {
                0.
            };
            for leaf in 0..leaves {
                let node = p.lerp(tip, 0.15 + 0.85 * leaf as f32 / (leaves - 1) as f32);
                let d = radial(angle + g.angle(leaf) + rotation);
                let base_of_leaf = node + d * spread * 0.025;
                petiole(a, node, base_of_leaf, o.size.y * 0.0010, version);
                if let Some(rng) = &mut blades {
                    use lamina::{Blade, Outline};
                    let age = 1. - leaf as f32 / (leaves - 1) as f32;
                    let pitch: f32 = rng.random_range(-0.60..0.54) + (0.48 - age) * 0.40;
                    let (sin, cos) = pitch.sin_cos();
                    let length = spread * rng.random_range(0.34..0.445);
                    Blade {
                        hub: base_of_leaf,
                        axis: d * cos + Vec3::Y * sin,
                        normal: Vec3::Y * cos - d * sin,
                        length,
                        width: length * rng.random_range(0.32..0.46),
                        outline: if shrub {
                            Outline::Shrub
                        } else {
                            Outline::Ficus
                        },
                        age,
                    }
                    .draw(foliage, space, g, rng);
                    continue;
                }
                let length = spread * r.random_range(0.33..0.41);
                blade(
                    foliage,
                    base_of_leaf,
                    incline(
                        d,
                        length,
                        r.random_range(-0.85..0.55),
                        base_of_leaf.y,
                        base.y,
                        o.size.y,
                    ),
                    length * r.random_range(0.33..0.43),
                    if shrub { 5 } else { 0 },
                    r.random(),
                    g,
                );
            }
        }
    }
}
