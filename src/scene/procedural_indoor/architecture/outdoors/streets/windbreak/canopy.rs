//! Street trees keep the nursery's silhouette and clear stem but group
//! neighboring leaves into small, opaque sprays on the same branch. Both
//! sides use the normal leaf atlas. No billboards or extra texture batches.
use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, materials::exterior::foliage};
use std::f32::consts::{PI, TAU};

/// A spray flares from a wood joint. The two triangles stay coplanar
/// and keep the same winding as the crown's aspect and twist change.
pub(in super::super::super) fn spray(g: &mut Geometry, root: Vec3, dir: Vec3, side: Vec3) {
    let n = side.cross(dir).normalize();
    g.vertex_quad(
        [
            root,
            root + dir * 0.64 + side,
            root + dir,
            root + dir * 0.53 - side * 0.83,
        ],
        [n; 4],
        [[0.5, 0.], [1., 0.64], [0.5, 1.], [0., 0.53]],
    );
}

fn needles(a: &mut Assembly, root: Vec3, spread: f32, h: f32, r: &mut impl Rng) {
    let rotation = r.random_range(0.0..TAU);
    let taper = r.random_range(0.66..0.91);
    let droop = r.random_range(0.02..0.12);
    let turns = r.random_range(28..=35);
    for i in 0..turns {
        let t = i as f32 / (turns - 1) as f32;
        let base = root + Vec3::Y * (h * (0.11 + 0.79 * t));
        let turn = rotation + 2.4 * i as f32 + r.random_range(-0.4..0.4);
        let width = spread * (1. - t * taper) * r.random_range(0.76..1.);
        for _ in 0..6 {
            let angle = turn + r.random_range(-0.43..0.43);
            let axis = Vec2::from_angle(angle).extend(0.).xzy();
            let slope = (0.1 * t - droop + r.random_range(-0.095..0.10)) * (1. - 0.72 * t);
            let reach = width * r.random_range(0.58..1.);
            let twist = r.random_range(-1.14_f32..1.14);
            let tip = axis * reach + Vec3::Y * (h * slope);
            let side = axis.cross(Vec3::Y) * twist.cos() * (reach * 0.49)
                + Vec3::Y * (h * twist.sin() * (1. - 0.74 * t) * 0.14);
            let tone = if r.random_bool(0.19) {
                Surface::LeafLight
            } else {
                Surface::Leaf
            };
            spray(a.part(tone, foliage::LABEL), base, tip, side);
        }
    }
}

fn rosette(a: &mut Assembly, center: Vec3, radii: Vec3, light: f64, r: &mut impl Rng) {
    let rotation = r.random_range(0.0..TAU);
    let count = r.random_range(12..=15);
    for j in 0..count {
        let angle = rotation + 2.40 * j as f32 + r.random_range(-0.28..0.28);
        let axis = Vec2::from_angle(angle).extend(0.).xzy();
        let y = 2. * (j as f32 + r.random_range(0.1..0.9)) / count as f32 - 1.;
        let direction = axis * (1. - y * y).sqrt() + Vec3::Y * y;
        let cross = axis.cross(Vec3::Y);
        let (sn, cs) = r.random_range(0.0..PI).sin_cos();
        let tangent = cross * cs + direction.cross(cross) * sn;
        let tone = if r.random_bool(light) {
            Surface::LeafLight
        } else {
            Surface::Leaf
        };
        // Even the wide shoulder lies inside the fitted ellipsoid.
        let dir = direction * radii * r.random_range(0.77..1.);
        let side = tangent * radii * r.random_range(0.48..0.76);
        spray(a.part(tone, foliage::LABEL), center, dir, side);
    }
}

pub(in super::super::super) fn build(
    a: &mut Assembly,
    base: Vec3,
    habit: Habit,
    spread: f32,
    h: f32,
    r: &mut impl Rng,
) {
    let gauge = (h * r.random_range(0.014..0.029)).min(spread * 0.14);
    let low = habit.first_branch_fraction(r) * h;
    if habit == Habit::Conifer {
        let leader = base + Vec3::Y * (low + 0.90 * (h - low));
        a.part(Surface::Bark, "plant")
            .tapered_tube(&[base, leader], gauge, gauge * 0.24, 6);
        needles(a, base + Vec3::Y * low, spread, h - low, r);
        return;
    }
    // Keep the stem vertical at grade. From the first fork each leader
    // carries its own side branches and finishes inside a tuft. Separate
    // clusters leave patches of sky even between overlapping street trees.
    let axis = |turn: f32| Vec2::from_angle(turn).extend(0.).xzy();
    let rotation = r.random_range(0.0..TAU);
    let fork = base
        + Vec3::Y * low * r.random_range(0.57..1.)
        + axis(rotation) * spread * r.random_range(0.045..0.22);
    a.part(Surface::Bark, "plant").tapered_tube(
        &[base, base + Vec3::Y * low * 0.18, fork],
        gauge,
        gauge * 0.64,
        6,
    );
    let light = r.random_range(0.12..0.57);
    let leaders: usize = r.random_range(1..=3);
    let shoots = r.random_range(8..=9) - leaders;
    let arc = TAU / leaders as f32;
    let lift = h - low;
    let fullness = r.random_range(0.76..1.);
    let hem = r.random_range(-0.06..0.065);
    let tier = |p: f32| base + Vec3::Y * (low + p * lift);
    for branch in 0..leaders {
        let turn = rotation + arc * branch as f32;
        let elbow = fork.lerp(tier(0.40), 0.64)
            + axis(turn + r.random_range(-0.5..0.5)) * spread * r.random_range(0.07..0.22);
        let height = if branch == 0 {
            0.71
        } else {
            r.random_range(0.51..0.72)
        };
        let reach = if branch == 0 {
            r.random_range(0.04..0.21)
        } else {
            r.random_range(0.25..0.48)
        };
        let tip = tier(height) + axis(turn) * spread * reach;
        a.part(Surface::Bark, "plant").tapered_tube(
            &[fork, elbow, tip],
            gauge * if leaders == 1 { 0.64 } else { 0.46 },
            gauge * 0.18,
            4,
        );
        let rad = (1. - reach).min(0.64) * spread * fullness;
        rosette(
            a,
            tip,
            Vec3::new(rad, (1. - height).min(0.31) * lift, rad),
            light,
            r,
        );
        let n = shoots / leaders + usize::from(branch < shoots % leaders);
        let bias = r.random_range(-0.14..0.14);
        for i in 0..n {
            let t = (i as f32 + r.random_range(0.12..0.88)) / n as f32;
            let theta = turn + arc * (t - 0.5 + bias);
            // Stagger the rise around the stem to avoid a flat skirt.
            let u = ((i / 2 + n.div_ceil(2) * (i % 2) + branch) % n) as f32 / n as f32;
            let (offset, at, extent) = match habit {
                Habit::Spreading => (0.53 - 0.15 * u, 0.27 + 0.38 * u, 0.33),
                Habit::FlatTopped => (0.58 - 0.12 * u, 0.50 + 0.24 * u, 0.26),
                Habit::Vase => (0.28 + 0.28 * u, 0.26 + 0.51 * u, 0.32),
                Habit::Conifer => unreachable!(),
            };
            let offset = offset + r.random_range(-0.09..0.08);
            let at: f32 = at + hem + r.random_range(-0.06..0.06);
            let center = tier(at) + axis(theta) * spread * offset;
            let from = if at < 0.46 {
                fork.lerp(elbow, at * 1.95)
            } else {
                elbow.lerp(tip, at - 0.36)
            };
            a.part(Surface::Bark, "plant").tapered_tube(
                &[from, center],
                gauge * 0.26,
                gauge * 0.115,
                3,
            );
            let rad = spread * (1. - offset).min(0.64) * fullness;
            let dz = lift * at.min(1. - at).min(extent);
            rosette(a, center, Vec3::new(rad, dz, rad), light, r);
        }
    }
}
