//! Distribute an outdoor lighting budget along the built walks. Dropping
//! indoor grid cells over the sky often left a whole arcade unserved.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::{CourtyardRoof, OPEN_EDGE_VERSION};

pub(super) fn roof(scene: &IndoorManifest) -> Option<CourtyardRoof> {
    if scene.generator_version < OPEN_EDGE_VERSION || scene.program.as_ref()?.zones.len() != 1 {
        return None;
    }
    scene.envelope.as_ref()?.courtyard
}

/// A gallery downlight also reaches a strip past the inner lip. Rate the
/// installation for that serviced area, not the open sky all the way to a
/// parapet. Count each corner once, including on L-shaped galleries.
pub(in super::super) fn serviced_area(scene: &IndoorManifest, floor: f32) -> f32 {
    let Some(roof) = roof(scene) else {
        return floor;
    };
    let spill = (0.33 * (scene.room_size.y - 0.75)).clamp(0.7, 1.35);
    let [back, right, front, left] =
        roof.walk_depths(scene.room_size)
            .map(|d| if d > 0. { spill } else { 0. });
    let unserved = roof.max - roof.min - Vec2::new(left + right, front + back);
    floor - unserved.max(Vec2::ZERO).element_product()
}

// Short eaves carry smaller versions of the same product. Keep the sampled
// size and aspect spread, with a gradual transition near the narrowest eaves.
pub(in super::super) fn fit_body(scene: &IndoorManifest, p: Vec2, size: Vec3) -> Vec3 {
    let Some(roof) = roof(scene) else {
        return size;
    };
    let half = scene.room_size.xz() * 0.5;
    if p.y > half.y {
        return size;
    }
    let distances = p - p.clamp(roof.min, roof.max);
    let span = if distances.x.abs() > distances.y.abs() {
        half.x - distances.x.signum() * p.x + distances.x.abs()
    } else {
        half.y - distances.y.signum() * p.y + distances.y.abs()
    };
    let ratio = size.xz().length() / (0.66 * span.max(0.6));
    let scale = (1. + ratio.powi(4)).sqrt().sqrt().recip();
    Vec3::new(size.x * scale, size.y, size.z * scale)
}

pub(super) fn aim(scene: &IndoorManifest, p: Vec2, r: &mut impl Rng) -> Option<Vec3> {
    let roof = roof(scene)?;
    if p.y > scene.room_size.z * 0.5 || !r.random_bool(0.73) {
        return None;
    }
    let toward = (p.clamp(roof.min, roof.max) - p).try_normalize()?;
    let across = toward + r.random_range(-0.46..0.46) * toward.perp();
    let slope = r.random_range(0.19..0.76);
    Some(Vec3::new(across.x * slope, -1., across.y * slope).normalize())
}

pub(super) fn fit(
    scene: &IndoorManifest,
    roof: CourtyardRoof,
    cells: UVec2,
    mut install: impl FnMut(Vec2) -> bool,
) -> bool {
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"WalkLamp"));
    let size = scene.room_size.xz();
    let depth = roof.walk_depths(scene.room_size);
    let lengths = (size + (roof.max - roof.min)) * 0.5;
    let supported = 1. - roof.open_area_m2() / size.element_product();
    // Retain product pitch and throw. Share corners and allocate one
    // position on each run before subdividing longer or deeper runs.
    let demand = supported * cells.element_product() as f32 * r.random_range(0.57..0.89);
    // A narrow eave still needs light along its length. Limit unserved
    // distance without forcing the density of an interior task grid.
    let run: f32 = (0..4)
        .filter(|&i| depth[i] > 0.)
        .map(|i| lengths[i % 2])
        .sum();
    let n = demand.round().max((run / 8.).ceil()).clamp(2., 12.) as usize;
    let weight: [f32; 4] =
        std::array::from_fn(|i| lengths[i % 2] * depth[i].sqrt() * r.random_range(0.83..1.17));
    let mut counts = depth.map(|d| usize::from(d > 0.));
    for _ in counts.iter().sum::<usize>()..n {
        let value = |i: usize| weight[i] / (counts[i] as f32 + 0.5);
        let j = (0..4)
            .max_by(|&a, &b| value(a).total_cmp(&value(b)))
            .unwrap();
        counts[j] += 1;
    }
    let mut fitted = false;
    let lo = (roof.min - size * 0.5) * 0.5;
    for (side, count) in counts.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let axis = side % 2;
        let sign = if matches!(side, 0 | 3) { -1. } else { 1. };
        let pitch = lengths[axis] / count as f32;
        let offset = r.random_range(0.43..0.62);
        for j in 0..count {
            for attempt in 0..4 {
                let mut p = Vec2::ZERO;
                let spread = if attempt == 0 { 0.16 } else { 0.36 };
                p[axis] = lo[axis] + pitch * (j as f32 + 0.5 + r.random_range(-spread..spread));
                p[1 - axis] = sign
                    * (size[1 - axis] * 0.5 - depth[side] * (offset + r.random_range(-0.07..0.07)));
                if install(p) {
                    fitted = true;
                    break;
                }
            }
        }
    }
    fitted
}

#[cfg(test)]
#[test]
fn courtyard_lights_serve_the_actual_walks_and_clear_the_bearings() {
    use crate::scene::procedural_indoor::{architecture, layout::IndoorLayout};
    let (mut mounts, mut served, mut walks, mut aimed) = (0, 0, 0, 0);
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let roof = roof(&scene).unwrap();
        let mut sides = [false; 4];
        let pos = architecture::fixture_positions(&scene);
        assert_eq!(pos, architecture::fixture_positions(&scene));
        let n = architecture::primary_fixture_count(&scene, &pos);
        assert!((1..=12).contains(&n), "{seed}: {n}");
        mounts += n;
        for (i, &p) in pos[..n].iter().enumerate() {
            let h = half(&scene, p);
            assert!(!roof.overlaps((p - h).xz(), (p + h).xz()));
            for post in &scene.envelope.as_ref().unwrap().pillars {
                let sep = ((p.xz() - post.center).abs() - h.xz())
                    .max(Vec2::ZERO)
                    .length();
                assert!(sep >= post.radius + 0.299);
            }
            let axis = fixtures::light_source(&scene, i, p).direction;
            assert_eq!(axis, fixtures::direction(&scene, p));
            let delta = p.xz() - p.xz().clamp(roof.min, roof.max);
            let side = if delta.x.abs() > delta.y.abs() {
                if delta.x > 0. {
                    1
                } else {
                    3
                }
            } else if delta.y > 0. {
                2
            } else {
                0
            };
            sides[side] = true;
            if axis.xz().dot(-delta.normalize()) > 0.15 {
                aimed += 1;
            }
        }
        walks += roof
            .walk_depths(scene.room_size)
            .iter()
            .filter(|&&m| m > 0.)
            .count();
        served += sides.into_iter().filter(|&v| v).count();
        if seed == 34 {
            assert!(sides[0] && sides[2]);
        }
    }
    eprintln!("{mounts} courtyard mounts, {served}/{walks} walks, {aimed} aimed inwards");
    assert!(served * 10 >= 9 * walks && aimed > 24 && mounts <= 128 * 7);
}
