//! Two unequal lengths share a combed section. Project both guides onto the
//! actual forehead and crown so fine ends follow a curved temple when posed.
use super::{sweep, Geometry, Groom};
use bevy::prelude::*;
use rand::Rng;

pub(super) fn append(
    geometry: &mut Geometry,
    groom: &Groom,
    surface: impl Fn(f32, f32) -> Option<Vec3>,
    width: f32,
    graduation: f32,
    group: u8,
    rng: &mut impl Rng,
) {
    const RINGS: usize = 10;
    let split = rng.random_range(0.38..0.62);
    let shorter = usize::from(rng.random_bool(0.5));
    let radii_sq = groom.size * groom.size;
    // Eleven samples on each narrow section retain the previous group's mesh budget.
    for (index, (centre, share)) in [(split - 1., split), (split, 1. - split)]
        .into_iter()
        .enumerate()
    {
        let reach = if index == shorter {
            1. - graduation * rng.random_range(0.51..1.)
        } else {
            rng.random_range(0.965..1.)
        };
        let drift = rng.random_range(0.16..0.40);
        let mut points = [Vec3::ZERO; RINGS + 1];
        let mut covered = true;
        for (i, p) in points.iter_mut().enumerate() {
            let t = i as f32 / RINGS as f32;
            let along = t * reach;
            let lateral = centre * width * (0.85 + drift * super::super::cut::smooth(t));
            let Some(outer) = surface(along, lateral) else {
                covered = false;
                break;
            };
            let emerge = super::super::cut::smooth((along - 0.25) / 0.50);
            let lift =
                (-0.0036_f32).lerp(0.00035 + 0.00065 * (t * std::f32::consts::PI).sin(), emerge);
            *p = outer + Vec3::NEG_Z * lift;
        }
        if !covered {
            continue;
        }
        let samples = points.iter().enumerate().map(|(i, &p)| {
            (
                p,
                (points[(i + 1).min(RINGS)] - points[i.saturating_sub(1)])
                    .normalize_or(Vec3::NEG_Y),
            )
        });
        sweep(
            geometry,
            samples,
            6,
            Vec2::new(width * share, 0.00062),
            |p, tangent| {
                tangent
                    .cross((p - groom.centre) / radii_sq)
                    .normalize_or(Vec3::X)
            },
            |_, t| {
                (0.16 + 0.84 * super::super::cut::smooth(t / 0.38))
                    * (1. - 0.965 * super::super::cut::smooth((t - 0.38) / 0.62))
            },
            f32::from(group) * 0.013 + index as f32 * 0.005,
        );
    }
}
