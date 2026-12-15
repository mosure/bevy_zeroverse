//! Continuous volumes for gathered hair. Both start inside the fitted scalp;
//! the tie, free length and wound bun stay in the wearer's existing hair mesh.
use super::{Geometry, Groom, Root};
use bevy::prelude::*;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

struct Ring {
    centre: Vec3,
    wide: Vec3,
    deep: Vec3,
}

fn shell(
    g: &mut Geometry,
    rows: usize,
    sides: usize,
    cross_length: f32,
    ring: impl Fn(f32) -> Ring,
    relief: impl Fn(f32, f32) -> f32,
    wound: bool,
) {
    let base = g.positions.len() as u32;
    let stride = sides as u32 + 1;
    let mut ends = [Vec3::ZERO; 2];
    let mut previous = Vec3::ZERO;
    let mut arc = 0.;
    for i in 0..=rows {
        let t = i as f32 / rows as f32;
        let r = ring(t);
        if i == 0 {
            ends[0] = r.centre;
        } else {
            arc += r.centre.distance(previous);
        }
        previous = r.centre;
        for j in 0..=sides {
            let u = j as f32 / sides as f32;
            let a = if j == sides { 0. } else { u * TAU };
            let (s, c) = a.sin_cos();
            let radial = r.wide * c + r.deep * s;
            g.positions
                .push((r.centre + radial * relief(t, a)).to_array());
            g.normals.push(radial.normalize_or(Vec3::Y).to_array());
            let across = cross_length * u;
            g.uvs.push(if wound {
                [arc - across * 0.10, across]
            } else {
                [across, arc]
            });
        }
    }
    ends[1] = previous;
    for i in 0..rows as u32 {
        for j in 0..sides as u32 {
            let a = base + i * stride + j;
            let b = a + stride;
            g.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
        }
    }
    for (i, centre) in ends.into_iter().enumerate() {
        let start = base + i as u32 * rows as u32 * stride;
        let pole = g.positions.len() as u32;
        g.positions.push(centre.to_array());
        g.normals.push(Vec3::Y.to_array());
        g.uvs.push([0., i as f32 * arc]);
        for j in 0..sides as u32 {
            let a = start + j;
            g.indices.extend(if i == 0 {
                [pole, a + 1, a]
            } else {
                [pole, a, a + 1]
            });
        }
    }
}

pub(super) fn lateral(axis: Vec3) -> Vec3 {
    (Vec3::X - axis * axis.x).normalize_or(Vec3::Y)
}

pub(super) fn bun(g: &mut Geometry, groom: &Groom, root: &Root, width: f32) {
    if let Some(cut) = groom.program.tie.and_then(|tie| tie.bun) {
        return super::bun::append(g, groom, root, width, cut);
    }
    let axis = root.normal.lerp(Vec3::Z, 0.25).normalize_or(Vec3::Z);
    let wide = lateral(axis);
    let up = axis.cross(wide);
    let program = &groom.program;
    let span = width * (1.28 + program.drop_m * 1.15);
    let depth = span * (0.95 + 0.45 * program.tie_height);
    let height = span * (0.79 + 0.23 * program.layers);
    let turns = 1.2 + 1.3 * program.layers;
    shell(
        g,
        22,
        26,
        TAU * span,
        |t| {
            let theta = PI * (0.08 + 0.90 * t);
            let (s, c) = theta.sin_cos();
            Ring {
                centre: root.point
                    + axis * (depth * (0.46 - 0.53 * c))
                    + wide * (span * program.sweep * 0.28 * s * s),
                wide: wide * (span * s),
                deep: up * (height * s),
            }
        },
        |t, a| {
            let phase = a + TAU * turns * t + 0.45 * (2. * a + program.sweep).sin();
            1. + 0.092 * phase.cos() + 0.045 * (3. * phase + 0.6).cos()
        },
        true,
    );
}

pub(super) fn ponytail(g: &mut Geometry, groom: &Groom, root: &Root, width: f32, high: bool) {
    let p = &groom.program;
    let length = p.drop_m + groom.size.y * 0.38;
    let launch = (root.normal.lerp(Vec3::Z, 0.51) + Vec3::Y * if high { 0.40 } else { 0.08 })
        .normalize_or(Vec3::Z);
    let bend = (width * (2.3 + p.tie_height * 2.2)).min(length * 0.46);
    let radius = bend / FRAC_PI_2;
    let phase = groom.part + p.crown_whorl;
    let wave = (0.002 + 0.24 * p.curl_radius_m) * (0.3 + groom.curl);
    let buried = (width * 0.42).clamp(0.007, 0.014);
    let axis = |t: f32| {
        let dist = t * length;
        let angle = FRAC_PI_2 * (dist / bend).min(1.);
        let (s, c) = angle.sin_cos();
        let w = super::super::cut::smooth((dist - bend * 0.45) / (length * 0.63));
        root.point + launch * (radius * s - buried)
            - Vec3::Y * (radius * (1. - c) + (dist - bend).max(0.))
            + w * Vec3::new(
                p.sweep * 0.04 * t + wave * (dist * TAU / p.wave_length_m + phase).sin(),
                0.,
                wave * (dist * TAU / p.wave_length_m + phase).cos(),
            )
    };
    shell(
        g,
        36,
        24,
        TAU * width,
        |t| {
            let tangent =
                (axis((t + 0.001).min(1.)) - axis((t - 0.001).max(0.))).normalize_or(Vec3::NEG_Y);
            let wide = lateral(tangent);
            let base = super::super::cut::smooth(t * length / (buried + 0.012));
            let plume = 0.12 + 0.39 * base + 0.62 * super::super::cut::smooth(t / 0.29);
            let taper = 1. - 0.96 * t.powf(1.55 + p.layers * 0.65);
            let span = width * plume * taper;
            Ring {
                centre: axis(t),
                wide: wide * (span * p.spread),
                deep: tangent.cross(wide) * (span * (0.69 + groom.curl * 0.16)),
            }
        },
        |t, a| {
            let sweep = a + 0.38 * (t * PI + phase).sin() + groom.curl * t * 0.8;
            1. + 0.065 * (3. * sweep + phase).sin()
                + 0.043 * (5. * sweep - phase).cos()
                + 0.028 * (7. * sweep + 0.5).cos()
        },
        false,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        envelope::ray_triangle,
        humans::{hair::HairStyle, sample_person, HumanPoseKind},
    };

    #[test]
    fn gathered_hair_has_a_filled_centre_an_attached_root_and_a_tapered_tail() {
        for seed in [4, 21, 71, 128] {
            let mut h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            for style in [HairStyle::Bun, HairStyle::Ponytail, HairStyle::HighPonytail] {
                h.set_hairstyle(style);
                let ext = Vec3::new(0.078, 0.117, 0.096);
                let groom = Groom::new(&h, -ext, ext);
                let root = Root {
                    point: Vec3::new(0.014, 0.05, 0.081),
                    normal: Vec3::new(0.12, 0.45, 0.86).normalize(),
                };
                let width = 0.026;
                let mut hair = Geometry::default();
                if style == HairStyle::Bun {
                    bun(&mut hair, &groom, &root, width);
                    let axis = root.normal.lerp(Vec3::Z, 0.25).normalize();
                    let side = lateral(axis);
                    let up = axis.cross(side);
                    for offset in [
                        Vec2::new(0.08, -0.1),
                        Vec2::new(-0.21, 0.15),
                        Vec2::new(0.16, 0.23),
                    ] {
                        let origin =
                            root.point + width * (side * offset.x + up * offset.y) + axis * 0.12;
                        let mut hits: Vec<_> = hair
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(|tri| {
                                ray_triangle(
                                    origin,
                                    -axis,
                                    tri.map(|j| Vec3::from_array(hair.positions[j as usize])),
                                )
                            })
                            .collect();
                        hits.sort_by(f32::total_cmp);
                        assert!(
                            hits.len() >= 2 && hits.last().unwrap() - hits[0] > 0.022,
                            "open bun {seed} {hits:?}"
                        );
                    }
                } else {
                    ponytail(
                        &mut hair,
                        &groom,
                        &root,
                        width,
                        style == HairStyle::HighPonytail,
                    );
                    let centre = |r: usize| {
                        hair.positions[r * 25..r * 25 + 24]
                            .iter()
                            .map(|&p| Vec3::from_array(p))
                            .sum::<Vec3>()
                            / 24.
                    };
                    let base = centre(0) - root.point;
                    assert!(base.length() <= 0.015 && base.dot(root.normal) < -0.005);
                    assert!((centre(2) - centre(0)).dot(root.normal) > 0.008);
                    assert!(centre(36).y < centre(0).y - groom.program.drop_m * 0.70);
                    let diam = |r: usize| {
                        Vec3::from_array(hair.positions[r * 25])
                            .distance(Vec3::from_array(hair.positions[r * 25 + 12]))
                    };
                    assert!(diam(9) > diam(0) * 1.4 && diam(36) < 0.10 * diam(9));
                }
                assert!(hair.positions.len() < 950);
                for tri in hair.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(hair.positions[i as usize]));
                    assert!((b - a).cross(c - a).length_squared() > 1e-18);
                }
            }
        }
    }
}
