//! Closed elliptical tresses, plaits, fringe and silhouette wisps. No alpha cards.
use super::{groom::Groom, Geometry, HairStyle, IndoorHuman};
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::{PI, TAU};

pub(super) fn tube(
    g: &mut Geometry,
    rings: u32,
    sides: u32,
    width: f32,
    centre: impl Fn(f32) -> Vec3,
    radius: impl Fn(f32) -> f32,
    uv_offset: f32,
) {
    tress(
        g,
        rings,
        sides,
        Vec2::splat(width),
        centre,
        radius,
        uv_offset,
    );
}

pub(super) fn tress(
    g: &mut Geometry,
    rings: u32,
    sides: u32,
    section: Vec2,
    centre: impl Fn(f32) -> Vec3,
    radius: impl Fn(f32) -> f32,
    uv_offset: f32,
) {
    let samples = (0..(rings as usize + 1)).map(|i| {
        let t = i as f32 / rings as f32;
        let tangent =
            (centre((t + 0.001).min(1.)) - centre((t - 0.001).max(0.))).normalize_or(Vec3::NEG_Y);
        (centre(t), tangent)
    });
    sweep(g, samples, sides, section, Vec3::X, radius, uv_offset);
}

/// Loose locks follow an already sampled guide. Their broad axis lies along
/// the head's circumference, including at the temples when seen in profile.
pub(super) fn loose_lock(
    g: &mut Geometry,
    path: &[Vec3],
    section: Vec2,
    across: Vec3,
    radius: impl Fn(f32) -> f32,
    uv_offset: f32,
) {
    let samples = path.iter().enumerate().map(|(i, &p)| {
        let tangent = path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)];
        (p, tangent.normalize_or(Vec3::NEG_Y))
    });
    sweep(g, samples, 10, section, across, radius, uv_offset);
}

fn sweep(
    g: &mut Geometry,
    samples: impl ExactSizeIterator<Item = (Vec3, Vec3)>,
    sides: u32,
    section: Vec2,
    across: Vec3,
    radius: impl Fn(f32) -> f32,
    uv_offset: f32,
) {
    let rings = samples.len() as u32 - 1;
    let base = g.positions.len() as u32;
    let mut distance = 0.;
    let mut first = Vec3::ZERO;
    let mut previous = Vec3::ZERO;
    for (row, (p, tangent)) in samples.enumerate() {
        let t = row as f32 / rings as f32;
        if row == 0 {
            first = p;
        } else {
            distance += p.distance(previous);
        }
        previous = p;
        let x = (across - tangent * tangent.dot(across))
            .try_normalize()
            .unwrap_or_else(|| tangent.any_orthonormal_vector());
        let y = tangent.cross(x);
        let taper = radius(t);
        for side in 0..=sides {
            let a = if side == sides {
                0.
            } else {
                TAU * side as f32 / sides as f32
            };
            let radial = x * (a.cos() * section.x) + y * (a.sin() * section.y);
            let n = (x * (a.cos() / section.x) + y * (a.sin() / section.y)).normalize_or(x);
            g.positions.push((p + radial * taper).to_array());
            g.normals.push(n.to_array());
            g.uvs.push([
                TAU * side as f32 / sides as f32 * section.x + uv_offset,
                distance,
            ]);
        }
    }
    for row in 0..rings {
        for side in 0..sides {
            let a = base + row * (sides + 1) + side;
            let b = a + sides + 1;
            g.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
        }
    }
    for row in [0, rings] {
        let cap = g.positions.len() as u32;
        let ring = base + row * (sides + 1);
        let t = row as f32 / rings as f32;
        g.positions
            .push(if row == 0 { first } else { previous }.to_array());
        g.normals.push(Vec3::Y.to_array());
        g.uvs.push([uv_offset, t * distance]);
        for side in 0..sides {
            if row == 0 {
                g.indices.extend([cap, ring + side + 1, ring + side]);
            } else {
                g.indices.extend([cap, ring + side, ring + side + 1]);
            }
        }
    }
}

/// Closed, thin backing fitted to the same paths as the outer loose locks.
/// It stays behind those locks and shares their metre-based fibre coordinates.
pub(super) fn backing(g: &mut Geometry, paths: &[Vec<Vec3>]) {
    if paths.len() < 2 {
        return;
    }
    let rows = paths[0].len();
    let layer = (rows * paths.len()) as u32;
    let base = g.positions.len() as u32;
    for offset in [-0.0045, -0.0020] {
        let mut cross_arc = vec![0.; rows];
        for (col, path) in paths.iter().enumerate() {
            let mut arc = 0.;
            for (row, &p) in path.iter().enumerate() {
                let prev = paths[col.saturating_sub(1)][row];
                let across = paths[(col + 1).min(paths.len() - 1)][row] - prev;
                let down = path[(row + 1).min(rows - 1)] - path[row.saturating_sub(1)];
                let outward = down.cross(across).normalize_or(Vec3::Z);
                arc += p.distance(path[row.saturating_sub(1)]);
                cross_arc[row] += p.distance(prev);
                g.positions.push((p + outward * offset).to_array());
                g.normals.push(outward.to_array());
                g.uvs.push([cross_arc[row], arc]);
            }
        }
    }
    let mut quad = |a, b, c, d| g.indices.extend([a, b, c, a, c, d]);
    for col in 0..paths.len() - 1 {
        for row in 0..rows - 1 {
            let a = base + (col * rows + row) as u32;
            let b = a + rows as u32;
            quad(a, b, b + 1, a + 1);
            quad(a + layer, a + layer + 1, b + layer + 1, b + layer);
        }
        for row in [0, rows - 1] {
            let a = base + (col * rows + row) as u32;
            let b = a + rows as u32;
            if row == 0 {
                quad(a, a + layer, b + layer, b);
            } else {
                quad(a, b, b + layer, a + layer);
            }
        }
    }
    for col in [0, paths.len() - 1] {
        for row in 0..rows - 1 {
            let a = base + (col * rows + row) as u32;
            if col == 0 {
                quad(a, a + 1, a + layer + 1, a + layer);
            } else {
                quad(a, a + layer, a + layer + 1, a + 1);
            }
        }
    }
}

pub(super) struct Root {
    pub point: Vec3,
    pub normal: Vec3,
}

pub(super) fn roots(
    h: &IndoorHuman,
    groom: &Groom,
    scalp: &[(Vec3, Vec3)],
    scale: f32,
) -> Vec<Root> {
    let style = HairStyle::from_id(h.hairstyle).unwrap();
    let count = if style == HairStyle::TwinBraids { 2 } else { 1 };
    let tie = groom.program.tie;
    let height = if style == HairStyle::HighPonytail {
        tie.map_or(0.76, |_| 0.635 + 0.30 * groom.program.tie_height)
    } else {
        groom.program.tie_height
    };
    (0..count)
        .filter_map(|i| {
            let side = if count == 2 { i as f32 * 2. - 1. } else { 0. };
            let offset = tie.map_or(side * 0.30, |t| {
                if count == 2 {
                    t.offset.clamp(-0.025, 0.025) + side * t.twin_half_span
                } else {
                    t.offset
                }
            });
            let rise = tie.map_or(0., |t| side * t.twin_rise);
            let target = groom.centre + groom.size * Vec3::new(offset, height + rise - 0.5, 0.5);
            // Only evaluate the hairline whenever a vertex could displace the
            // current closest covered root. Fibre UVs and bulk are needed once.
            let mut nearest = f32::INFINITY;
            let mut source = None;
            for &(p, normal) in scalp {
                if p.z <= groom.centre.z || (side != 0. && (p.x - groom.centre.x) * side <= 0.) {
                    continue;
                }
                let distance = p.distance_squared(target);
                if distance < nearest && groom.hairline_field(p) > 0.022 {
                    nearest = distance;
                    source = Some((p, normal));
                }
            }
            source.map(|(p, normal)| Root {
                // Bury the gathered base slightly in the rendered cap.
                // Height is a world-metre offset; the rest mesh is scaled.
                point: p + normal * (groom.sample(p).0 - 0.003) / scale,
                normal,
            })
        })
        .collect()
}

/// A three-strand plait alternates over and under at each crossing. At the
/// side-to-centre half-turn the same strand has crossed the other two.
fn plait_course(angle: f32) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    Vec3::new(1.08 * sin, 0., 0.76 * 2. * sin * cos)
}

pub(super) fn tied(h: &IndoorHuman, groom: &Groom, roots: &[Root], g: &mut Geometry) {
    let style = HairStyle::from_id(h.hairstyle).unwrap();
    let program = &groom.program;
    let length = program.drop_m + groom.size.y * 0.38;
    let width = (groom.size.x * 0.14 * groom.volume.sqrt()).clamp(0.018, 0.037);
    for root in roots {
        tube(
            g,
            6,
            12,
            width * 0.85,
            |t| root.point + root.normal * (0.012 * t) - Vec3::Y * (0.010 * t),
            |t| 0.80 + 0.20 * t,
            0.,
        );
    }
    if style == HairStyle::Bun {
        let Some(root) = roots.first() else { return };
        let origin = root.point;
        for k in 0..3 {
            tube(
                g,
                40,
                12,
                width * 0.38,
                |t| {
                    let a = t * TAU * 1.8 + k as f32 * TAU / 3.;
                    let r = width * (0.8 + 0.22 * (PI * t).sin());
                    origin + Vec3::new(r * a.sin(), r * a.cos(), width * 0.6 + t * width * 0.7)
                },
                |t| 1. - 0.55 * t.powi(8),
                k as f32 * 0.017,
            );
        }
        return;
    }
    for root in roots {
        let start = root.point;
        let braided = matches!(style, HairStyle::Braid | HairStyle::TwinBraids);
        let plait = program.tie.filter(|_| braided);
        let splay = if style == HairStyle::TwinBraids && plait.is_some() {
            (start.x - groom.centre.x).signum() * width
        } else {
            0.
        };
        let axis = |t: f32| {
            let fall = (PI * t * 0.75).sin();
            start
                + Vec3::new(
                    program.sweep * 0.038 * t * t + splay * fall,
                    -length * t
                        + if style == HairStyle::HighPonytail {
                            0.065 * (PI * t).sin()
                        } else {
                            0.
                        },
                    (0.06 + width) * fall,
                )
        };
        let strands = if braided { 3 } else { 7 };
        let turns = plait.map_or(length / 0.07, |tie| length / (2. * tie.braid_pitch_m));
        let steps = if plait.is_some() {
            (turns * 16.).ceil().clamp(26., 120.) as u32
        } else if braided {
            72
        } else {
            40
        };
        let strand_width = if plait.is_some() {
            0.46
        } else if braided {
            0.48
        } else {
            0.33
        };
        // Gather the three centres a little faster than the tufts taper, so
        // their tips still meet. Free ponytail locks retain their spread.
        let taper = if plait.is_some() { 0.73 } else { 0.65 };
        for k in 0..strands {
            let phase = k as f32 * TAU / strands as f32;
            tube(
                g,
                steps,
                10,
                width * strand_width,
                |t| {
                    let a = phase
                        + if braided {
                            if plait.is_some() {
                                t * turns * TAU
                            } else {
                                t * length / 0.07 * TAU
                            }
                        } else {
                            t * groom.curl * TAU * 0.65
                        };
                    let gather = (t * length / 0.045).clamp(0., 1.);
                    let gather = gather * gather * (3. - 2. * gather);
                    let radius = width * (0.18 + 0.46 * gather) * (1. - taper * t.powf(1.4));
                    let section = if plait.is_some() {
                        plait_course(a)
                    } else {
                        Vec3::new(a.sin(), 0., a.cos())
                    };
                    axis(t) + section * radius
                },
                |t| 0.95 - 0.73 * t.powf(2.4),
                k as f32 * 0.009,
            );
        }
    }
}

fn front_surface(xy: Vec2, triangles: &[[Vec3; 3]]) -> Option<Vec3> {
    let mut z = f32::INFINITY;
    for &[a, b, c] in triangles {
        let ab = (b - a).truncate();
        let ac = (c - a).truncate();
        let delta = xy - a.truncate();
        let det = ab.perp_dot(ac);
        if det.abs() < 1e-10 {
            continue;
        }
        let u = delta.perp_dot(ac) / det;
        let v = ab.perp_dot(delta) / det;
        if u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 {
            z = z.min(a.z + u * (b.z - a.z) + v * (c.z - a.z));
        }
    }
    z.is_finite().then_some(xy.extend(z))
}

pub(super) fn fringe(h: &IndoorHuman, groom: &Groom, triangles: &[[Vec3; 3]], g: &mut Geometry) {
    let style = HairStyle::from_id(h.hairstyle).unwrap();
    let heading = groom.program.comb_angle_rad;
    let coverage = if style == HairStyle::Pixie && heading.is_some() {
        0.16 + 0.58 * groom.program.bangs
    } else if style == HairStyle::Pixie {
        0.36
    } else {
        groom.program.bangs.max(0.2)
    };
    let count = groom.program.fringe_groups.unwrap_or(9).clamp(5, 12);
    let cut = groom.program.fringe_groups.is_some();
    let mut layout = super::super::stream(h.seed, u64::from_le_bytes(*b"FringeXY"));
    let part_bias: f32 = layout.random_range(-0.35..0.35);
    for k in 0..count {
        let cell = if heading.is_some() {
            layout.random_range(-0.23..0.23)
        } else {
            0.
        };
        let f = 2. * (k as f32 + cell) / (count - 1) as f32 - 1.;
        let turn = if cut {
            groom.noise(Vec3::new(f * 2., 0.24, 1.7), 2.6)
        } else {
            0.
        };
        let graduation = if cut {
            0.12 * groom.program.sweep * f + 0.075 * turn
        } else {
            0.
        };
        let variation: f32 = if heading.is_some() {
            layout.random_range(-1.0..1.0)
        } else {
            0.
        };
        let root = groom.centre.truncate()
            + Vec2::new(
                f * groom.size.x * 0.29 + groom.part * 0.012,
                groom.size.y * 0.44,
            );
        let end = groom.centre.truncate()
            + Vec2::new(
                f * groom.size.x * 0.39
                    + groom.program.sweep * 0.02
                    + turn * 0.009
                    + heading.unwrap_or(0.) * 0.020,
                groom.size.y * (0.35 - coverage * 0.15 + graduation)
                    + f.abs() * 0.008
                    + variation * 0.005,
            );
        // Project the combed path onto the actual upper forehead. Bounding-box
        // corners left horizontal free-floating spikes on smaller Anny heads.
        let bow = groom.program.sweep * 0.006 + heading.map_or(0., |a| (a + part_bias * f) * 0.011);
        // Every point on this curved guide is inside this rectangle. Keep all
        // intersecting forehead triangles, including those crossing a boundary.
        let margin = Vec2::new(bow.abs() + 0.0001, 0.0001);
        let lo = root.min(end) - margin;
        let hi = root.max(end) + margin;
        let candidates: Vec<_> = triangles
            .iter()
            .copied()
            .filter(|&[a, b, c]| {
                a.min(b).min(c).truncate().cmple(hi).all()
                    && a.max(b).max(c).truncate().cmpge(lo).all()
            })
            .collect();
        const STEPS: usize = 18;
        let points: Vec<_> = (0..=STEPS)
            .filter_map(|i| {
                let t = i as f32 / STEPS as f32;
                let mut xy = root.lerp(end, t);
                xy.x += bow * (PI * t).sin();
                front_surface(xy, &candidates).map(|p| {
                    let n = ((p - groom.centre) / groom.size.powf(2.)).normalize_or(Vec3::NEG_Z);
                    let lift = if cut {
                        // Bury the root in the scalp hair, bringing the end
                        // flush with the forehead as the section tapers.
                        -0.0008 + 0.0024 * (PI * t).sin() + t * 0.0014
                    } else {
                        0.0028
                    };
                    p + n * (groom.sample(p).0 + lift)
                })
            })
            .collect();
        if points.len() != STEPS + 1 {
            continue;
        }
        if cut {
            let width =
                groom.size.x * (0.29 + 0.036 * turn + variation * 0.052) / (count - 1) as f32;
            loose_lock(
                g,
                &points,
                Vec2::new(width, 0.0009),
                Vec3::X,
                |t| (0.96 - 0.89 * t.powf(1.5 + 0.40 * turn + 0.36 * variation)).max(0.07),
                k as f32 * 0.013,
            );
            continue;
        }
        tress(
            g,
            STEPS as u32,
            10,
            Vec2::new(groom.size.x * 0.055, 0.0018),
            |t| {
                let s = t * STEPS as f32;
                let i = (s as usize).min(STEPS - 1);
                points[i].lerp(points[i + 1], s - i as f32)
            },
            |t| 0.85 - 0.50 * t.powi(3),
            k as f32 * 0.013,
        );
    }
}

/// Face-area normals after posing; the closed topology retains outward winding.
pub(super) fn recompute_normals(g: &mut Geometry, first_vertex: usize, first_index: usize) {
    let mut sums = vec![Vec3::ZERO; g.positions.len() - first_vertex];
    for tri in g.indices[first_index..].as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
        let n = (b - a).cross(c - a);
        for &i in tri {
            sums[i as usize - first_vertex] += n;
        }
    }
    let mut welds = std::collections::HashMap::<[u32; 3], Vec3>::new();
    for (p, &sum) in g.positions[first_vertex..].iter().zip(&sums) {
        *welds.entry(p.map(f32::to_bits)).or_default() += sum;
    }
    for (p, n) in g.positions[first_vertex..]
        .iter()
        .zip(&mut g.normals[first_vertex..])
    {
        *n = welds[&p.map(f32::to_bits)].normalize_or(Vec3::Y).to_array();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

    #[test]
    fn a_profile_lock_and_its_backing_have_width_along_the_temple() {
        let path = |z| {
            vec![
                Vec3::new(0.09, 0.12, z),
                Vec3::new(0.09, 0.05, z),
                Vec3::new(0.09, -0.02, z),
            ]
        };
        let paths = [path(0.013), path(0.), path(-0.013)];
        let mut lock = Geometry::default();
        loose_lock(
            &mut lock,
            &paths[1],
            Vec2::new(0.009, 0.003),
            Vec3::NEG_Z,
            |_| 1.,
            0.,
        );
        let span = lock.positions.iter().map(|p| Vec3::from_array(*p)).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        );
        let span = span.1 - span.0;
        assert!(span.z > 0.017 && span.x < 0.0061);
        let mut base = Geometry::default();
        backing(&mut base, &paths);
        for layer in 0..2 {
            for (col, path) in paths.iter().enumerate() {
                for (row, vertex) in path.iter().enumerate() {
                    let i = layer * 9 + col * 3 + row;
                    let p = Vec3::from_array(base.positions[i]);
                    assert!(p.x < 0.089 && p.x > 0.085);
                    assert!((p.z - vertex.z).abs() < 1e-7);
                    assert!((base.uvs[i][0] - col as f32 * 0.013).abs() < 1e-7);
                    assert!((base.uvs[i][1] - row as f32 * 0.07).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn plait_crossings_alternate_and_the_strands_remain_separate() {
        for (step, degrees) in [30., 150., 210., 330.].into_iter().enumerate() {
            let theta = degrees * PI / 180.;
            let a = plait_course(theta);
            let phase = if step % 2 == 0 {
                TAU / 3.
            } else {
                2. * TAU / 3.
            };
            let b = plait_course(theta + phase);
            assert!((a.x - b.x).abs() < 1e-5);
            assert!((1.20..1.38).contains(&(a.z - b.z).abs()));
            assert_eq!(a.z > b.z, step % 2 == 0);
        }
    }

    #[test]
    fn tied_roots_stay_on_individual_scalp_sides_at_extreme_tie_heights() {
        let mut h = sample_person(
            31,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        for size in [Vec3::new(0.135, 0.285, 0.18), Vec3::new(0.19, 0.34, 0.23)] {
            let centre = Vec3::new(0., 1.65, 0.);
            let scalp: Vec<_> = (1..24)
                .flat_map(|row| (0..48).map(move |col| (row, col)))
                .map(|(row, col)| {
                    let theta = PI * row as f32 / 24.;
                    let phi = TAU * col as f32 / 48.;
                    let direction = Vec3::new(
                        theta.sin() * phi.sin(),
                        theta.cos(),
                        theta.sin() * phi.cos(),
                    );
                    (
                        centre + direction * size * 0.5,
                        (direction / size).normalize(),
                    )
                })
                .collect();
            for style in [
                HairStyle::Bun,
                HairStyle::Ponytail,
                HairStyle::Braid,
                HairStyle::TwinBraids,
                HairStyle::HighPonytail,
            ] {
                h.hairstyle = style as u8;
                h.appearance.as_mut().unwrap().hair_program.tie =
                    super::super::HairTie::sample(91, style);
                let mut heights = Vec::new();
                for height in [0., 0.18, 0.5, 0.78, 1.] {
                    h.appearance.as_mut().unwrap().hair_program.tie_height = height;
                    let groom = Groom::new(&h, centre - size * 0.5, centre + size * 0.5);
                    for scale in [0.8, 1.25] {
                        let roots = roots(&h, &groom, &scalp, scale);
                        assert_eq!(
                            roots.len(),
                            if style == HairStyle::TwinBraids { 2 } else { 1 }
                        );
                        if roots.len() == 2 {
                            assert!(roots[0].point.x < centre.x && roots[1].point.x > centre.x);
                            assert!(roots[0].point.distance(roots[1].point) > size.x * 0.2);
                        }
                        if scale == 0.8 {
                            heights.push(roots[0].point.y);
                        }
                        for root in roots {
                            let distance = scalp
                                .iter()
                                .map(|(p, _)| p.distance(root.point))
                                .fold(f32::INFINITY, f32::min);
                            assert!(distance < 0.018, "detached {style:?} root: {distance} m");
                            assert!(
                                groom.sample(root.point).1 > 0.01,
                                "root below the rendered hairline"
                            );
                        }
                    }
                }
                if style == HairStyle::HighPonytail {
                    assert!(heights[4] - heights[0] > 0.018, "{heights:?}");
                    assert!(heights.windows(2).all(|p| p[1] + 0.001 >= p[0]));
                    h.appearance.as_mut().unwrap().hair_program.tie = None;
                    let legacy_root = |h: &IndoorHuman| {
                        let groom = Groom::new(h, centre - size * 0.5, centre + size * 0.5);
                        roots(h, &groom, &scalp, 1.)[0].point
                    };
                    let upper = legacy_root(&h);
                    h.appearance.as_mut().unwrap().hair_program.tie_height = 0.;
                    assert_eq!(upper, legacy_root(&h));
                }
            }
        }
    }
}
