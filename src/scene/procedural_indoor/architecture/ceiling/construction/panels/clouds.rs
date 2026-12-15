//! Horizontal acoustic rafts. One closed slab with a flat underside and a
//! continuous fabric wrap around the edge, including the return on rounded ends.
use super::*;

struct Corner {
    xz: Vec2,
    smooth_normal: Option<Vec2>,
}

pub(super) fn draw(
    g: &mut Geometry,
    f: &Frame,
    top: f32,
    outline: CloudOutline,
    fraction: f32,
) -> f32 {
    let half = Vec2::new(f.length - 0.018, f.width - 0.012) * 0.5;
    let cut = 2. * half.y * fraction;
    let bottom = top - f.m.thickness_m.min(f.height * 0.30);
    let mut rim = Vec::with_capacity(24);
    match outline {
        CloudOutline::Rectangle | CloudOutline::ClippedCorners => {
            for s in [
                Vec2::ONE,
                Vec2::new(-1., 1.),
                Vec2::NEG_ONE,
                Vec2::new(1., -1.),
            ] {
                let tip = half * s;
                if outline == CloudOutline::Rectangle {
                    rim.push(Corner {
                        xz: tip,
                        smooth_normal: None,
                    });
                } else {
                    let inner_x = tip - Vec2::X * (s.x * cut);
                    let inner_z = tip - Vec2::Y * (s.y * cut);
                    let ends = if s.x == s.y {
                        [inner_z, inner_x]
                    } else {
                        [inner_x, inner_z]
                    };
                    rim.extend(ends.map(|xz| Corner {
                        xz,
                        smooth_normal: None,
                    }));
                }
            }
        }
        CloudOutline::RoundedCorners => {
            for (i, sign) in [
                Vec2::ONE,
                Vec2::new(-1., 1.),
                Vec2::NEG_ONE,
                Vec2::new(1., -1.),
            ]
            .into_iter()
            .enumerate()
            {
                let center = (half - Vec2::splat(cut)) * sign;
                for j in 0..=4 {
                    let direction = Vec2::from_angle(
                        (i as f32 + j as f32 * 0.25) * std::f32::consts::FRAC_PI_2,
                    );
                    rim.push(Corner {
                        xz: center + cut * direction,
                        smooth_normal: Some(direction),
                    });
                }
            }
        }
        CloudOutline::Oval => {
            for i in 0..24 {
                let direction = Vec2::from_angle(std::f32::consts::TAU * i as f32 / 24.);
                rim.push(Corner {
                    xz: half * direction,
                    smooth_normal: Some((direction / half).normalize()),
                });
            }
        }
    }
    for (y, upper) in [(bottom, false), (top, true)] {
        let base = g.positions.len() as u32;
        let normal = if upper { Vec3::Y } else { Vec3::NEG_Y };
        for p in std::iter::once(Vec2::ZERO).chain(rim.iter().map(|corner| corner.xz)) {
            g.positions.push([p.x, y, p.y]);
            g.normals.push(normal.to_array());
            g.uvs.push([p.x, if upper { -p.y } else { p.y }]);
        }
        for i in 0..rim.len() {
            let a = base + 1 + i as u32;
            let b = base + 1 + ((i + 1) % rim.len()) as u32;
            g.indices
                .extend(if upper { [base, b, a] } else { [base, a, b] });
        }
    }
    // Fit the back carrier to the chord at its outer edge. Its ends must
    // also cover the hanger eyes where the cloud recedes around a corner.
    let carrier_x = f.length * CARRIER_X + 0.5 * CARRIER_WIDTH_M;
    let mut half_chord = 0.0_f32;
    let mut u = 0.;
    for (i, a) in rim.iter().enumerate() {
        let b = &rim[(i + 1) % rim.len()];
        let edge = b.xz - a.xz;
        if (a.xz.x > carrier_x) != (b.xz.x > carrier_x) {
            let t = (carrier_x - a.xz.x) / edge.x;
            half_chord = half_chord.max((a.xz.y + t * edge.y).abs());
        }
        let flat = (-edge.perp()).normalize();
        let unext = u + edge.length();
        let point = |p: Vec2, y| Vec3::new(p.x, y, p.y);
        let na = point(a.smooth_normal.unwrap_or(flat), 0.);
        let nb = point(b.smooth_normal.unwrap_or(flat), 0.);
        g.vertex_quad(
            [
                point(a.xz, bottom),
                point(a.xz, top),
                point(b.xz, top),
                point(b.xz, bottom),
            ],
            [na, na, nb, nb],
            [
                [u, 0.],
                [u, bottom - top],
                [unext, bottom - top],
                [unext, 0.],
            ],
        );
        u = unext;
    }
    let eye_clearance = HANGER_Z * f.width + 0.004;
    2. * (half_chord - 0.008).min(0.44 * f.width).max(eye_clearance)
}
