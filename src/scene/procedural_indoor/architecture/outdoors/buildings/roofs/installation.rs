//! Fit one assembly to an exposed roof. All coordinates are measured
//! along the actual pitch, including the support and the module joints.
use super::*;
use crate::scene::procedural_indoor::materials::exterior::solar;

#[derive(Debug, Clone, Copy)]
struct Array {
    panel: Vec2,
    turned: bool,
    across: usize,
    along: usize,
    gap: f32,
}

impl Array {
    fn fit(space: Vec2, r: &mut impl Rng) -> Option<Self> {
        let panel = Vec2::new(r.random_range(0.91..1.16), r.random_range(1.51..2.04));
        let gap = r.random_range(0.024..0.061);
        let order = r.random_bool(0.5);
        [order, !order]
            .into_iter()
            .map(|turned| {
                let panel = if turned { panel.yx() } else { panel };
                let fit = ((space + gap) / (panel + gap)).floor().as_uvec2();
                Self {
                    panel,
                    turned,
                    across: fit.x.min(3) as usize,
                    along: fit.y.min(2) as usize,
                    gap,
                }
            })
            .filter(|s| s.across * s.along > 0)
            .max_by_key(|s| s.across * s.along)
    }

    fn span(self) -> Vec2 {
        (self.panel + self.gap) * Vec2::new(self.across as f32, self.along as f32) - self.gap
    }
}

struct Deck {
    frame: Transform,
    metal: String,
    pane: String,
}

impl Deck {
    fn box_on(&self, a: &mut Assembly, at: Vec2, bottom: f32, size: Vec2, h: f32, glass: bool) {
        let (s, name) = if glass {
            (Surface::Glass, &self.pane)
        } else {
            (Surface::Metal, &self.metal)
        };
        let pos = Vec3::new(at.x, bottom + 0.5 * h, at.y);
        a.part(s, name).cuboid(
            Vec3::new(size.x, h, size.y),
            0.,
            self.frame * Transform::from_translation(pos),
        );
    }

    fn array(&self, a: &mut Assembly, center: Vec2, rack: Array) {
        let span = rack.span();
        let first = center - 0.5 * (span - rack.panel);
        for j in 0..rack.along {
            let z = first.y + j as f32 * (rack.panel.y + rack.gap);
            for sign in [-1., 1.] {
                self.box_on(
                    a,
                    Vec2::new(center.x, z + sign * 0.29 * rack.panel.y),
                    -0.003,
                    Vec2::new(span.x - 0.14, 0.06),
                    0.088,
                    false,
                );
            }
            for i in 0..rack.across {
                let x = first.x + i as f32 * (rack.panel.x + rack.gap);
                self.module(a, Vec2::new(x, z), rack);
            }
        }
    }

    fn module(&self, a: &mut Assembly, center: Vec2, rack: Array) {
        // The laminate replaces the top face. It is part of the sealed
        // casing, with no second skin for the depth buffer to arbitrate.
        let corners = [Vec2::ZERO, Vec2::Y, Vec2::ONE, Vec2::X];
        let at = |c: Vec2, h| {
            self.frame
                .transform_point((center + (c - 0.5) * rack.panel).extend(h).xzy())
        };
        let top = corners.map(|c| at(c, 0.129));
        let base = corners.map(|c| at(c, 0.083));
        let axes = self.frame.rotation;
        let g = a.part(Surface::Metal, &self.metal);
        g.metric_quad(base, axes * Vec3::NEG_Y);
        for (i, n) in [Vec3::NEG_X, Vec3::Z, Vec3::X, Vec3::NEG_Z]
            .into_iter()
            .enumerate()
        {
            let j = (i + 1) % 4;
            g.metric_quad([base[i], base[j], top[j], top[i]], axes * n);
        }
        let uv = corners.map(|p| {
            if rack.turned {
                [p.y, 1. - p.x]
            } else {
                p.to_array()
            }
        });
        a.part(Surface::Metal, solar::LABEL)
            .vertex_quad(top, [axes * Vec3::Y; 4], uv);
    }
}

pub(super) fn fit(
    a: &mut Assembly,
    p: &Parcel,
    center: Vec3,
    size: Vec2,
    angle: f32,
    solar_fraction: f32,
) {
    let available = size - 0.46;
    if available.min_element() < 0.49 {
        return;
    }
    let mut r = stream(
        p.seed,
        u64::from_le_bytes(*b"RoofWork") + u64::from(center.x > 0.),
    );
    let role = r.random::<f32>();
    // The choices of mechanical services and rooflights stay independent
    // of local solar adoption. Roofs without modules may simply be bare.
    if role < 0.57 - solar_fraction {
        return;
    }
    let yaw = Quat::from_rotation_y(p.yaw);
    let deck = Deck {
        frame: Transform::from_translation(p.center.extend(0.).xzy() + yaw * center)
            .with_rotation(yaw * Quat::from_rotation_z(angle)),
        metal: finish(Surface::Metal, "other_structure", p.seed),
        pane: finish(Surface::Glass, "window", p.seed),
    };
    let offset = Vec2::new(r.random_range(-0.43..0.43), r.random_range(-0.43..0.43));
    if role < 0.57 {
        if let Some(rack) = Array::fit(available, &mut r) {
            deck.array(a, offset * (available - rack.span()), rack);
            return;
        }
    }
    let curb = available.min(Vec2::new(
        r.random_range(0.68..1.62),
        r.random_range(0.84..2.38),
    ));
    let at = offset * (available - curb);
    if angle == 0. && role > 0.71 {
        // A plant housing has a raised intake and separate exhaust fins.
        let h = r.random_range(0.29..0.82);
        deck.box_on(a, at, -0.005, curb, h, false);
        let n = (curb.y / r.random_range(0.15..0.28)).round().clamp(3., 8.) as usize;
        let pitch = (curb.y - 0.12) / n as f32;
        for i in 0..n {
            let z = pitch * ((i as f32 + 0.5) - n as f32 * 0.5);
            deck.box_on(
                a,
                at + Vec2::Y * z,
                h - 0.008,
                Vec2::new(curb.x - 0.12, pitch * 0.54),
                0.055,
                false,
            );
        }
    } else {
        // Low rooflights have a weathering curb and a few divided lights.
        let h = r.random_range(0.068..0.133);
        deck.box_on(a, at, -0.003, curb, h, false);
        let n = (curb.y / r.random_range(0.47..0.93)).round().max(1.) as usize;
        let pitch = (curb.y - 0.068) / n as f32;
        for i in 0..n {
            let z = pitch * ((i as f32 + 0.5) - n as f32 * 0.5);
            deck.box_on(
                a,
                at + Vec2::Y * z,
                h - 0.006,
                Vec2::new(curb.x - 0.125, pitch - 0.052),
                0.022,
                true,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::architecture::outdoors::qualification;

    #[test]
    fn services_follow_the_support_plane_with_clear_edges_and_no_floating_panels() {
        let mut counts = [0; 4];
        for seed in 0..192 {
            let mut r = stream(seed, 1934);
            let p = Parcel {
                center: Vec2::new(12.17, -7.31),
                size: Vec2::new(7.3, 6.1),
                yaw: r.random_range(-3.0..3.0),
                kind: 0,
                seed,
            };
            let angle = if seed % 3 == 0 {
                0.
            } else {
                r.random_range(-0.55..0.55)
            };
            let size = Vec2::new(r.random_range(1.1..7.0), r.random_range(1.2..5.9));
            let center = Vec3::new(if seed % 2 == 0 { 0.6 } else { -1.2 }, 5.82, 0.39);
            let frame = Transform::from_translation(p.center.extend(0.).xzy())
                .with_rotation(Quat::from_rotation_y(p.yaw))
                * Transform::from_translation(center).with_rotation(Quat::from_rotation_z(angle));
            let inverse = frame.compute_affine().inverse();
            let mut a = Assembly::default();
            fit(&mut a, &p, center, size, angle, 0.41);
            let mut bottom = f32::INFINITY;
            let mut kind = if a.parts.is_empty() { 0 } else { 1 };
            for ((surface, label), g) in &a.parts {
                if label == solar::LABEL {
                    kind = 3;
                    assert!((1..=6).contains(&(g.positions.len() / 4)));
                    let (quads, rest) = g.uvs.as_chunks::<4>();
                    assert!(rest.is_empty());
                    for quad in quads {
                        let mut corners = *quad;
                        corners.sort_by_key(|p| (p[0] as i32, p[1] as i32));
                        assert_eq!(&corners, &[[0., 0.], [0., 1.], [1., 0.], [1., 1.]]);
                    }
                } else if *surface == Surface::Glass {
                    kind = 2;
                }
                for point in &g.positions {
                    let v = inverse.transform_point3((*point).into());
                    assert!(
                        (size * 0.5 - v.xz().abs()).min_element() > 0.229,
                        "seed={seed} {v:?}"
                    );
                    bottom = bottom.min(v.y);
                    if label == solar::LABEL {
                        assert!((v.y - 0.129).abs() < 0.00001);
                    }
                }
            }
            if kind != 0 {
                assert!((-0.0051..=-0.0029).contains(&bottom));
                assert!(qualification::check(&a) <= 144);
            }
            counts[kind] += 1;
        }
        assert!(counts.iter().all(|n| *n > 4), "{counts:?}");
    }
}
