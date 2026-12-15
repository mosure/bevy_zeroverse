//! Small sewn features fitted to the actual dressed surface, not box-shaped
//! torso attachments. Their vertices use the same Anny weight transfer as cloth.
use super::super::{activity::binding::Binding, HumanOutfit};
use super::{GarmentCut, HumanAssembly, HumanSurface, IndoorHuman};
use bevy::prelude::*;

mod panel;

#[derive(Clone, Copy, Default)]
pub(super) struct ClothPoint {
    pub position: Vec3,
    pub normal: Vec3,
    pub binding: Option<Binding>,
}

pub(in crate::scene::procedural_indoor::humans) fn append(
    h: &IndoorHuman,
    cut: &GarmentCut,
    rest: &[Vec3],
    faces: &[i64],
    positions: &[Vec3],
    normals: &[Vec3],
    mesh: &mut HumanAssembly,
) {
    if !h.outfit.buttoned() && !cut.program.pocket {
        return;
    }
    let layers = h.appearance.as_ref().and_then(|a| a.layers.as_ref());
    let front_hem = cut.front_hem();
    let band_center = |y: f32, side: f32| {
        if layers.is_some() {
            super::fastenings::band_center(cut, h.outfit, y, side)
        } else {
            0.
        }
    };
    // Project onto the exact front-facing garment triangles. Nearest-vertex
    // averages sit *inside* curved necks/chests and bury collars in the body.
    let cell = |p: Vec2| ((p.x / 0.03).floor() as i32, (p.y / 0.03).floor() as i32);
    let mut grid = std::collections::HashMap::<_, Vec<[usize; 3]>>::new();
    for quad in faces.as_chunks::<4>().0 {
        let [a, b, c, d] = quad.map(|i| i as usize);
        for ids in [[a, b, c], [a, c, d]] {
            let [a, b, c] = ids.map(|i| rest[i]);
            if (b - a).cross(c - a).z >= -1e-9 {
                continue;
            }
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            if hi.y < front_hem || lo.y > cut.neck || lo.x > 0.22 || hi.x < -0.22 {
                continue;
            }
            let (lx, ly) = cell(lo.truncate());
            let (hx, hy) = cell(hi.truncate());
            for x in lx..=hx {
                for y in ly..=hy {
                    grid.entry((x, y)).or_default().push(ids);
                }
            }
        }
    }
    let sources = mesh.fitted_surfaces.as_ref().map(|_| {
        super::super::body::activity_bindings(mesh.hand_rig.is_some(), mesh.facial_rig.is_some())
    });
    let project = |xy: Vec2, max_distance_sq: f32| -> Option<ClothPoint> {
        let (x, y) = cell(xy);
        let mut best = None;
        let mut score = f32::INFINITY;
        let mut best_distance = f32::INFINITY;
        for radius in 0_i32..=2 {
            for dx in -radius..=radius {
                for dy in -radius..=radius {
                    if dx.abs().max(dy.abs()) != radius {
                        continue;
                    }
                    let Some(triangles) = grid.get(&(x + dx, y + dy)) else {
                        continue;
                    };
                    for &ids in triangles {
                        let corners = ids.map(|i| rest[i].truncate());
                        let weights = triangle_weights(xy, corners);
                        let projected = corners[0] * weights.x
                            + corners[1] * weights.y
                            + corners[2] * weights.z;
                        let distance = xy.distance_squared(projected);
                        if distance > max_distance_sq {
                            continue;
                        }
                        let depth = ids
                            .iter()
                            .zip(weights.to_array())
                            .map(|(&i, w)| rest[i].z * w)
                            .sum::<f32>();
                        let candidate = distance + depth * 1e-6;
                        if candidate >= score {
                            continue;
                        }
                        score = candidate;
                        best_distance = distance;
                        let mut p = Vec3::ZERO;
                        let mut n = Vec3::ZERO;
                        for (&i, w) in ids.iter().zip(weights.to_array()) {
                            p += positions[i] * w;
                            n += normals[i] * w;
                        }
                        let n = n.normalize_or(Vec3::NEG_Z);
                        best = Some((p + n * 0.004, n, ids, weights));
                    }
                }
            }
            if best_distance < 1e-10 {
                break;
            }
        }
        best.map(|(position, normal, ids, weights)| ClothPoint {
            position,
            normal,
            binding: sources.map(|s| {
                Binding::blend([
                    (s[ids[0]], weights.x),
                    (s[ids[1]], weights.y),
                    (s[ids[2]], weights.z),
                ])
            }),
        })
    };
    let sample = |xy| project(xy, 0.0036);
    if let Some(collar) = cut.program.collar {
        let facing = if cut.program.binding_width_m.is_some() {
            HumanSurface::Shirt
        } else if h.outfit == HumanOutfit::Polo {
            HumanSurface::Seam
        } else {
            HumanSurface::Top
        };
        for side in [-1., 1.] {
            if let Some((wing, roll)) = collar.wing(cut, side) {
                panel::append(
                    mesh,
                    facing,
                    &wing,
                    panel::Profile::Turned {
                        roll,
                        // The hem folds with the facing, independently of
                        // the stitch strip on the rest of the shirt.
                        edge: cut.program.buttons.map(|_| {
                            (0.095 * roll + 0.065 * cut.program.placket_width).clamp(0.0012, 0.0024)
                        }),
                    },
                    &sample,
                );
            }
        }
    }
    let panel = |mesh: &mut HumanAssembly, surface, outline: &[Vec2; 4], lift| {
        panel::append(
            mesh,
            surface,
            outline,
            panel::Profile::Applied(lift),
            &sample,
        )
    };
    if h.outfit.collared() && cut.program.collar.is_none() {
        for side in [-1.0, 1.0] {
            if let Some(front) = cut
                .program
                .outer_front
                .filter(|_| h.outfit == HumanOutfit::Blazer)
            {
                for piece in front.lapel(cut.waist, cut.neck, side) {
                    panel(mesh, HumanSurface::Top, &piece, 0.009);
                }
                continue;
            }
            panel(
                mesh,
                if h.outfit == HumanOutfit::Blazer || cut.program.binding_width_m.is_some() {
                    HumanSurface::Shirt
                } else {
                    HumanSurface::Top
                },
                &[
                    Vec2::new(side * 0.020, cut.neck - 0.009),
                    Vec2::new(side * (0.020 + cut.program.collar_width), cut.neck - 0.022),
                    Vec2::new(
                        side * (0.013 + cut.program.collar_width * 0.60),
                        cut.neck - 0.04 - cut.program.collar_width,
                    ),
                    Vec2::new(side * 0.012, cut.neck - 0.043),
                ],
                0.006,
            );
            if h.outfit == HumanOutfit::Blazer {
                panel(
                    mesh,
                    HumanSurface::Top,
                    &[
                        Vec2::new(side * 0.070, cut.neck - 0.032),
                        Vec2::new(side * 0.132, cut.chest - 0.025),
                        Vec2::new(side * 0.035, cut.waist + 0.075),
                        Vec2::new(side * 0.019, cut.chest - 0.10),
                    ],
                    0.007,
                );
            }
        }
    }
    let seam_len = |m: &HumanAssembly| {
        m.parts
            .get(&HumanSurface::Seam)
            .map_or(0, |g| g.indices.len())
    };
    let band_start = seam_len(mesh);
    if matches!(
        h.outfit,
        HumanOutfit::Shirt | HumanOutfit::Polo | HumanOutfit::Cardigan
    ) {
        let (end, _) = super::fastenings::placket_top(cut);
        let bottom = if h.outfit == HumanOutfit::Polo {
            (cut.neck - 0.135).min(end - 0.078)
        } else {
            front_hem + 0.008
        };
        let half = cut.program.placket_width * 0.5;
        let sides: &[f32] = if h.outfit.open_front() && layers.is_some() {
            &[-1., 1.]
        } else {
            &[1.]
        };
        for i in 0..12 {
            let y0 = bottom + (end - bottom) * i as f32 / 12.0;
            let y1 = bottom + (end - bottom) * (i + 1) as f32 / 12.0;
            for &side in sides {
                let x0 = band_center(y0, side);
                let x1 = band_center(y1, side);
                panel::append(
                    mesh,
                    HumanSurface::Seam,
                    &[
                        Vec2::new(x0 - half, y0),
                        Vec2::new(x0 + half, y0),
                        Vec2::new(x1 + half, y1),
                        Vec2::new(x1 - half, y1),
                    ],
                    if cut.program.buttons.is_some() {
                        panel::Profile::Placket
                    } else {
                        panel::Profile::Applied(0.)
                    },
                    &sample,
                );
            }
        }
    }
    let placket = band_start..seam_len(mesh);
    if cut.program.pocket && cut.program.pocket_cut.is_none() {
        let centre = layers.map_or(0.085, |f| f.pocket_side * f.pocket_offset);
        let half = cut.program.pocket_width * 0.5;
        let top = cut.chest - 0.035;
        panel(
            mesh,
            HumanSurface::Top,
            &[
                Vec2::new(centre - half, top - cut.program.pocket_height),
                Vec2::new(centre + half, top - cut.program.pocket_height),
                Vec2::new(centre + half, top),
                Vec2::new(centre - half, top),
            ],
            0.001,
        );
        panel(
            mesh,
            HumanSurface::Seam,
            &[
                Vec2::new(centre - half, top - 0.003),
                Vec2::new(centre + half, top - 0.003),
                Vec2::new(centre + half, top),
                Vec2::new(centre - half, top),
            ],
            0.002,
        );
    }
    if let Some(pattern) = cut.program.pocket_cut.filter(|_| cut.program.pocket) {
        let side = layers.map_or(1., |f| f.pocket_side);
        let offset = layers.map_or(0.085, |f| f.pocket_offset);
        for pocket in pattern
            .fit(cut, h.outfit, side, offset)
            .into_iter()
            .flatten()
        {
            pocket.append(|xy| project(xy, 0.002_f32.powi(2)), mesh);
        }
    }
    if let Some(f) = layers.filter(|_| h.outfit.buttoned()) {
        let buttons = h.appearance.as_ref().and_then(|a| a.button_finish());
        for (centre, r) in super::fastenings::buttons(cut, h.outfit, f) {
            // A button only belongs to a visible band. If a panel did not
            // fit, never fall back to a different material such as bare skin.
            let anchor = if buttons.is_some() && h.outfit != HumanOutfit::Blazer {
                panel::on_placket(mesh, placket.clone(), centre)
            } else {
                sample(centre)
            };
            if let Some(p) = anchor {
                let detail = mesh.part(HumanSurface::Detail);
                let start = detail.positions.len();
                if let Some(finish) = buttons {
                    // Sample() includes a 4 mm facing offset. A blazer's buttons
                    // sit directly on the jacket instead of the raised band.
                    let offset = if h.outfit == HumanOutfit::Blazer {
                        -0.0037
                    } else {
                        0.0003
                    };
                    finish.append(detail, p.position + p.normal * offset, p.normal, r);
                } else {
                    detail.ellipsoid(
                        Vec3::new(r, r, r * 0.29),
                        Transform::from_translation(p.position + p.normal * 0.0016)
                            .with_rotation(Quat::from_rotation_arc(Vec3::Z, p.normal)),
                    );
                }
                let count = detail.positions.len() - start;
                mesh.record_bindings(
                    HumanSurface::Detail,
                    start,
                    std::iter::repeat_n(p.binding, count),
                );
            }
        }
    }
}

/// Exact barycentrics inside a triangle; closest edge barycentrics outside it.
fn triangle_weights(p: Vec2, [a, b, c]: [Vec2; 3]) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let delta = p - a;
    let det = ab.perp_dot(ac);
    let v = delta.perp_dot(ac) / det;
    let w = ab.perp_dot(delta) / det;
    let inside = Vec3::new(1.0 - v - w, v, w);
    if inside.min_element() >= 0.0 {
        return inside;
    }
    let vertices = [a, b, c];
    let mut weights = Vec3::X;
    let mut distance = f32::INFINITY;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = vertices[j] - vertices[i];
        let t = ((p - vertices[i]).dot(edge) / edge.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let d = p.distance_squared(vertices[i] + edge * t);
        if d < distance {
            distance = d;
            weights = Vec3::ZERO;
            weights[i] = 1.0 - t;
            weights[j] = t;
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attachments_stay_on_the_surface_instead_of_averaging_inside_it() {
        let triangle = [Vec2::ZERO, Vec2::X, Vec2::Y];
        for (point, expected) in [
            (Vec2::new(0.2, 0.3), Vec2::new(0.2, 0.3)),
            (Vec2::new(0.4, -0.2), Vec2::new(0.4, 0.0)),
            (Vec2::new(1.0, 1.0), Vec2::splat(0.5)),
        ] {
            let w = triangle_weights(point, triangle);
            assert!(w.min_element() >= 0.0);
            assert!((w.element_sum() - 1.0).abs() < 1e-6);
            assert!(
                (triangle[0] * w.x + triangle[1] * w.y + triangle[2] * w.z).distance(expected)
                    < 1e-6
            );
        }
    }
}
