//! Projected garment patches. A turned collar stands over its seam and folds
//! back towards the chest at the free edge. Other applied details lie flat.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Profile {
    Applied(f32),
    Placket,
    Turned { roll: f32, edge: Option<f32> },
}

impl Profile {
    fn minimum_segments(self) -> f32 {
        match self {
            Self::Turned { .. } => 6.,
            Self::Applied(_) | Self::Placket => 2.,
        }
    }

    fn height(self, u: f32, v: f32) -> f32 {
        match self {
            Self::Placket => 0.,
            Self::Applied(lift) => lift * u * (1. - 0.4 * v),
            Self::Turned { roll, edge } => {
                let ridge = 6.75 * v * (1. - v).powi(2);
                let span = 0.62 + 0.38 * 4.0 * u * (1. - u);
                // The projection already includes a 4 mm facing offset. Seat
                // the seam and the tip close to the support, leaving the roll proud.
                -0.002 + roll * ridge * span + edge.unwrap_or(0.) * (0.8 * v * v)
            }
        }
    }

    fn uv(self, xy: Vec2) -> Vec2 {
        match self {
            Self::Applied(_) | Self::Placket => xy * 0.4,
            Self::Turned { .. } => Vec2::new(xy.y, xy.x.abs()) * 0.4,
        }
    }
}

/// Find the actual triangle under a fastening. The placket bridges small folds
/// in the shirt. Re-projecting onto that shirt can bury the centre of a button
/// even when the added facing offset is identical.
pub(super) fn on_placket(
    mesh: &HumanAssembly,
    range: std::ops::Range<usize>,
    centre: Vec2,
) -> Option<ClothPoint> {
    let g = mesh.parts.get(&HumanSurface::Seam)?;
    let uv = Profile::Applied(0.).uv(centre);
    for tri in g.indices[range].as_chunks::<3>().0 {
        let ids = tri.map(|i| i as usize);
        let corners @ [a, b, c] = ids.map(|i| Vec2::from_array(g.uvs[i]));
        if !uv.cmpge(a.min(b).min(c)).all() || !uv.cmple(a.max(b).max(c)).all() {
            continue;
        }
        let w = triangle_weights(uv, corners);
        if (a * w.x + b * w.y + c * w.z).distance_squared(uv) > 1e-12 {
            continue;
        }
        let [p, q, r] = ids.map(|i| Vec3::from_array(g.positions[i]));
        let Some(face) = (q - p).cross(r - p).try_normalize() else {
            continue;
        };
        // Most buttons sit exactly on the placket's centre crease. Align
        // with the cloth on both sides instead of the first incident face.
        let [na, nb, nc] = ids.map(|i| Vec3::from_array(g.normals[i]));
        let normal = (na * w.x + nb * w.y + nc * w.z).normalize_or(face);
        let binding = mesh.fitted_surfaces.as_ref().and_then(|m| {
            let s = m.get(&HumanSurface::Seam)?;
            Some(Binding::blend([
                (s[ids[0]]?, w.x),
                (s[ids[1]]?, w.y),
                (s[ids[2]]?, w.z),
            ]))
        });
        return Some(ClothPoint {
            position: p * w.x + q * w.y + r * w.z,
            normal,
            binding,
        });
    }
    None
}

pub(super) fn append(
    mesh: &mut HumanAssembly,
    surface: HumanSurface,
    outline: &[Vec2; 4],
    profile: Profile,
    sample: &impl Fn(Vec2) -> Option<ClothPoint>,
) {
    let n = (outline
        .iter()
        .enumerate()
        .map(|(i, p)| p.distance(outline[(i + 1) % 4]))
        .fold(0.0, f32::max)
        / 0.022)
        .ceil()
        .clamp(profile.minimum_segments(), 16.0) as usize;
    let mut points = Vec::with_capacity((n + 1) * (n + 1));
    for y in 0..=n {
        for x in 0..=n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let xy = outline[0]
                .lerp(outline[1], u)
                .lerp(outline[3].lerp(outline[2], u), v);
            let Some(mut point) = sample(xy) else {
                return;
            };
            point.position += point.normal * profile.height(u, v);
            points.push((point, xy));
        }
    }
    if matches!(profile, Profile::Placket) {
        for row in points.chunks_exact_mut(n + 1) {
            bridge_fold(row);
        }
    }
    let g = mesh.part(surface);
    let base = g.positions.len() as u32;
    #[cfg(test)]
    let start = g.indices.len();
    for &(p, xy) in &points {
        g.positions.push(p.position.to_array());
        g.normals.push([0.0; 3]);
        g.uvs.push(profile.uv(xy).to_array());
    }
    for y in 0..n {
        for x in 0..n {
            let i = (y * (n + 1) + x) as u32;
            for mut ids in [
                [i, i + 1, i + n as u32 + 2],
                [i, i + n as u32 + 2, i + n as u32 + 1],
            ] {
                let [a, b, c] = ids.map(|j| points[j as usize].0.position);
                let mut normal = (b - a).cross(c - a);
                if normal.dot(points[i as usize].0.normal) < 0.0 {
                    ids.swap(1, 2);
                    normal = -normal;
                }
                for j in ids {
                    let index = (base + j) as usize;
                    g.normals[index] = (Vec3::from_array(g.normals[index]) + normal).to_array();
                    g.indices.push(base + j);
                }
            }
        }
    }
    for (i, &(point, _)) in points.iter().enumerate() {
        g.normals[base as usize + i] = Vec3::from_array(g.normals[base as usize + i])
            .normalize_or(point.normal)
            .to_array();
    }
    #[cfg(test)]
    if matches!(profile, Profile::Turned { .. }) {
        let end = g.indices.len();
        mesh.collar_wings.push((surface, start..end));
    }
    mesh.record_bindings(
        surface,
        base as usize,
        points.iter().map(|(p, _)| p.binding),
    );
    if let Profile::Turned {
        edge: Some(width), ..
    } = profile
    {
        folded_edge(mesh, surface, &points, n, width);
    }
}

/// A narrow strip with a doubled facing spans the crease between
/// its seams. Retain outward curves and both sewn edges. A new point
/// on the span moves with the same two anchors in the animated mesh.
fn bridge_fold(row: &mut [(ClothPoint, Vec2)]) {
    let end = row.len() - 1;
    let (left, right) = (row[0].0, row[end].0);
    for (i, (p, _)) in row[1..end].iter_mut().enumerate() {
        let t = (i + 1) as f32 / end as f32;
        let line = left.position.lerp(right.position, t);
        if (line - p.position).dot(p.normal) <= 0. {
            continue;
        }
        p.position = line;
        p.binding = left
            .binding
            .zip(right.binding)
            .map(|(l, r)| Binding::blend([(l, 1. - t), (r, t)]));
    }
}

/// Turn the three unsewn edges of the collar under. The bevel follows both
/// the rolled profile and its support normals, with one pair of matched
/// bindings per knot. Leave the neckline itself attached to the shirt.
fn folded_edge(
    mesh: &mut HumanAssembly,
    face: HumanSurface,
    points: &[(ClothPoint, Vec2)],
    n: usize,
    width: f32,
) {
    // Both materials are already used by the shirt and its placket. A
    // contrast collar can turn back to the original cloth at its edge.
    let edge = if face == HumanSurface::Top {
        HumanSurface::Seam
    } else {
        HumanSurface::Top
    };
    let g = mesh.part(edge);
    let start = g.positions.len();
    let stride = n + 1;
    let edge_point = |i: usize| {
        let (x, y) = if i <= n {
            (0, i)
        } else if i <= 2 * n {
            (i - n, n)
        } else {
            (n, 3 * n - i)
        };
        let p = points[y * stride + x].0;
        let inner = points[y.min(n - 1) * stride + x.clamp(1, n - 1)].0;
        let away = p.position - inner.position;
        let out = (away - p.normal * away.dot(p.normal)).normalize_or_zero();
        (p, out)
    };
    let depth = width.clamp(0.0012, 0.0024);
    let mut distance = 0.;
    for i in 0..=3 * n {
        let (p, out) = edge_point(i);
        let top = p.position;
        let end = top
            - depth.min(0.00165 + (i.min(3 * n - i) as f32 / n as f32) * 0.001) * p.normal
            + depth * 0.62 * out;
        let bevel = (out + p.normal * 0.62).normalize_or(p.normal);
        if i > 0 {
            distance += top.distance(Vec3::from_array(g.positions[g.positions.len() - 2]));
        }
        let uv = Vec2::new(distance * 0.4, 0.);
        let k = g.positions.len() as u32;
        g.positions.extend([top.to_array(), end.to_array()]);
        g.normals.extend([bevel.to_array(); 2]);
        g.uvs
            .extend([uv.to_array(), (uv + Vec2::Y * (depth * 0.4)).to_array()]);
        if i == 0 {
            continue;
        }
        for mut tri in [[k - 2, k - 1, k], [k, k - 1, k + 1]] {
            let [a, b, c] = tri.map(|v| Vec3::from_array(g.positions[v as usize]));
            if (b - a).cross(c - a).dot(bevel) < 0. {
                tri.swap(1, 2);
            }
            g.indices.extend(tri);
        }
    }
    mesh.record_bindings(
        edge,
        start,
        (0..=3 * n).flat_map(|i| [edge_point(i).0.binding; 2]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn turned_wing_has_a_supported_seam_and_tip_and_an_outward_facing_roll() {
        let rotation = Quat::from_euler(EulerRot::XYZ, 0.47, -0.33, 0.14);
        let normal = rotation * Vec3::NEG_Z;
        let outline = [
            Vec2::new(0.008, 0.93),
            Vec2::new(0.065, 0.98),
            Vec2::new(0.076, 0.964),
            Vec2::new(0.027, 0.894),
        ];
        let mut mesh = HumanAssembly::default();
        let support = |xy: Vec2| {
            Some(ClothPoint {
                position: rotation * xy.extend(0.) + 0.004 * normal,
                normal,
                binding: None,
            })
        };
        append(
            &mut mesh,
            HumanSurface::Top,
            &outline,
            Profile::Turned {
                roll: 0.012,
                edge: None,
            },
            &support,
        );
        let g = &mesh.parts[&HumanSurface::Top];
        let n = g.positions.len().isqrt() - 1;
        let mut peak = 0.0_f32;
        for (i, p) in g.positions.iter().enumerate() {
            let height = Vec3::from_array(*p).dot(normal);
            assert!((0.00199..=0.01401).contains(&height));
            if i / (n + 1) == 0 || i / (n + 1) == n {
                assert!((height - 0.002).abs() < 1e-6);
            }
            peak = peak.max(height);
            assert!(Vec3::from_array(g.normals[i]).dot(normal) > 0.25);
        }
        assert!(peak > 0.013);
        assert_eq!(g.indices.len(), n * n * 6);
    }

    #[test]
    fn mirrored_collar_edges_stay_joined_under_motion() {
        for side in [1., -1.] {
            let normal = Vec3::NEG_Z;
            let mut mesh = HumanAssembly {
                fitted_surfaces: Some(default()),
                ..default()
            };
            let outline = [
                Vec2::new(0.010, 0.93),
                Vec2::new(0.065, 0.98),
                Vec2::new(0.076, 0.964),
                Vec2::new(0.027, 0.894),
            ]
            .map(|v| Vec2::new(v.x * side, v.y));
            append(
                &mut mesh,
                HumanSurface::Top,
                &outline,
                Profile::Turned {
                    roll: 0.009,
                    edge: Some(0.002),
                },
                &|xy| {
                    Some(ClothPoint {
                        position: xy.extend(-0.004),
                        normal,
                        binding: Some(Binding::rigid(if xy.x.abs() > 0.05 { 1 } else { 2 })),
                    })
                },
            );
            let g = &mesh.parts[&HumanSurface::Seam];
            let panel = &mesh.parts[&HumanSurface::Top];
            let binds = mesh.fitted_surfaces.unwrap();
            let edge = &binds[&HumanSurface::Seam];
            assert_eq!(g.positions.len(), edge.len());
            assert_eq!(g.indices.len(), 3 * 6 * 6);
            for k in (0..edge.len()).step_by(2) {
                let at = panel
                    .positions
                    .iter()
                    .position(|p| *p == g.positions[k])
                    .unwrap();
                assert!(
                    edge[k].is_some()
                        && edge[k] == edge[k + 1]
                        && edge[k] == binds[&HumanSurface::Top][at]
                );
                let span =
                    Vec3::from_array(g.positions[k]).distance(Vec3::from_array(g.positions[k + 1]));
                assert!((0.001..0.003).contains(&span));
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|v| Vec3::from_array(g.positions[v as usize]));
                let norm = (b - a).cross(c - a);
                assert!(norm.length_squared() > 1e-16 && norm.dot(normal) > 0.);
            }
        }
    }

    #[test]
    fn fastening_uses_sewn_band_triangle_and_its_binding() {
        let mut mesh = HumanAssembly {
            fitted_surfaces: Some(default()),
            ..default()
        };
        let outline = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y].map(|p| p * 0.035);
        append(
            &mut mesh,
            HumanSurface::Seam,
            &outline,
            Profile::Applied(0.),
            &|xy| {
                Some(ClothPoint {
                    position: xy.extend(0.5 * xy.y + 0.004),
                    normal: Vec3::Z,
                    binding: Some(Binding::rigid(2)),
                })
            },
        );
        let point = Vec2::new(0.012, 0.008);
        let range = 0..mesh.parts[&HumanSurface::Seam].indices.len();
        assert!(on_placket(&mesh, 0..0, point).is_none());
        assert!(on_placket(&mesh, range.clone(), -point).is_none());
        let p = on_placket(&mesh, range, point).unwrap();
        assert!(p.position.distance(point.extend(0.008)) < 1e-6);
        assert!(p.normal.dot(Vec3::new(0., -0.5, 1.).normalize()) > 0.99999);
        assert!(p.binding == Some(Binding::rigid(2)));
    }

    #[test]
    fn a_button_on_the_centre_crease_faces_outward() {
        let mut mesh = HumanAssembly::default();
        let outline = [
            Vec2::new(-0.01, 0.),
            Vec2::new(0.01, 0.),
            Vec2::new(0.01, 0.032),
            Vec2::new(-0.01, 0.032),
        ];
        append(
            &mut mesh,
            HumanSurface::Seam,
            &outline,
            Profile::Applied(0.),
            &|xy| {
                Some(ClothPoint {
                    position: xy.extend(0.23 * xy.x.abs()),
                    normal: Vec3::Z,
                    binding: None,
                })
            },
        );
        let range = 0..mesh.parts[&HumanSurface::Seam].indices.len();
        let p = on_placket(&mesh, range, Vec2::new(0., 0.016)).unwrap();
        assert!(p.normal.dot(Vec3::Z) > 0.99999);
    }

    #[test]
    fn placket_bridges_deep_folds_without_changing_convex_surfaces() {
        for sign in [-1., 1.] {
            let mut mesh = HumanAssembly {
                fitted_surfaces: Some(default()),
                ..default()
            };
            let outline = [
                Vec2::new(-0.007, 0.),
                Vec2::new(0.007, 0.),
                Vec2::new(0.007, 0.032),
                Vec2::new(-0.007, 0.032),
            ];
            append(
                &mut mesh,
                HumanSurface::Seam,
                &outline,
                Profile::Placket,
                &|xy| {
                    Some(ClothPoint {
                        position: xy.extend(sign * (1. - xy.x.abs() / 0.007) * 0.0047),
                        normal: Vec3::Z,
                        binding: Some(Binding::rigid(if xy.x < 0. {
                            1
                        } else if xy.x > 0. {
                            2
                        } else {
                            3
                        })),
                    })
                },
            );
            let g = &mesh.parts[&HumanSurface::Seam];
            let p = on_placket(&mesh, 0..g.indices.len(), Vec2::new(0., 0.016)).unwrap();
            assert!(
                p.position
                    .distance(Vec3::new(0., 0.016, if sign > 0. { 0.0047 } else { 0. }))
                    < 1e-6
            );
            assert!(p.normal.dot(Vec3::Z) > 0.99999);
            let (rows, rest) = g.positions.as_chunks::<3>();
            assert!(rest.is_empty());
            for row in rows {
                assert_eq!(row[0][0], -0.007);
                assert_eq!(row[2][0], 0.007);
                assert!(row[0][2].abs() < 1e-6 && row[2][2].abs() < 1e-6);
            }
            let expected = if sign > 0. {
                Binding::rigid(3)
            } else {
                Binding::blend([(Binding::rigid(1), 0.5), (Binding::rigid(2), 0.5)])
            };
            assert!(p.binding == Some(expected));
        }
    }
}
