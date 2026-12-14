//! Small flatlock ridges on a continuous cloth boundary. Each point on
//! the crown belongs to the same skin blend as the cut edge beneath
//! it. The underside is embedded in the garment.
use super::*;

/// The fallback radius keeps the original round piping on archived tops.
pub(in super::super) struct Stitch<'a> {
    mesh: &'a mut HumanAssembly,
    width: Option<f32>,
    radius: f32,
}

impl GarmentCut {
    pub(super) fn stitch<'a>(&self, mesh: &'a mut HumanAssembly, radius: f32) -> Stitch<'a> {
        Stitch {
            mesh,
            radius,
            width: self.program.stitch_width_m,
        }
    }
}

impl Stitch<'_> {
    pub(super) fn append(self, a: GarmentVertex, b: GarmentVertex) {
        let Some(width) = self.width else {
            self.piping(a, b);
            return;
        };
        let h = width * 0.26;
        let p = a.position + h * a.normal;
        let q = b.position + h * b.normal;
        let delta = q - p;
        let length = delta.length();
        if length < 0.00001 {
            return;
        }
        let along = delta / length;
        let Some(across) = along.cross(a.normal + b.normal).try_normalize() else {
            return;
        };
        let out = across.cross(along);
        // Embed the edges just under the cloth. The crown meets the adjoining
        // run exactly even at a bend, with no facing caps or shared planes.
        let g = self.mesh.part(HumanSurface::Seam);
        let i = g.positions.len() as u32;
        let nside = across * 0.56;
        let normals = [(out - nside).normalize(), out, (out + nside).normalize()];
        for (origin, v) in [(p, a), (q, b)] {
            for (axis, normal) in [-1., 0., 1.].into_iter().zip(normals) {
                let offset = axis * width * 0.5;
                let drop = axis * axis * width * 0.38;
                g.positions
                    .push((origin + across * offset - out * drop).to_array());
                g.normals.push(normal.to_array());
                g.uvs.push((v.uv + Vec2::X * (offset * 0.25)).to_array());
            }
        }
        g.indices.extend([
            i,
            i + 1,
            i + 3,
            i + 1,
            i + 4,
            i + 3,
            i + 1,
            i + 2,
            i + 4,
            i + 2,
            i + 5,
            i + 4,
        ]);
        self.mesh.record_bindings(
            HumanSurface::Seam,
            i as usize,
            [
                a.binding, a.binding, a.binding, b.binding, b.binding, b.binding,
            ],
        );
    }

    fn piping(self, a: GarmentVertex, b: GarmentVertex) {
        let mesh = self.mesh;
        let radius = self.radius;
        let p = a.position + a.normal * 0.0012;
        let q = b.position + b.normal * 0.0012;
        let seam = mesh.part(HumanSurface::Seam);
        let start = seam.positions.len();
        seam.rod(p, q, radius);
        if let Some((a, b)) = a.binding.zip(b.binding) {
            // The capped cylinder has rings only at its two endpoints.
            let seam = &mesh.parts[&HumanSurface::Seam];
            let part = mesh
                .fitted_surfaces
                .as_mut()
                .unwrap()
                .entry(HumanSurface::Seam)
                .or_default();
            debug_assert_eq!(part.len(), start);
            part.extend(seam.positions[start..].iter().map(|v| {
                let v = Vec3::from_array(*v);
                Some(if v.distance_squared(p) <= v.distance_squared(q) {
                    a
                } else {
                    b
                })
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::activity::binding::Binding;

    #[test]
    fn the_ridge_follows_a_bend_and_inherits_both_endpoints() {
        let mut mesh = HumanAssembly {
            fitted_surfaces: Some(default()),
            ..default()
        };
        let mut cut = super::super::tests::test_cut();
        cut.program.stitch_width_m = Some(0.002);
        let [a, b, c] =
            [Vec3::ZERO, Vec3::X * 0.019, Vec3::new(0.024, 0.007, 0.)].map(|p| GarmentVertex {
                position: p,
                rest: p,
                normal: Vec3::Z,
                uv: p.truncate(),
                skin_field: 0.,
                binding: Some(Binding::rigid(if p.y > 0. {
                    7
                } else if p.x > 0. {
                    6
                } else {
                    5
                })),
            });
        for (start, end) in [(a, b), (c, b), (b, b)] {
            cut.stitch(&mut mesh, 0.0022).append(start, end);
        }
        let g = &mesh.parts[&HumanSurface::Seam];
        let binding = &mesh.fitted_surfaces.as_ref().unwrap()[&HumanSurface::Seam];
        assert_eq!((g.positions.len(), g.indices.len()), (12, 24));
        assert_eq!(g.positions[4], g.positions[10]);
        assert!(g.positions[4][2] > 0. && g.positions[5][2] < 0.);
        for (segment, v) in binding.as_chunks::<3>().0.iter().zip([a, b, c, b]) {
            assert!(segment.iter().all(|b| *b == v.binding));
        }
        for tri in g.indices.as_chunks::<3>().0 {
            let [x, y, z] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
            let n = (y - x).cross(z - x);
            assert!(
                n.z > 0.
                    && tri
                        .iter()
                        .all(|&i| n.dot(Vec3::from_array(g.normals[i as usize])) > 0.)
            );
        }
    }
}
