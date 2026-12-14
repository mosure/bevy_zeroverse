//! Diced patches on the Anny scalp. Clip the two banks of a part before
//! rasterization so both RGB and geometric annotations see the exposed skin.
use super::{groom::Groom, HairStyle};
use crate::scene::procedural_indoor::geometry::Geometry;
use bevy::prelude::*;
pub(super) mod source;

#[derive(Clone, Copy)]
struct Vertex {
    p: Vec3,
    inner: Vec3,
    n: Vec3,
    uv: Vec2,
    field: f32,
    bank: Vec2,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    groom: &Groom,
    style: HairStyle,
    rest: &[Vec3],
    posed: &[Vec3],
    normals: &[Vec3],
    faces: &[i64],
    head: impl Fn(usize) -> bool,
    rotation: Quat,
    head_transform: Mat4,
    g: &mut Geometry,
) -> Vec<[Vec2; 2]> {
    let mut perimeter = Vec::new();
    let inv_rotation = rotation.inverse();
    let head_scale = head_transform.x_axis.truncate().length();
    let fibres = groom
        .loose_fibres
        .as_ref()
        .map(|f| (f, head_transform.inverse()));
    let scale = if groom.program.scale_with_head {
        head_scale
    } else {
        1.
    };
    // Tessellate only head quads intersecting the hairline. Phong interpolation
    // removes the polygonal silhouette without altering the underlying Anny mesh.
    let curls = groom
        .program
        .coil_groups
        .filter(|_| style.coiled())
        .map(|cut| super::coils::groups::Field::fit(groom, cut, rest, faces, &head));
    // Remove subpixel slivers at the clipped edge of the diced curls. Squared
    // area scales with the fourth power of length. The absolute floor also
    // protects render meshes at unusually small user-supplied head scales.
    let min_area_squared = if curls.is_some() {
        (1e-16 * head_scale.powi(4)).max(1e-18)
    } else {
        1e-18
    };
    const MAX_STEPS: usize = 4;
    let steps = if curls.is_some() {
        MAX_STEPS
    } else if style.coiled() {
        3
    } else {
        2
    };
    let axis = if fibres.is_some() {
        0
    } else {
        groom.periodic_axis()
    };
    let first_vertex = g.positions.len();
    let first_index = g.indices.len();
    let scalp_chart = groom.coverage.is_some() || groom.clipper.is_some();
    // A clipper or thinning map already controls the root transition. Wear
    // the other fitted styles down to the same skin triangles without
    // replacing the strand UVs by the short-cut chart.
    let fade = if scalp_chart {
        Some(0.012)
    } else {
        groom.root_contact()
    };
    let period = fibres.map_or_else(|| groom.uv_period(), |(f, _)| f.period());
    let mut samples =
        bevy::platform::collections::HashMap::<(usize, usize, usize), Vertex>::default();
    let mut grid = Vec::with_capacity((steps + 1) * (steps + 1));
    let mut hairline = vec![f32::NAN; rest.len()];
    for q in faces.as_chunks::<4>().0 {
        if !q.iter().all(|&i| head(i as usize)) {
            continue;
        }
        let indices = q.map(|i| i as usize);
        if indices.iter().all(|&i| {
            if hairline[i].is_nan() {
                hairline[i] = groom.hairline_field(rest[i]);
            }
            hairline[i] < -0.012
        }) {
            continue;
        }
        let rest_normals = indices.map(|i| inv_rotation * normals[i]);
        grid.clear();
        for y in 0..=steps {
            for x in 0..=steps {
                let sample = || {
                    let u = x as f32 / steps as f32;
                    let v = y as f32 / steps as f32;
                    let w = [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v];
                    let interpolate = |values: &[Vec3]| {
                        indices
                            .iter()
                            .zip(w)
                            .map(|(&i, w)| values[i] * w)
                            .sum::<Vec3>()
                    };
                    let mut p = interpolate(rest);
                    let outer = interpolate(posed);
                    let n = interpolate(normals).normalize_or(Vec3::Y);
                    let correction: Vec3 = indices
                        .iter()
                        .zip(rest_normals)
                        .zip(w)
                        .map(|((&i, rn), w)| -rn * (p - rest[i]).dot(rn) * w * 0.75)
                        .sum();
                    p += correction;
                    // The shared scalp cage is already posed. Convert its remaining
                    // rest-space offsets with the same head scale used by the locks.
                    let outer = outer + rotation * (correction * scale);
                    let (height, field, uv) = groom.sample(p);
                    let (height, normal) = if let Some(curls) = &curls {
                        let t = (field / 0.021).clamp(0., 1.);
                        (height + t * t * (3. - 2. * t) * curls.height(p), n)
                    } else if groom.gathered() || fade.is_some() {
                        (height, n)
                    } else {
                        let rn = inv_rotation * n;
                        let tangent = rn.any_orthonormal_vector();
                        let bitangent = rn.cross(tangent);
                        let derivative = |d| {
                            (groom.sample(p + d * 0.0002).0 - groom.sample(p - d * 0.0002).0)
                                / 0.0004
                        };
                        (
                            height,
                            rotation
                                * (rn
                                    - tangent * derivative(tangent)
                                    - bitangent * derivative(bitangent))
                                .normalize_or(rn),
                        )
                    };
                    // The rendered skin is two flat triangles per Anny quad.
                    let inner = if groom.program.scalp_cut.is_some() || groom.coverage.is_some() {
                        skin_point(posed, indices, u, v) - n * (0.00035 * scale)
                    } else {
                        outer + n * (0.0004 * scale)
                    };
                    let mut surface = outer + n * (height * scale);
                    if let Some(width) = fade.filter(|&width| field < width) {
                        surface = inner.lerp(surface, super::cut::smooth(field / width));
                    }
                    let uv = fibres.map_or(uv, |(f, inverse)| {
                        f.crown(inverse.transform_point3(surface))
                    });
                    Vertex {
                        p: surface,
                        inner,
                        n: normal,
                        uv,
                        field,
                        bank: groom.part_coordinates(p),
                    }
                };
                let vertex = match shared_point(indices, x, y, steps) {
                    Some(key) => *samples.entry(key).or_insert_with(sample),
                    None => sample(),
                };
                grid.push(vertex);
            }
        }
        // Share diced vertices inside a scalp quad. Only the two sides of an
        // actual atlas seam need distinct vertices at the same position.
        let mut emitted = [[u32::MAX; 2]; (MAX_STEPS + 1) * (MAX_STEPS + 1)];
        for y in 0..steps {
            for x in 0..steps {
                let i = y * (steps + 1) + x;
                let cells = [i, i + 1, i + steps + 2, i + steps + 1];
                let mut quad = cells.map(|i| grid[i]);
                let seam = !scalp_chart && curls.is_none() && {
                    let (min, max) = quad
                        .iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                            (lo.min(v.uv[axis]), hi.max(v.uv[axis]))
                        });
                    max - min > period * 0.5
                };
                if seam {
                    for vertex in &mut quad {
                        if vertex.uv[axis] < 0.0 {
                            vertex.uv[axis] += period;
                        }
                    }
                }
                let touches_part = groom.parting.is_some() && intersects_part(&quad);
                if quad.iter().all(|v| v.field >= 0.) && !touches_part {
                    let indices: [u32; 4] = std::array::from_fn(|k| {
                        let cell = cells[k];
                        let wrap = usize::from(seam && grid[cell].uv[axis] < 0.);
                        let id = &mut emitted[cell][wrap];
                        if *id == u32::MAX {
                            *id = emit_vertex(quad[k], g);
                        }
                        *id
                    });
                    for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
                        if (quad[b].p - quad[a].p)
                            .cross(quad[c].p - quad[a].p)
                            .length_squared()
                            > min_area_squared
                        {
                            g.indices.extend([indices[a], indices[b], indices[c]]);
                        }
                    }
                } else {
                    for tri in [[0, 1, 2], [0, 2, 3]] {
                        cut_triangle(
                            tri.map(|i| quad[i]),
                            touches_part,
                            fade.is_some(),
                            min_area_squared,
                            g,
                            groom.clipper.is_some().then_some(&mut perimeter),
                        );
                    }
                }
            }
        }
    }
    // A tuft's outer fibres scatter light across neighbouring turns. Keep the
    // silhouette, while letting the fibre atlas supply the finer normal detail.
    let tuft_normal = if curls.is_some() {
        groom
            .program
            .coil_profile
            .map_or(0.60, |c| 0.45 + 0.25 * c.definition)
    } else {
        1.
    };
    if scalp_chart {
        super::strands::shade_normals(g, first_vertex, first_index, |skin, shell, uv| {
            let p = super::ScalpCoverage::point(uv);
            let density = groom.coverage.map_or(1., |c| c.density(c.distance(p)));
            let guard = groom.clipper.map_or(1., |t| t.guard(p));
            skin.lerp(shell, tuft_normal * density * guard)
                .normalize_or(skin)
        });
    } else if curls.is_some() {
        super::strands::shade_normals(g, first_vertex, first_index, |skin, shell, _| {
            skin.lerp(shell, tuft_normal).normalize_or(skin)
        });
    } else if groom.gathered() {
        super::strands::recompute_normals(g, first_vertex, first_index);
    } else if fade.is_some() {
        // Weld the normals across diced cells and UV seams. This uses the
        // actual shape at the roots and part and avoids four extra samples
        // of the procedural volume at every vertex for finite differences.
        super::strands::shade_normals(g, first_vertex, first_index, |skin, shell, _| {
            skin.lerp(shell, 0.78).normalize_or(skin)
        });
    }
    if let Some(cut) = groom.coverage {
        // Recession and crown openings already have a graded transition.
        // Clipping can create a second closed contour inside the scalp.
        // Preserve the original pigment there, even in sparse regions.
        perimeter.retain(|&[a, b]| cut.distance(super::ScalpCoverage::point(a.midpoint(b))) >= 0.);
    }
    perimeter
}

fn skin_point(posed: &[Vec3], [a, b, c, d]: [usize; 4], u: f32, v: f32) -> Vec3 {
    if u >= v {
        posed[a] * (1. - u) + posed[b] * (u - v) + posed[c] * v
    } else {
        posed[a] * (1. - v) + posed[c] * u + posed[d] * (v - u)
    }
}

// Canonical source corner or direction-independent edge fraction. UV unwrap
// and clipping are per cell and take place after sampling the shared point.
fn shared_point(q: [usize; 4], x: usize, y: usize, steps: usize) -> Option<(usize, usize, usize)> {
    let (a, b, step) = if y == 0 {
        (q[0], q[1], x)
    } else if y == steps {
        (q[3], q[2], x)
    } else if x == 0 {
        (q[0], q[3], y)
    } else if x == steps {
        (q[1], q[2], y)
    } else {
        return None;
    };
    Some(if step == 0 {
        (a, a, 0)
    } else if step == steps {
        (b, b, 0)
    } else if a < b {
        (a, b, step)
    } else {
        (b, a, steps - step)
    })
}

fn intersects_part(patch: &[Vertex]) -> bool {
    patch.iter().any(|v| v.bank.y > 0.)
        && !patch.iter().all(|v| v.bank.x > v.bank.y)
        && !patch.iter().all(|v| -v.bank.x > v.bank.y)
}

#[derive(Clone, Copy)]
enum Edge {
    Hairline,
    Bank(f32),
}

impl Edge {
    fn distance(self, v: Vertex) -> f32 {
        match self {
            Self::Hairline => v.field,
            Self::Bank(side) => side * v.bank.x - v.bank.y,
        }
    }
    fn crossing(self, a: Vertex, b: Vertex, projected: bool) -> Vertex {
        let da = self.distance(a);
        let t = da / (da - self.distance(b));
        let mut c = Vertex {
            p: a.p.lerp(b.p, t),
            inner: a.inner.lerp(b.inner, t),
            n: a.n.lerp(b.n, t).normalize_or(a.n),
            uv: a.uv.lerp(b.uv, t),
            field: a.field + (b.field - a.field) * t,
            bank: a.bank.lerp(b.bank, t),
        };
        match self {
            Self::Hairline => c.field = 0.,
            Self::Bank(side) => c.bank.x = side * c.bank.y,
        }
        // Where the part ends, both banks meet on an uncut edge of the
        // next triangle. Keep that split on its original chord. Pulling it
        // under the skin would leave a triangular hole in the crown.
        if projected && (matches!(self, Self::Hairline) || c.bank.y > 0.) {
            c.p = c.inner;
        }
        c
    }
    fn clip(self, poly: &[Vertex], projected: bool) -> Vec<Vertex> {
        let mut out = Vec::with_capacity(poly.len() + 1);
        for (i, &a) in poly.iter().enumerate() {
            let b = poly[(i + 1) % poly.len()];
            let da = self.distance(a);
            let db = self.distance(b);
            if da >= 0. {
                out.push(a);
            }
            if da * db < 0. {
                out.push(self.crossing(a, b, projected));
            }
        }
        out
    }
}

fn cut_triangle(
    tri: [Vertex; 3],
    part: bool,
    projected: bool,
    min_area_squared: f32,
    g: &mut Geometry,
    perimeter: Option<&mut Vec<[Vec2; 2]>>,
) {
    if tri.iter().all(|v| v.field < 0.) {
        return;
    }
    let clipped;
    let face = if tri.iter().all(|v| v.field >= 0.) {
        &tri[..]
    } else {
        clipped = Edge::Hairline.clip(&tri, projected);
        // Keep the actual UV crossing, including at a fitted temple. Do not
        // treat the two banks of an exposed part as a second hairline.
        if let Some(perimeter) = perimeter {
            let mut rim = clipped.iter().filter(|v| v.field == 0.);
            if let (Some(a), Some(b)) = (rim.next(), rim.next()) {
                perimeter.push([a.uv, b.uv]);
            }
        }
        &clipped[..]
    };
    if part && intersects_part(face) {
        for side in [-1., 1.] {
            let edge = Edge::Bank(side);
            let bank = edge.clip(face, projected);
            emit_cut(&bank, Some(edge), projected, min_area_squared, g);
        }
    } else {
        emit_cut(face, None, projected, min_area_squared, g);
    }
}

fn emit_cut(
    face: &[Vertex],
    part: Option<Edge>,
    projected: bool,
    min_area_squared: f32,
    g: &mut Geometry,
) {
    if face.len() < 3 {
        return;
    }
    append_face(face, min_area_squared, g);
    // A cropped hairline is already under the skin. The tip of a part
    // can still be raised where it rejoins the uncut surface.
    if projected && part.is_none() {
        return;
    }
    for (i, &a) in face.iter().enumerate() {
        let b = face[(i + 1) % face.len()];
        let bank = part.is_some_and(|cut| {
            cut.distance(a) == 0. && cut.distance(b) == 0. && a.bank.y + b.bank.y > 0.
        });
        if projected && a.p == a.inner && b.p == b.inner {
            continue;
        }
        if (!projected && a.field == 0. && b.field == 0.) || bank {
            let points = [a.p, a.inner, b.inner, b.p];
            // At the tip only one of the wall triangles has area.
            let diagonal = points[2] - points[0];
            let n = (points[1] - points[0])
                .cross(diagonal)
                .try_normalize()
                .unwrap_or_else(|| diagonal.cross(points[3] - points[0]).normalize_or(a.n));
            let base = g.positions.len() as u32;
            g.positions.extend(points.map(|p| p.to_array()));
            g.normals.extend([n.to_array(); 4]);
            if projected {
                // The root pigment is local to this bank, especially on a
                // thinning crown. Turn a small strip of the same chart into
                // the seam, keeping the outer edge continuous and avoiding
                // a zero-area texture triangle at the lifted tip.
                let centre = face.iter().map(|v| v.uv).sum::<Vec2>() / face.len() as f32;
                let root = |v: Vertex| {
                    if v.p == v.inner {
                        v.uv
                    } else {
                        v.uv.lerp(centre, 0.25)
                    }
                };
                g.uvs
                    .extend([a.uv, root(a), root(b), b.uv].map(|uv| uv.to_array()));
            } else {
                let u = a.p.distance(b.p);
                g.uvs.extend([
                    [0., a.p.distance(a.inner)],
                    [0., 0.],
                    [u, 0.],
                    [u, b.p.distance(b.inner)],
                ]);
            }
            for tri in [[0, 1, 2], [0, 2, 3]] {
                let [p, q, r] = tri.map(|j| points[j]);
                if (q - p).cross(r - p).length_squared() > min_area_squared {
                    g.indices.extend(tri.map(|j| base + j as u32));
                }
            }
        }
    }
}
fn append_face(vertices: &[Vertex], min_area_squared: f32, g: &mut Geometry) {
    let base = g.positions.len() as u32;
    for &v in vertices {
        emit_vertex(v, g);
    }
    for i in 1..vertices.len().saturating_sub(1) {
        let [a, b, c] = [vertices[0].p, vertices[i].p, vertices[i + 1].p];
        if (b - a).cross(c - a).length_squared() > min_area_squared {
            g.indices
                .extend([base, base + i as u32, base + i as u32 + 1]);
        }
    }
}

fn emit_vertex(v: Vertex, g: &mut Geometry) -> u32 {
    let index = g.positions.len() as u32;
    g.positions.push(v.p.to_array());
    g.normals.push(v.n.to_array());
    g.uvs.push(v.uv.to_array());
    index
}

#[cfg(test)]
mod tests;
