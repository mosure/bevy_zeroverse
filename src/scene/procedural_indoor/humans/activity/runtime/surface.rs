//! A clip can move only a subset of the dressed mesh. Save those bind vertices
//! once, together with the exact bounds of everything left in place.
use super::*;
use bevy::mesh::VertexAttributeValues;
use std::ops::Range;

pub(super) struct SurfaceRest {
    spans: Vec<Range<usize>>,
    fixed_min: Vec3,
    fixed_max: Vec3,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Option<Vec<[f32; 4]>>,
}

impl SurfaceRest {
    pub(super) fn new(mesh: &Mesh, indices: &[u16], changing: &[bool]) -> Self {
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .unwrap()
            .as_float3()
            .unwrap();
        debug_assert_eq!(positions.len(), indices.len());
        let mut spans = Vec::new();
        let mut count = 0;
        let mut start = 0;
        for group in indices.chunk_by(|a, b| changing[*a as usize] == changing[*b as usize]) {
            let end = start + group.len();
            if changing[group[0] as usize] {
                spans.push(start..end);
                count += group.len();
            }
            start = end;
        }
        // Dense bodies benefit from a single sequential pass. Keep the same
        // path for highly fragmented surfaces with very little data to skip.
        if count > 0
            && (indices.len() - count < indices.len().div_ceil(8)
                || (spans.len() > 16 && indices.len() - count < 4 * spans.len()))
        {
            spans.clear();
            spans.push(0..indices.len());
            count = indices.len();
        }
        let mut fixed_min = Vec3::splat(f32::INFINITY);
        let mut fixed_max = -fixed_min;
        let mut include_fixed = |vertices: &[[f32; 3]]| {
            for &v in vertices {
                let p = Vec3::from(v);
                fixed_min = fixed_min.min(p);
                fixed_max = fixed_max.max(p);
            }
        };
        let mut end = 0;
        for span in &spans {
            include_fixed(&positions[end..span.start]);
            end = span.end;
        }
        include_fixed(&positions[end..]);
        fn save<T: Copy>(values: &[T], spans: &[Range<usize>], count: usize) -> Vec<T> {
            let mut saved = Vec::with_capacity(count);
            for r in spans {
                saved.extend_from_slice(&values[r.clone()]);
            }
            saved
        }
        let tangents = match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
            Some(VertexAttributeValues::Float32x4(v)) => Some(save(v, &spans, count)),
            _ => None,
        };
        Self {
            positions: save(positions, &spans, count),
            normals: save(normals, &spans, count),
            tangents,
            spans,
            fixed_min,
            fixed_max,
        }
    }

    pub(super) fn deform(
        &self,
        mesh: &mut Mesh,
        indices: &[u16],
        palette: &[SkinTransform],
    ) -> Aabb {
        let mut lo = self.fixed_min;
        let mut hi = self.fixed_max;
        if let Some(VertexAttributeValues::Float32x3(values)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
        {
            self.write(values, &self.positions, indices, palette, |m, v| {
                let p = if m.identity {
                    Vec3::from(v)
                } else {
                    m.matrix.transform_point3(Vec3::from(v))
                };
                lo = lo.min(p);
                hi = hi.max(p);
                p.to_array()
            });
        }
        if let Some(VertexAttributeValues::Float32x3(values)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
        {
            self.write(values, &self.normals, indices, palette, |m, v| {
                if m.identity {
                    v
                } else {
                    (m.normal * Vec3::from(v)).normalize_or(Vec3::Y).to_array()
                }
            });
        }
        if let (Some(bind), Some(VertexAttributeValues::Float32x4(values))) =
            (&self.tangents, mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT))
        {
            self.write(values, bind, indices, palette, |m, v| {
                if m.identity {
                    v
                } else {
                    m.matrix
                        .transform_vector3(Vec3::new(v[0], v[1], v[2]))
                        .normalize_or(Vec3::X)
                        .extend(v[3])
                        .to_array()
                }
            });
        }
        Aabb::from_min_max(lo, hi)
    }

    fn write<T: Copy>(
        &self,
        out: &mut [T],
        saved: &[T],
        ids: &[u16],
        palette: &[SkinTransform],
        mut transform: impl FnMut(&SkinTransform, T) -> T,
    ) {
        let mut source = saved;
        for r in &self.spans {
            let (bind, tail) = source.split_at(r.len());
            for ((dst, &v), &id) in out[r.clone()].iter_mut().zip(bind).zip(&ids[r.clone()]) {
                *dst = transform(&palette[id as usize], v);
            }
            source = tail;
        }
    }
}

#[cfg(test)]
mod tests;
