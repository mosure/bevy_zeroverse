//! Smooth small indexed surface patches without allocating a normals buffer.
use super::*;
pub(crate) fn append_patch<const V: usize>(
    g: &mut Geometry,
    positions: [Vec3; V],
    uvs: [[f32; 2]; V],
    indices: &[u32],
) {
    let mut normals = [Vec3::ZERO; V];
    for tri in indices.as_chunks::<3>().0 {
        let [i, j, k] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let n = (positions[j] - positions[i]).cross(positions[k] - positions[i]);
        for index in [i, j, k] {
            normals[index] += n;
        }
    }
    write(g, positions, uvs, normals, indices);
}

#[inline]
pub(crate) fn write<const V: usize>(
    g: &mut Geometry,
    positions: [Vec3; V],
    uvs: [[f32; 2]; V],
    normals: [Vec3; V],
    indices: &[u32],
) {
    let first = g.positions.len() as u32;
    g.positions
        .extend(positions.into_iter().map(|p| p.to_array()));
    g.normals
        .extend(normals.into_iter().map(|n| n.normalize().to_array()));
    g.uvs.extend(uvs);
    g.indices.extend(indices.iter().map(|i| first + i));
}
