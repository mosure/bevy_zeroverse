use super::super::geometry::patch::write;
use super::*;

/// Unfold a whorl around a terminal shoot. Sharing each petal's root
/// with the tip keeps the colour on the branch, including on inclined buds.
pub(super) fn blossom(
    mesh: &mut super::super::geometry::Geometry,
    r: &mut impl Rng,
    tip: Vec3,
    axis: Vec3,
    radius: f32,
    phase: f32,
) {
    let right = axis.any_orthonormal_vector();
    let front = axis.cross(right);
    let lobes = r.random_range(4..=6);
    for j in 0..lobes {
        let angle = phase + TAU * (j as f32 + r.random_range(-0.07..0.07)) / lobes as f32;
        let (sin, cos) = angle.sin_cos();
        let along = right * cos + front * sin;
        let across = axis.cross(along);
        let span = radius * r.random_range(0.73..1.);
        let center = tip + (along * 0.58 + axis * 0.20) * span;
        let end = tip + (along * 0.86 + axis * r.random_range(0.21..0.62)) * span;
        let wing = across * (2.0 * span / lobes as f32);
        append_leaf_patch(
            mesh,
            [tip, center - wing, end, center + wing],
            [[0.5, 0.], [0., 0.6], [0.5, 1.], [1., 0.6]],
            &[0, 1, 2, 0, 2, 3],
        );
    }
}

/// Pitch the lamina independently of the branch. Available vertical clearance
/// constrains the sampled direction before tessellation, never the vertices.
pub(super) fn incline(dir: Vec3, length: f32, pitch: f32, y: f32, soil: f32, ceiling: f32) -> Vec3 {
    let dy = (length * pitch.sin()).clamp(-(y - soil).max(0.) * 0.50, (ceiling - y).max(0.) * 0.45);
    dir * length * pitch.cos() + Vec3::Y * dy
}

/// Each blade owns its UV domain: the central vein follows the midrib, even on
/// a twisted leaf. Area-weighted mesh normals follow the actual curved surface.
pub(super) fn blade(
    a: &mut Assembly,
    base: Vec3,
    delta: Vec3,
    half_width: f32,
    shape: u32,
    seed: u64,
    morphology: &Growth,
) {
    let axis = delta.normalize();
    let side = axis.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let up = side.cross(axis).normalize();
    let mut rng = stream(seed, 91);
    let half_width = half_width * morphology.leaf_aspect;
    let bend = rng.random_range(0.18..0.50);
    let twist = rng.random_range(-0.30..0.30);
    let asymmetry = rng.random_range(-0.13..0.13);
    let exponent = if shape == 2 {
        rng.random_range(0.25..0.6)
    } else {
        morphology.leaf_tip_exponent * rng.random_range(0.90..1.06)
    };
    let surface = if shape == 2 {
        Surface::LeafVariegated
    } else if ((seed % 1000) as f32) < 80. + (1. - morphology.maturity) * 220. {
        Surface::LeafLight
    } else {
        Surface::Leaf
    };
    let mut positions = [Vec3::ZERO; 23];
    let mut uvs = [[0.; 2]; 23];
    positions[0] = base;
    uvs[0] = [0.5, 0.0];
    for row in 1..8 {
        let t = row as f32 / 8.0;
        let envelope = (PI * t).sin().powf(exponent)
            * if shape == 4 {
                (1.30 - t).clamp(0.35, 1.0)
            } else {
                1.0
            };
        let lobes = if shape == 3 {
            0.48 + 0.52 * (t * PI * morphology.leaf_lobes).cos().abs()
        } else if shape == 5 {
            0.88 + 0.12 * (t * PI * 12.0).cos().abs()
        } else {
            1.0
        };
        let mid =
            base + delta * t + up * half_width * (bend * (PI * t).sin() - morphology.droop * t * t);
        for (column, sign) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
            let w = half_width * envelope * lobes * sign * (1.0 + sign * asymmetry);
            let i = 1 + (row - 1) * 3 + column;
            positions[i] = mid + side * w + up * (w * twist * t - w.abs() * morphology.leaf_curl);
            uvs[i] = [0.5 + sign * envelope * lobes * 0.5, t];
        }
    }
    positions[22] = base + delta - up * half_width * morphology.droop;
    uvs[22] = [0.5, 1.0];
    morphology.veins.blade(a, surface, positions, uvs);
}

/// Pointed ends and a shared midrib. Each three-vertex section adds four triangles.
const fn strip_indices<const N: usize>() -> [u32; N] {
    assert!(N >= 12 && N.is_multiple_of(12));
    let rows = N / 12;
    let mut indices = [0; N];
    indices[0] = 0;
    indices[1] = 2;
    indices[2] = 1;
    indices[3] = 0;
    indices[4] = 3;
    indices[5] = 2;
    let mut row = 0;
    while row + 1 < rows {
        let k = 1 + row as u32 * 3;
        let quad = [
            k,
            k + 1,
            k + 3,
            k + 1,
            k + 4,
            k + 3,
            k + 1,
            k + 2,
            k + 4,
            k + 2,
            k + 5,
            k + 4,
        ];
        let mut i = 0;
        while i < 12 {
            indices[6 + row * 12 + i] = quad[i];
            i += 1;
        }
        row += 1;
    }
    let k = 1 + 3 * (rows as u32 - 1);
    indices[N - 6] = k;
    indices[N - 5] = k + 1;
    indices[N - 4] = k + 3;
    indices[N - 3] = k + 1;
    indices[N - 2] = k + 2;
    indices[N - 1] = k + 3;
    indices
}

// A connected leaf patch has the same fixed topology for simple and palmate blades.
pub(super) fn append(
    a: &mut Assembly,
    surface: Surface,
    positions: [Vec3; 23],
    uvs: [[f32; 2]; 23],
) {
    append_strip::<_, 84>(a.part(surface, "other_prop"), positions, uvs);
}

/// A pointed blade has three vertices per section and a tip at either end.
/// Walk successive sections directly, retaining the original accumulation order
/// for the area-weighted normals (including the two diagonals at each rib).
pub(super) fn append_strip<const V: usize, const N: usize>(
    g: &mut super::super::geometry::Geometry,
    positions: [Vec3; V],
    uvs: [[f32; 2]; V],
) {
    const {
        assert!(V >= 5 && N == (V - 2) * 4);
    }
    let mut normals = [Vec3::ZERO; V];
    let mut face = |i: usize, j: usize, k: usize| {
        let n = (positions[j] - positions[i]).cross(positions[k] - positions[i]);
        normals[i] += n;
        normals[j] += n;
        normals[k] += n;
    };
    face(0, 2, 1);
    face(0, 3, 2);
    for i in (1..V - 4).step_by(3) {
        face(i, i + 1, i + 3);
        face(i + 1, i + 4, i + 3);
        face(i + 1, i + 2, i + 4);
        face(i + 2, i + 5, i + 4);
    }
    face(V - 4, V - 3, V - 1);
    face(V - 3, V - 2, V - 1);

    write(g, positions, uvs, normals, const { &strip_indices::<N>() });
}

#[cfg(test)]
#[test]
fn section_normals_match_indexed_faces_bit_for_bit() {
    fn check<const V: usize, const N: usize>() {
        use super::super::geometry::Geometry;
        let mut indexed = Geometry::default();
        let mut strip = Geometry::default();
        for i in 0..48 {
            let positions = std::array::from_fn(|j| {
                let t = (i * V + j) as f32;
                Vec3::new((t * 0.11).cos(), t * 0.007, (t * 0.034).sin())
            });
            let uvs = std::array::from_fn(|j| [j as f32 / V as f32, 0.5]);
            append_leaf_patch(&mut indexed, positions, uvs, &strip_indices::<N>());
            append_strip::<V, N>(&mut strip, positions, uvs);
        }
        assert_eq!(indexed.positions, strip.positions);
        assert_eq!(indexed.uvs, strip.uvs);
        assert_eq!(indexed.indices, strip.indices);
        assert_eq!(indexed.normals.len(), strip.normals.len());
        for (a, b) in indexed.normals.iter().zip(strip.normals) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
    }
    check::<14, 48>();
    check::<20, 72>();
    check::<23, 84>();
}
