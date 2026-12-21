//! Four independent Möller–Trumbore intersections. Keep the operation
//! order, strict distance limits and edge comparisons of `triangle_hit`.
use super::{Vec3, Vec4};

#[derive(Default)]
pub(super) struct Geometry {
    pub a: [Vec4; 3],
    pub ab: [Vec4; 3],
    pub ac: [Vec4; 3],
}

#[derive(Default)]
pub(super) struct Hits {
    pub mask: u32,
    pub distance: Vec4,
    pub u: Vec4,
    pub v: Vec4,
}

impl Geometry {
    /// Early rejects avoid transposing unused components of compact shadow
    /// geometry. The prepacked tree can evaluate all four lanes branchlessly.
    #[inline(always)]
    pub(super) fn intersect<const EARLY_OUT: bool>(
        &self,
        origin: [Vec4; 3],
        direction: Vec3,
        max: f32,
    ) -> Hits {
        let ab = self.ab;
        let ac = self.ac;
        let p = [
            direction.y * ac[2] - direction.z * ac[1],
            direction.z * ac[0] - direction.x * ac[2],
            direction.x * ac[1] - direction.y * ac[0],
        ];
        let det = ab[0] * p[0] + ab[1] * p[1] + ab[2] * p[2];
        let mut valid = det.abs().cmpge(Vec4::splat(1e-9));
        if EARLY_OUT && !valid.any() {
            return Hits::default();
        }
        let inverse = det.recip();
        let t = [
            origin[0] - self.a[0],
            origin[1] - self.a[1],
            origin[2] - self.a[2],
        ];
        let u = (t[0] * p[0] + t[1] * p[1] + t[2] * p[2]) * inverse;
        valid &= u.cmpge(Vec4::ZERO) & u.cmple(Vec4::ONE);
        if EARLY_OUT && !valid.any() {
            return Hits::default();
        }
        let q = [
            t[1] * ab[2] - t[2] * ab[1],
            t[2] * ab[0] - t[0] * ab[2],
            t[0] * ab[1] - t[1] * ab[0],
        ];
        let v = (direction.x * q[0] + direction.y * q[1] + direction.z * q[2]) * inverse;
        valid &= !v.cmplt(Vec4::ZERO) & !(u + v).cmpgt(Vec4::ONE);
        if EARLY_OUT && !valid.any() {
            return Hits::default();
        }
        let distance = (ac[0] * q[0] + ac[1] * q[1] + ac[2] * q[2]) * inverse;
        let mask = (valid & distance.cmpgt(Vec4::splat(0.0002)) & distance.cmplt(Vec4::splat(max)))
            .bitmask();
        Hits {
            mask,
            distance,
            u,
            v,
        }
    }
}
