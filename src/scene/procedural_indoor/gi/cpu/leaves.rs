//! Use only one representation at a time. All surfaces retain their source
//! IDs and leaf order, including the final short group of each leaf.
use super::{
    super::packet::Geometry, BakeScene, Branch, Triangle, Vec2, Vec3, Vec4, MASK, MIN_TRIANGLES,
    SHIFT,
};

pub(super) struct Packet {
    geometry: Geometry,
    indices: [u32; 4],
}

impl Packet {
    fn new(ids: &[u32], triangles: &[Triangle]) -> Self {
        // Unused lanes have zero area and fail the determinant test.
        let mut geometry = Geometry::default();
        let mut indices = [u32::MAX; 4];
        for (lane, &id) in ids.iter().enumerate() {
            let t = &triangles[id as usize];
            for axis in 0..3 {
                geometry.a[axis][lane] = t.a[axis];
                geometry.ab[axis][lane] = t.ab[axis];
                geometry.ac[axis][lane] = t.ac[axis];
            }
            indices[lane] = id;
        }
        Self { geometry, indices }
    }
}

pub(super) enum Leaves {
    Scalar(Box<[u32]>),
    Packed(Box<[Packet]>),
}

impl Leaves {
    pub(super) fn build(
        branches: &mut [Branch],
        triangles: &[Triangle],
        ids: Vec<u32>,
        budget: usize,
    ) -> Self {
        if ids.len() >= MIN_TRIANGLES {
            if let Some(packets) = Self::pack(branches, triangles, &ids, budget) {
                return Self::Packed(packets);
            }
        }
        Self::Scalar(ids.into_boxed_slice())
    }

    fn pack(
        branches: &mut [Branch],
        triangles: &[Triangle],
        ids: &[u32],
        budget: usize,
    ) -> Option<Box<[Packet]>> {
        // Budget the conversion, including the temporary source indices. Leave
        // links intact until all required storage is reserved.
        let remaining = budget.checked_sub(std::mem::size_of_val(ids))?;
        let total: usize = branches
            .iter()
            .flat_map(|b| b.links)
            .map(|link| ((link >> SHIFT) as usize).div_ceil(4))
            .sum();
        if total > remaining / size_of::<Packet>() || total > MASK as usize {
            return None;
        }
        let mut packets = Vec::new();
        packets.try_reserve_exact(total).ok()?;
        for link in branches.iter_mut().flat_map(|b| &mut b.links) {
            let count = (*link >> SHIFT) as usize;
            if count == 0 {
                continue;
            }
            let start = (*link & MASK) as usize;
            *link = (*link & !MASK) | packets.len() as u32;
            for chunk in ids[start..start + count].chunks(4) {
                packets.push(Packet::new(chunk, triangles));
            }
        }
        Some(packets.into_boxed_slice())
    }

    pub(super) fn resident_bytes(&self) -> usize {
        match self {
            Self::Scalar(ids) => std::mem::size_of_val(ids.as_ref()),
            Self::Packed(packets) => std::mem::size_of_val(packets.as_ref()),
        }
    }

    /// Visit hits in the original leaf order. A shadow ray can stop at its
    /// first hit, while a diffuse path still checks for equal distances.
    #[inline(always)]
    pub(super) fn visit(
        &self,
        start: usize,
        count: usize,
        scene: &BakeScene,
        ray: (Vec3, Vec3, f32),
        mut accept: impl FnMut(usize, f32, Vec2) -> bool,
    ) {
        let (origin, direction, max) = ray;
        match self {
            Self::Scalar(ids) => {
                for &id in &ids[start..start + count] {
                    let Some((distance, uv)) =
                        scene.triangles[id as usize].hit(origin, direction, max)
                    else {
                        continue;
                    };
                    if accept(id as usize, distance, uv) {
                        return;
                    }
                }
            }
            Self::Packed(packets) => {
                let o = origin.to_array().map(Vec4::splat);
                for packet in &packets[start..start + count.div_ceil(4)] {
                    let mut hits = packet.geometry.intersect::<false>(o, direction, max);
                    while hits.mask != 0 {
                        let lane = hits.mask.trailing_zeros() as usize;
                        hits.mask &= hits.mask - 1;
                        if accept(
                            packet.indices[lane] as usize,
                            hits.distance[lane],
                            Vec2::new(hits.u[lane], hits.v[lane]),
                        ) {
                            return;
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn sources(&self) -> Vec<u32> {
        match self {
            Self::Scalar(ids) => ids.to_vec(),
            Self::Packed(packets) => packets
                .iter()
                .flat_map(|p| p.indices)
                .filter(|id| *id != u32::MAX)
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::gi::tests::daylight_floor;

    #[test]
    fn packing_keeps_scalar_order_distances_and_uvs_in_short_leaves() {
        let mut scene = daylight_floor();
        let triangle = Triangle {
            a: Vec3::new(-2., -1., -2.),
            ab: Vec3::X * 4.,
            ac: Vec3::Z * 4.,
            ..scene.triangles[0]
        };
        scene.triangles.clear();
        for i in 0..8 {
            scene.triangles.push(Triangle {
                a: triangle.a - Vec3::Y * (i as f32 + 1.) * 0.25,
                ..triangle
            });
        }
        for count in 1..=8 {
            let mut branches = [Branch::default()];
            let link = (count as u32) << SHIFT;
            branches[0].links[0] = link;
            let ids = (0..count as u32).rev().collect::<Vec<_>>();
            let bytes = ids.len() * size_of::<u32>() + ids.len().div_ceil(4) * size_of::<Packet>();
            assert!(Leaves::pack(&mut branches, &scene.triangles, &ids, bytes - 1).is_none());
            assert_eq!(branches[0].links[0], link);
            let packed =
                Leaves::Packed(Leaves::pack(&mut branches, &scene.triangles, &ids, bytes).unwrap());
            assert_eq!(packed.sources(), ids);
            let scalar = Leaves::Scalar(ids.into_boxed_slice());
            let mut seen = 0;
            for z in [-0.1, 0., 0.3] {
                for x in -8..=8 {
                    let direction = Vec3::new(x as f32 * 0.1, -1., z).normalize();
                    let trace = |leaves: &Leaves, limit| {
                        let mut hits = Vec::new();
                        leaves.visit(
                            0,
                            count,
                            &scene,
                            (Vec3::ZERO, direction, limit),
                            |id, distance, uv| {
                                hits.push((
                                    id,
                                    distance.to_bits(),
                                    uv.to_array().map(f32::to_bits),
                                ));
                                false
                            },
                        );
                        hits
                    };
                    let expected = trace(&scalar, 50.);
                    seen += expected.len();
                    assert_eq!(trace(&packed, 50.), expected);
                    for &(_, distance, _) in &expected {
                        let d = f32::from_bits(distance);
                        assert_eq!(trace(&packed, d), trace(&scalar, d));
                        assert_eq!(trace(&packed, d.next_up()), trace(&scalar, d.next_up()));
                    }
                }
            }
            assert!(seen > 0);
        }
    }
}
