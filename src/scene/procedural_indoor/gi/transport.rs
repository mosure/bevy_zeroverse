//! Compact shadow geometry. Surface attributes remain in the authoritative
//! median tree and are resolved only when serializing the GPU transport input.
use super::{Node, Triangle, Vec2, Vec3};
use std::sync::Arc;
mod packet;

/// Native shadow traversal and WGSL read the same two 16-byte blocks. A leaf
/// addresses its first triangle; an interior node addresses its right child.
#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TransportNode {
    pub(super) lo: Vec3,
    pub(super) index: u32,
    pub(super) hi: Vec3,
    pub(super) tag: u32,
}

impl TransportNode {
    pub(super) const LEAF: u32 = 1 << 31;

    pub(super) fn from_node(n: Node) -> Self {
        let (index, tag) = if n.count == 0 {
            (n.right, n.axis as u32)
        } else {
            (n.start, Self::LEAF | n.count as u32)
        };
        Self {
            lo: n.lo,
            hi: n.hi,
            index: u32::try_from(index).expect("transport node index fits u32"),
            tag,
        }
    }
}

/// Forty bytes instead of a second eighty-byte complete triangle. The source
/// index refers to the finalized median order, never an assembly or asset ID.
#[derive(Clone, Copy)]
pub(super) struct TransportTriangle {
    pub(super) a: Vec3,
    pub(super) ab: Vec3,
    pub(super) ac: Vec3,
    pub(super) source: u32,
}

impl TransportTriangle {
    pub(super) fn new(source: usize, triangle: &Triangle) -> Self {
        Self {
            a: triangle.a,
            ab: triangle.ab,
            ac: triangle.ac,
            source: u32::try_from(source).expect("transport triangle index fits u32"),
        }
    }

    fn hit(&self, origin: Vec3, direction: Vec3, max: f32) -> Option<(f32, Vec2)> {
        super::triangle_hit(self.a, self.ab, self.ac, origin, direction, max)
    }
}

pub(super) struct TransportTree {
    pub(super) triangles: Vec<TransportTriangle>,
    pub(super) nodes: Arc<Vec<TransportNode>>,
    pub(super) preparation_ms: f64,
}

impl TransportTree {
    /// A large native CPU bake can amortize the same compact shadow tree as
    /// the GPU path. Count only valid probes and use a deliberately conservative
    /// build threshold. Small bakes continue using the already resident median tree.
    pub(super) fn worthwhile_for_cpu(
        triangles: usize,
        local_lights: usize,
        valid_probes: usize,
        settings: super::BakeSettings,
    ) -> bool {
        // Each binary tree has at most two nodes per triangle. Bound additional
        // resident geometry even when a caller requests an unusually large room.
        const MAX_BYTES: usize = 96 * 1024 * 1024;
        const BYTES_PER_TRIANGLE: usize =
            size_of::<TransportTriangle>() + 2 * size_of::<TransportNode>();
        if !(16..=MAX_BYTES / BYTES_PER_TRIANGLE).contains(&triangles) || local_lights == 0 {
            return false;
        }
        let light_samples = (valid_probes as u64)
            .saturating_mul(u64::from(settings.rays_per_probe))
            .saturating_mul(u64::from(settings.diffuse_bounces))
            .saturating_mul(local_lights as u64);
        light_samples >= (8 * triangles as u64).max(65_536)
    }

    pub(super) fn resident_bytes(&self) -> usize {
        self.triangles.capacity() * size_of::<TransportTriangle>()
            + self.nodes.capacity() * size_of::<TransportNode>()
    }

    pub(super) fn surfaces<'a>(
        &'a self,
        scene: &'a super::BakeScene,
    ) -> impl ExactSizeIterator<Item = &'a Triangle> {
        self.triangles
            .iter()
            .map(|triangle| &scene.triangles[triangle.source as usize])
    }

    pub(super) fn occluded(
        &self,
        origin: Vec3,
        direction: Vec3,
        max: f32,
        recent: Option<&mut usize>,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inverse = direction.recip();
        let mut stack = [0usize; 64];
        let mut len = 1;
        // Consecutive probe texels often see the same blocker. Try its
        // leaf first, keeping the root on the stack for a full retry.
        // The leaf is popped before descending, so stack depth is unchanged.
        // Finite reciprocals ensure that a box hit implies an ancestor hit.
        if let Some(&leaf) = recent.as_deref() {
            if inverse.is_finite()
                && self
                    .nodes
                    .get(leaf)
                    .is_some_and(|node| node.tag & TransportNode::LEAF != 0)
            {
                stack[1] = leaf;
                len = 2;
            }
        }
        while len > 0 {
            len -= 1;
            let index = stack[len];
            let node = &self.nodes[index];
            if !super::intersects_bounds(node.lo, node.hi, origin, inverse, max) {
                continue;
            }
            let first = node.index as usize;
            if node.tag & TransportNode::LEAF != 0 {
                let count = (node.tag & !TransportNode::LEAF) as usize;
                let (packets, remainder) = self.triangles[first..first + count].as_chunks::<4>();
                if packets
                    .iter()
                    .any(|triangles| packet::occluded(triangles, origin, direction, max))
                    || remainder
                        .iter()
                        .any(|t| t.hit(origin, direction, max).is_some())
                {
                    if let Some(recent) = recent {
                        *recent = index;
                    }
                    return true;
                }
            } else {
                let (near, far) = if direction[node.tag as usize] >= 0.0 {
                    (index + 1, first)
                } else {
                    (first, index + 1)
                };
                stack[len] = far;
                stack[len + 1] = near;
                len += 2;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_records_preserve_all_sources_and_bound_attributes() {
        assert_eq!(std::mem::size_of::<TransportTriangle>(), 40);
        assert_eq!(std::mem::size_of::<Triangle>(), 80);
        let triangles = (0..4097)
            .map(|i| Triangle {
                a: Vec3::new((i % 31) as f32, (i % 11) as f32, (i / 31) as f32),
                ab: Vec3::X * 0.13,
                ac: Vec3::Y * 0.27,
                normal: if i % 2 == 0 { Vec3::Z } else { -Vec3::Z },
                uv: [Vec2::ZERO, Vec2::X, Vec2::new(i as f32, 1.)],
                material: i,
            })
            .collect();
        let mut scene = super::super::BakeScene {
            triangles,
            nodes: Vec::new(),
            transport_tree: Default::default(),
            cpu_index: Default::default(),
            materials: Vec::new(),
            lights: Vec::new(),
            sun_direction: Vec3::Y,
            sun: Vec3::ZERO,
            sky: Vec3::ZERO,
            sky_field: Default::default(),
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            preparation_ms: 0.,
            world_rotation: bevy::prelude::Quat::IDENTITY,
            probe_domain: None,
        };
        drop(scene.build_bvh());
        scene.gpu_transport();
        // Attributes bind after tree construction. GPU serialization must see
        // those bindings, while shadow geometry retains the exact coordinates.
        for triangle in &mut scene.triangles {
            triangle.material += 7;
            triangle.uv[0] = Vec2::new(0.17, -0.25);
        }
        let tree = scene.gpu_transport();
        let mut sources: Vec<_> = tree.triangles.iter().map(|t| t.source).collect();
        sources.sort_unstable();
        assert_eq!(
            sources,
            (0..scene.triangles.len() as u32).collect::<Vec<_>>()
        );
        for (compact, surface) in tree.triangles.iter().zip(tree.surfaces(&scene)) {
            assert_eq!(
                compact.a.to_array().map(f32::to_bits),
                surface.a.to_array().map(f32::to_bits)
            );
            assert_eq!(
                compact.ab.to_array().map(f32::to_bits),
                surface.ab.to_array().map(f32::to_bits)
            );
            assert_eq!(
                compact.ac.to_array().map(f32::to_bits),
                surface.ac.to_array().map(f32::to_bits)
            );
            assert_eq!(surface.uv[0], Vec2::new(0.17, -0.25));
            assert!(surface.material >= 7);
        }
        drop(scene.build_bvh());
        assert!(
            scene.transport_tree.get().is_none(),
            "reordering invalidates source indices"
        );
        scene.gpu_transport();
        assert_eq!(
            scene.gpu_transport().surfaces(&scene).len(),
            scene.triangles.len()
        );
    }
}
