//! Indexed CPU lighting for large volumes. Pack two levels of the same
//! surface-area tree into four lanes. The only per-triangle payload is
//! its index into the authoritative probe geometry.
use super::{bvh, BakeScene, BakeSettings, Node, Triangle, Vec2, Vec3, Vec4};

// Inactive lanes have their mask bit cleared. Leaves fit in four high
// bits (1..=8 triangles). The low bits address the flat source array.
const SHIFT: u32 = 28;
const MASK: u32 = (1 << SHIFT) - 1;
const MAX_BYTES: usize = 96 * 1024 * 1024;
// The probe tree has already arranged the geometry in median order.
// Build at most four spatially adjacent groups, one at a time. This cap
// keeps the temporary centroid/bounds array under 48 MiB even in a crowd.
const GROUP: usize = MAX_BYTES / 2 / size_of::<bvh::Primitive>();

#[derive(Default)]
struct Branch {
    lo: [Vec4; 3],
    hi: [Vec4; 3],
    links: [u32; 4],
    active: u32,
}

impl Branch {
    fn push(&mut self, child: &Node, link: u32) {
        let lane = self.active.count_ones() as usize;
        for axis in 0..3 {
            self.lo[axis][lane] = child.lo[axis];
            self.hi[axis][lane] = child.hi[axis];
        }
        self.links[lane] = link;
        self.active |= 1 << lane;
    }
}

pub(super) struct Index {
    branches: Box<[Branch]>,
    sources: Box<[u32]>,
    // Rooms that previously traced shadow rays with the compact transport
    // tree use that exact SAH partition. Other rays need the median oracle
    // at numerically ambiguous edges.
    sah_shadows: bool,
}

impl Index {
    pub(super) fn worthwhile(triangles: usize, valid: usize, settings: BakeSettings) -> bool {
        // Even in a room with few local lights, the volume can require
        // millions of diffuse surface hits. Skip a small or empty bake.
        let paths = (valid as u64)
            .saturating_mul(u64::from(settings.rays_per_probe))
            .saturating_mul(u64::from(settings.diffuse_bounces));
        (65_536..=4 * GROUP).contains(&triangles) && paths >= (triangles as u64 / 4).max(65_536)
    }

    pub(super) fn build(triangles: &[Triangle], sah_shadows: bool) -> Option<Self> {
        Self::grouped(triangles, GROUP, MAX_BYTES, sah_shadows)
    }

    fn grouped(
        triangles: &[Triangle],
        group: usize,
        budget: usize,
        sah_shadows: bool,
    ) -> Option<Self> {
        let n = triangles.len();
        if n < 16 || n > group * 4 {
            return None;
        }
        let chunks = n.div_ceil(group).next_power_of_two();
        if n / chunks <= 8 {
            // The packed root needs at least one binary split per group.
            return None;
        }
        let max = budget.checked_sub(n * size_of::<u32>())? / size_of::<Branch>();
        let mut branches = Vec::with_capacity(max.min(n / 10));
        let mut sources = Vec::with_capacity(n);
        if chunks > 1 {
            branches.push(Branch::default());
        }
        for chunk in 0..chunks {
            let base = chunk * n / chunks;
            let end = (chunk + 1) * n / chunks;
            let (ids, nodes) = bvh::build_shadow_indices(&triangles[base..end]);
            let head = Self::pack(&nodes, &mut branches, 0, base, max)?;
            if chunks > 1 {
                branches[0].push(&nodes[0], head);
            }
            sources.extend(ids.into_iter().map(|id| base as u32 + id));
        }
        Some(Self {
            branches: branches.into_boxed_slice(),
            sources: sources.into_boxed_slice(),
            sah_shadows: sah_shadows && chunks == 1,
        })
    }

    fn pack(
        nodes: &[Node],
        out: &mut Vec<Branch>,
        at: usize,
        base: usize,
        max: usize,
    ) -> Option<u32> {
        let current = out.len();
        if current >= max {
            return None;
        }
        out.push(Branch::default());
        let mut branch = Branch::default();
        for child in [at + 1, nodes[at].right] {
            let split = nodes[child].count == 0;
            let first = if split { child + 1 } else { child };
            for id in [first, nodes[child].right] {
                let node = &nodes[id];
                let link = if node.count == 0 {
                    Self::pack(nodes, out, id, base, max)?
                } else {
                    debug_assert!(node.count <= 8 && base + node.start <= MASK as usize);
                    (node.count as u32) << SHIFT | (base + node.start) as u32
                };
                branch.push(node, link);
                if !split {
                    break;
                }
            }
        }
        out[current] = branch;
        Some(current as u32)
    }

    pub(super) fn resident_bytes(&self) -> usize {
        std::mem::size_of_val(self.branches.as_ref()) + std::mem::size_of_val(self.sources.as_ref())
    }

    pub(super) fn trace<const ANY: bool>(
        &self,
        scene: &BakeScene,
        origin: Vec3,
        direction: Vec3,
        max: f32,
    ) -> Option<(usize, f32, Vec2)> {
        let inv = direction.recip();
        // Scalar min/max defines contact with a parallel slab, including
        // signed zero. Avoid the differing SIMD treatment of 0 * infinity.
        if !inv.is_finite() {
            return scene.hit(origin, direction, max, ANY);
        }
        // Each level descends two binary splits, leaving <= 3 siblings.
        // SAH allows 24 unbalanced levels, then at most 32 median splits.
        let mut stack = [0u32; 96];
        let mut len = 0;
        let o = origin.to_array().map(Vec4::splat);
        let i = inv.to_array().map(Vec4::splat);
        let mut limit = max;
        let mut result = None;
        let mut tie = false;
        let mut current = 0u32;
        // Near a long thin edge, cancellation in the barycentric test can
        // put an accepted hit beyond its individual triangle's tight box.
        // Widen only the candidate search by 1 mm. Validate uncertain hits
        // against the original tree, with no change to the triangle test.
        let check_edges = !ANY || !self.sah_shadows;
        let guard = if check_edges {
            Vec4::splat(0.001)
        } else {
            Vec4::ZERO
        };
        let inside = |index: usize, distance| {
            let (lo, hi) = scene.triangles[index].bounds();
            let padding = Vec3::splat(1e-5);
            super::intersects_bounds(lo - padding, hi + padding, origin, inv, distance)
        };
        loop {
            let count = (current >> SHIFT) as usize;
            if count == 0 {
                let branch = &self.branches[current as usize];
                let mut near = Vec4::ZERO;
                let mut far = Vec4::splat(limit);
                for axis in 0..3 {
                    let a = (branch.lo[axis] - o[axis] - guard) * i[axis];
                    let b = (branch.hi[axis] - o[axis] + guard) * i[axis];
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                }
                let mut hits = near.cmple(far).bitmask() & branch.active;
                if hits != 0 {
                    let first = hits.trailing_zeros() as usize;
                    current = branch.links[first];
                    hits &= hits - 1;
                    if hits != 0 {
                        let mut front = near[first];
                        while hits != 0 {
                            let lane = hits.trailing_zeros() as usize;
                            hits &= hits - 1;
                            let mut sibling = branch.links[lane];
                            if !ANY && near[lane] < front {
                                front = near[lane];
                                std::mem::swap(&mut current, &mut sibling);
                            }
                            stack[len] = sibling;
                            len += 1;
                        }
                    }
                    continue;
                }
            } else {
                let start = (current & MASK) as usize;
                for &source in &self.sources[start..start + count] {
                    let index = source as usize;
                    let Some((distance, uv)) = scene.triangles[index].hit(origin, direction, max)
                    else {
                        continue;
                    };
                    if ANY {
                        if check_edges && !inside(index, max) {
                            return scene.hit(origin, direction, max, true);
                        }
                        return Some((index, distance, uv));
                    }
                    if distance < limit {
                        result = Some((index, distance, uv));
                        limit = distance;
                        tie = false;
                    } else if distance == limit {
                        tie = true;
                    }
                }
            }
            if len == 0 {
                break;
            }
            len -= 1;
            current = stack[len];
        }
        if tie || result.is_some_and(|(id, distance, _)| !inside(id, distance)) {
            // Coplanar / opposing surfaces can have different normals and
            // materials. Resolve exact ties with the original median order.
            return scene.hit(origin, direction, max, false);
        }
        result
    }
}

#[cfg(test)]
mod tests;
