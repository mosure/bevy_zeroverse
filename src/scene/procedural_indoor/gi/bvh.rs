//! Binned surface-area splits for the GPU diffuse-transport BVH.
//! Only the acceleration structure changes: every triangle and its attributes
//! survive verbatim. Compact references avoid repeatedly moving full triangles
//! or recomputing their bounds during construction.
use super::{Node, Triangle, Vec3};

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

pub(super) struct Primitive {
    bounds: Bounds,
    centroid: Vec3,
    original: u32,
}

pub(super) fn primitives(triangles: &[Triangle]) -> Vec<Primitive> {
    // The transport format addresses triangles with 32-bit indices. Keep
    // this bound explicit before narrowing any source or permutation index.
    assert!(
        u32::try_from(triangles.len()).is_ok(),
        "GI triangle index overflow"
    );
    triangles
        .iter()
        .enumerate()
        .map(|(original, t)| {
            let (lo, hi) = t.bounds();
            Primitive {
                bounds: Bounds { lo, hi },
                centroid: t.a + (t.ab + t.ac) / 3.0,
                original: original as u32,
            }
        })
        .collect()
}

// Probe classification uses the original median tree. At touching/opposed faces,
// equal-distance hits can have opposite normal signs: changing traversal order
// would change solid classification and therefore relocate otherwise identical
// probes. Keep that discrete placement decision and the CPU oracle unchanged.
pub(super) fn build_probe_tree(triangles: &mut [Triangle]) -> Vec<Node> {
    build_probe_tree_and_primitives(triangles).0
}

/// The median permutation leaves the bounds and centroids in the same order as
/// the triangles. A following shadow build can consume them directly.
pub(super) fn build_probe_tree_and_primitives(
    triangles: &mut [Triangle],
) -> (Vec<Node>, Vec<Primitive>) {
    let parallel = triangles.len() >= 65_536 && parallel_builds();
    build_probe_tree_with_parallelism(triangles, parallel)
}

// Materials and mesh/tangent jobs already share this pool. Tiny worker budgets
// cannot profitably split tree branches as well: a nested blocking join may
// steal a long unrelated job and delay lighting readiness. Keep independent
// asset stages parallel, and fork trees only when there are spare workers.
fn parallel_builds() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        native_pool().thread_num() >= 4
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
}

// Median subdivision depends only on the count and leaf limit. Reserve its exact
// final layout, so disjoint subtrees can write directly without node copies.
fn probe_node_count(count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    if count <= 8 {
        return 1;
    }
    let quotient = count / 8;
    let branches = 1usize << (usize::BITS - 1 - quotient.leading_zeros());
    let leaves = if count / branches == 8 {
        branches + count % branches
    } else {
        2 * branches
    };
    2 * leaves - 1
}

#[cfg(not(target_arch = "wasm32"))]
fn native_pool() -> &'static bevy::tasks::TaskPool {
    // Nested scopes cooperatively execute queued work: no blocking permits or
    // separate four-thread BVH pool multiplying each producer's CPU budget.
    super::super::preparation::workers::pool()
}

fn build_probe_tree_with_parallelism(
    triangles: &mut [Triangle],
    parallel: bool,
) -> (Vec<Node>, Vec<Primitive>) {
    let mut primitives = primitives(triangles);
    #[cfg(not(target_arch = "wasm32"))]
    let forks = if parallel {
        native_pool().thread_num().ilog2().min(3)
    } else {
        0
    };
    #[cfg(target_arch = "wasm32")]
    let forks = {
        let _ = parallel;
        0
    };
    let nodes = probe_nodes(&mut primitives, forks);

    // Follow cycles through one compact index per triangle. Chasing links
    // through the entire bounds/centroid array is expensive on large rooms.
    // Restore source indices for the later shadow builder in the same pass.
    let mut order: Vec<_> = primitives
        .iter_mut()
        .enumerate()
        .map(|(i, p)| std::mem::replace(&mut p.original, i as u32))
        .collect();
    for start in 0..order.len() {
        if order[start] as usize == start {
            continue;
        }
        // Keep only the first triangle on the stack and move each other
        // triangle once. Mark the cycle as visited by restoring identity.
        let first = triangles[start];
        let mut current = start;
        loop {
            let next = std::mem::replace(&mut order[current], current as u32) as usize;
            if next == start {
                break;
            }
            triangles[current] = triangles[next];
            current = next;
        }
        triangles[current] = first;
    }
    (nodes, primitives)
}

fn probe_nodes(primitives: &mut [Primitive], forks: u32) -> Vec<Node> {
    fn split(
        triangles: &mut [Primitive],
        start: usize,
        index: usize,
        nodes: &mut [Node],
        forks: u32,
    ) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for t in triangles.iter() {
            lo = lo.min(t.bounds.lo);
            hi = hi.max(t.bounds.hi);
        }
        nodes[0] = Node {
            lo: lo - Vec3::splat(1e-5),
            hi: hi + Vec3::splat(1e-5),
            start,
            count: triangles.len(),
            right: 0,
            axis: 0,
        };
        if triangles.len() > 8 {
            let size = hi - lo;
            let axis = if size.x > size.y && size.x > size.z {
                0
            } else if size.y > size.z {
                1
            } else {
                2
            };
            let middle = triangles.len() / 2;
            triangles.select_nth_unstable_by(middle, |a, b| {
                a.centroid[axis].total_cmp(&b.centroid[axis])
            });
            let (left, right) = triangles.split_at_mut(middle);
            let right_index = index + 1 + probe_node_count(left.len());
            nodes[0].right = right_index;
            nodes[0].axis = axis;
            nodes[0].count = 0;
            let (left_nodes, right_nodes) = nodes[1..].split_at_mut(right_index - index - 1);
            // Reserve disjoint output slices in traversal order. At most
            // eight independent branches share the preparation pool, with
            // no extra workers or small tasks below the split threshold.
            #[cfg(not(target_arch = "wasm32"))]
            if forks > 0 && left.len() + right.len() >= 65_536 {
                native_pool().scope(|scope| {
                    scope.spawn(async move {
                        split(right, start + middle, right_index, right_nodes, forks - 1)
                    });
                    // Complete useful local work before the scope starts
                    // stealing global jobs while waiting for its other branch.
                    split(left, start, index + 1, left_nodes, forks - 1);
                });
                return;
            }
            split(left, start, index + 1, left_nodes, 0);
            split(right, start + middle, right_index, right_nodes, 0);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = forks;
    }
    let count = probe_node_count(primitives.len());
    let mut nodes = Vec::with_capacity(count);
    nodes.resize_with(count, || Node {
        lo: Vec3::ZERO,
        hi: Vec3::ZERO,
        start: 0,
        count: 0,
        right: 0,
        axis: 0,
    });
    if !primitives.is_empty() {
        split(primitives, 0, 0, &mut nodes, forks);
    }
    nodes
}

#[cfg(any(test, target_arch = "wasm32"))]
pub(super) mod web;

#[cfg(not(target_arch = "wasm32"))]
mod sah;

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn build_transport(
    triangles: &[Triangle],
    primitives: Vec<Primitive>,
) -> (Vec<super::TransportTriangle>, Vec<Node>) {
    sah::build_shadow(triangles, primitives)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn build_shadow_indices(triangles: &[Triangle]) -> (Vec<u32>, Vec<Node>) {
    sah::build_mapped(
        triangles,
        primitives(triangles),
        parallel_builds(),
        |i, _| i as u32,
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) fn build_transport_scalar_reference(
    triangles: &[Triangle],
) -> (Vec<Triangle>, Vec<Node>) {
    sah::build_scalar_reference(triangles)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) fn build(triangles: &mut [Triangle]) -> Vec<Node> {
    let (ordered, nodes) = sah::build(triangles);
    triangles.copy_from_slice(&ordered);
    nodes
}

#[cfg(test)]
mod probe_tests;
