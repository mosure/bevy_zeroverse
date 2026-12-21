//! Transfer only float bounds/centroids to the worker. Full triangles and their
//! shading attributes stay in the renderer. Preserve native median ordering and ties.
use super::*;
use crate::scene::procedural_indoor::preparation::cooperate;
#[cfg(target_arch = "wasm32")]
use crate::scene::procedural_indoor::preparation::pipeline::browser;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use web_sys::js_sys::{Float32Array, Uint32Array};

const CHUNK: usize = 4096;
const NODE_WORDS: usize = 10;

#[cfg(target_arch = "wasm32")]
pub(in crate::scene::procedural_indoor::gi) async fn build(
    triangles: &mut [Triangle],
) -> Result<Option<Vec<Node>>, String> {
    if triangles.len() < CHUNK || !browser::worker_enabled() {
        return Ok(None);
    }
    let input = Float32Array::new_with_length((triangles.len() * 9) as u32);
    let mut scratch = Vec::with_capacity(CHUNK * 9);
    for (i, chunk) in triangles.chunks(CHUNK).enumerate() {
        scratch.clear();
        for t in chunk {
            let (lo, hi) = t.bounds();
            scratch.extend(lo.to_array());
            scratch.extend(hi.to_array());
            scratch.extend((t.a + (t.ab + t.ac) / 3.).to_array());
        }
        let start = (i * CHUNK * 9) as u32;
        input
            .subarray(start, start + scratch.len() as u32)
            .copy_from(&scratch);
        cooperate().await;
    }
    let Some(result) = browser::run("probeTree", &input).await? else {
        return Ok(None);
    };
    let buffer = result
        .dyn_into::<Uint32Array>()
        .map_err(|_| "probeTree worker returned a non-integer buffer")?;
    if buffer.length() as usize != probe_node_count(triangles.len()) * NODE_WORDS + triangles.len()
    {
        return Err("probeTree worker returned an unexpected tree size".into());
    }
    unpack(&mut buffer.to_vec(), triangles)
        .await
        .map(Some)
        .ok_or_else(|| "probeTree worker returned invalid tree data".into())
}

// Validate the complete reply before modifying any of the original geometry.
// Checking length alone cannot prevent an invalid child index or a permutation
// cycle that never returns to its starting triangle.
async fn unpack(buffer: &mut [u32], triangles: &mut [Triangle]) -> Option<Vec<Node>> {
    let count = probe_node_count(triangles.len());
    if buffer.len() != count * NODE_WORDS + triangles.len() {
        return None;
    }
    let (tree, order) = buffer.split_at_mut(count * NODE_WORDS);
    let mut nodes = Vec::with_capacity(count);
    let mut ranges = vec![(0, triangles.len())];
    for chunk in tree.chunks(CHUNK * NODE_WORDS) {
        for n in chunk.as_chunks::<NODE_WORDS>().0 {
            let node = Node {
                lo: Vec3::new(
                    f32::from_bits(n[0]),
                    f32::from_bits(n[1]),
                    f32::from_bits(n[2]),
                ),
                hi: Vec3::new(
                    f32::from_bits(n[3]),
                    f32::from_bits(n[4]),
                    f32::from_bits(n[5]),
                ),
                start: n[6] as usize,
                count: n[7] as usize,
                right: n[8] as usize,
                axis: n[9] as usize,
            };
            let (start, len) = ranges.pop()?;
            if node.start != start
                || !node.lo.is_finite()
                || !node.hi.is_finite()
                || !node.lo.cmple(node.hi).all()
                || node.axis >= 3
            {
                return None;
            }
            if len > 8 {
                let left = len / 2;
                if node.count != 0 || node.right != nodes.len() + 1 + probe_node_count(left) {
                    return None;
                }
                ranges.push((start + left, len - left));
                ranges.push((start, left));
            } else if node.count != len || node.right != 0 {
                return None;
            }
            nodes.push(node);
        }
        cooperate().await;
    }
    let mut seen = vec![false; order.len()];
    for chunk in order.chunks(CHUNK) {
        for &slot in chunk {
            if std::mem::replace(seen.get_mut(slot as usize)?, true) {
                return None;
            }
        }
        cooperate().await;
    }
    // Use the same in-place cycles as the scalar path. Keep only indices in
    // transit and yield even inside a single long permutation cycle.
    let mut swaps = 0;
    for start in 0..order.len() {
        let mut i = start;
        while order[i] as usize != start {
            let next = order[i] as usize;
            triangles.swap(i, next);
            order[i] = i as u32;
            i = next;
            swaps += 1;
            if swaps == CHUNK {
                cooperate().await;
                swaps = 0;
            }
        }
        order[i] = i as u32;
    }
    Some(nodes)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = zeroverseProbeTree))]
pub fn probe_tree(bounds: &[f32]) -> Vec<u32> {
    let mut primitives: Vec<_> = bounds
        .as_chunks::<9>()
        .0
        .iter()
        .enumerate()
        .map(|(original, p)| Primitive {
            bounds: Bounds {
                lo: Vec3::from_slice(p),
                hi: Vec3::from_slice(&p[3..]),
            },
            centroid: Vec3::from_slice(&p[6..]),
            original: original as u32,
        })
        .collect();
    let nodes = probe_nodes(&mut primitives, 0);
    let mut words = Vec::with_capacity(nodes.len() * NODE_WORDS + primitives.len());
    for n in nodes {
        words.extend(n.lo.to_array().map(f32::to_bits));
        words.extend(n.hi.to_array().map(f32::to_bits));
        words.extend([
            n.start as u32,
            n.count as u32,
            n.right as u32,
            n.axis as u32,
        ]);
    }
    words.extend(primitives.into_iter().map(|p| p.original));
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn studio_probe_worker_preserves_scalar_nodes_and_triangle_tie_order() {
        for n in [0, 1, 8, 9, 4097] {
            let mut triangles: Vec<Triangle> = (0..n)
                .map(|i| Triangle {
                    a: Vec3::new((i % 31) as f32, (i % 3) as f32, (i % 17) as f32),
                    ab: Vec3::X,
                    ac: Vec3::Z,
                    uv: Default::default(),
                    normal: Vec3::Y,
                    material: i,
                })
                .collect();
            let mut raw = Vec::new();
            for t in &triangles {
                let (lo, hi) = t.bounds();
                raw.extend(lo.to_array());
                raw.extend(hi.to_array());
                raw.extend((t.a + (t.ab + t.ac) / 3.).to_array());
            }
            let words = probe_tree(&raw);
            let mut decoded = triangles.clone();
            let decoded_nodes =
                bevy::tasks::block_on(unpack(&mut words.clone(), &mut decoded)).unwrap();
            let (nodes, _) = build_probe_tree_with_parallelism(&mut triangles, false);
            assert_eq!(decoded_nodes.len(), nodes.len());
            assert!(decoded
                .iter()
                .zip(&triangles)
                .all(|(a, b)| a.material == b.material));
            let (packed, order) = words.split_at(nodes.len() * NODE_WORDS);
            for (r, n) in packed.as_chunks::<NODE_WORDS>().0.iter().zip(nodes) {
                assert_eq!(r[..3], n.lo.to_array().map(f32::to_bits));
                assert_eq!(r[3..6], n.hi.to_array().map(f32::to_bits));
                assert_eq!(
                    r[6..],
                    [n.start, n.count, n.right, n.axis].map(|v| v as u32)
                );
            }
            assert_eq!(
                order,
                triangles
                    .iter()
                    .map(|t| t.material as u32)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn malformed_worker_data_cannot_trap_or_partially_reorder_a_room() {
        let n = 17;
        let original: Vec<_> = (0..n)
            .map(|material| Triangle {
                a: Vec3::splat(material as f32),
                ab: Vec3::X,
                ac: Vec3::Z,
                uv: Default::default(),
                normal: Vec3::Y,
                material,
            })
            .collect();
        let words = probe_tree(&[0.; 17 * 9]);
        for (i, bad) in [
            (0, f32::NAN.to_bits()),
            (7, 1),
            (8, u32::MAX),
            (9, 3),
            (NODE_WORDS + 6, 1),
            (words.len() - 1, u32::MAX),
            (words.len() - 1, words[words.len() - 2]),
        ] {
            let mut invalid = words.clone();
            invalid[i] = bad;
            let mut triangles = original.clone();
            assert!(bevy::tasks::block_on(unpack(&mut invalid, &mut triangles)).is_none());
            assert!(triangles.iter().enumerate().all(|(i, t)| i == t.material));
        }
    }
}
