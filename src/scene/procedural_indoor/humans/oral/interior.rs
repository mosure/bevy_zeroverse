//! The reference cavity extends all the way to the back of the throat,
//! leaving lateral sight lines past the last modelled premolars. Bring
//! the soft palate and tongue root together behind the dental arches.
use super::*;
use crate::scene::procedural_indoor::humans::anatomy::{mouth_region, MouthRegion};
use std::sync::OnceLock;

// Topology is shared with every fitted Anny body. Work on each vertex once,
// before posing, including vertices shared by adjacent lining quads.
fn interior(faces: &[i64]) -> &'static [u16] {
    static INDICES: OnceLock<Vec<u16>> = OnceLock::new();
    INDICES.get_or_init(|| {
        let mut vertices = Vec::new();
        for (i, q) in faces.as_chunks::<4>().0.iter().enumerate() {
            if mouth_region(i) == MouthRegion::Lining || TONGUE_QUADS.contains(&i) {
                vertices.extend(q.map(|v| u16::try_from(v).expect("pinned human vertex")));
            }
        }
        vertices.sort_unstable();
        vertices.dedup();
        vertices
    })
}

impl Mouth {
    pub(in super::super) fn fit_interior(&self, vertices: &mut [Vec3], faces: &[i64]) {
        // The tip, lips and anterior bite are unchanged. Beyond the arch
        // contract the entire cross section, with a continuous derivative
        // at the join. Applying one monotone field to the lining *and* the
        // tongue avoids a disconnected back wall or overlapping cap.
        let size = self.scale.sqrt();
        let depth = (self.appearance.arch_depth - 0.84) / 0.28;
        let start = 0.029 * size;
        let run = 0.021 * size;
        let compression = 0.57 - 0.12 * depth;
        for &id in interior(faces) {
            let p = &mut vertices[usize::from(id)];
            let z = p.z - self.origin.z - start;
            if z <= 0. {
                continue;
            }
            // Integral of a slope that ramps up and then stays constant.
            let transition = (z / run).min(1.);
            p.z -= compression * transition * (z - 0.5 * transition * run);
            let throat = super::super::eyes::smoothstep(0., 0.056 * size, z);
            p.x -= (p.x - self.origin.x) * throat * (0.22 - 0.06 * depth);
            p.y -= (p.y - self.origin.y) * throat * 0.135;
        }
    }
}
