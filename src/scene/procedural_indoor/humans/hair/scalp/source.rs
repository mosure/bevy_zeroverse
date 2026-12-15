//! Membership follows anatomical surface, not the dominant bone alone.
//! Inside the skull, the palate and socket floors also follow the head.
//! Projecting their cut edges onto an outer scalp can put dark seams all
//! the way across the crown. Omit them before dicing or placing fibres.
use super::super::super::{anatomy, oral};
use burn_human::AnnyBody;
use std::sync::OnceLock;

pub(in super::super) fn exterior(body: &AnnyBody, head: impl Fn(usize) -> bool) -> &'static [i64] {
    static SOURCE: OnceLock<Vec<i64>> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let reference = &body.metadata().static_data;
        let names = body.bone_hierarchy().0;
        let eye = names.iter().position(|n| n == "eye.L").unwrap();
        let [x, front, height] = reference.template_bone_heads.data.as_chunks::<3>().0[eye];
        let half = x.abs();
        // The space from the nose to the inner temples, below the brow
        // ridge and forward of the ears, has no scalp. Use reference
        // landmarks so a blink, a hairstyle or an unusual head shape
        // cannot add/remove quads. Keep the entire bordering ring.
        let outside_orbit = |index: usize| {
            let [u, v, w] = reference.template_vertices.data.as_chunks::<3>().0[index];
            u.abs() >= 1.75 * half || w >= height + 0.71 * half || v >= front + 2.1 * half
        };
        let mut output = Vec::new();
        for (face, vertices) in body
            .faces_quads()
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            if vertices.iter().all(|&i| head(i as usize))
                && anatomy::mouth_region(face) == anatomy::MouthRegion::Skin
                && !oral::TONGUE_QUADS.contains(&face)
                && vertices.iter().any(|&i| outside_orbit(i as usize))
            {
                output.extend_from_slice(vertices);
            }
        }
        output
    })
}
