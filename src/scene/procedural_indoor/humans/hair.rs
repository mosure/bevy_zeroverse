//! Opaque fitted grooms: directional scalp relief, a tapered hairline and curved
//! bundles. Roots follow the Anny head and supported long ends follow the torso.
mod back;
mod coils;
mod curtain;
mod cut;
mod groom;
mod program;
mod scalp;
mod strands;
use super::{super::geometry::Geometry, IndoorHuman};
use bevy::prelude::*;
pub use cut::ScalpCut;
pub(crate) use program::torso_weight;
pub use program::{HairProgram, HairStyle, HairTie};

pub(super) fn finish_material(material: &mut StandardMaterial, h: &IndoorHuman) {
    material.reflectance = 0.28;
    if let Some(style @ (HairStyle::TightCurls | HairStyle::Afro)) = HairStyle::from_id(h.hairstyle)
    {
        let radius = h
            .appearance
            .as_ref()
            .map_or(0.012, |a| a.hair_program.curl_radius_m);
        coils::finish(material, style, radius);
    } else if let Some(a) = &h.appearance {
        material.perceptual_roughness = 0.64 + 0.10 * (a.hair_curl / 0.06).clamp(0., 1.);
        if h.hairstyle == HairStyle::Buzz as u8 {
            if let Some(cut) = a.hair_program.scalp_cut {
                let coverage = cut.buzz_coverage();
                material.perceptual_roughness = 0.78 + 0.10 * (1. - coverage);
                material.anisotropy_strength = 0.08 + 0.18 * coverage;
                // V follows the fibres in the shared, mipmapped groom atlas.
                let along_fibre = (0.0075 / cut.clip_length_m).clamp(1., 7.5);
                material.uv_transform *=
                    bevy::math::Affine2::from_scale(Vec2::new(1., along_fibre));
            }
        }
    }
}

pub(super) struct HairFrame {
    pub head: Mat4,
    pub torso: Mat4,
    pub head_origin: Vec3,
}
#[derive(Clone, Default)]
pub(crate) struct GroomBinding {
    /// Quantized upper-back support in the original anatomy, including split seams.
    pub torso_weights: Vec<u8>,
    /// Generated rear locks, excluding the scalp, fringe and front panels.
    pub rear_locks: std::ops::Range<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    h: &IndoorHuman,
    rest: &[Vec3],
    posed: &[Vec3],
    garment: &[Vec3],
    normals: &[Vec3],
    faces: &[i64],
    dominant: &[usize],
    labels: &[String],
    rotation: Quat,
    frame: HairFrame,
    g: &mut Geometry,
) -> GroomBinding {
    if h.hairstyle == 5 {
        return GroomBinding::default();
    }
    let style = HairStyle::from_id(h.hairstyle).expect("validated hair style");
    let head = |i: usize| labels[dominant[i]] == "head";
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for (_, p) in rest.iter().enumerate().filter(|(i, _)| head(*i)) {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let groom = groom::Groom::new(h, lo, hi);
    let inv_rotation = rotation.inverse();
    scalp::append(
        &groom, style, rest, posed, normals, faces, head, rotation, g,
    );
    let start = g.positions.len();
    let first_index = g.indices.len();
    let mut rear_end = start;
    if style.loose() {
        rear_end = curtain::append(h, &groom, rest, dominant, labels, g);
    }
    if style.tied() {
        let scalp: Vec<_> = rest
            .iter()
            .enumerate()
            .filter(|(i, _)| head(*i))
            .map(|(i, &p)| (p, (inv_rotation * normals[i]).normalize_or(Vec3::Y)))
            .collect();
        let roots = strands::roots(h, &groom, &scalp, frame.head.x_axis.truncate().length());
        strands::tied(h, &groom, &roots, g);
        rear_end = g.positions.len();
    }
    if (groom.program.bangs > 0. || matches!(style, HairStyle::Pixie | HairStyle::Swept))
        && !matches!(
            style,
            HairStyle::Buzz
                | HairStyle::Bald
                | HairStyle::TightCurls
                | HairStyle::Afro
                | HairStyle::Locs
        )
    {
        let triangles: Vec<_> = faces
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| q.iter().all(|&i| head(i as usize)))
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .map(|tri| tri.map(|i| rest[i as usize]))
            .collect();
        strands::fringe(h, &groom, &triangles, g);
    }
    let scale = frame.head.x_axis.truncate().length();
    let falling = style.falls();
    let mut weights = if falling {
        Vec::with_capacity(g.positions.len())
    } else {
        Vec::new()
    };
    if falling {
        weights.resize(start, 0); // The scalp and all root attachment faces follow the head.
    }
    for (i, raw) in g.positions[start..].iter_mut().enumerate() {
        let p = Vec3::from(*raw);
        let below = (frame.head_origin.y - p.y) * scale;
        let posterior = start + i < rear_end;
        let mut weight = torso_weight(h.hairstyle, below, h.stature);
        if falling && posterior {
            // At the nape a lock transitions to the upper back. Compute this
            // from its original anatomy, once, before head rotation or grounding.
            let t = ((below / (h.stature / 1.75) - 0.026) / 0.133).clamp(0., 1.);
            weight = weight.max(t * t * (3. - 2. * t));
        }
        let w = (255. * weight).round() as u8;
        if falling {
            weights.push(w);
        }
        *raw = frame
            .head
            .transform_point3(p)
            .lerp(frame.torso.transform_point3(p), f32::from(w) / 255.)
            .to_array();
    }
    let binding = GroomBinding {
        torso_weights: weights,
        rear_locks: start..rear_end,
    };
    if falling
        && binding.torso_weights[binding.rear_locks.clone()]
            .iter()
            .any(|&w| w > 0)
    {
        back::Back::fit(&frame, garment, faces, dominant, labels).route(
            &mut g.positions[binding.rear_locks.clone()],
            &binding.torso_weights[binding.rear_locks.clone()],
            &frame,
        );
    }
    strands::recompute_normals(g, start, first_index);
    binding
}

#[cfg(test)]
mod tests {
    use super::super::{build_human, sample_person, HumanPoseKind, HumanSurface};
    use bevy::prelude::*;

    #[test]
    fn groom_extremes_remain_bounded_on_the_anny_head() {
        for style in 0..super::HairStyle::ALL.len() as u8 {
            for (length, curl, part) in [(0.006, 0.0, -0.6), (0.11, 0.06, 0.6)] {
                let mut h = sample_person(
                    31,
                    0,
                    Vec3::ZERO,
                    0.0,
                    HumanPoseKind::StandingRelaxed,
                    None,
                    false,
                );
                h.hairstyle = style;
                let appearance = h.appearance.as_mut().unwrap();
                appearance.hair_length = length;
                appearance.hair_curl = curl;
                appearance.hair_part = part;
                appearance.body_gender = Some(if curl == 0. { 0.05 } else { 0.95 });
                appearance.hair_program.drop_m = if curl == 0. { 0.08 } else { 0.65 };
                appearance.hair_program.layers = if curl == 0. { 0. } else { 1. };
                appearance.hair_program.spread = if curl == 0. { 0.7 } else { 1.4 };
                let mut assembly = build_human(&h);
                let hair = assembly.parts.remove(&HumanSurface::Hair);
                if style == 5 {
                    assert!(hair.is_none_or(|g| g.indices.is_empty()));
                    continue;
                }
                let hair = hair.unwrap();
                assert!(
                    !hair.indices.is_empty() && hair.positions.len() < 100_000,
                    "style {style}: {} vertices",
                    hair.positions.len()
                );
                for p in &hair.positions {
                    let p = Vec3::from_array(*p);
                    assert!(
                        p.is_finite() && p.distance(h.joints[4]) < 1.15,
                        "style {style}: {p}"
                    );
                }
                for normal in &hair.normals {
                    assert!((Vec3::from_array(*normal).length() - 1.0).abs() < 0.005);
                }
                for uv in &hair.uvs {
                    assert!(Vec2::from_array(*uv).is_finite());
                }
                assert!(hair
                    .indices
                    .iter()
                    .all(|&i| (i as usize) < hair.positions.len()));
                for triangle in hair.indices.as_chunks::<3>().0 {
                    let [a, b, c] = triangle.map(|i| Vec3::from_array(hair.positions[i as usize]));
                    assert!(
                        (b - a).cross(c - a).length_squared() > 1e-18,
                        "collapsed hair triangle: style {style}"
                    );
                }
            }
        }
    }
}
