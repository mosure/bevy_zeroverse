//! Opaque fitted grooms: directional scalp relief, a tapered hairline and curved
//! bundles. Roots follow the Anny head and supported long ends follow the torso.
mod back;
mod clipper;
mod coils;
mod coverage;
mod curtain;
mod cut;
mod fringe;
mod groom;
mod program;
mod scalp;
mod strands;
mod temple;
mod tied;
use super::{super::geometry::Geometry, IndoorHuman};
pub(super) use back::RaisedPanels;
use bevy::prelude::*;
pub use clipper::ClipperTaper;
pub use coverage::{ScalpCoverage, ScalpThinning};
pub use cut::ScalpCut;
pub(super) use fringe::ForeheadLandmarks;
pub use fringe::FringeHem;
pub(crate) use program::torso_weight;
pub use program::{
    BraidPattern, BunPattern, BunShape, CoilGroups, CoilProfile, FringeLay, HairProgram, HairStyle,
    HairTie, LocCut, TieCombing,
};
pub use temple::TempleCut;

/// A taper has its own equal-area pigment chart. Recover the two banks
/// in that chart using the same centre line as the geometry. The small
/// individual clumps still vary along the line in the mesh.
pub(crate) struct CombedPart(cut::Part, f32);

impl CombedPart {
    pub(crate) fn for_taper(h: &IndoorHuman) -> Option<Self> {
        if !h.has_parted_crown() || h.worn_clipper().is_none() {
            return None;
        }
        let a = h.appearance.as_ref()?;
        let part = a
            .hair_program
            .parting(HairStyle::from_id(h.hairstyle)?, a.hair_part)?;
        Some(Self(part, 0.118 + 0.084 * a.hair_program.sweep.abs()))
    }

    /// Sweep the two groups outwards. Fade the darkened roots and comb
    /// direction together before reaching the back of the head.
    pub(crate) fn pigment(&self, point: Vec2) -> (f32, f32) {
        // Invert ScalpCoverage::project on the unit sphere.
        let y = 1. - point.length_squared();
        if y <= 0.05 {
            return (0., 1.);
        }
        let flat = point * (1. + y).sqrt();
        let bank = self.0.coordinates(Vec3::new(flat.x, y, flat.y), 1.);
        let amount = 2. * bank.y / self.0.width;
        let offset = self.1 * (0.12 - point.y).max(0.) * bank.x / (bank.x.abs() + 0.18);
        let root = cut::smooth(1. - bank.x.abs() / 0.23);
        (offset * amount, 1. - 0.38 * root * amount)
    }
}

pub(super) fn finish_material(material: &mut StandardMaterial, h: &IndoorHuman) {
    material.reflectance = 0.28;
    if let Some(style) = h.coiled_fibre_style() {
        let radius = h
            .appearance
            .as_ref()
            .map_or(0.012, |a| a.hair_program.curl_radius_m);
        coils::finish(material, style, radius);
        if h.portrait_detail().is_some() {
            coils::fibre_finish(material, h.seed, style);
        }
        if let Some(groups) = h.worn_curl_groups() {
            let frequency = (0.008 / groups.turn_radius_m).sqrt();
            material.uv_transform *= bevy::math::Affine2::from_scale(Vec2::splat(frequency));
        }
    } else if let Some(a) = &h.appearance {
        material.perceptual_roughness = 0.64 + 0.10 * (a.hair_curl / 0.06).clamp(0., 1.);
        if a.hair_program.root_fade_m.is_some()
            && h.hairstyle != HairStyle::Buzz as u8
            && h.worn_clipper().is_none()
            && h.worn_scalp_coverage().is_none()
        {
            // Reuse one mipmapped fibre atlas. Change bundle width, length,
            // sheen and phase independently per head, keeping V along the
            // strands. Close cuts and textured curls have their own charts.
            use rand::Rng;
            let mut rng = super::stream(h.seed, u64::from_le_bytes(*b"HairSilk"));
            let gloss = rng.random_range(0.0..1.0_f32);
            material.reflectance = 0.20 + 0.12 * gloss;
            material.perceptual_roughness += 0.09 - 0.15 * gloss;
            material.anisotropy_strength *= rng.random_range(0.65..1.22);
            material.uv_transform = bevy::math::Affine2::from_scale_angle_translation(
                Vec2::new(rng.random_range(0.52..1.18), rng.random_range(0.44..1.13)),
                0.,
                Vec2::new(rng.random(), rng.random()),
            ) * material.uv_transform;
        }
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

/// Reuse the face atlas for the fine hairs between exposed forehead and
/// opaque groom. Match its first few rows to this head's actual cut, once
/// at fitting. Do not apply a second hairline to a taper, buzz or bald head.
fn map_roots(skin: &mut Geometry, groom: &groom::Groom, head: Mat4) {
    let from_actor = head.inverse();
    let root = super::complexion::ROOT_V;
    // A combed part shows the undercoat between two banks of hair.
    // Keep individual fibres visible on the inner side of the root strip.
    let floor = if groom.has_part_roots() {
        root - 0.78 / super::complexion::FACE_CHART_SIZE as f32
    } else {
        0.006
    };
    for (&position, uv) in skin.positions.iter().zip(&mut skin.uvs) {
        // Body, nail, nostril and eyelid UVs are in separate charts.
        let [u, v] = *uv;
        const BASE: f32 = 0.22;
        if !(0.06..0.94).contains(&u) || !(0.0..BASE).contains(&v) {
            continue;
        }
        let p = from_actor.transform_point3(position.into());
        let distance = -groom.hairline_field(p);
        let brow = (BASE - v) / 3.45;
        let mapped = if groom.clipper.is_some() {
            // Keep the whole exposed temple and forehead on the neutral
            // side of the strip. Only shade skin inside a parted crown.
            let clear = v.max(0.115);
            clear + (floor - clear) * cut::smooth((-distance - 0.002) / 0.011)
        } else if distance < 0. {
            (root + 2.5 * distance).max(floor)
        } else {
            root + (BASE - root) * distance / (distance + brow).max(0.020)
        };
        let blend = cut::smooth(brow / 0.015) * cut::smooth((0.44 - (u - 0.5).abs()) / 0.085);
        uv[1] = v + blend * (mapped - v);
    }
}

pub(super) struct HairFrame<'a> {
    pub head: Mat4,
    pub torso: Mat4,
    pub head_origin: Vec3,
    pub groom_bounds: Option<(Vec3, Vec3)>,
    pub eye_level: Option<f32>,
    pub forehead: Option<(ForeheadLandmarks, &'a super::face::projection::Topology)>,
    pub animated: bool,
}

/// Size the cut before fitting the nose and free ear rims. Changing an ear
/// should not widen the wearer's parting or move the roots of a ponytail.
pub(super) fn groom_bounds(
    h: &IndoorHuman,
    points: &[Vec3],
    dominant: &[usize],
    head_index: usize,
) -> Option<(Vec3, Vec3)> {
    if h.hairstyle == HairStyle::Bald as u8 {
        return None;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for (&p, &bone) in points.iter().zip(dominant) {
        if bone == head_index {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    Some((lo, hi))
}
/// Hairline segments in the equiareal scalp chart, shared with pigment baking.
/// Never refitted from the current pose or included in the room manifest.
pub(crate) type ClipperLine = std::sync::Arc<[[Vec2; 2]]>;
pub(crate) type ClipperLines = std::collections::BTreeMap<usize, ClipperLine>;

#[derive(Clone, Default)]
pub(crate) struct GroomBinding {
    pub clipper_line: Option<ClipperLine>,
    pub beard_line: Option<super::grooming::BeardLine>,
    /// Quantized torso support in the original anatomy, including split seams.
    pub torso_weights: Vec<u8>,
    /// Generated rear locks, excluding the scalp, fringe and front panels.
    pub rear_locks: std::ops::Range<usize>,
    /// Triangle indices between the crown and fringe for independent optical probes.
    #[cfg(test)]
    pub fall_indices: std::ops::Range<usize>,
    #[cfg(test)]
    pub fringe_vertices: std::ops::Range<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    h: &IndoorHuman,
    rest: &[Vec3],
    posed: &[Vec3],
    garment: &[Vec3],
    normals: &[Vec3],
    body: &burn_human::AnnyBody,
    dominant: &[usize],
    labels: &[String],
    rotation: Quat,
    frame: HairFrame<'_>,
    panels: Option<RaisedPanels>,
    mesh: &mut super::HumanAssembly,
) -> GroomBinding {
    let Some((lo, hi)) = frame.groom_bounds else {
        mesh.part(super::HumanSurface::Hair);
        return GroomBinding::default();
    };
    let style = HairStyle::from_id(h.hairstyle).expect("validated hair style");
    let head = |i: usize| labels[dominant[i]] == "head";
    let faces = &body.faces_quads().data;
    let skull = if h.portrait().is_some() {
        scalp::source::exterior(body, head)
    } else {
        faces
    };
    let mut groom = groom::Groom::new(h, lo, hi);
    groom.fit_head(rest, frame.eye_level);
    if h.has_root_chart() {
        if let Some(skin) = mesh.parts.get_mut(&super::HumanSurface::Skin) {
            map_roots(skin, &groom, frame.head);
        }
    }
    let g = mesh.part(super::HumanSurface::Hair);
    let inv_rotation = rotation.inverse();
    let scale = frame.head.x_axis.truncate().length();
    let perimeter = scalp::append(
        &groom, style, rest, posed, normals, skull, head, rotation, frame.head, g,
    );
    let start = g.positions.len();
    let first_index = g.indices.len();
    let mut rear_end = start;
    if style.loose() {
        rear_end = curtain::append(h, &groom, rest, skull, dominant, labels, g);
    }
    if style.tied() {
        let scalp: Vec<_> = rest
            .iter()
            .enumerate()
            .filter(|(i, _)| head(*i))
            .map(|(i, &p)| (p, (inv_rotation * normals[i]).normalize_or(Vec3::Y)))
            .collect();
        let roots = strands::roots(h, &groom, &scalp, scale);
        strands::tied(h, &groom, &roots, g);
        rear_end = g.positions.len();
    }
    let fringe_start = g.positions.len();
    let mut roots = None;
    #[cfg(test)]
    let fall_indices = first_index..g.indices.len();
    if let (Some((landmarks, topology)), Some(hem)) = (frame.forehead, groom.program.fringe_hem) {
        let inverse = frame.head.inverse();
        let crown: Vec<_> = g.positions[..start]
            .iter()
            .map(|&p| inverse.transform_point3(Vec3::from_array(p)))
            .collect();
        let crown_faces = g.indices[..first_index]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| crown[i as usize]));
        if let Some(forehead) = fringe::Forehead::fit(
            &groom,
            landmarks,
            |patch| topology.for_each_fitted_triangle(posed, inverse, |t| patch.insert(t)),
            crown_faces,
        ) {
            forehead.append(&groom, hem, g);
            if groom.program.root_fade_m.is_some() {
                roots = Some(forehead.roots(&g.positions[fringe_start..]));
            }
        }
    } else if groom.program.wears_fringe(style) {
        let mut triangles: Vec<_> = skull
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| q.iter().all(|&i| head(i as usize)))
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .map(|tri| tri.map(|i| rest[i as usize]))
            .collect();
        if groom.program.fringe_lay.is_some() {
            // Fit the fringe to the same displaced crown that casts its shadow.
            // Include bare forehead in the union where the cut exposes skin.
            let inverse = frame.head.inverse();
            let crown: Vec<_> = g.positions[..start]
                .iter()
                .map(|&p| inverse.transform_point3(Vec3::from_array(p)))
                .collect();
            triangles.extend(
                g.indices[..first_index]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter_map(|t| {
                        let tri = t.map(|i| crown[i as usize]);
                        let low = tri[0].min(tri[1]).min(tri[2]);
                        let high = tri[0].max(tri[1]).max(tri[2]);
                        (low.z <= groom.centre.z && high.y >= groom.centre.y).then_some(tri)
                    }),
            );
        }
        strands::fringe(h, &groom, &triangles, g);
    }
    let falling = style.falls();
    let front = rear_end..fringe_start;
    let draped = falling && groom.program.collar_drape && !front.is_empty();
    let mut weights = if falling {
        Vec::with_capacity(g.positions.len())
    } else {
        Vec::new()
    };
    if falling {
        weights.resize(start, 0); // The scalp and all root attachment faces follow the head.
    }
    let seated = h.pose_program.as_ref().is_some_and(|p| {
        p.pan_posture.is_some()
            || (p.chair_seat_height_m.is_some()
                && p.stool_support.is_none()
                && h.portrait_detail().is_some())
    });
    for (i, raw) in g.positions[start..].iter_mut().enumerate() {
        let p = Vec3::from(*raw);
        let below = (frame.head_origin.y - p.y) * scale;
        let posterior = start + i < rear_end;
        let mut weight = if start + i >= fringe_start && groom.program.fringe_hem.is_some() {
            0.
        } else {
            torso_weight(h.hairstyle, below, h.stature)
        };
        if draped && front.contains(&(start + i)) {
            // A strand in front of the shoulder rests on the collar
            // before it reaches the breast. Preserve its combed root.
            let depth = below / (h.stature / 1.75);
            weight = weight.max(cut::smooth((depth - 0.022) / 0.144));
        } else if falling && posterior {
            // At the nape a lock transitions to the upper back. Compute this
            // from its original anatomy, once, before head rotation or grounding.
            let short = matches!(style, HairStyle::Bob | HairStyle::AsymmetricBob);
            let (start, span) = if seated && frame.animated {
                // When the lengths rest between a shoulder and the chair,
                // the collar supports them earlier during a head turn.
                (0.020, 0.107)
            } else if short && !frame.animated {
                (0.068, 0.165)
            } else {
                (0.026, 0.133)
            };
            let t = ((below / (h.stature / 1.75) - start) / span).clamp(0., 1.);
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
        beard_line: None,
        clipper_line: (!perimeter.is_empty()).then(|| perimeter.into()),
        torso_weights: weights,
        rear_locks: start..rear_end,
        #[cfg(test)]
        fall_indices,
        #[cfg(test)]
        fringe_vertices: fringe_start..g.positions.len(),
    };
    if falling {
        // Keep forehead locks separate. Tied styles and short lengths
        // clear of the shoulders don't need a chest field.
        let supported =
            |range: std::ops::Range<usize>| binding.torso_weights[range].iter().any(|&w| w > 0);
        let rear = binding.rear_locks.clone();
        let on_back = supported(rear.clone());
        let on_chest = draped && supported(front.clone());
        if on_back || on_chest {
            let mut chest = on_chest.then(|| back::Drape::empty(&frame));
            let back = back::Drape::fit(&frame, garment, faces, dominant, labels, chest.as_mut());
            if on_back {
                back.route::<false>(
                    &mut mesh.part(super::HumanSurface::Hair).positions[rear.clone()],
                    &binding.torso_weights[rear],
                    &frame,
                    seated,
                );
            }
            if let Some(mut field) = chest {
                if let Some(panels) = panels {
                    panels.project(&mut field, mesh, &frame);
                }
                field.route::<true>(
                    &mut mesh.part(super::HumanSurface::Hair).positions[front.clone()],
                    &binding.torso_weights[front.clone()],
                    &frame,
                    seated,
                );
                if h.pose.seated() {
                    back::clear_lap(mesh, front, &frame);
                }
            }
        }
    }
    let g = mesh.part(super::HumanSurface::Hair);
    strands::recompute_normals(g, start, first_index);
    let plaited = matches!(style, HairStyle::Braid | HairStyle::TwinBraids)
        && groom.program.tie.is_some_and(|t| t.braid.is_some());
    let sectioned_locs = style == HairStyle::Locs && groom.program.loc_cut.is_some();
    if groom.loose_fibres.is_some() || plaited || sectioned_locs {
        curtain::blend_root_normals(g, start..fringe_start, &groom, frame.head, rotation);
    } else if style.loose() {
        strands::blend_scalp_normals(
            g,
            start..fringe_start,
            &groom,
            frame.head,
            rotation,
            |height| 0.94 * cut::smooth((height + 0.015) / 0.23),
        );
    }
    let end = g.positions.len();
    if groom.program.fringe_lay.is_some() && fringe_start < end {
        let blend = if groom.program.fringe_hem.is_some() {
            0.49
        } else {
            0.76
        };
        strands::blend_scalp_normals(g, fringe_start..end, &groom, frame.head, rotation, |_| {
            blend
        });
    }
    if let Some(roots) = roots {
        roots.shade(&mut g.normals[fringe_start..], rotation);
    }
    binding
}

#[cfg(test)]
mod tests {
    use super::super::{build_human, sample_person, HumanPoseKind, HumanSurface};
    use bevy::prelude::*;

    #[test]
    fn an_internal_oral_loop_cannot_project_a_seam_across_the_crown() {
        // A head in room 546 whose palate was projected across the pole
        // of the scalp map. Use its own identity independent of attendance.
        let mut actor = sample_person(
            18315754652349141796,
            76,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        actor.set_hairstyle(super::HairStyle::Buzz);
        assert!(actor.worn_scalp_coverage().is_none());
        let shell = build_human(&actor);
        let perimeter = shell.groom_binding.clipper_line.unwrap();
        assert!(perimeter.len() > 100);
        for &[a, b] in perimeter.iter() {
            let d = b - a;
            let p = Vec2::splat(0.5) - a;
            let near = p - d * (p.dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
            assert!(near.length() > 0.15, "internal scalp edge {a} {b}");
        }
    }

    #[test]
    fn full_grooms_replay_fibre_spacing_phase_and_sheen_without_touching_archived_cuts() {
        use bevy::math::Affine2;
        let finish = |person: &super::IndoorHuman| {
            let mut m = StandardMaterial {
                uv_transform: Affine2::from_scale(Vec2::splat(25.)),
                anisotropy_strength: 0.55,
                ..default()
            };
            super::finish_material(&mut m, person);
            (
                m.uv_transform,
                m.reflectance,
                m.perceptual_roughness,
                m.anisotropy_strength,
            )
        };
        let mut sheens = [false; 6];
        let mut frequencies = [false; 6];
        for seed in 0..96 {
            let mut h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            h.set_hairstyle(super::HairStyle::AsymmetricBob);
            let p = &mut h.appearance.as_mut().unwrap().hair_program;
            p.coverage = None;
            p.clipper = None;
            let (uv, sheen, roughness, anisotropy) = finish(&h);
            assert_eq!((uv, sheen, roughness, anisotropy), finish(&h));
            assert!(
                uv.translation.cmpge(Vec2::ZERO).all() && uv.translation.cmplt(Vec2::ONE).all()
            );
            assert_eq!(uv.matrix2.x_axis.y, 0.);
            assert_eq!(uv.matrix2.y_axis.x, 0.);
            assert!((0.20..=0.32).contains(&sheen));
            assert!((0.57..=0.84).contains(&roughness));
            assert!((0.35..=0.68).contains(&anisotropy));
            sheens[((sheen - 0.20) * 50.) as usize] = true;
            frequencies[((uv.matrix2.x_axis.x / 25. - 0.52) / 0.11) as usize] = true;
            h.appearance.as_mut().unwrap().hair_program.root_fade_m = None;
            let (uv, sheen, _, energy) = finish(&h);
            assert_eq!(
                (uv, sheen, energy),
                (Affine2::from_scale(Vec2::splat(25.)), 0.28, 0.55)
            );
        }
        assert!(sheens.into_iter().all(|b| b) && frequencies.into_iter().all(|b| b));
    }

    #[test]
    fn changing_cuts_replays_the_wearers_own_groom_and_bounds() {
        use super::HairStyle;
        for seed in [7, 29, 101] {
            let original = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            let mut wearer = original.clone();
            for style in [
                HairStyle::Afro,
                HairStyle::Bald,
                HairStyle::Swept,
                HairStyle::WavyLong,
                HairStyle::Locs,
                HairStyle::Bun,
            ] {
                wearer.set_hairstyle(style);
                let p = &wearer.appearance.as_ref().unwrap().hair_program;
                assert_eq!(p.coil_groups.is_some(), style.coiled());
                assert_eq!(p.loc_cut.is_some(), style == HairStyle::Locs);
                assert_eq!(p.tie.is_some(), style.tied());
                p.validate().unwrap();
            }
            wearer.set_hairstyle(HairStyle::from_id(original.hairstyle).unwrap());
            assert_eq!(wearer, original);
            let restored: super::IndoorHuman =
                serde_json::from_slice(&serde_json::to_vec(&wearer).unwrap()).unwrap();
            assert_eq!(restored, original);
        }
    }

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
                let cut = super::HairStyle::from_id(style).unwrap();
                if cut.coiled() {
                    let bulky = curl > 0.;
                    appearance.hair_program.fit_style(h.seed, cut);
                    appearance.hair_program.coil_loft_m = Some(if bulky { 0.118 } else { 0.020 });
                    appearance.hair_program.coil_groups = Some(super::CoilGroups {
                        turn_radius_m: if bulky { 0.012 } else { 0.004 },
                        groups_per_m2: if bulky { 4200. } else { 2000. },
                        crown_bias: if bulky { 0.22 } else { -0.35 },
                        side_bias: if bulky { -0.16 } else { 0.16 },
                    });
                    super::super::update_bounds(&mut h);
                } else if cut == super::HairStyle::Bun {
                    appearance.hair_program.fit_style(h.seed, cut);
                    let bun = appearance
                        .hair_program
                        .tie
                        .as_mut()
                        .unwrap()
                        .bun
                        .as_mut()
                        .unwrap();
                    bun.shape = if curl == 0. {
                        super::BunShape::Wound { turns: 1.05 }
                    } else {
                        super::BunShape::Folded { crossover: 0.23 }
                    };
                    bun.fullness = if curl == 0. { 0.75 } else { 1.07 };
                    bun.aspect = if curl == 0. { 0.80 } else { 1.64 };
                    super::super::update_bounds(&mut h);
                } else if cut == super::HairStyle::Locs {
                    appearance.hair_program.fit_style(h.seed, cut);
                    let locs = appearance.hair_program.loc_cut.as_mut().unwrap();
                    locs.length_fraction = if curl == 0. { 0.035 } else { 1. };
                    locs.diameter_m = if curl == 0. { 0.008 } else { 0.019 };
                    super::super::update_bounds(&mut h);
                }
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
                    if cut.coiled() || matches!(cut, super::HairStyle::Bun | super::HairStyle::Locs)
                    {
                        assert!(
                            p.cmpge(h.bounds_min).all() && p.cmple(h.bounds_max).all(),
                            "{cut:?} outside planning bounds at {p}, expected {}..{}",
                            h.bounds_min,
                            h.bounds_max
                        );
                    }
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
