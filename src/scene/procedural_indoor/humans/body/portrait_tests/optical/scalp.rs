use super::raster::{indexed_depth, surface_depth};
use super::*;
use crate::sample::Sample;

/// Recolour only the sides and nape in a second exposure. This also catches
/// a correct rest mesh bound to the wrong material in the furnished renderer.
pub(super) fn verify_clipper_pigment(app: &mut App, actual: &Sample, modes: Vec<RenderMode>) {
    use crate::scene::procedural_indoor::humans::hair::ScalpCoverage;
    let mut images = app.world_mut().resource_mut::<Assets<Image>>();
    let ids: Vec<_> = images
        .iter()
        .filter(|(_, im)| im.texture_descriptor.label == Some("Indoor clipper scalp pigment"))
        .map(|(id, _)| id)
        .collect();
    assert!(ids.len() >= 2);
    for id in ids {
        let mut image = images.get_mut(id).unwrap();
        let mut size = image.width() as usize;
        let mut level = image.data.as_mut().unwrap().as_mut_slice();
        while size > 0 {
            let (texels, next) = level.split_at_mut(size * size * 4);
            for (i, texel) in texels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let uv = (Vec2::new((i % size) as f32, (i / size) as f32) + 0.5) / size as f32;
                if ScalpCoverage::point(uv).length_squared() > 0.65 * 0.65 {
                    *texel = [0, 255, 0, 255];
                }
            }
            size /= 2;
            level = next;
        }
    }
    let marked = capture(app, vec![], modes);
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    assert_eq!(actual.views.len(), marked.views.len());
    for (i, (a, b)) in actual.views.iter().zip(&marked.views).enumerate() {
        assert_eq!(a.calibration, b.calibration);
        assert_eq!(a.world_from_view, b.world_from_view);
        assert!(a.depth == b.depth && a.semantic == b.semantic);
        let n = rgba(&a.color)
            .iter()
            .zip(rgba(&b.color))
            .zip(rgba(&a.semantic))
            .filter(|((a, b), s)| **s == label && b[1] - a[1] > 0.025 && b[1] - b[0] > 0.035)
            .count();
        assert!(n > 100, "only {n} visible clipper-chart pixels in view {i}");
        println!("clipper view {i}, {n} person pixels responded to the side/nape pigment control");
    }
}

pub(super) fn verify_visible_hair(
    sample: &Sample,
    people: [&IndoorHuman; 4],
    kind: CoworkerPortrait,
) {
    let stride = match kind {
        // At the crown a tapered part can terminate within a single cell.
        // Check both banks at every pixel, including their rear silhouette.
        CoworkerPortrait::PartLine => 1,
        CoworkerPortrait::Plaits
        | CoworkerPortrait::Bun
        | CoworkerPortrait::Locs
        | CoworkerPortrait::Fringe => 2,
        _ => 4,
    };
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mut ownership = std::env::var_os("ZEROVERSE_HAIR_JOIN_MASK")
        .map(|path| (path, image::GrayImage::new(640, 640)));
    for (i, (view, person)) in sample.views.iter().zip(people).enumerate() {
        let body = super::super::super::build(person);
        let mesh = &body.parts[&HumanSurface::Hair];
        let hair = surface_depth(mesh, person, view, stride);
        let fall = &body.groom_binding.fall_indices;
        let selected = match kind {
            CoworkerPortrait::Plaits | CoworkerPortrait::Bun | CoworkerPortrait::Locs => {
                Some(&mesh.indices[fall.clone()])
            }
            CoworkerPortrait::Fringe => Some(&mesh.indices[fall.end..]),
            _ => None,
        };
        let strands = selected.map(|indices| indexed_depth(mesh, indices, person, view, stride));
        let mut nearest_other = vec![f32::INFINITY; hair.len()];
        for (surface, mesh) in &body.parts {
            if !matches!(surface, HumanSurface::Hair | HumanSurface::Lens) {
                for (z, other) in nearest_other
                    .iter_mut()
                    .zip(surface_depth(mesh, person, view, stride))
                {
                    *z = z.min(other);
                }
            }
        }
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let w = view.calibration.as_ref().unwrap().image_size[0] as usize;
        if let Some((_, map)) = &mut ownership {
            let mesh = &body.parts[&HumanSurface::Hair];
            let fall = &body.groom_binding.fall_indices;
            let scalp = indexed_depth(mesh, &mesh.indices[..fall.start], person, view, 1);
            let lengths = indexed_depth(mesh, &mesh.indices[fall.clone()], person, view, 1);
            for (j, (a, b)) in scalp.into_iter().zip(lengths).enumerate() {
                if sem[j] == label && (a.min(b) - depth[j][0]).abs() < 0.0008 {
                    let x = j % w + i % 2 * w;
                    let y = j / w + i / 2 * w;
                    map.put_pixel(
                        x as u32,
                        y as u32,
                        image::Luma([if a < b { 80 } else { 220 }]),
                    );
                }
            }
        }
        let mut errors = Vec::new();
        let mut unlabelled = 0;
        for (j, (&z, &other)) in hair.iter().zip(&nearest_other).enumerate() {
            if z + 0.001 >= other {
                continue;
            }
            let k = (j / (w / stride) * stride + stride / 2) * w
                + j % (w / stride) * stride
                + stride / 2;
            // A nearer room furnishing may occlude the actor in a real room.
            if depth[k][0] < z - 0.005 && sem[k] != label {
                continue;
            }
            // Restrict strand checks to their own pixels. The scalp could hide a missing lock.
            if strands
                .as_ref()
                .is_some_and(|fall| (fall[j] - z).abs() > 0.00001)
            {
                continue;
            }
            if sem[k] != label {
                unlabelled += 1;
                // Keep the mismatch in both totals. A small missing patch can
                // pass the aggregate threshold, so also check the local mask.
                let (x, y) = (k % w, k / w);
                let mut neighbors = 0;
                for row in y.saturating_sub(1)..=(y + 1).min(sem.len() / w - 1) {
                    for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        neighbors += usize::from(sem[row * w + col] == label);
                    }
                }
                println!(
                    "hair view {i} at ({x}, {y}), projected {z:.6} m, captured {:.6} m, {neighbors} adjacent person pixels",
                    depth[k][0],
                );
                assert!(
                    neighbors > 0,
                    "missing person label around a visible hair probe in view {i} at ({x}, {y})"
                );
            }
            errors.push((depth[k][0] - z).abs());
        }
        assert!(
            errors.len() >= 100,
            "only {} visible hair probes in view {i}",
            errors.len()
        );
        assert!(
            unlabelled * 100 <= errors.len(),
            "hair labels in view {i}: {unlabelled} mismatches"
        );
        errors.sort_by(f32::total_cmp);
        let p95 = errors[errors.len() * 95 / 100];
        println!(
            "hair view {i}, {} independent probes, {unlabelled} person-label mismatches, depth p95 {:.3} mm",
            errors.len(),
            p95 * 1000.
        );
        assert!(p95 < 0.002, "hair depth in view {i}: {p95} m");
    }
    if let Some((path, map)) = ownership {
        map.save(path).unwrap();
    }
}

pub(super) fn verify(sample: &Sample, people: [&IndoorHuman; 4]) {
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mut by_person = [0; 2];
    let mut errors = Vec::new();
    for (i, (view, person)) in sample.views.iter().zip(people).enumerate() {
        let current = super::super::super::build(person);
        let mut prior = person.clone();
        prior.appearance.as_mut().unwrap().hair_program.coverage = None;
        let control = super::super::super::build(&prior);
        let before = surface_depth(&control.parts[&HumanSurface::Hair], person, view, 8);
        let after = surface_depth(&current.parts[&HumanSurface::Hair], person, view, 8);
        let skin = surface_depth(&current.parts[&HumanSurface::Skin], person, view, 8);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let read = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let w = view.calibration.as_ref().unwrap().image_size[0] as usize;
        for (j, ((old, new), skin)) in before.into_iter().zip(after).zip(skin).enumerate() {
            let ix = (j / (w / 8) * 8 + 4) * w + (j % (w / 8) * 8 + 4);
            if old + 0.001 < skin && skin < new && skin.is_finite() {
                assert_eq!(sem[ix], label);
                errors.push((read[ix][0] - skin).abs());
                by_person[i / 2] += 1;
            }
        }
    }
    assert!(
        by_person.iter().all(|&n| n >= 8),
        "exposed scalp probes {by_person:?}"
    );
    errors.sort_by(f32::total_cmp);
    let p95 = errors[errors.len() * 95 / 100];
    println!(
        "newly exposed scalp probes by wearer {by_person:?}, depth error p95 {:.3} mm",
        p95 * 1000.
    );
    assert!(p95 < 0.002, "rendered scalp depth p95 {p95}");
}
