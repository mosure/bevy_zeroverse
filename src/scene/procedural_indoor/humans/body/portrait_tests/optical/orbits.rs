use super::{raster::surface_depth, *};
use crate::sample::Sample;

pub(super) fn verify_pigment(app: &mut App, actual: &Sample, modes: Vec<RenderMode>) {
    let mut images = app.world_mut().resource_mut::<Assets<Image>>();
    let ids: Vec<_> = images
        .iter()
        .filter(|(_, im)| {
            im.texture_descriptor.label == Some("Indoor facial pigment with lid margins")
        })
        .map(|(id, _)| id)
        .collect();
    assert!(!ids.is_empty());
    for id in ids {
        let mut im = images.get_mut(id).unwrap();
        let mut size = im.width() as usize;
        let data = im.data.as_mut().unwrap();
        let mut offset = 0;
        while size >= 8 {
            let row = offset + size * (size - 1) * 4;
            let end = offset + size * size * 4;
            let neutral: [u8; 4] = data[end - 4..end].try_into().unwrap();
            let (texels, _) = data[row..end].as_chunks_mut::<4>();
            for (x, texel) in texels.iter_mut().enumerate() {
                if (x as f32 + 0.5) / (size as f32) < 0.39 {
                    *texel = neutral;
                }
            }
            offset = end;
            size /= 2;
        }
    }
    let flat = capture(app, vec![], modes);
    let mut changed = [0; 4];
    for (i, (a, b)) in actual.views.iter().zip(&flat.views).enumerate() {
        assert_eq!(a.calibration, b.calibration);
        assert_eq!(a.world_from_view, b.world_from_view);
        assert!(a.semantic == b.semantic && a.depth == b.depth);
        let label = SemanticLabel::Person.color().to_linear().to_f32_array();
        let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
        changed[i] = rgba(&a.color)
            .iter()
            .zip(rgba(&b.color))
            .zip(rgba(&a.semantic))
            .filter(|((a, b), s)| **s == label && b[0] - a[0] > 0.001)
            .count();
    }
    println!("person pixels darkened by lash-root pigment at fixed exposure {changed:?}");
    assert!(changed.iter().all(|&n| n >= 8), "{changed:?}");
}

pub(super) fn verify(sample: &Sample, people: [&IndoorHuman; 4]) {
    const STRIDE: usize = 4;
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mut errors = Vec::new();
    let mut by_view = [0; 4];
    let mut changed_surface = 0;
    for (i, (view, person)) in sample.views.iter().zip(people).enumerate() {
        assert!(!person.glasses);
        let fitted = super::super::super::build(person);
        let mut old = person.clone();
        old.appearance
            .as_mut()
            .unwrap()
            .form
            .as_mut()
            .unwrap()
            .orbits = None;
        let control = super::super::super::build(&old);
        let z = |mesh: &HumanAssembly, surface| {
            surface_depth(&mesh.parts[&surface], person, view, STRIDE)
        };
        let old_skin = z(&control, HumanSurface::Skin);
        let old_eye = z(&control, HumanSurface::Eye);
        let skin = z(&fitted, HumanSurface::Skin);
        let eye = z(&fitted, HumanSurface::Eye);
        let brow = z(&fitted, HumanSurface::Brow);
        let hair = z(&fitted, HumanSurface::Hair);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let captured = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let width = view.calibration.as_ref().unwrap().image_size[0] as usize;
        for j in 0..eye.len() {
            if !eye[j].is_finite() || !old_eye[j].is_finite() {
                continue;
            }
            let surface = skin[j].min(eye[j]);
            let old_surface = old_skin[j].min(old_eye[j]);
            let exposed = (eye[j] < skin[j]) != (old_eye[j] < old_skin[j]);
            if brow[j].min(hair[j]) <= surface
                || (!exposed && (surface - old_surface).abs() < 0.0002)
            {
                continue;
            }
            let y = j / (width / STRIDE) * STRIDE + STRIDE / 2;
            let x = j % (width / STRIDE) * STRIDE + STRIDE / 2;
            let ix = y * width + x;
            assert_eq!(sem[ix], label);
            errors.push((captured[ix][0] - surface).abs());
            by_view[i] += 1;
            changed_surface += usize::from(exposed);
        }
    }
    assert!(
        by_view.iter().all(|&n| n >= 15) && changed_surface >= 5,
        "{by_view:?}, {changed_surface}"
    );
    errors.sort_by(f32::total_cmp);
    let p95 = errors[errors.len() * 95 / 100];
    println!("orbital depth probes {by_view:?}, {changed_surface} changed between skin and eye visibility, p95 depth error {:.4} mm", p95 * 1000.);
    assert!(p95 < 0.00075, "{p95}");
}
