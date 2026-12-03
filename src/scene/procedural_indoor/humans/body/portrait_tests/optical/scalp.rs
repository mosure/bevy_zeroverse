use super::raster::surface_depth;
use super::*;
use crate::sample::Sample;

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
