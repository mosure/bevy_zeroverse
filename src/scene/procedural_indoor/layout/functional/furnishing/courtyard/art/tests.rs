use super::*;
use crate::scene::procedural_indoor::{
    objects,
    validation::{validate_geometry, validate_layout},
};
use std::collections::BTreeSet;

#[test]
fn courtyard_plaza_art_is_grounded_independent_of_seating_and_outside_the_approach() {
    let mut forms = BTreeSet::new();
    let mut widths = BTreeSet::new();
    let mut depths = BTreeSet::new();
    let mut pieces = 0;
    let mut examples = Vec::new();
    let mut counts = [[0; 3]; 2];
    let mut peak = 0;
    for seed in 0..320 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let p = &scene.functional_programs()[0];
        let r = scene.envelope.as_ref().unwrap().courtyard.unwrap();
        let art = scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::Sculpture)
            .collect::<Vec<_>>();
        let free = p.requested_capacity == 0;
        if free {
            assert_eq!(p.accepted_capacity, 0);
            assert!(!scene.objects.iter().any(|o| !o.neighbor
                && matches!(
                    o.kind,
                    ObjectKind::Bench
                        | ObjectKind::Chair
                        | ObjectKind::CoffeeTable
                        | ObjectKind::Table
                )));
        }
        counts[usize::from(free)][art.len()] += 1;
        if art.is_empty() {
            continue;
        }
        validate_layout(&scene).unwrap();
        if examples.len() < 5 {
            validate_geometry(&scene).unwrap();
            examples.push(seed);
        }
        for o in &art {
            assert!(p.members.contains(&o.id));
            assert!(o.solid && o.position.y == 0. && o.variant == sculpture::OUTDOOR);
            assert_eq!(o.finish_seed, art[0].finish_seed);
            let (lo, hi) = o.bounds();
            assert!(r.contains(lo.xz()) && r.contains(hi.xz()));
            assert!(p.reservations.iter().all(|path| !path.overlaps(lo, hi)));
            let a = objects::build_manifest_object(&scene, o);
            objects::audit::check(o, &a).unwrap();
            let (lo, hi) = a.bounds();
            assert!(lo.y.abs() < 0.0001 && hi.y > o.size.y * 0.68);
            assert!(hi.max(-lo).xz().cmple(o.size.xz() * 0.5 + 0.001).all());
            let tris = a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
            peak = peak.max(tris);
            forms.insert(sculpture::parameters(o).form);
            widths.insert((o.size.x * 1000.).round() as u32);
            depths.insert((o.size.z * 1000.).round() as u32);
            pieces += 1;
        }
    }
    eprintln!(
        "plaza art counts by seating {counts:?}, forms {forms:?}, peak {peak} triangles, seeds {examples:?}"
    );
    assert!(counts[0][1] >= 22 && counts[0][2] >= 3 && counts[1][0] >= 12);
    assert!(counts[1][1] + counts[1][2] > 0 && forms.len() >= 7 && peak < 5400);
    assert!(widths.len().min(depths.len()) * 10 >= 9 * pieces);
}
