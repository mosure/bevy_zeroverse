use super::*;
use crate::scene::procedural_indoor::validation::validate_layout;

#[test]
fn exhibition_collections_overlap_and_leave_the_viewing_routes_clear() {
    use ObjectKind::{ExhibitPlinth, ExhibitionPanel, InformationStand};
    let mut events = [0; 4];
    let mut turns = [0; 3];
    let mut hanging = 0;
    for activity in [IndoorLayout::Gallery, IndoorLayout::Showroom] {
        for seed in 336400..336528 {
            let s = IndoorManifest::generate_with_humans(seed, activity, 0.65, 0, 0.45).unwrap();
            validate_layout(&s).unwrap();
            let program = s
                .functional_programs()
                .iter()
                .find(|p| p.activity == activity)
                .unwrap();
            assert_eq!(program.required, anchors(&s, program.zone, activity));
            assert!(program.requested_capacity >= program.accepted_capacity);
            let path = &program.reservations[0];
            let across = usize::from(path.min.x == program.min.x && path.max.x == program.max.x);
            let mut board = false;
            let mut pedestal = false;
            for &j in &program.members {
                let o = &s.objects[j];
                if o.kind == ExhibitionPanel {
                    board = true;
                    let normal = (o.transform().rotation * Vec3::Z).xz()[across].abs();
                    turns[usize::from(normal > 0.3) + usize::from(normal > 0.82)] += 1;
                }
                if o.kind == ExhibitPlinth {
                    pedestal = true;
                    assert!(s.objects.iter().any(|c| c.support == Some(j)));
                }
            }
            assert!(board || pedestal);
            if activity == IndoorLayout::Gallery {
                events[usize::from(board) + 2 * usize::from(pedestal)] += 1;
            } else {
                assert!(pedestal && program.required.contains(&InformationStand));
                hanging += usize::from(board);
            }
        }
    }
    eprintln!("gallery display combinations {events:?}, showroom graphics {hanging}, panel headings {turns:?}");
    assert!(events[1] > 2 && events[2] > 2 && events[3] > 38);
    assert!((6..110).contains(&hanging));
    assert!(turns.into_iter().all(|n| n > 15));
}
