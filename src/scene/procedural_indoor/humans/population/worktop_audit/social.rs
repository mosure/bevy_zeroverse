//! Measure binocular attention on actual seated bodies. Targets are the
//! fitted midpoints of other pairs of eyes, independent of any gaze proposal.
use super::*;

#[test]
#[ignore = "fitted eye rays in meeting rooms, restaurants and cafeterias"]
fn tablemate_sightlines() {
    let mut samples = 0;
    let mut chosen = 0;
    let mut aligned = 0;
    let mut aside = 0;
    for layout in [
        IndoorLayout::Conference,
        IndoorLayout::Restaurant,
        IndoorLayout::Cafeteria,
    ] {
        for seed in 93000..93024 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            let people: Vec<_> = room
                .humans
                .iter()
                .filter_map(|h| {
                    let table = h.meeting_table(&room)?.id;
                    let b = body::build_expressive(h);
                    let rig = b.facial_rig?;
                    let tf = h.transform();
                    let eyes = rig.eyes.map(|e| tf.transform_point(e));
                    let midpoint = (eyes[0] + eyes[1]) * 0.5;
                    let focus = midpoint + tf.rotation * (rig.head * rig.optics?.1);
                    Some((h, table, eyes, midpoint, focus))
                })
                .collect();
            let mut block = sight::Sightlines::default();
            for &(h, table, eyes, origin, focus) in &people {
                if !matches!(
                    h.pose,
                    HumanPoseKind::SeatedTalking | HumanPoseKind::SeatedListening
                ) {
                    continue;
                }
                if let Some(distance) = h.pose_program.as_ref().and_then(|p| p.seated_focus_m) {
                    let (id, look) =
                        super::super::focus::conversation(&room, h, &mut block).unwrap();
                    assert!((focus.distance(origin) - distance).abs() < 1e-5);
                    assert_eq!(distance, look.distance_m);
                    let &(_, _, _, goal, _) =
                        people.iter().find(|(peer, ..)| peer.id == id).unwrap();
                    let clear = eyes
                        .iter()
                        .all(|&eye| block.visible(&room, h, id, eye, goal));
                    let error = eyes
                        .map(|eye| (focus - eye).angle_between(goal - eye).to_degrees())
                        .into_iter()
                        .fold(0., f32::max);
                    chosen += 1;
                    // A seed can land on the mouth or cheek rather than the
                    // bridge of the nose. Allow a face-sized aim region.
                    assert!(clear && error < 10. && focus.distance(goal) < 0.16,
                        "{layout:?} {seed} person {} to {id}, clear {clear}, angle {error}, error {} m",h.id,focus.distance(goal));
                    eprintln!("PARTNER {layout:?} {seed} {} {id} clear={clear} angle={error:.3} distance_error_m={:.3}",h.id,focus.distance(goal));
                }
                let forward =
                    h.transform().rotation * rig::cranial_rotation(&h.joints, 0.) * Vec3::NEG_Z;
                let mut nearest = 180.0_f32;
                let mut eligible = 0;
                for &(other, id, _, target, _) in &people {
                    if table != id || h.id == other.id {
                        continue;
                    }
                    let delta = target - origin;
                    if !(0.60..=5.0).contains(&delta.length())
                        || forward.dot(delta.normalize()) < 0.50
                        || !eyes
                            .iter()
                            .all(|&eye| block.visible(&room, h, other.id, eye, target))
                    {
                        continue;
                    }
                    let error =
                        eyes.map(|eye| (focus - eye).angle_between(target - eye).to_degrees());
                    nearest = nearest.min(error[0].max(error[1]));
                    eligible += 1;
                }
                let pitch = (focus - origin).normalize().y.asin().to_degrees();
                eprintln!("SOCIAL {layout:?} {seed} {} {} {:?} {table} {eligible} {nearest:.3} {pitch:.3}", h.id,h.seed,h.pose);
                samples += usize::from(eligible > 0);
                aligned += usize::from(nearest < 6.);
                aside += usize::from(eligible > 0 && nearest > 15.);
            }
        }
    }
    eprintln!("SOCIAL_METRICS samples={samples} aligned={aligned} aside={aside}");
    assert!(samples > 160 && chosen > 80);
    assert!(aligned * 4 > samples && aside * 10 > samples);
}
