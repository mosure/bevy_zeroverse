use super::super::contact::WorktopContact;
use super::*;
use crate::scene::procedural_indoor::envelope::polygon;

/// Compare pose choices and metric hand placement on exactly the same supports.
#[test]
#[ignore = "seeded office and meeting posture census"]
fn seated_worktop_census() {
    for layout in [
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
    ] {
        for seed in 543..607 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.).unwrap();
            super::super::validate(&scene).unwrap();
            for h in &scene.humans {
                let Some(chair) = h.chair.map(|i| &scene.objects[i]) else {
                    continue;
                };
                let Some(table) = chair
                    .interaction_target
                    .map(|i| &scene.objects[i])
                    .filter(|o| matches!(o.kind, ObjectKind::Table | ObjectKind::Desk))
                else {
                    continue;
                };
                let top = table.position.y + table.size.y - h.position.y;
                let mm = |v: f32| (1000. * v).round() as i32;
                let gap = |i: usize| mm(h.joints[i].y - top);
                let distance = |i: usize| mm(-h.joints[i].z);
                let palms = h
                    .worktop_contact
                    .as_ref()
                    .map_or(0, |c| c.palms.iter().filter(|&&p| p).count());
                let surface = WorktopContact::new(h, table);
                let front = polygon::edges(&surface.outline)
                    .map(|(a, b)| polygon::point_segment(Vec2::ZERO, a, b))
                    .fold(f32::INFINITY, f32::min);
                println!(
                    "WORKTOP {layout:?} {seed} {} {} {} {:?} {:?} {} {} {} {} {} {} {} {} {} {} {}",
                    h.id,
                    h.seed,
                    chair.id,
                    table.kind,
                    h.pose,
                    palms,
                    mm(front),
                    mm(top),
                    gap(7),
                    gap(11),
                    gap(8),
                    gap(12),
                    gap(6),
                    gap(10),
                    distance(7),
                    distance(11)
                );
            }
        }
    }
}

/// Intersect both actual iris axes with emitted glass triangles. A look at
/// the monitor stand, lid edge, or between neighbouring monitors is a miss.
#[test]
#[ignore = "binocular display alignment on complete generated desks"]
fn fitted_screen_attention() {
    use crate::scene::procedural_indoor::{envelope::ray_triangle, materials::Surface, objects};
    let mut workers = 0;
    let mut watching = 0;
    let mut selected = 0;
    let mut obscured = Vec::new();
    for layout in [
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
    ] {
        for seed in 543..607 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.).unwrap();
            for h in &scene.humans {
                if h.pose != HumanPoseKind::SeatedWorking
                    || h.pose_program
                        .as_ref()
                        .is_none_or(|p| p.hand_fixation.is_some())
                {
                    continue;
                }
                let Some(worktop) = h.chair.and_then(|i| scene.objects[i].interaction_target)
                else {
                    continue;
                };
                let displays = scene
                    .objects
                    .iter()
                    .filter(|o| {
                        o.support == Some(worktop)
                            && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop)
                    })
                    .collect::<Vec<_>>();
                if displays.is_empty() {
                    continue;
                }
                let head = body::build_expressive(h);
                let rig = head.facial_rig.as_ref().unwrap();
                let origin = rig.eyes.map(|e| h.transform().transform_point(e));
                let centre = (origin[0] + origin[1]) * 0.5;
                let focus = centre + h.transform().rotation * (rig.head * rig.optics.unwrap().1);
                let offsets =
                    rig.head.inverse() * ((rig.eyes[0] + rig.eyes[1]) * 0.5 - h.joints[4]);
                let mut nearest = 180_f32;
                let mut seen = false;
                for display in &displays {
                    let assembly = objects::build_manifest_object(&scene, display);
                    let inverse = display.transform().to_matrix().inverse();
                    let focus_ray = inverse.transform_point3(focus);
                    let eyes = origin.map(|e| inverse.transform_point3(e));
                    let mut found = false;
                    for ((surface, _), mesh) in &assembly.parts {
                        if *surface != Surface::Screen {
                            continue;
                        }
                        found = true;
                        let intersects = |from: Vec3| {
                            mesh.indices.as_chunks::<3>().0.iter().any(|f| {
                                ray_triangle(
                                    from,
                                    (focus_ray - from).normalize(),
                                    f.map(|i| Vec3::from_array(mesh.positions[i as usize])),
                                )
                                .is_some()
                            })
                        };
                        seen |= eyes.into_iter().all(intersects);
                        let (lo, hi) = mesh.positions.iter().map(|p| Vec3::from_array(*p)).fold(
                            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                            |(lo, hi), v| (lo.min(v), hi.max(v)),
                        );
                        let midpoint = display.transform().transform_point((lo + hi) * 0.5);
                        nearest = nearest.min(
                            (midpoint - centre)
                                .angle_between(focus - centre)
                                .to_degrees(),
                        );
                    }
                    assert!(found, "{:?}", display.kind);
                }
                if let Some(look) =
                    super::screens::choice(&scene, h, &mut sight::Sightlines::default())
                {
                    selected += 1;
                    let distance = centre.distance(focus);
                    assert!((0.30..1.7).contains(&distance));
                    assert!((distance - look.distance_m).abs() < 1e-5);
                    assert_eq!(look.yaw, h.head_yaw);
                    assert_eq!(look.pitch, h.pose_program.as_ref().unwrap().head_pitch);
                    assert!(
                        seen,
                        "both eyes should land on one panel in room {seed}, actor {}",
                        h.id
                    );
                    let local = h
                        .transform()
                        .compute_affine()
                        .inverse()
                        .transform_point3(focus);
                    if let Some(surface) = sight::self_occlusion(&head, rig.eyes, local) {
                        obscured.push((layout, seed, h.id, surface));
                    }
                }
                workers += 1;
                watching += usize::from(seen);
                println!(
                    "DISPLAY {layout:?} {seed} {} {:?} {} {} {nearest:.2} {offsets:.4?}",
                    h.id,
                    scene.objects[worktop].kind,
                    displays.len(),
                    u8::from(seen)
                );
            }
        }
    }
    println!("DISPLAY_SUMMARY {watching} of {workers} workers aligned, {selected} aimed");
    assert!(obscured.is_empty(), "screen behind wearer {obscured:?}");
    assert!(workers > 60 && selected > 30 && workers - watching > 30);
}

#[test]
#[ignore = "fitted crowd silhouettes under the placement contract"]
fn seated_bound_audit() {
    for seeds in [71..81, 543..567] {
        let mut tested = 0;
        for layout in [
            IndoorLayout::Conference,
            IndoorLayout::Cafeteria,
            IndoorLayout::LectureHall,
            IndoorLayout::OpenOffice,
            IndoorLayout::Coworking,
        ] {
            for seed in seeds.clone() {
                let room =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.25).unwrap();
                for h in room.humans.iter().filter(|h| h.pose.seated()) {
                    tested += 1;
                    let (lo, hi) = super::super::build_human(h).bounds();
                    let error = (h.bounds_min - lo).max(hi - h.bounds_max);
                    assert!(
                        error.max_element() <= 0.003,
                        "{layout:?} {seed}, {} {:?} overrun {error:?}",
                        h.id,
                        h.pose
                    );
                }
            }
        }
        assert!(tested > 100);
        eprintln!("ENVELOPES {seeds:?} checked={tested}");
    }
}

mod social;

mod student;
