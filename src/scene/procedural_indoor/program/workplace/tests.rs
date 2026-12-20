use super::*;
use crate::scene::procedural_indoor::{layout::ObjectKind, validation::validate_layout};

const SIZE: Vec3 = Vec3::new(10., 3.4, 8.);
const OUTLINE: [Vec2; 4] = [
    Vec2::new(-5., -4.),
    Vec2::new(5., -4.),
    Vec2::new(5., 4.),
    Vec2::new(-5., 4.),
];

fn two_bays(first: IndoorLayout, second: IndoorLayout) -> IndoorProgram {
    let mut p = IndoorProgram::sample(7, SIZE, IndoorLayout::Classroom, 0.65);
    let mut right = p.zones[0].clone();
    right.min.x = 0.;
    right.activity = second;
    p.zones[0].max.x = 0.;
    p.zones[0].activity = first;
    p.zones.push(right);
    let mut w = Partition::sample_frontage(&mut stream(8, 71), 0, 0., (-4., 4.), 0.14, 0.85, 0.);
    w.door_center = 0.;
    p.partitions = vec![w];
    p
}

#[test]
fn clipped_bays_retain_a_real_doorway_on_both_sides_of_the_partition() {
    for seed in [151_138, 165_896, 1_653_979, 1_656_066] {
        let s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
        let topology = s.room_topology();
        assert!(
            topology.connected() && topology.boundary_partitions.is_empty(),
            "{seed}"
        );
        assert!(topology.portals.len() >= 2);
        for portal in &topology.portals {
            let wall = &s.program.as_ref().unwrap().partitions[portal.partition];
            let half = wall.size(wall.door_width, 0., 0.).xz() * 0.5 + wall.portal_probe_offset();
            let at = portal.center.xz();
            assert!(polygon::box_inside(
                &s.envelope.as_ref().unwrap().footprint,
                at - half,
                at + half,
                0.
            ));
        }
        validate_layout(&s).unwrap();
    }
}

#[test]
fn use_assignment_keeps_the_roster_and_tracks_the_real_arrival_bay() {
    let mut east = [0; 2];
    for seed in 0..192 {
        for (i, x) in [-2.7, 2.7].into_iter().enumerate() {
            let mut p = two_bays(IndoorLayout::Reception, IndoorLayout::Library);
            p.arrange_workplace(seed, IndoorLayout::Reception, SIZE, &OUTLINE, Some(x));
            let has_east = p.zones[1].activity == IndoorLayout::Reception;
            east[i] += usize::from(has_east);
            assert_ne!(p.zones[0].activity, p.zones[1].activity);
            assert_eq!(p.partitions[0].access, PartitionAccess::Doorway);
            if has_east {
                for (i, z) in p.zones.iter().enumerate() {
                    assert_eq!(
                        z.composition,
                        Some(ActivityMix::sample(seed, i, z.activity))
                    );
                    assert_eq!(
                        z.furnishing,
                        Some(FurnishingField::sample(seed, i, z.activity))
                    );
                }
            }
        }
    }
    assert!(
        (4..63).contains(&east[0]) && (129..188).contains(&east[1]),
        "{east:?}"
    );
}

#[test]
fn compatible_frontages_keep_both_enclosed_and_walk_through_layouts() {
    let mut kinds = [0; 4];
    let mut attached = [false; 2];
    for seed in 0..256 {
        let mut p = two_bays(IndoorLayout::Coworking, IndoorLayout::Lounge);
        p.arrange_workplace(seed, IndoorLayout::Coworking, SIZE, &OUTLINE, Some(-2.));
        let original = p.partitions[0].clone();
        p.open_workplace_fronts(seed, IndoorLayout::Coworking, &OUTLINE);
        match p.partitions.first().map(|w| w.access) {
            Some(PartitionAccess::Doorway) => kinds[0] += 1,
            Some(PartitionAccess::OpenPassage) => kinds[1] += 1,
            Some(PartitionAccess::Solid) => {
                kinds[2] += 1;
                let w = &p.partitions[0];
                assert!(w.door.is_none() && !w.has_portal());
                let outside_start = w.start == original.start;
                assert!(outside_start || w.end == original.end);
                attached[usize::from(outside_start)] = true;
                assert!(
                    w.end < original.door_center - original.door_width * 0.5
                        || w.start > original.door_center + original.door_width * 0.5
                );
            }
            None => kinds[3] += 1,
        }
        let opened = p.partitions.first().is_none_or(|w| !w.has_portal());
        assert_eq!(p.shared_aisles.len(), usize::from(opened));
        if opened {
            let r = p.shared_aisles[0];
            assert!(polygon::box_inside(&OUTLINE, r.min, r.max, 0.1));
            let at = original.position(original.door_center, 0.);
            assert!(r.center().distance(at.xz()) < 1e-5);
            assert!(!p.portal_clear(at - Vec3::splat(0.2), at + Vec3::splat(0.2)));
            assert!(p.portal_clear(at + 2.3 * Vec3::Y, at + Vec3::new(0.2, 2.7, 0.2)));
            assert!(p.portal_clear(at, at + Vec3::new(0.2, 0.012, 0.2)));
        }
    }
    assert!(kinds.into_iter().all(|n| n > 7), "{kinds:?}");
    assert_eq!(attached, [true; 2]);
}

#[test]
fn perimeter_returns_do_not_seal_the_last_bay_of_a_split_floor() {
    for layout in [
        IndoorLayout::Workshop,
        IndoorLayout::Training,
        IndoorLayout::Studio,
    ] {
        let room = IndoorManifest::generate_with_humans(5_240_888, layout, 0.31, 0, 0.).unwrap();
        validate_layout(&room).unwrap();
        let t = room.room_topology();
        assert!(t.regions.len() > 2);
        assert!(t.connected());
        assert!(t.boundary_partitions.is_empty());
        assert!(room.envelope.as_ref().unwrap().footprint.len() > 4);
    }
}

#[test]
fn rig_size_preserves_the_floor_plan_and_a_full_solid_return_cannot_claim_connectivity() {
    let build = |cameras| {
        IndoorManifest::generate_with_humans(1024, IndoorLayout::Coworking, 0.65, cameras, 0.)
            .unwrap()
    };
    let s = build(0);
    let paired = build(2);
    let program = s.program.as_ref().unwrap();
    assert_eq!(paired.program.as_ref(), Some(program));
    assert_eq!(paired.envelope, s.envelope);
    assert_eq!(program.zones.len(), 2);
    let mut blocked = program.clone();
    blocked.shared_aisles.clear();
    let w = &mut blocked.partitions[0];
    assert_eq!(w.access, PartitionAccess::Solid);
    let along = 1 - w.axis;
    w.start = -s.room_size.xz()[along] * 0.5;
    w.end = -w.start;
    w.door_center = 0.;
    assert_eq!(
        blocked.validate(&s).unwrap_err(),
        "workplace has an isolated floor region"
    );
}

#[test]
fn generated_workplaces_preserve_access_and_place_signature_furniture_in_its_activity() {
    let mut open = 0;
    let mut objects = [0; 3];
    for (i, (layout, signature)) in [
        (IndoorLayout::Reception, ObjectKind::ReceptionDesk),
        (IndoorLayout::Workshop, ObjectKind::Workbench),
        (IndoorLayout::Studio, ObjectKind::ArtistEasel),
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 1000..1040 {
            let s = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            let p = s.program.as_ref().unwrap();
            if p.zones.len() < 2 {
                continue;
            }
            validate_layout(&s).unwrap_or_else(|e| panic!("{layout:?} {seed}: {e}"));
            assert!(s.room_topology().connected(), "{layout:?} {seed}");
            for o in s
                .objects
                .iter()
                .filter(|o| !o.neighbor && o.kind == signature)
            {
                assert!(
                    p.zones.iter().any(|z| z.activity == layout
                        && o.position.xz().cmpge(z.min).all()
                        && o.position.xz().cmple(z.max).all()),
                    "{layout:?} {seed} {:?}",
                    o.position
                );
                objects[i] += 1;
            }
            if !p.shared_aisles.is_empty() {
                open += 1;
                let envelope = s.envelope.as_ref().unwrap();
                let structure = envelope.structural_boxes(s.room_size);
                for r in &p.shared_aisles {
                    for at in [
                        r.center(),
                        r.min,
                        r.max,
                        Vec2::new(r.min.x, r.max.y),
                        Vec2::new(r.max.x, r.min.y),
                    ] {
                        assert_eq!(s.floor_height(at), 0., "{layout:?} {seed} {at:?}");
                    }
                    let blocks = |(lo, hi): (Vec3, Vec3)| {
                        lo.y < 2.10
                            && hi.y > 0.035
                            && lo.xz().cmplt(r.max).all()
                            && hi.xz().cmpgt(r.min).all()
                    };
                    assert!(
                        !structure.iter().copied().any(blocks),
                        "{layout:?} {seed}: structure in crossing"
                    );
                    assert!(
                        !s.objects
                            .iter()
                            .filter(|o| o.solid && !o.neighbor)
                            .map(|o| o.bounds())
                            .any(blocks),
                        "{layout:?} {seed}: furniture in crossing"
                    );
                }
                let encoded = serde_json::to_vec(p).unwrap();
                let restored: IndoorProgram = serde_json::from_slice(&encoded).unwrap();
                assert_eq!(restored.shared_aisles, p.shared_aisles);
                assert_eq!(restored.partitions, p.partitions);
                let mut invalid = restored;
                invalid.shared_aisles[0] =
                    Rect::from_center_size(s.room_size.xz(), Vec2::splat(1.2));
                assert!(invalid.validate(&s).is_err());
            } else {
                let json = serde_json::to_value(p).unwrap();
                assert!(json.get("shared_aisles").is_none());
                assert!(serde_json::from_value::<IndoorProgram>(json)
                    .unwrap()
                    .shared_aisles
                    .is_empty());
            }
        }
    }
    assert!(
        open > 0 && objects.into_iter().all(|n| n > 1),
        "{open} {objects:?}"
    );
}
