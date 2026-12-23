use super::*;
mod prior;

#[test]
fn mixed_profile_catalog_covers_every_concrete_room_and_all_aliases() {
    let variants = <IndoorLayout as clap::ValueEnum>::value_variants();
    let concrete: Vec<_> = variants
        .iter()
        .copied()
        .filter(|v| *v != IndoorLayout::Mixed)
        .collect();
    assert_eq!(IndoorLayout::PROFILES.as_slice(), concrete);
    for name in ["mixed", "Mixed", "all", "All", "ALL"] {
        assert_eq!(
            <IndoorLayout as clap::ValueEnum>::from_str(name, true).unwrap(),
            IndoorLayout::Mixed
        );
    }
    for name in ["Mixed", "mixed", "All", "all"] {
        assert_eq!(
            serde_json::from_value::<IndoorLayout>(serde_json::json!(name)).unwrap(),
            IndoorLayout::Mixed
        );
    }
}

#[test]
fn mixed_constructs_every_program_with_default_cameras_and_valid_meshes() {
    let mut covered = std::collections::BTreeSet::new();
    for seed in 0..4096 {
        let selected =
            IndoorLayout::sample_profile(seed, &IndoorLayout::PROFILES, &mut stream(seed, 0));
        if !covered.insert(format!("{selected:?}")) {
            continue;
        }
        let scene = IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 4, 0.25)
            .unwrap_or_else(|e| panic!("seed={seed}, {selected:?}: {e}"));
        assert_eq!(scene.layout, selected);
        assert_eq!(scene.cameras.len(), 4);
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap_or_else(|e| panic!("seed={seed}, {selected:?}: {e}"));
        assert_eq!(
            scene,
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 4, 0.25).unwrap()
        );
        if covered.len() == IndoorLayout::PROFILES.len() {
            break;
        }
    }
    assert_eq!(covered.len(), IndoorLayout::PROFILES.len());
}

#[test]
fn long_curly_hair_keeps_its_wave_extent_outside_worktops() {
    use super::super::{humans, objects};
    // Retain the reported seed and test a fixed cohort: clutter can change
    // which seated humans fit, but must never bypass the hair/worktop gate.
    let mut checked = 0;
    for seed in [199].into_iter().chain(0..64) {
        let scene = IndoorManifest::office_regression_fixture(seed, 0.7, 0, 0.7).unwrap();
        for person in &scene.humans {
            let Some(table) = person
                .chair
                .and_then(|id| scene.objects[id].interaction_target)
                .map(|id| &scene.objects[id])
            else {
                continue;
            };
            let solid = objects::tables::Clearance::new(table);
            let tf =
                table.transform().compute_affine().inverse() * person.transform().compute_affine();
            let mesh = humans::build_human(person);
            if let Some(hair) = mesh.parts.get(&humans::HumanSurface::Hair) {
                for v in &hair.positions {
                    let p = tf.transform_point3(Vec3::from_array(*v));
                    assert!(
                        p.y >= table.size.y - 1e-5 || !solid.hits_capsule(p, p, 0.001),
                        "person {}: hair intersects worktop at {p:?}",
                        person.id
                    );
                }
                checked +=
                    usize::from(person.hairstyle == humans::hair::HairStyle::CurlyLong as u8);
            }
        }
    }
    assert!(checked > 0, "exercise seated long-curly hair in the cohort");
}
use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};

#[test]
fn contact_clothing_clears_table_edges_across_public_programs() {
    use super::super::{envelope::polygon, humans, objects};
    // Keep the reported seed, but do not require the evolving room grammar
    // to select a particular seated person there. Exercise all admitted
    // contacts in a fixed cohort, with an explicit nonempty coverage guard.
    let mut checked = 0;
    // 151 and 162 include split cuffs straddling the edge on supported arms.
    for seed in (0..128).chain([151, 162, 411]) {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 3, 0.7).unwrap();
        for human in &scene.humans {
            let Some(contact) = &human.worktop_contact else {
                continue;
            };
            let table = &scene.objects[contact.table];
            let solid = objects::tables::Clearance::new(table);
            let tf =
                table.transform().compute_affine().inverse() * human.transform().compute_affine();
            for (surface, g) in humans::build_human(human).parts {
                for v in g.positions {
                    let local = Vec3::from_array(v);
                    let p = tf.transform_point3(local);
                    let distance = polygon::edges(&contact.outline)
                        .map(|(a, b)| {
                            let d = b - a;
                            local.xz().distance(
                                a + d
                                    * ((local.xz() - a).dot(d) / d.length_squared()).clamp(0., 1.),
                            )
                        })
                        .fold(f32::INFINITY, f32::min);
                    assert!(p.y >= table.size.y - 1e-5 || !solid.hits_capsule(p, p, 0.0001),
                    "seed={seed} person={} surface={surface:?} local={local:?} table={p:?} inside={} edge_distance={distance} palms={:?} height={} joints={:?}",
                    human.id, contact.contains(local, 0.), contact.palms, contact.height, human.joints);
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

fn pan_enters_table_outline(
    pan: f32,
    mesh: &super::super::objects::Assembly,
    into_table: bevy::math::Affine3A,
    outline: &[Vec2],
) -> bool {
    mesh.parts.values().flat_map(|g| &g.positions).any(|&v| {
        let p = Vec3::from_array(v);
        p.y > pan - 0.05
            && p.y < pan + 0.01
            && super::super::envelope::polygon::contains(
                outline,
                into_table.transform_point3(p).xz(),
                0.,
            )
    })
}

#[test]
#[ignore = "CPU population survey of seated body dimensions at worktops"]
fn measure_occupied_worktop_scale() {
    use super::super::objects;
    let mut statures = [Vec::new(), Vec::new()];
    let mut with_drawn_feet = [0; 2];
    for seed in 0..1024 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 0, 0.7).unwrap();
        for person in room.humans.iter().filter(|h| !h.neighbor) {
            let Some(chair) = person
                .chair
                .and_then(|id| room.objects.get(id))
                .filter(|o| o.kind == ObjectKind::Chair)
            else {
                continue;
            };
            let Some(table) = chair.interaction_target.and_then(|id| room.objects.get(id)) else {
                continue;
            };
            let group = usize::from(pan_enters_table_outline(
                objects::chairs::seat_surface_height(chair, room.generator_version),
                &objects::build_object(chair),
                table.transform().compute_affine().inverse() * chair.transform().compute_affine(),
                &objects::tables::outline(table),
            ));
            statures[group].push(person.stature);
            with_drawn_feet[group] += usize::from(
                person
                    .pose_program
                    .as_ref()
                    .is_some_and(|p| p.seated_ankle_setback_m.is_some()),
            );
        }
    }
    for (group, heights) in statures.iter_mut().enumerate() {
        heights.sort_unstable_by(f32::total_cmp);
        let n = heights.len();
        assert!(n > 0);
        println!("inserted={group} occupants={n} stature_p05_m={:.3} stature_p50_m={:.3} stature_p95_m={:.3} drawn_feet={}", heights[n / 20], heights[n / 2], heights[n * 19 / 20], with_drawn_feet[group]);
    }
}

#[test]
fn tucked_seating_and_surface_programs_cover_occupied_and_empty_cases() {
    use super::super::{envelope::polygon, humans, objects};
    let mut total = 0;
    let mut at_worktops = 0;
    let mut seated_total = 0;
    let mut tucked = 0;
    let mut occupied = 0;
    let mut occupied_with_drawn_feet = 0;
    let mut drawn_feet_total = 0;
    let mut empty = 0;
    let mut occupied_poses = std::collections::BTreeMap::new();
    let mut hands_over_table = 0;
    let mut contact_people = 0;
    let mut contact_palms = 0;
    let mut max_compression = 0.0_f32;
    let mut max_skin_compression = 0.0_f32;
    let mut contact_errors = Vec::new();
    let mut supports = std::collections::BTreeSet::new();
    let mut notebook_cells = std::collections::BTreeSet::new();
    // The expanded construction catalog admits fewer occupied tucked seats
    // per room. Keep the minimum case counts and all physical assertions;
    // broaden the consecutive cohort instead of selecting favorable seeds.
    for seed in 0..1024 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 3, 0.7).unwrap();
        validate_layout(&scene).unwrap();
        let replay =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 3, 0.7).unwrap();
        assert_eq!(scene, replay);
        for human in scene.humans.iter().filter(|h| h.worktop_contact.is_some()) {
            let contact = human.worktop_contact.as_ref().unwrap();
            let mesh = humans::build_human(human);
            let replay: humans::IndoorHuman =
                serde_json::from_str(&serde_json::to_string(human).unwrap()).unwrap();
            assert_eq!(*human, replay);
            assert!(
                humans::standing_at(human, human.position, human.yaw, human.neighbor)
                    .worktop_contact
                    .is_none()
            );
            for base in [5, 9] {
                let [upper, forearm] = human.arm_lengths();
                assert!(
                    (mesh.local_joints[base].distance(mesh.local_joints[base + 1]) - upper).abs()
                        < 1e-5
                );
                assert!(
                    (mesh.local_joints[base + 1].distance(mesh.local_joints[base + 2]) - forearm)
                        .abs()
                        < 1e-5
                );
            }
            assert_eq!(
                mesh.contacts.len(),
                contact.palms.iter().filter(|&&v| v).count()
            );
            contact_people += 1;
            contact_palms += mesh.contacts.len();
            for report in &mesh.contacts {
                max_compression = max_compression.max(report.cloth_compression_metres);
                max_skin_compression = max_skin_compression.max(report.skin_compression_metres);
                if !(report.palm_gap_metres >= -1e-5
                    && report.palm_gap_metres < 0.003
                    && report.minimum_gap_metres >= -1e-5
                    && report.minimum_gap_metres < 0.003
                    && report.contact_vertices > 0
                    && report.cloth_compression_metres <= 0.025
                    && report.skin_compression_metres <= 0.006)
                {
                    contact_errors
                        .push(format!("seed={seed} human={} contact={report:?}", human.id));
                }
            }
            let table = &scene.objects[contact.table];
            let solid = objects::tables::Clearance::new(table);
            let tf =
                table.transform().compute_affine().inverse() * human.transform().compute_affine();
            for (surface, geometry) in &mesh.parts {
                for v in &geometry.positions {
                    let p = tf.transform_point3(Vec3::from_array(*v));
                    assert!(
                        p.y >= table.size.y - 1e-5 || !solid.hits_capsule(p, p, 0.0001),
                        "contact mesh clips seed={seed} human={} surface={surface:?} p={p}",
                        human.id
                    );
                }
            }
        }
        seated_total += scene
            .humans
            .iter()
            .filter(|h| h.chair.is_some() && !h.neighbor)
            .count();
        drawn_feet_total += scene
            .humans
            .iter()
            .filter(|h| {
                h.pose_program
                    .as_ref()
                    .is_some_and(|p| p.seated_ankle_setback_m.is_some())
            })
            .count();
        for chair in scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::Chair)
        {
            let Some(table) = chair
                .interaction_target
                .and_then(|id| scene.objects.get(id))
            else {
                continue;
            };
            total += 1;
            // Match settle_seating. Low coffee tables need space for feet,
            // so a larger lounge must not dilute the worktop insertion rate.
            // Keep checking the actual chair mesh for *every* linked seat.
            let worktop = matches!(table.kind, ObjectKind::Table | ObjectKind::Desk);
            at_worktops += usize::from(worktop);
            let outline = objects::tables::outline(table);
            let inverse = table.transform().compute_affine().inverse();
            let tf = inverse * chair.transform().compute_affine();
            let mesh = objects::build_object(chair);
            let pan = objects::chairs::seat_surface_height(chair, scene.generator_version);
            if !pan_enters_table_outline(pan, &mesh, tf, &outline) {
                continue;
            }
            assert!(
                worktop,
                "chair {} tucked into a low table in {seed}",
                chair.id
            );
            tucked += 1;
            supports.insert(objects::tables::parameters(table).support);
            let solid = objects::tables::Clearance::new(table);
            for v in mesh.parts.values().flat_map(|g| &g.positions) {
                let p = tf.transform_point3(Vec3::from_array(*v));
                assert!(
                    !solid.hits_capsule(p, p, 0.001),
                    "chair mesh clipping seed={seed} chair={}",
                    chair.id
                );
            }
            if let Some(person) = scene.humans.iter().find(|h| h.chair == Some(chair.id)) {
                occupied_with_drawn_feet += usize::from(
                    person
                        .pose_program
                        .as_ref()
                        .is_some_and(|p| p.seated_ankle_setback_m.is_some()),
                );
                occupied += 1;
                *occupied_poses
                    .entry(format!("{:?}", person.pose))
                    .or_insert(0) += 1;
                let tf = inverse * person.transform().compute_affine();
                let mesh = humans::build_human(person);
                if [8, 12].into_iter().any(|i| {
                    let p = tf.transform_point3(mesh.local_joints[i]);
                    p.y > table.size.y + 0.02 && polygon::contains(&outline, p.xz(), 0.005)
                }) {
                    hands_over_table += 1;
                }
                for (surface, geometry) in &mesh.parts {
                    for v in &geometry.positions {
                        let p = tf.transform_point3(Vec3::from_array(*v));
                        assert!(
                            p.y >= table.size.y - 1e-5 || !solid.hits_capsule(p, p, if person.worktop_contact.is_some() { 0.0001 } else { 0.001 }),
                            "human mesh clipping seed={seed} person={} table={} surface={surface:?} p={p}",
                            person.id,
                            table.id
                        );
                    }
                }
            } else {
                empty += 1;
            }
        }
        for o in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Notebook)
        {
            let Some(s) = o.support.map(|id| &scene.objects[id]) else {
                continue;
            };
            let p = s
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(o.position)
                / s.size;
            notebook_cells.insert(((p.x * 10.).floor() as i32, (p.z * 10.).floor() as i32));
        }
    }
    println!("seating_coverage total={total} worktops={at_worktops} seated_total={seated_total} tucked={tucked} occupied={occupied} empty={empty} support_families={} notebook_cells={}",supports.len(),notebook_cells.len());
    println!("tucked occupied poses={occupied_poses:?}");
    println!("tucked occupied with hands over table={hands_over_table}");
    println!("clear feet-back postures={drawn_feet_total}, including {occupied_with_drawn_feet} tucked occupants");
    println!("supported people={contact_people} palms={contact_palms} max_cloth_compression={max_compression}");
    println!("max_skin_compression={max_skin_compression}");
    assert!(contact_errors.is_empty(), "{}", contact_errors.join("\n"));
    assert!(contact_people >= 8 && contact_palms > contact_people);
    assert!(tucked > at_worktops / 8 && occupied >= 32 && empty >= 128);
    assert!(drawn_feet_total > 0);
    assert!(
        hands_over_table * 8 >= occupied && occupied_poses.len() == 3,
        "tucked seats lost their working/listening/talking mixture: {hands_over_table}/{occupied} tabletop reaches"
    );
    assert!(supports.len() >= 5 && notebook_cells.len() >= 30);
}

#[test]
fn validation_outline_cache_preserves_admission_for_rotated_props_across_supports() {
    let mut reused = 0;
    let mut outcomes = [0; 2];
    for seed in 0..6 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.8, 0, 0.)
                .unwrap();
        let mut cache = std::collections::HashMap::new();
        let mut children = 0;
        for prop in &scene.objects {
            let Some(parent) = prop.support.and_then(|id| scene.objects.get(id)) else {
                continue;
            };
            if !parent.kind.has_table_outline()
                || scene.support_plane(prop) != Some(SupportPlane::Top)
            {
                continue;
            }
            children += 1;
            for fraction in [0., 0.35, 0.68] {
                let mut candidate = prop.clone();
                candidate.yaw += fraction * 1.7;
                candidate.position +=
                    parent.transform().rotation * Vec3::X * (fraction * parent.size.x);
                let accepted = scene.prop_clear(&candidate, parent, 0.004);
                assert_eq!(
                    scene.prop_clear_cached(&candidate, parent, 0.004, Some(&mut cache)),
                    accepted
                );
                outcomes[usize::from(accepted)] += 1;
            }
        }
        reused += children - cache.len();
    }
    assert!(reused > 0 && outcomes.iter().all(|&n| n > 0));
}

#[test]
fn reported_sunken_room_props_remain_on_their_supports() {
    for seed in [47_586_113, 47_359_576, 47_062_729] {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 4, 0.25).unwrap();
        for prop in scene.objects.iter().filter(|o| o.support.is_some()) {
            let support = &scene.objects[prop.support.unwrap()];
            if prop.kind == ObjectKind::Cable {
                // Connected leads can hang between ports above a tabletop.
                // Their exact graph and swept jacket, rather than their AABB's
                // root height, define support without penetrating the surface.
                assert!(super::equipment::cable_route_clear(&scene, prop));
                let target = &scene.objects[prop.cable_target.unwrap()];
                if !matches!(
                    target.kind,
                    ObjectKind::WallOutlet | ObjectKind::FloorOutlet
                ) {
                    assert!(prop.bounds().0.y >= support.position.y + support.size.y - 0.001);
                }
                continue;
            }
            let height = match scene.support_plane(prop).unwrap() {
                SupportPlane::Seat => {
                    super::super::objects::chairs::SeatBearing::for_chair(
                        support,
                        scene.generator_version,
                    )
                    .unwrap()
                    .height
                }
                SupportPlane::Top => support.size.y,
                SupportPlane::Vise => {
                    super::super::objects::public::workbench::Bench::clamped_bottom(support)
                }
                SupportPlane::Worktop => {
                    super::super::objects::public::reception::Counter::sample(support).worktop_m
                }
                SupportPlane::LowerShelf => {
                    super::super::objects::tables::parameters(support)
                        .lounge_shelf(support, scene.generator_version)
                        .unwrap()
                        .top_y_m
                }
            };
            assert!(
                (prop.position.y - support.position.y - height).abs() < 1e-5,
                "seed {seed}: {:?} {} at {} on {:?} {} at {} + {}",
                prop.kind,
                prop.id,
                prop.position.y,
                support.kind,
                support.id,
                support.position.y,
                height
            );
        }
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap();
    }
}

#[test]
fn supported_props_keep_exact_heights_across_world_zero() {
    let mut scene =
        IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.program = None; // Exercise placement without probabilistic clutter thinning.
    let mut support = scene.objects[0].clone();
    support.id = 0;
    support.kind = ObjectKind::Cabinet;
    support.size = Vec3::new(1., 0.42, 1.);
    support.yaw = 0.7;
    support.support = None;
    support.neighbor = false;
    support.interaction_target = None;
    for top in [
        -0.001, -0.0001, -0.00005, 0., 0.00005, 0.0001, 0.001, 0.42, 1.5,
    ] {
        support.position = Vec3::new(0., top - support.size.y, 0.);
        scene.envelope.as_mut().unwrap().floor_patches = vec![super::super::envelope::FloorPatch {
            min: Vec2::splat(-2.),
            max: Vec2::splat(2.),
            height: support.position.y,
        }];
        scene.objects = vec![support.clone()];
        let offset = Vec3::new(0.1, 0., -0.1);
        scene.prop(
            &support,
            ObjectKind::Mug,
            offset,
            Vec3::new(0.12, 0.1, 0.09),
            0.2,
            &mut stream(0, 99),
        );
        assert_eq!(scene.objects.len(), 2, "top={top}: prop must be retained");
        let prop = &scene.objects[1];
        let expected = support
            .transform()
            .transform_point(offset + Vec3::Y * support.size.y);
        assert_eq!(
            prop.position, expected,
            "top={top}: support contact must be exact"
        );
        assert_eq!(prop.support, Some(support.id));
    }
}

#[test]
fn reported_sunken_room_seeds_cover_density_and_activity_variants() {
    for seed in [47_586_113, 47_359_576, 47_062_729] {
        for layout in IndoorLayout::PROFILES {
            for density in [0.15, 0.65, 1.] {
                let scene =
                    IndoorManifest::generate_with_humans(seed, layout, density, 3, 0.25).unwrap();
                validate_layout(&scene).unwrap();
                validate_geometry(&scene).unwrap_or_else(|e| {
                    panic!("seed={seed},layout={layout:?},density={density}: {e}")
                });
            }
        }
    }
}

#[test]
fn reported_57m_room_seeds_cover_density_and_activity_variants() {
    for seed in [57_541_088, 57_491_588] {
        for layout in IndoorLayout::PROFILES {
            for density in [0.15, 0.65, 1.] {
                let scene = IndoorManifest::generate_with_humans(seed, layout, density, 3, 0.25)
                    .unwrap_or_else(|e| {
                        panic!("seed={seed},layout={layout:?},density={density}: {e}")
                    });
                validate_layout(&scene).unwrap();
                validate_geometry(&scene).unwrap_or_else(|e| {
                    panic!("seed={seed},layout={layout:?},density={density}: {e}")
                });
            }
        }
    }
}
