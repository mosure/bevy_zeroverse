use super::*;
use crate::scene::procedural_indoor::{
    objects::{audit, build_object_at_version},
    validation,
};
use std::collections::BTreeSet;

mod hardware;
#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn handwritten_reminders_vary_the_message_on_identically_sized_office_slips() {
    let month = artwork::Month {
        year: 2029,
        number: 12,
    };
    let mut distinct = BTreeSet::new();
    for seed in 0..512 {
        let sample = || copy::reminder(IndoorLayout::OpenOffice, month, &mut stream(seed, 19));
        let message = sample();
        assert_eq!(message, sample());
        assert!(!message.0.is_empty() && !message.1.is_empty());
        distinct.insert(message);
    }
    eprintln!("handwritten copy unique={} samples=512", distinct.len());
    assert!(distinct.len() >= 170);
}

#[test]
fn calendars_follow_gregorian_months_and_small_slips_do_not_get_dense_grids() {
    for (year, number, days, sunday_column) in [
        (1900, 2, 28, 4),
        (2000, 1, 31, 6),
        (2000, 2, 29, 2),
        (2024, 2, 29, 4),
        (2024, 9, 30, 0),
        (2026, 11, 30, 0),
    ] {
        let month = artwork::Month { year, number };
        assert_eq!(month.days(), days);
        assert_eq!(month.first_column(false), sunday_column);
        assert_eq!(month.first_column(true), (sunday_column + 6) % 7);
    }
    let mut forms = BTreeSet::new();
    let mut dates = BTreeSet::new();
    for seed in 0..200 {
        let mut n = Pinup {
            center: Vec2::ZERO,
            yaw: 0.,
            size: Vec2::new(0.14, 0.09),
            seed,
        };
        assert!(matches!(
            Posting::for_sheet(&n),
            Posting::Reminder | Posting::Announcement
        ));
        n.size = Vec2::new(0.20, 0.29);
        forms.insert(Posting::for_sheet(&n));
        let m = artwork::Month::for_room(seed);
        dates.insert((m.year, m.number));
    }
    assert_eq!(forms.len(), 5);
    assert!(dates.len() > 100);
}

#[test]
fn printed_noticeboards_preserve_sheet_placement_pins_and_bounds_with_four_print_triangles_each() {
    let mut triangles = [0usize; 2];
    let mut sheets = 0;
    let mut empty = 0;
    let mut counts = BTreeMap::new();
    for seed in 0..160 {
        let mut o = audit::fixture(ObjectKind::NoticeBoard, seed);
        o.size = Vec3::new(
            0.60 + 0.015 * (seed % 100) as f32,
            0.54 + 0.008 * (seed % 60) as f32,
            0.05,
        );
        let notes = pinups::placements_at(&o, &equipment::parameters_at(&o, VERSION), VERSION);
        let p = equipment::parameters_at(&o, VERSION - 1);
        let old_notes = pinups::placements_at(&o, &p, VERSION - 1);
        assert_eq!(
            serde_json::to_value(&old_notes).unwrap(),
            serde_json::to_value(&notes).unwrap()
        );
        let old = build_object_at_version(&o, None, VERSION - 1);
        let new = build_object_at_version(&o, None, VERSION);
        triangles[0] += audit::check(&o, &old).unwrap().triangles;
        triangles[1] += audit::check(&o, &new).unwrap().triangles;
        assert_eq!(old.bounds(), new.bounds());
        assert!(!old.parts.keys().any(|(s, _)| *s == Surface::PrintedPaper));
        let mut charts = 0;
        for ((surface, label), g) in &new.parts {
            if *surface == Surface::PrintedPaper {
                assert!(label.starts_with("paper#") && label.ends_with("#uv_local"));
                let id = super::super::super::finish_slot(*surface, label).unwrap();
                let page = id - slot(&o, 0);
                let batch = &notes[page * TILES..notes.len().min((page + 1) * TILES)];
                assert_eq!(g.positions.len(), batch.len() * 8);
                assert_eq!(g.indices.len(), batch.len() * 12);
                for (i, uvs) in g.uvs.as_chunks::<8>().0.iter().enumerate() {
                    let min = Vec2::from(uv(i, Vec2::ZERO));
                    let max = Vec2::from(uv(i, Vec2::ONE));
                    assert!(uvs.iter().all(|&q| {
                        let v = Vec2::from(q);
                        v.cmpge(min).all() && v.cmple(max).all()
                    }));
                    assert_eq!(
                        [uvs[0], uvs[1], uvs[6], uvs[7]],
                        [
                            [min.x, max.y],
                            [max.x, max.y],
                            [max.x, min.y],
                            [min.x, min.y]
                        ]
                    );
                }
                charts += 1;
            } else if matches!(
                surface,
                Surface::Metal
                    | Surface::Plastic
                    | Surface::Chrome
                    | Surface::FabricAlt
                    | Surface::WoodEdge
            ) {
                let prior = &old.parts[&(*surface, label.clone())];
                assert_eq!(g.positions, prior.positions);
                assert_eq!(g.indices, prior.indices);
            }
        }
        assert_eq!(charts, notes.len().div_ceil(TILES));
        for n in &notes {
            *counts.entry(Posting::for_sheet(n)).or_insert(0) += 1;
        }
        empty += usize::from(notes.is_empty());
        sheets += notes.len();
    }
    assert!(empty > 4 && sheets > 500 && counts.len() == 5 && triangles[1] < triangles[0]);
    eprintln!("posted mesh boards=160 blank={empty} sheets={sheets} triangles_before_after={triangles:?} forms={counts:?}");
}

#[test]
fn full_boards_mix_independent_topics_and_keep_the_original_per_sheet_draws_on_replay() {
    let mut distinct = BTreeSet::new();
    for &layout in IndoorLayout::PROFILES.iter() {
        for seed in [4, 890, 1198] {
            let draw = || {
                let mut next = copy::topics(layout, stream(seed, 15));
                (0..pinups::MAX_POSTINGS)
                    .map(|_| next())
                    .collect::<Vec<_>>()
            };
            let all = draw();
            assert_eq!(all, draw());
            let pairs: BTreeSet<_> = all.iter().copied().collect();
            assert_eq!(pairs.len(), pinups::MAX_POSTINGS);
            let subjects: BTreeSet<_> = all.iter().map(|(_, title)| title).collect();
            assert_eq!(subjects.len(), pinups::MAX_POSTINGS);
            distinct.extend(pairs);
        }
    }
    assert!(distinct.len() >= 58, "{distinct:?}");
    let old: BTreeSet<_> = (0..1024)
        .map(|s| copy::legacy_topic(IndoorLayout::Classroom, &mut stream(s, 78)))
        .collect();
    assert_eq!(old.len(), 12);
    assert!(old.contains(&("BOOK CLUB", "READING HOUR")));
    assert!(old.contains(&("MEET UP", "LUNCH CLUB")));
    assert!(!old.contains(&("CAMPUS NEWS", "PHOTO CONTEST")));
}

#[test]
fn task_columns_share_a_project_while_replay_and_loose_slips_keep_freeform_copy() {
    let mut scene =
        IndoorManifest::generate_with_humans(42, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    let mut status = [0; 2];
    let mut agenda = BTreeSet::new();
    let mut colors = BTreeSet::new();
    let mut projects = 0;
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::NoticeBoard, seed);
        o.size = Vec3::new(1.72, 1.14, 0.05);
        scene.generator_version = pinups::ARRANGEMENT_VERSION;
        let p = equipment::parameters_at(&o, scene.generator_version);
        let count = p.note_count;
        let notes = pinups::placements_at(&o, &p, scene.generator_version);
        let style = pinups::Arrangement::for_board(&o, count, scene.generator_version);
        let print = editions(&scene, &o, count, &notes);
        assert_eq!(print, editions(&scene, &o, count, &notes));
        let mut used = BTreeSet::new();
        for item in print {
            if let Some(task) = item.task {
                assert_eq!(style, pinups::Arrangement::TaskGroups);
                assert_eq!(item.kind, Posting::Reminder);
                assert!(item.topic.is_none());
                assert!(used.insert(task.action));
                agenda.insert(task.action);
                colors.insert(task.color);
                status[usize::from(task.done)] += 1;
            }
        }
        projects += usize::from(!used.is_empty());
        scene.generator_version -= 1;
        for (item, note) in editions(&scene, &o, count, &notes).iter().zip(&notes) {
            assert_eq!(item.kind, Posting::for_sheet(note));
            assert!(item.topic.is_none() && item.task.is_none());
        }
    }
    eprintln!("project boards={projects} tasks by state={status:?}");
    assert!(projects > 32 && status.into_iter().all(|n| n >= 50));
    assert_eq!((colors.len(), agenda.len()), (6, 24));
}

#[test]
fn print_atlases_isolate_sheets_filter_ink_and_only_allocate_demanded_pages() {
    let mut scene =
        IndoorManifest::generate_with_humans(42, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    // The second page must depend on the first even when the first
    // texture isn't requested. Find two raw month draws across that cut.
    let mut board = (0..1024)
        .map(|seed| {
            let mut o = audit::fixture(ObjectKind::NoticeBoard, seed);
            o.size = Vec3::new(1.72, 1.14, 0.05);
            o
        })
        .find(|o| {
            let notes = pinups::placements(o);
            let plans = Posting::for_board(&notes, pinups::ARRANGEMENT_VERSION - 1);
            plans.len() >= 6
                && plans[..TILES].contains(&Posting::MonthPlanner)
                && plans[TILES..plans.len().min(TILES * 2)].contains(&Posting::MonthPlanner)
        })
        .unwrap();
    board.id = 0;
    let notes = pinups::placements(&board);
    let mut other = board.clone();
    other.id = 1;
    other.seed += 202;
    assert_ne!(slot(&board, 1), slot(&other, 0));
    scene.objects = vec![board.clone(), other];
    let mut sel = MaterialSelection {
        surfaces: Default::default(),
        direct_surfaces: Default::default(),
        finishes: Default::default(),
    };
    let bake = |scene: &IndoorManifest, sel: Option<&MaterialSelection>| {
        let mut images = Assets::default();
        let mut mats = Assets::default();
        let mut variants = BTreeMap::new();
        install(scene, &mut images, &mut mats, sel, &mut variants);
        assert_eq!((images.len(), mats.len()), (variants.len(), variants.len()));
        (images, mats, variants)
    };
    assert!(bake(&scene, Some(&sel)).2.is_empty());
    let wanted = (Surface::PrintedPaper, slot(&board, 1));
    sel.finishes.insert(wanted);
    let (images, mats, variants) = bake(&scene, Some(&sel));
    assert_eq!(variants.len(), 1);
    let mat = mats.get(&variants[&wanted]).unwrap();
    assert_eq!(mat.alpha_mode, AlphaMode::Opaque);
    let img = images
        .get(mat.base_color_texture.as_ref().unwrap())
        .unwrap();
    assert_eq!(img.texture_descriptor.mip_level_count, 9);
    assert_eq!(img.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
    let bytes = img.data.as_ref().unwrap();
    let forms = Posting::for_board(&notes, scene.generator_version);
    assert!(forms[..TILES].contains(&Posting::MonthPlanner));
    assert!(!forms[TILES..].contains(&Posting::MonthPlanner));
    let count = equipment::parameters(&board).note_count;
    let edition = editions(&scene, &board, count, &notes);
    assert_eq!(edition, editions(&scene, &board, count, &notes));
    let assigned: Vec<_> = edition.iter().filter_map(|job| job.topic).collect();
    assert_eq!(
        assigned.len(),
        assigned.iter().collect::<BTreeSet<_>>().len()
    );
    assert!(edition[TILES..].iter().any(|job| job.topic.is_some()));
    let (all_images, all_mats, all_variants) = bake(&scene, None);
    let all_mat = all_mats.get(&all_variants[&wanted]).unwrap();
    let full = all_images
        .get(all_mat.base_color_texture.as_ref().unwrap())
        .unwrap();
    assert_eq!(bytes, full.data.as_ref().unwrap());
    let page = 4..notes.len().min(8);
    assert_eq!(
        bytes,
        atlas(&scene, &notes[page.clone()], &edition[page.clone()])
            .data
            .as_ref()
            .unwrap()
    );
    assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
    let mut changed = notes[4..notes.len().min(8)].to_vec();
    let mut other_note = changed[0].clone();
    other_note.seed ^= 43876;
    changed[0] = other_note;
    let edited = atlas(&scene, &changed, &edition[page]).data.unwrap();
    let mut differences = 0;
    for y in 0..256 {
        for x in 0..256 {
            let i = (y * 256 + x) * 4;
            if bytes[i..i + 4] != edited[i..i + 4] {
                differences += 1;
                assert!(x < 128 && y < 128, "ink bled across tile");
            }
        }
    }
    assert!(differences > 150);
    scene.generator_version = VERSION - 1;
    assert!(bake(&scene, None).2.is_empty());
    scene.generator_version = VERSION;
    scene.objects.clear();
    assert!(bake(&scene, None).2.is_empty());
}

#[test]
fn installed_notices_in_work_and_teaching_rooms_pass_layout_and_geometry_validation() {
    let mut boards = 0;
    let mut posted = 0;
    let mut with_notes = [0; 2];
    for (i, layout) in [IndoorLayout::OpenOffice, IndoorLayout::Classroom]
        .into_iter()
        .enumerate()
    {
        for seed in 18000..18048 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.18).unwrap();
            validation::validate_layout(&scene)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            for board in scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::NoticeBoard && !o.neighbor)
            {
                boards += 1;
                let sheets = pinups::placements(board).len();
                posted += sheets;
                if sheets > 0 {
                    if with_notes[i] == 0 {
                        let geometry = validation::validate_geometry(&scene)
                            .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
                        eprintln!(
                            "complete posted room {layout:?} seed={seed} vertices={}",
                            geometry.vertices
                        );
                    }
                    with_notes[i] += 1;
                }
            }
        }
    }
    assert!(with_notes.iter().all(|&n| n > 0));
    eprintln!(
        "installed rooms=96 boards={boards} sheets={posted} occupied_by_layout={with_notes:?}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "matched complete furnished-room CPU preparation with and without printed sheets"]
fn measure_furnished_noticeboard_preparation() {
    measure_versions([VERSION - 1, VERSION]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "matched furnished rooms before and after coordinated postings"]
fn measure_furnished_board_layout_and_printing() {
    measure_versions([pinups::ARRANGEMENT_VERSION - 1, pinups::PIN_STRIP_VERSION]);
}

#[cfg(not(target_arch = "wasm32"))]
fn measure_versions(versions: [u32; 2]) {
    use crate::scene::procedural_indoor::preparation::{PreparedIndoor, StagedAssets};
    use std::{hint::black_box, time::Instant};
    crate::headless::setup_globals(None);
    let rooms: Vec<_> = (18000..18384)
        .filter_map(|seed| {
            let layout = if seed % 2 == 0 {
                IndoorLayout::OpenOffice
            } else {
                IndoorLayout::Classroom
            };
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            room.objects
                .iter()
                .any(|o| o.kind == ObjectKind::NoticeBoard && pinups::placements(o).len() >= 3)
                .then_some(room)
        })
        .take(6)
        .collect();
    assert_eq!(rooms.len(), 6);
    let mut times = [Vec::new(), Vec::new()];
    for pair in 0..5 {
        for arm in [pair % 2, 1 - pair % 2] {
            let t = Instant::now();
            for room in &rooms {
                let mut room = room.clone();
                room.generator_version = versions[arm];
                let images = Assets::<Image>::default();
                let mats = Assets::<StandardMaterial>::default();
                let meshes = Assets::<Mesh>::default();
                black_box(
                    bevy::tasks::block_on(PreparedIndoor::build_with_materials(
                        room,
                        default(),
                        default(),
                        vec![],
                        StagedAssets::new(&images),
                        StagedAssets::new(&mats),
                        StagedAssets::new(&meshes),
                        true,
                    ))
                    .unwrap(),
                );
            }
            if pair > 0 {
                times[arm].push(t.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    eprintln!(
        "six furnished rooms old_ms={:?} new_ms={:?}",
        times[0], times[1]
    );
}
