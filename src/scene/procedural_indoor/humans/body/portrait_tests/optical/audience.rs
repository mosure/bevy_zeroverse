//! Check the clothes seen through both cameras in a crowded room.
use super::*;
use crate::scene::procedural_indoor::{
    humans::{body::build_for_scene, IndoorHumanSurface},
    layout::{segment_hits_box, IndoorManifest, IndoorObject},
    motion::capture_tests::save_color_gallery,
};
use std::collections::BTreeSet;

fn seats(room: &IndoorManifest) -> impl Iterator<Item = &IndoorHuman> {
    room.humans
        .iter()
        .filter(|h| !h.neighbor && h.pose.seated())
}

fn front_row_views(room: &IndoorManifest) -> [(Vec3, Vec3); 2] {
    let heads: Vec<_> = seats(room)
        .map(|h| h.transform().transform_point(h.joints[4]))
        .collect();
    let target = heads.iter().sum::<Vec3>() / heads.len() as f32 - Vec3::Y * 0.18;
    let mut obstacles = room.camera_obstacles();
    obstacles.extend(room.objects.iter().flat_map(IndoorObject::obstacle_bounds));
    // A divider can leave the class in the frustum while hiding most of the
    // students. Pick the clearest of a few viewpoints on each side of the aisle.
    [(-1., 2.15), (1., 1.65)].map(|(side, height)| {
        let eye = [0.08, 0.17, 0.27, 0.34]
            .into_iter()
            .flat_map(|x| {
                [0.31, 0.37, 0.43].map(move |z| {
                    let p = room.room_size * Vec3::new(side * x, 0., -z);
                    p.with_y(room.floor_height(p.xz()) + height)
                })
            })
            .filter(|&p| room.camera_clear(p) && room.camera_view_clear(p, target))
            .max_by_key(|&p| {
                heads
                    .iter()
                    .filter(|&&head| {
                        obstacles
                            .iter()
                            .all(|&(lo, hi)| !segment_hits_box(p, head, lo, hi))
                    })
                    .count()
            })
            .expect("a clear view from each side of the aisle");
        (eye, target)
    })
}

fn upper(part: HumanSurface) -> bool {
    matches!(part, HumanSurface::Top | HumanSurface::Shirt)
}

// Change just the upper garments on a second exposure. A valid skeleton
// and person mask alone cannot detect a missing or transparent RGB garment.
fn mark_garments(world: &mut World) {
    let handles: BTreeSet<_> = world
        .query::<(&IndoorHumanSurface, &MeshMaterial3d<StandardMaterial>)>()
        .iter(world)
        .filter(|(part, _)| upper(part.0))
        .map(|(_, material)| material.0.id())
        .collect();
    assert!(handles.len() > 8);
    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
    for handle in handles {
        let mut shirt = materials.get_mut(handle).unwrap();
        assert_eq!(shirt.alpha_mode, AlphaMode::Opaque);
        shirt.base_color_texture = None;
        shirt.base_color = Color::srgb(0., 1., 0.);
        shirt.unlit = true;
    }
}

#[test]
#[ignore = "native two-view crowd capture and garment colour control"]
fn upper_garments_are_visible_on_the_same_students_in_both_views() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::CoVisibility,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        indoor_layout: IndoorLayout::LectureHall,
        indoor_seed: Some(86),
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_human_density: 1.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        width: 640.,
        height: 384.,
        rotation_augmentation: false,
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        playback_steps: 1,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    assert!(seats(&room).count() > 16);
    let shots = front_row_views(&room);
    aim(&mut app, &shots, 52.);
    let sample = capture(&mut app, vec![], modes.clone());
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_CLASS_PNG");
    mark_garments(app.world_mut());
    let marked = capture(&mut app, vec![], modes);
    save_color_gallery(&marked, 2, &[0], "ZEROVERSE_CLASS_CONTROL_PNG");
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let mut seen: [BTreeSet<_>; 2] = default();
    for (camera, visible) in seen.iter_mut().enumerate() {
        let view = &sample.views[camera];
        let control = &marked.views[camera];
        assert_eq!(view.world_from_view, control.world_from_view);
        assert_eq!(view.calibration, control.calibration);
        assert!(
            view.depth == control.depth
                && view.semantic == control.semantic
                && view.co_visibility == control.co_visibility
        );
        let depth = rgba(&view.depth);
        let labels = rgba(&view.semantic);
        let visibility = rgba(&view.co_visibility);
        let original = rgba(&view.color);
        let green = rgba(&control.color);
        let (mut samples, mut shared, mut responses) = (0, 0, 0);
        for wearer in seats(&room) {
            let mesh = build_for_scene(&room, wearer);
            let mut expected = vec![f32::INFINITY; depth.len()];
            for (&part, g) in &mesh.parts {
                if upper(part) {
                    for (d, z) in expected
                        .iter_mut()
                        .zip(raster::surface_depth(g, wearer, view, 1))
                    {
                        *d = d.min(z);
                    }
                }
            }
            let (mut exposed, mut aligned, mut dyed) = (0, 0, 0);
            for (k, z) in expected.into_iter().enumerate() {
                // Discard only demonstrably nearer desk, sleeve, hair or body.
                if !z.is_finite() || (depth[k][0] > 0. && depth[k][0] < z - 0.001) {
                    continue;
                }
                exposed += 1;
                if labels[k] != person || (depth[k][0] - z).abs() > 0.001 {
                    continue;
                }
                aligned += 1;
                shared += usize::from(visibility[k][0] as u32 & (1 << (1 - camera)) != 0);
                dyed += usize::from(
                    green[k][1] > original[k][1] + 0.02 && green[k][1] > green[k][0] + 0.04,
                );
            }
            samples += exposed;
            responses += dyed;
            if exposed >= 32 {
                eprintln!(
                    "SHIRT camera={camera} actor={} exposed={exposed} aligned={aligned} dyed={dyed}",
                    wearer.id
                );
                assert!(
                    aligned * 100 >= exposed * 97 && dyed * 10 >= exposed * 7,
                    "camera {camera} student {} has {aligned} depth matches and {dyed} \
                     colour responses for {exposed} visible garment probes",
                    wearer.id
                );
                visible.insert(wearer.id);
            }
        }
        eprintln!(
            "CROWD camera={camera} eye={:?} people={} samples={samples} \
             shared={shared} responses={responses}",
            shots[camera].0,
            visible.len()
        );
        assert!(samples > 4000 && shared > 1000);
    }
    let overlap = seen[0].intersection(&seen[1]).count();
    eprintln!("CROWD common={overlap}");
    // The fixture has 18 students visible from both sides. Leave a margin
    // for silhouettes near a desk edge, but require a genuinely crowded view.
    assert!(
        overlap >= 15,
        "only {overlap} students visible in both views"
    );
}

#[test]
#[ignore = "paired native lecture hall render and independent page depth"]
fn seated_reader_and_page_keep_both_views() {
    reader_at(
        IndoorLayout::LectureHall,
        9,
        Some(103),
        "ZEROVERSE_READER_PNG",
    );
}

#[test]
#[ignore = "paired native classroom render and independent open leaf depth"]
fn angled_reader_and_book_keep_both_views() {
    reader_at(
        IndoorLayout::Classroom,
        130,
        Some(46),
        "ZEROVERSE_GROUP_PNG",
    );
}

#[test]
#[ignore = "native classroom reader with two armrests and a reading surface"]
fn seated_reader_between_armrests() {
    reader_at(IndoorLayout::Classroom, 141, None, "ZEROVERSE_ARMREST_PNG");
}

fn reader_at(layout: IndoorLayout, seed: u64, id: Option<usize>, export_var: &str) {
    use crate::scene::procedural_indoor::motion::capture_tests::object_depth_errors;
    let _guard = SAMPLER.lock().unwrap();
    let config = study_config(layout, seed);
    let modes = config.render_modes.clone();
    let (mut app, room) = load(config);
    let h = seats(&room)
        .find(|h| {
            if let Some(id) = id {
                return h.id == id;
            }
            h.pose_program
                .as_ref()
                .is_some_and(|p| p.page_target_m().is_some())
                && h.chair.is_some_and(|i| {
                    let seat = &room.objects[i];
                    crate::scene::procedural_indoor::objects::chairs::parameters_at(
                        seat,
                        room.generator_version,
                    )
                    .arm_pad(seat, room.generator_version)
                    .is_some()
                })
        })
        .expect("seated reader");
    let pose = h.pose_program.as_ref().unwrap();
    let target = h.transform().transform_point(pose.page_target_m().unwrap());
    let item = room
        .objects
        .iter()
        .find(|o| {
            o.interaction_target == h.chair
                && matches!(
                    o.kind,
                    crate::scene::procedural_indoor::objects::ObjectKind::Notebook
                        | crate::scene::procedural_indoor::objects::ObjectKind::Notepad
                )
        })
        .unwrap();
    let face = h
        .transform()
        .transform_point(h.joints[4] + Vec3::NEG_Z * 0.07);
    let centre = face.lerp(target, 0.54);
    let shots = [Vec3::new(-0.64, 0.25, -0.81), Vec3::new(0.72, 0.26, -0.36)].map(|offset| {
        let at = centre + h.transform().rotation * offset;
        (at, centre)
    });
    aim(&mut app, &shots, 54.);
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], export_var);
    for view in &sample.views {
        let errors = object_depth_errors(&room, item, view, &SemanticLabel::Paper);
        let person = SemanticLabel::Person.color().to_linear().to_f32_array();
        let covered = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic)
            .iter()
            .filter(|p| **p == person)
            .count();
        println!(
            "Student {} in room {seed}, {} paper samples, median {} m, {covered} person pixels",
            h.id,
            errors.len(),
            errors.get(errors.len() / 2).unwrap_or(&f32::INFINITY)
        );
        assert!(errors.len() >= 10 && errors[errors.len() / 2] < 0.001);
        assert!(covered > 15000);
    }
}

fn study_config(layout: IndoorLayout, seed: u64) -> BevyZeroverseConfig {
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::CoVisibility,
    ];
    BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: layout,
        indoor_density: 0.65,
        indoor_human_density: 0.75,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        width: 640.,
        height: 512.,
        rotation_augmentation: false,
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        playback_steps: 1,
        depth_format: DepthFormat::Linear,
        render_modes: modes,
        ..default()
    }
}

#[test]
#[ignore = "native right- and left-handed writing tablet RGB and depth"]
fn seated_tablets_meet_the_rendered_chair_and_clear_the_wearer() {
    use crate::scene::procedural_indoor::{
        motion::capture_tests::object_depth_errors, objects::chairs::TeachingSeat,
    };
    let _guard = SAMPLER.lock().unwrap();
    let config = study_config(IndoorLayout::LectureHall, 2);
    let modes = config.render_modes.clone();
    let (mut app, room) = load(config);
    let desks = [false, true].map(|left| {
        seats(&room)
            .find_map(|h| {
                let seat = &room.objects[h.chair?];
                if seat.variant != 10 {
                    return None;
                }
                let tablet = TeachingSeat::sample(seat).tablet?;
                (tablet.left_handed == left).then_some((h, seat))
            })
            .unwrap()
    });
    let shots = desks.map(|(h, seat)| {
        let tf = h.transform();
        let hand = if TeachingSeat::sample(seat).tablet.unwrap().left_handed {
            -1.
        } else {
            1.
        };
        let centre = tf.transform_point(Vec3::new(hand * 0.09, h.joints[0].y + 0.29, -0.13));
        let at = centre + tf.rotation * Vec3::new(hand * 0.54, 0.25, -0.69);
        (at, centre)
    });
    aim(&mut app, &shots, 54.);
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_TABLET_PNG");
    assert_eq!(sample.views.len(), 2);
    for ((person, seat), view) in desks.into_iter().zip(&sample.views) {
        let errors = object_depth_errors(&room, seat, view, &SemanticLabel::Chair);
        let median = errors
            .get(errors.len() / 2)
            .copied()
            .unwrap_or(f32::INFINITY);
        let label = SemanticLabel::Person.color().to_linear().to_f32_array();
        let count = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic)
            .iter()
            .filter(|s| **s == label)
            .count();
        println!("Writing tablet at chair {}, actor {}, {} samples, median error {median} m and {count} person pixels",seat.id,person.id,errors.len());
        assert!(count > 12000 && errors.len() >= 30 && median < 0.001);
    }
}
