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
