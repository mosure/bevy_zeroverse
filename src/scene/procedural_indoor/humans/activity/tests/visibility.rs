use super::*;
use crate::{
    app::BevyZeroverseConfig,
    camera::{Playback, PlaybackMode, ZeroverseCamera},
    headless::{create_app, setup_globals},
    io::image_copy::{CapturePipelineReadiness, ImageCopier, ImageCopyPlugin},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{aim, SAMPLER},
            reset_indoor_sequence,
        },
        RegenerateSceneEvent, ZeroverseSceneType,
    },
};
use bevy::render::{
    mesh::RenderMesh,
    render_asset::{RenderAssetBytesPerFrame, RenderAssets},
    renderer::RenderDevice,
    RenderApp,
};
use std::time::{Duration, Instant};

const SEED: u64 = 93000;
type Surface = (HumanSurface, AssetId<Mesh>, Entity);

fn moving_surfaces(world: &mut World) -> Vec<Surface> {
    world
        .query_filtered::<&Children, With<runtime::Participant>>()
        .iter(world)
        .flat_map(|children| children.iter())
        .filter_map(|id| {
            Some((
                world.get::<IndoorHumanSurface>(id)?.0,
                world.get::<Mesh3d>(id)?.id(),
                id,
            ))
        })
        .collect()
}

fn missing(app: &App, surfaces: &[Surface]) -> Vec<HumanSurface> {
    let meshes = app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<RenderMesh>>();
    surfaces
        .iter()
        .filter(|(_, mesh, _)| meshes.get(*mesh).is_none())
        .map(|(surface, _, _)| *surface)
        .collect()
}

/// Wait with playback already running, as it does when a kiosk replaces a room.
fn cold_room(app: &mut App, retired_surface: Option<Entity>) -> Vec<Surface> {
    let start = Instant::now();
    let surfaces = loop {
        app.update();
        let surfaces = moving_surfaces(app.world_mut());
        if !surfaces.is_empty()
            && retired_surface.is_none_or(|id| app.world().get_entity(id).is_err())
        {
            break surfaces;
        }
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "room generation timed out"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    for required in [
        HumanSurface::Skin,
        HumanSurface::Top,
        HumanSurface::Trousers,
    ] {
        assert!(
            surfaces.iter().any(|(s, _, _)| *s == required),
            "{required:?}"
        );
    }
    for _ in 0..120 {
        if missing(app, &surfaces).is_empty() {
            return surfaces;
        }
        app.update();
    }
    panic!("cold room lost {:?}", missing(app, &surfaces));
}

fn rider_camera(app: &mut App) -> (Entity, ImageCopier) {
    let rider = app
        .world()
        .resource::<IndoorManifest>()
        .humans
        .iter()
        .find(|p| p.pose == HumanPoseKind::Cycling)
        .unwrap();
    let tf = rider.transform();
    aim(
        app,
        &[(
            tf.transform_point(Vec3::new(1.6, 1.25, -1.2)),
            tf.transform_point(Vec3::Y * 1.05),
        )],
        54.,
    );
    let world = app.world_mut();
    let target = world
        .query_filtered::<&bevy::camera::RenderTarget, With<ZeroverseCamera>>()
        .single(world)
        .unwrap();
    let bevy::camera::RenderTarget::Image(target) = target else {
        panic!("offscreen camera")
    };
    let handle = target.handle.clone();
    let image = world.resource::<Assets<Image>>().get(&handle).unwrap();
    let copier = ImageCopier::for_targets(
        vec![handle],
        image.texture_descriptor.size,
        image.texture_descriptor.format,
        world.resource::<RenderDevice>(),
    );
    (world.spawn(copier.clone()).id(), copier)
}

fn compare_draws(app: &mut App, surfaces: &[Surface], limit: usize) {
    app.world_mut().resource_mut::<Playback>().mode = PlaybackMode::Still;
    let (probe, copier) = rider_camera(app);
    let device = app.world().resource::<RenderDevice>().clone();
    for i in 0..120 {
        app.update();
        if i >= 3 && app.world().resource::<CapturePipelineReadiness>().ready() {
            break;
        }
    }
    assert!(app.world().resource::<CapturePipelineReadiness>().ready());
    // Compare the first RGB draw after each pose write, including a rewind.
    // Additional settle frames here would hide the missing-surface regression.
    let mut reference = Vec::new();
    let mut request = 0;
    for budget in [None, Some(limit)] {
        app.world_mut()
            .resource_mut::<RenderAssetBytesPerFrame>()
            .max_bytes = budget;
        for (i, t) in [0.13, 0.57, 0.83, 0.57, 0.0].into_iter().enumerate() {
            app.world_mut().resource_mut::<Playback>().progress = t;
            request += 1;
            copier.request(request);
            app.update();
            let absent = missing(app, surfaces);
            assert!(
                absent.is_empty(),
                "pose {t} lost drawable surfaces {absent:?}"
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let pixels = copier
                .take(request)
                .expect("RGB from this exact draw")
                .planes
                .remove(0);
            if budget.is_none() {
                reference.push(pixels);
            } else {
                assert!(
                    pixels == reference[i],
                    "budget {budget:?} changed RGB at pose {t}"
                );
            }
        }
    }
    assert!(
        reference[0] != reference[1],
        "optical camera did not see motion"
    );
    println!("{} moving-person surfaces resident, five first-draw RGB frames matched the unlimited control with budget {limit}", surfaces.len());
    app.world_mut().despawn(probe);
}

#[test]
#[ignore = "renders a native viewer fixture on Vulkan, including llvmpipe"]
fn live_pose_updates_keep_every_clothed_surface_drawable() {
    let _guard = SAMPLER.lock().unwrap();
    setup_globals(None);
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::CyclingStudio,
        indoor_seed: Some(SEED),
        indoor_human_density: 1.,
        indoor_motion: Some("{}".into()),
        human_motion: Some(r#"{"engine":"procedural","fraction":1,"max_actors":8}"#.into()),
        num_cameras: 1,
        width: 128.,
        height: 128.,
        ssaa_factor: 1,
        playback_mode: PlaybackMode::Sin,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: true,
        headless: true,
        editor: false,
        image_copiers: false,
        ..default()
    };
    let mut app = create_app(None, Some(config), false);
    app.add_plugins(ImageCopyPlugin);
    app.finish();
    // Inspect the render-world mesh table from the exact frame being read back.
    app.remove_sub_app(bevy::render::pipelined_rendering::RenderExtractApp);
    app.cleanup();
    let normal = app
        .world()
        .resource::<RenderAssetBytesPerFrame>()
        .max_bytes
        .unwrap();
    assert_eq!(normal, 32 * 1024 * 1024);
    let surfaces = cold_room(&mut app, None);
    compare_draws(&mut app, &surfaces, normal);

    // Recreate the same room and isolate pose uploads. Screens and other
    // independently animated assets are allowed to defer at a one-byte budget.
    app.world_mut()
        .resource_mut::<BevyZeroverseConfig>()
        .indoor_motion = Some("false".into());
    app.world_mut().resource_mut::<Playback>().mode = PlaybackMode::Sin;
    reset_indoor_sequence(app.world_mut(), SEED);
    app.world_mut().write_message(RegenerateSceneEvent);
    let replacement = cold_room(&mut app, Some(surfaces[0].2));
    compare_draws(&mut app, &replacement, 1);
}
