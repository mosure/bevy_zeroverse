#![recursion_limit = "256"]
//! Exercise the public ECS snapshot and raw offscreen WGPU renderer on native or browser WebGPU.
//! Pixel transfers here are test oracles. The offscreen_schematic consumer requires none.
use bevy::{ecs::system::SystemState, prelude::*};
use bevy_zeroverse::{
    annotation::{
        pose::HumanPose,
        schematic::{gpu::*, Overlay, RenderOptions},
    },
    app::BevyZeroverseConfig,
    camera::{CaptureCameraIndex, Playback, PlaybackMode},
    scene::{
        procedural_indoor::{
            humans::{IndoorHumanInstance, HUMAN_BONE_PARENTS},
            layout::{IndoorLayout, IndoorManifest, ObjectKind},
            motion::{IndoorMotionReport, MechanismReport},
        },
        ZeroverseSceneRoot,
    },
};
use wgpu::{BufferUsages, TextureUsages};

const SIDE: u32 = 512;

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    pollster::block_on(qualify());
    #[cfg(target_arch = "wasm32")]
    {
        console_error_panic_hook::set_once();
        wasm_bindgen_futures::spawn_local(qualify());
    }
}

// A known rigid carrier, its payload and a live skeleton occupy separate visible regions.
fn fixture() -> IndoorManifest {
    let mut room =
        IndoorManifest::generate_with_humans(400, IndoorLayout::Mixed, 0.65, 1, 0.).unwrap();
    let mut chair = room.objects[0].clone();
    chair.id = 0;
    chair.kind = ObjectKind::Chair;
    chair.position = Vec3::new(-1.5, 0., 0.);
    chair.size = Vec3::new(1.0, 0.9, 0.6);
    chair.yaw = 0.2;
    chair.neighbor = false;
    chair.solid = true;
    let mut item = chair.clone();
    item.id = 1;
    item.kind = ObjectKind::Mug;
    item.size = Vec3::splat(0.16);
    item.position += Vec3::new(0.25, 0.65, 0.1);
    item.solid = false;
    item.support = Some(0);
    let stroke: MechanismReport = serde_json::from_value(serde_json::json!({
        "kind":"chair","object_id":0,"carried_object_ids":[1],"joint":0,"interval":[0.0,1.0],
        "rejection":null,"swept_bounds":[],"translation_m":[1.7,0.,0.4],"angle_radians":1.,
        "pivot":chair.position, "axis":[0.,1.,0.]
    }))
    .unwrap();
    room.objects = vec![chair, item];
    let mut motion = IndoorMotionReport::new(Default::default());
    motion.mechanisms.push(stroke);
    room.indoor_motion = Some(motion);
    room.fast_human_motion = None;
    room
}
fn root(world: &mut World, tf: GlobalTransform) -> (Entity, Entity) {
    let root = world.spawn((ZeroverseSceneRoot, tf)).id();
    world.spawn((
        CaptureCameraIndex(0),
        tf,
        Projection::default(),
        ChildOf(root),
    ));
    let human = world
        .spawn((
            IndoorHumanInstance {
                id: 0,
                local_joints: vec![],
                local_head_rotation: Quat::IDENTITY,
            },
            HumanPose {
                bone_positions: vec![],
                bone_rotations: vec![],
            },
            ChildOf(root),
        ))
        .id();
    (root, human)
}
fn set_time(world: &mut World, human: Entity, tf: GlobalTransform, t: f32) {
    world.resource_mut::<Playback>().progress = t;
    world.get_mut::<HumanPose>(human).unwrap().bone_positions = (0..HUMAN_BONE_PARENTS.len())
        .map(|i| {
            let step = i as f32 * 0.35;
            tf.transform_point(Vec3::new(
                1.6 + step.sin() * 0.32,
                0.12 * i as f32,
                -1.8 + t * 2.0 + step.cos() * 0.21,
            ))
        })
        .collect();
}
async fn pixels(frame: &SchematicFrame, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("schematic qualification readback"),
        size: (SIDE * SIDE * 4).into(),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        frame.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * SIDE),
                rows_per_image: None,
            },
        },
        frame.texture.size(),
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.receive().await.unwrap().unwrap();
    // On WebGPU the completion promise is delivered independently of the map callback.
    let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
    queue.on_submitted_work_done(move || {
        tx.send(()).unwrap();
    });
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.receive().await.unwrap();
    assert!(frame.is_complete());
    let result = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    buffer.unmap();
    result
}
fn changed_near(a: &[u8], b: &[u8], point: [f32; 2]) -> usize {
    let [x, y] = point.map(|v| v.round() as i32);
    let mut count = 0;
    for row in (y - 12).max(0)..=(y + 12).min(SIDE as i32 - 1) {
        for col in (x - 12).max(0)..=(x + 12).min(SIDE as i32 - 1) {
            let i = (row as usize * SIDE as usize + col as usize) * 4;
            count += usize::from(a[i..i + 3] != b[i..i + 3]);
        }
    }
    count
}
async fn qualify() {
    let adapter = wgpu::Instance::default()
        .request_adapter(&Default::default())
        .await
        .unwrap();
    let info = adapter.get_info();
    let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
    let mut renderer = SchematicRenderer::new(&device, &queue);
    let mut world = World::new();
    world.insert_resource(Playback {
        mode: PlaybackMode::Still,
        ..default()
    });
    world.insert_resource(BevyZeroverseConfig {
        width: 320.,
        height: 240.,
        ..default()
    });
    world.insert_resource(fixture());
    let tf = GlobalTransform::from(
        Transform::from_xyz(2., 0., -1.).with_rotation(Quat::from_rotation_y(0.37)),
    );
    let (first, human) = root(&mut world, tf);
    let mut state = SystemState::<SchematicSource>::new(&mut world);
    let options = RenderOptions {
        width: SIDE,
        height: SIDE,
        labels: false,
        camera_paths: false,
        ..default()
    };
    let overlay = Overlay::default();
    set_time(&mut world, human, tf, 0.);
    let start = state.get_mut(&mut world).unwrap().capture(10).unwrap();
    let a = renderer.render(&start, &options, &overlay).unwrap();
    assert_eq!(a.stamp.root, first);
    assert!(start.cameras[0].calibration.is_some());
    let before = pixels(&a, &device, &queue).await;
    assert!(before
        .as_chunks::<4>()
        .0
        .iter()
        .any(|p| p[0] < 115 && p[1] < 135));
    set_time(&mut world, human, tf, 0.875);
    let end = state.get_mut(&mut world).unwrap().capture(11).unwrap();
    let b = renderer.render(&end, &options, &overlay).unwrap();
    assert_eq!(a.texture, b.texture);
    assert_eq!(b.stamp.trajectory_progress, 0.875);
    let after = pixels(&b, &device, &queue).await;
    let first_plan = start.diagram();
    let second_plan = end.diagram();
    let mechanism = &world
        .resource::<IndoorManifest>()
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms[0];
    let delta = tf.to_matrix()
        * mechanism.rigid_transform_at(0.875).unwrap().to_matrix()
        * tf.to_matrix().inverse();
    let mut changes = vec![];
    for id in [0, 1] {
        let old = first_plan
            .footprints
            .iter()
            .find(|f| f.instance_id == Some(id))
            .unwrap();
        let new = second_plan
            .footprints
            .iter()
            .find(|f| f.instance_id == Some(id))
            .unwrap();
        for (p, q) in old.points.iter().zip(&new.points) {
            assert!(delta
                .transform_point3(Vec3::from_array(*p))
                .abs_diff_eq(Vec3::from_array(*q), 1e-5));
        }
        changes.push(changed_near(
            &before,
            &after,
            a.projection.project(old.points[0]),
        ));
    }
    changes.push(changed_near(
        &before,
        &after,
        a.projection.project(start.poses[0].joints[0]),
    ));
    assert!(
        changes.iter().all(|&n| n > 5),
        "missing moving footprint or human: {changes:?}"
    );
    let paused = state.get_mut(&mut world).unwrap().capture(12).unwrap();
    let frame = renderer.render(&paused, &options, &overlay).unwrap();
    assert_eq!(after, pixels(&frame, &device, &queue).await);
    set_time(&mut world, human, tf, 0.);
    let rewind = state.get_mut(&mut world).unwrap().capture(13).unwrap();
    let frame = renderer.render(&rewind, &options, &overlay).unwrap();
    assert_eq!(before, pixels(&frame, &device, &queue).await);
    world.despawn(first);
    assert!(state.get_mut(&mut world).unwrap().capture(14).is_err());
    let (next, actor) = root(&mut world, tf);
    set_time(&mut world, actor, tf, 0.);
    let replacement = state.get_mut(&mut world).unwrap().capture(15).unwrap();
    assert_ne!(next, first);
    assert_eq!(replacement.stamp().root, next);
    assert_eq!(replacement.stamp().seed, start.stamp().seed);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("caller panel"),
        size: a.texture.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let c = renderer
        .render_to(&target, &replacement, &options, &overlay)
        .unwrap();
    assert_eq!(c.texture, target);
    assert_eq!(before, pixels(&c, &device, &queue).await);
    assert!(renderer
        .render_to(
            &target,
            &replacement,
            &RenderOptions {
                width: SIDE / 2,
                ..options
            },
            &overlay
        )
        .is_err());
    let mut selected = start.clone();
    let camera = selected.cameras.pop().unwrap();
    let camera_origin = Mat4::from_cols_array_2d(&camera.world_from_view)
        .transform_point3(Vec3::ZERO)
        .to_array();
    let pixel = a.projection.project(camera_origin);
    let reconstructed = a.projection.unproject(pixel, camera_origin[1]);
    assert!(Vec3::from_array(reconstructed).abs_diff_eq(Vec3::from_array(camera_origin), 1e-5));
    let hidden = renderer.render(&selected, &options, &overlay).unwrap();
    let hidden_pixels = pixels(&hidden, &device, &queue).await;
    assert!(changed_near(&before, &hidden_pixels, pixel) > 5);
    let mut prediction = camera;
    prediction.label = "Pred C0".into();
    let predicted = Overlay {
        cameras: vec![prediction],
        ..default()
    };
    let restored = renderer.render(&selected, &options, &predicted).unwrap();
    let predicted_pixels = pixels(&restored, &device, &queue).await;
    assert!(changed_near(&hidden_pixels, &predicted_pixels, pixel) > 5);
    let replay = renderer.render(&end, &options, &overlay).unwrap();
    assert_eq!(replay.stamp, b.stamp);
    assert_eq!(after, pixels(&replay, &device, &queue).await);
    let report = format!("SCHEMATIC_PASS {:?} {} | chair, carried object, human changed pixels {:?} | pause, rewind, replacement, archived exposure identical",info.backend,info.name,changes);
    #[cfg(not(target_arch = "wasm32"))]
    println!("{report}");
    #[cfg(target_arch = "wasm32")]
    web_sys::window()
        .unwrap()
        .document()
        .unwrap()
        .document_element()
        .unwrap()
        .set_attribute("data-proof", &report)
        .unwrap();
}
