use super::*;
use crate::{
    camera::Playback,
    scene::{
        capture_ready::SceneReadyForCapture,
        procedural_indoor::{
            architecture::doors::{DoorInstallation, DoorMechanism, DoorProgram},
            layout::{IndoorLayout, IndoorManifest},
            motion::{AnimatedPart, IndoorMotionConfig},
            objects::Assembly,
        },
        ZeroverseSceneRoot,
    },
};
use bevy::{ecs::system::SystemState, prelude::*};

#[test]
fn schematic_leaves_follow_the_rendered_joints_for_every_portal_mechanism() {
    let scene =
        IndoorManifest::generate_with_humans(400, IndoorLayout::Mixed, 0.65, 1, 0.).unwrap();
    for mechanism in DoorMechanism::ALL {
        let mut scene = scene.clone();
        let door = DoorInstallation {
            id: 0,
            center: Vec3::new(1., 0., -2.),
            yaw: 0.53,
            width: if mechanism == DoorMechanism::Revolving {
                2.5
            } else {
                1.4
            },
            height: 2.2,
            wall_depth: 0.19,
            program: DoorProgram::sample(43, mechanism),
        };
        let mut assembly = Assembly {
            motion_policy: Some(IndoorMotionConfig {
                door_fraction: 1.,
                ..default()
            }),
            ..default()
        };
        door.build(&mut assembly, true);
        let leaf_count = door.leaves().len();
        assert_eq!(assembly.joints.len(), leaf_count);
        scene.entry_door = Some(door);
        let mut world = World::new();
        world.insert_resource(Playback::default());
        let rest = Transform::from_xyz(1., 0., -3.).with_rotation(Quat::from_rotation_y(-0.4));
        let root = world
            .spawn((ZeroverseSceneRoot, GlobalTransform::from(rest)))
            .id();
        world.insert_resource(scene);
        let mut moving = vec![];
        for (leaf, joint) in assembly.joints.iter().enumerate() {
            let mut tagged = vec![];
            for key in &joint.parts {
                let part = AnimatedPart::new(joint, key, &assembly.parts[key]);
                if let Some(id) = part.schematic_leaf {
                    assert_eq!(id, (0, leaf));
                    tagged.push(
                        world
                            .spawn((part, GlobalTransform::from(rest), ChildOf(root)))
                            .id(),
                    );
                }
            }
            assert_eq!(tagged.len(), 1);
            moving.push((tagged[0], joint.transform(joint.amount(1.))));
        }
        let mut sampler = SystemState::<SchematicSource>::new(&mut world);
        let start = sampler.get_mut(&mut world).unwrap().capture(0).unwrap();
        for &(entity, delta) in &moving {
            *world.get_mut::<GlobalTransform>(entity).unwrap() =
                GlobalTransform::from(rest).mul_transform(delta);
        }
        world.resource_mut::<Playback>().progress = 1.;
        let end = sampler.get_mut(&mut world).unwrap().capture(1).unwrap();
        assert!(std::sync::Arc::ptr_eq(&start.room, &end.room));
        let label = format!("Door 0 {mechanism:?}");
        let start_plan = start.diagram();
        let end_plan = end.diagram();
        let old: Vec<_> = start_plan
            .footprints
            .iter()
            .filter(|f| f.label == label)
            .collect();
        let new: Vec<_> = end_plan
            .footprints
            .iter()
            .filter(|f| f.label == label)
            .collect();
        assert_eq!(old.len(), leaf_count);
        let mut displaced = false;
        for ((a, b), (_, delta)) in old.iter().zip(new).zip(moving) {
            let matrix = rest.to_matrix() * delta.to_matrix() * rest.to_matrix().inverse();
            for (p, q) in a.points.iter().zip(&b.points) {
                let (p, q) = (Vec3::from_array(*p), Vec3::from_array(*q));
                assert!(matrix.transform_point3(p).abs_diff_eq(q, 2e-5));
                displaced |= p.distance(q) > 0.02;
            }
        }
        assert!(displaced, "{mechanism:?}");
        let unqualified = SceneReadyForCapture {
            root,
            seed: 400,
            generation: 9,
            views: vec![],
        };
        assert!(sampler
            .get_mut(&mut world)
            .unwrap()
            .capture_for(&unqualified, 2, 1.)
            .is_err());
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "renders two cold headless rooms on the selected native graphics adapter"]
fn accepted_optical_exposures_follow_live_actors_and_retire_same_seed_receipts() {
    use crate::{
        app::{viewer_app, BevyZeroverseConfig},
        camera::PlaybackMode,
        scene::{
            capture_ready::{SceneCaptureReadyPlugin, SceneCaptureState},
            procedural_indoor::reset_indoor_sequence,
            RegenerateSceneEvent, ZeroverseSceneType,
        },
    };
    let seed = 1057;
    let mut app = viewer_app(None,Some(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor, indoor_layout: IndoorLayout::Conference,
        indoor_seed:Some(seed), num_cameras:2, width:96.,height:96., indoor_human_density:0.55,
        indoor_motion:Some(r#"{"chair_fraction":1.0,"chair_travel_m":0.9,"chair_swivel_degrees":65,"door_fraction":1.0}"#.into()),
        dynamic_scene:true, playback_mode:PlaybackMode::Still, headless:true,editor:false,image_copiers:false,
        indoor_gi_rays:64, ssaa_factor:1, indoor_camera:Some(r#"{"lenses":{"probability":1,"circular_probability":1}}"#.into()),
        regenerate_ms:0, initialize_scene:false, ..default()
    }));
    app.add_plugins((SceneCaptureReadyPlugin, SchematicCapturePlugin));
    app.finish();
    app.cleanup();
    app.update();
    let mut source = SystemState::<SchematicSource>::new(app.world_mut());
    let mut previous = None;
    for _ in 0..2 {
        let world = app.world_mut();
        reset_indoor_sequence(world, seed);
        world.write_message(RegenerateSceneEvent);
        app.update();
        if let Some(old) = &previous {
            assert!(source
                .get_mut(app.world_mut())
                .unwrap()
                .capture_for(old, 0, 0.)
                .is_err());
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        let ready = loop {
            app.update();
            if let Some(r) = app.world().resource::<SceneCaptureState>().ready() {
                break r.clone();
            }
            assert!(app
                .world()
                .resource::<crate::sample::CaptureFailure>()
                .0
                .is_none());
            assert!(
                std::time::Instant::now() < deadline,
                "optical readiness: {:?}",
                app.world().resource::<SceneCaptureState>().stage()
            );
            std::thread::sleep(std::time::Duration::from_millis(3));
        };
        let a = source
            .get_mut(app.world_mut())
            .unwrap()
            .capture_for(&ready, 11, 0.)
            .unwrap();
        assert_eq!(a.stamp().capture_generation, Some(ready.generation));
        assert_eq!(a.cameras.len(), 2);
        assert!(a
            .cameras
            .iter()
            .all(|c| c.calibration.as_ref().unwrap().fisheye.is_some()));
        assert!(!a.poses.is_empty());
        app.world_mut().resource_mut::<Playback>().progress = 0.7;
        app.update();
        let mut s = source.get_mut(app.world_mut()).unwrap();
        assert!(s.capture_for(&ready, 12, 0.).is_err());
        let b = s.capture_for(&ready, 12, 0.7).unwrap();
        assert_ne!(a.poses, b.poses);
        let moved = a
            .diagram()
            .footprints
            .iter()
            .zip(b.diagram().footprints)
            .filter(|(p, q)| p.instance_id.is_some() && p.points != q.points)
            .count();
        assert!(moved > 0, "expected a moving object footprint");
        app.world_mut().resource_mut::<Playback>().progress = 0.;
        app.update();
        let rewound = source
            .get_mut(app.world_mut())
            .unwrap()
            .capture_for(&ready, 13, 0.)
            .unwrap();
        assert_eq!(a.diagram(), rewound.diagram());
        eprintln!(
            "qualified generation {}: {} calibrated cameras, {} people, {moved} moving footprints",
            ready.generation,
            a.cameras.len(),
            a.poses.len()
        );
        if let Some(old) = previous {
            assert_ne!(ready.generation, old.generation);
            assert_ne!(ready.root, old.root);
        }
        previous = Some(ready);
    }
}
