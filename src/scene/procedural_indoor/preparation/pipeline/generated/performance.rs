use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, motion, preparation::SceneGeometry};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    time::Instant,
};

fn mesh_digest(mesh: &Geometry, hash: &mut DefaultHasher) {
    for bytes in [
        bytemuck::cast_slice(&mesh.positions),
        bytemuck::cast_slice(&mesh.normals),
        bytemuck::cast_slice(&mesh.uvs),
        bytemuck::cast_slice(&mesh.indices),
    ] {
        hash.write(bytes);
    }
}

/// Compare revisions with the same toolchain. Hashing is outside the timed spans.
#[test]
#[ignore = "CPU generation timings and same-seed output fingerprints"]
fn room_motion_preparation_panel() {
    use layout::IndoorLayout::*;
    let settings = ZeroverseSceneSettings {
        num_cameras: 2,
        ..default()
    };
    for (mode, dynamic, humans) in [
        ("static-empty", false, 0.),
        ("static-people", false, 0.85),
        ("objects", true, 0.),
        ("mixed", true, 0.85),
    ] {
        for (layout, seed) in [
            (Coworking, 93000),
            (Kitchen, 93002),
            (FitnessRoom, 93004),
            (YogaStudio, 93001),
        ] {
            let config = BevyZeroverseConfig {
                indoor_layout: layout,
                indoor_human_density: humans,
                dynamic_scene: dynamic,
                ..default()
            };
            let started = Instant::now();
            let mut scene = plan(&Request::new(seed, &config, &settings, default()))
                .unwrap()
                .scene;
            let plan_ms = started.elapsed().as_secs_f64() * 1000.;
            let started = Instant::now();
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            let geometry_ms = started.elapsed().as_secs_f64() * 1000.;
            let started = Instant::now();
            motion::prepare(&mut scene, &mut geometry);
            let admission_ms = started.elapsed().as_secs_f64() * 1000.;
            let mut manifest = DefaultHasher::new();
            manifest.write(&serde_json::to_vec(&scene).unwrap());
            let mut meshes = DefaultHasher::new();
            for assembly in std::iter::once(&geometry.architecture).chain(&geometry.objects) {
                for (key, mesh) in &assembly.parts {
                    (key.0 as usize, &key.1).hash(&mut meshes);
                    mesh_digest(mesh, &mut meshes);
                }
            }
            let mut poses = DefaultHasher::new();
            let mut frames = 0;
            for actor in &geometry.humans {
                for (surface, mesh) in &actor.parts {
                    (*surface as usize).hash(&mut meshes);
                    mesh_digest(mesh, &mut meshes);
                }
                for joint in &actor.local_joints {
                    poses.write(bytemuck::bytes_of(&joint.to_array()));
                }
                if let Some(clip) = &actor.fast_clip {
                    frames += clip.0.len();
                    for frame in &clip.0 {
                        for bone in frame
                            .bones
                            .iter()
                            .chain(frame.fingers.iter().flatten().flat_map(|h| h.iter()))
                        {
                            poses.write(bytemuck::bytes_of(&bone.to_cols_array()));
                        }
                        for joint in &frame.joints {
                            poses.write(bytemuck::bytes_of(&joint.to_array()));
                        }
                        poses.write(bytemuck::bytes_of(&frame.head.to_array()));
                    }
                }
            }
            eprintln!("ROOM {mode} {layout:?} {seed} {} {frames} {:016x} {:016x} {:016x} {plan_ms:.3} {geometry_ms:.3} {admission_ms:.3}",
                geometry.humans.len(), manifest.finish(), meshes.finish(), poses.finish());
        }
    }
}
