//! Snapshot live ECS measurements after motion, pose and transform propagation.
use super::super::{Camera as PlanCamera, Footprint, Pose, Projection, RenderOptions, Schematic};
use crate::{
    camera::{lens::LensCamera, CaptureCameraIndex, Playback},
    scene::{
        capture_ready::{SceneCaptureState, SceneReadyForCapture},
        procedural_indoor::{
            humans::{IndoorHumanInstance, HUMAN_BONE_PARENTS},
            layout::IndoorManifest,
            motion::{AnimatedPart, MotionKind},
            objects::IndoorInstance,
        },
        ZeroverseSceneRoot,
    },
};
use bevy::{
    ecs::{change_detection::Tick, system::SystemParam},
    prelude::*,
};
use std::{collections::HashMap, sync::Arc};

/// Schedule exposure sampling in this set in `PostUpdate`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SchematicCaptureSystems;

/// Installs ordering only. Sampling and drawing are explicitly demand driven.
pub struct SchematicCapturePlugin;
impl Plugin for SchematicCapturePlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            PostUpdate,
            SchematicCaptureSystems
                .after(bevy::transform::TransformSystems::Propagate)
                .after(crate::annotation::pose::compute_human_poses)
                .after(crate::scene::procedural_indoor::humans::update_human_poses)
                .after(crate::scene::capture_ready::SceneCaptureReadyUpdate),
        );
    }
}

/// The entity includes Bevy's generation bits, even when the same seed regenerates.
/// `capture_generation` is present when the optical readiness plugin has qualified this root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchematicStamp {
    pub root: Entity,
    pub seed: u64,
    pub capture_generation: Option<u64>,
    /// Caller-assigned exposure or sequence identifier.
    pub exposure: u64,
    pub trajectory_progress: f32,
}

#[derive(Debug)]
enum Driver {
    Rigid(usize),
    Door(Entity),
    Pickup(Entity, Mat4),
}

#[derive(Debug)]
pub(super) struct Room {
    pub plan: Schematic,
    pub moving: Vec<usize>,
    drivers: Vec<Driver>,
    root: Entity,
    transform: Mat4,
    tick: Tick,
}

/// An owned pose and camera snapshot. Static geometry is shared across exposures.
/// Retaining this value permits drawing it after a seek or scene replacement.
#[derive(Clone, Debug)]
pub struct SchematicExposure {
    stamp: SchematicStamp,
    /// Logical camera order. Filter these to draw a selected camera; labels preserve its palette.
    pub cameras: Vec<PlanCamera>,
    pub poses: Vec<Pose>,
    pub(super) room: Arc<Room>,
    pub(super) footprints: Vec<Footprint>,
}
impl SchematicExposure {
    pub fn stamp(&self) -> SchematicStamp {
        self.stamp
    }

    pub fn projection(&self, options: &RenderOptions) -> Result<Projection, String> {
        self.room.plan.projection(options)
    }
    /// Materialize the canonical CPU diagram for inspection or export.
    pub fn diagram(&self) -> Schematic {
        let mut p = self.room.plan.clone();
        p.trajectory_progress = self.stamp.trajectory_progress;
        p.cameras.clone_from(&self.cameras);
        p.poses.clone_from(&self.poses);
        for (&i, f) in self.room.moving.iter().zip(&self.footprints) {
            p.footprints[i].clone_from(f);
        }
        p
    }
    #[cfg(feature = "viewer")]
    pub(crate) fn same_drawing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.room, &other.room)
            && self.footprints == other.footprints
            && self.poses == other.poses
            && self.cameras == other.cameras
    }
}

type OpticalCamera = (
    Entity,
    &'static CaptureCameraIndex,
    &'static GlobalTransform,
    &'static bevy::camera::Projection,
    Option<&'static LensCamera>,
    Option<&'static crate::render::ssaa::SsaaCamera>,
    Option<&'static crate::camera::ZeroverseCamera>,
);

/// Bevy system parameter for collecting the state that formed an optical exposure.
/// Call in [`SchematicCaptureSystems`]. Its room cache is local to the sampling system.
#[derive(SystemParam)]
pub struct SchematicSource<'w, 's> {
    scene: Option<Res<'w, IndoorManifest>>,
    clock: Res<'w, Playback>,
    config: Option<Res<'w, crate::app::BevyZeroverseConfig>>,
    ready: Option<Res<'w, SceneCaptureState>>,
    roots: Query<'w, 's, (Entity, &'static GlobalTransform), With<ZeroverseSceneRoot>>,
    parents: Query<'w, 's, &'static ChildOf>,
    cameras: Query<'w, 's, OpticalCamera>,
    humans: Query<
        'w,
        's,
        (
            Entity,
            &'static IndoorHumanInstance,
            &'static crate::annotation::pose::HumanPose,
        ),
    >,
    parts: Query<'w, 's, (Entity, &'static AnimatedPart, &'static GlobalTransform)>,
    objects: Query<'w, 's, (Entity, &'static IndoorInstance, &'static GlobalTransform)>,
    cache: Local<'s, Option<Arc<Room>>>,
}
impl SchematicSource<'_, '_> {
    /// Reject an obsolete optical receipt or a timeline that has already advanced.
    pub fn capture_for(
        &mut self,
        ready: &SceneReadyForCapture,
        exposure: u64,
        progress: f32,
    ) -> Result<SchematicExposure, String> {
        let current = self.ready.as_ref().and_then(|s| s.ready());
        if !current.is_some_and(|r| {
            (r.root, r.seed, r.generation) == (ready.root, ready.seed, ready.generation)
        }) || self.clock.trajectory_progress() != progress
            || self.roots.single().map(|r| r.0).ok() != Some(ready.root)
        {
            return Err(
                "schematic exposure no longer matches the optical generation or timeline".into(),
            );
        }
        let snapshot = self.capture(exposure)?;
        if snapshot.stamp.capture_generation != Some(ready.generation) {
            return Err("schematic manifest no longer matches the optical generation".into());
        }
        Ok(snapshot)
    }
    pub fn capture(&mut self, exposure: u64) -> Result<SchematicExposure, String> {
        let scene = self.scene.as_ref().ok_or("no procedural indoor manifest")?;
        let (root, tf) = self
            .roots
            .single()
            .map_err(|_| "expected one live indoor root")?;
        let transform = tf.to_matrix();
        let belongs = |entity| self.parents.iter_ancestors(entity).any(|p| p == root);
        let progress = self.clock.trajectory_progress();
        if !progress.is_finite() || !(0. ..=1.).contains(&progress) {
            return Err("invalid schematic timeline".into());
        }
        if self.cache.as_ref().is_none_or(|s| {
            s.root != root || s.tick != scene.last_changed() || s.transform != transform
        }) {
            let mut leaves = Vec::new();
            let mut plan = Schematic::with_door_leaves(scene, 0., |i, door, leaf| {
                leaves.push((i, (door, leaf)))
            })?;
            plan.transform_geometry(transform * Mat4::from_rotation_y(-scene.world_yaw));
            let mut drivers = Vec::new();
            let live_leaves: HashMap<_, _> = self
                .parts
                .iter()
                .filter_map(|(e, p, _)| Some((p.schematic_leaf?, e)))
                .filter(|(_, e)| belongs(*e))
                .collect();
            for (i, key) in leaves {
                if let Some(&entity) = live_leaves.get(&key) {
                    drivers.push((i, Driver::Door(entity)));
                }
            }
            let mut objects = HashMap::new();
            if let Some(motion) = &scene.indoor_motion {
                for (index, m) in motion
                    .mechanisms
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.rejection.is_none())
                {
                    if matches!(
                        m.kind,
                        MotionKind::Chair | MotionKind::Prop | MotionKind::Cart
                    ) {
                        if let Some(id) = m.object_id {
                            objects.insert(id, index);
                        }
                    }
                    for id in &m.carried_object_ids {
                        objects.insert(*id, index);
                    }
                }
            }
            let mut pickups = HashMap::new();
            if let Some(take) = &scene.fast_human_motion {
                for pickup in take.actors.iter().filter_map(|a| a.pickup) {
                    if let Some((e, id, _)) = self
                        .objects
                        .iter()
                        .find(|(e, id, _)| id.id == pickup.object_id && belongs(*e))
                    {
                        let object = scene
                            .objects
                            .get(id.id)
                            .filter(|o| o.id == id.id)
                            .or_else(|| scene.objects.iter().find(|o| o.id == id.id))
                            .ok_or("carried object has no manifest footprint")?;
                        pickups.insert(id.id, (e, object.transform().to_matrix().inverse()));
                    }
                }
            }
            for (i, f) in plan.footprints.iter().enumerate() {
                let Some(id) = f.instance_id else { continue };
                if let Some(&(e, inv)) = pickups.get(&id) {
                    drivers.push((i, Driver::Pickup(e, inv)));
                } else if let Some(&index) = objects.get(&id) {
                    drivers.push((i, Driver::Rigid(index)));
                }
            }
            drivers.sort_by_key(|(i, _)| *i);
            let (moving, drivers) = drivers.into_iter().unzip();
            *self.cache = Some(Arc::new(Room {
                plan,
                moving,
                drivers,
                root,
                transform,
                tick: scene.last_changed(),
            }));
        }
        let room = self.cache.as_ref().unwrap();
        let inverse = transform.inverse();
        let mut footprints = Vec::with_capacity(room.moving.len());
        for (&i, driver) in room.moving.iter().zip(&room.drivers) {
            let delta = match *driver {
                Driver::Rigid(index) => {
                    transform
                        * scene.indoor_motion.as_ref().unwrap().mechanisms[index]
                            .rigid_transform_at(progress)
                            .ok_or("missing admitted schematic stroke")?
                            .to_matrix()
                }
                Driver::Door(e) => self
                    .parts
                    .get(e)
                    .map_err(|_| "retired door leaf")?
                    .2
                    .to_matrix(),
                Driver::Pickup(e, rest_inverse) => {
                    self.objects
                        .get(e)
                        .map_err(|_| "retired carried object")?
                        .2
                        .to_matrix()
                        * rest_inverse
                }
            } * inverse;
            let mut f = room.plan.footprints[i].clone();
            for p in &mut f.points {
                *p = delta.transform_point3(Vec3::from_array(*p)).to_array();
            }
            footprints.push(f);
        }
        let mut live: Vec<_> = self.cameras.iter().filter(|(e, ..)| belongs(*e)).collect();
        live.sort_by_key(|(_, i, ..)| i.0);
        let mut cameras = Vec::with_capacity(live.len());
        for (_, i, tf, proj, lens, ssaa, optical) in live {
            let (p, offset) = crate::camera::pinhole::parameters(proj)
                .ok_or("invalid schematic camera projection")?;
            let planned_extent = scene
                .cameras
                .get(i.0)
                .and_then(|c| c.output_extent)
                .map(|e| e.size());
            let extent = ssaa
                .map(|s| s.output_size.to_array())
                .or_else(|| optical.and_then(|c| c.resolution).map(|v| v.to_array()))
                .or(planned_extent)
                .or_else(|| {
                    self.config
                        .as_ref()
                        .map(|c| [c.width as u32, c.height as u32])
                });
            let calibration = match (lens, extent) {
                (Some(lens), _) => Some(lens.calibration.clone()),
                (None, Some([w, h])) => Some(crate::camera::pinhole::calibration(proj, w, h)?),
                (None, None) => None,
            };
            cameras.push(PlanCamera {
                label: format!("C{}", i.0),
                world_from_view: tf.to_matrix().to_cols_array_2d(),
                fov_y: calibration
                    .as_ref()
                    .and_then(|c| c.fisheye)
                    .map_or(p.fov, |f| f.max_angle * 2.),
                aspect: p.aspect_ratio,
                principal_point_offset: Some(offset),
                calibration,
                path: room
                    .plan
                    .cameras
                    .get(i.0)
                    .map_or_else(Vec::new, |c| c.path.clone()),
            });
        }
        let mut poses: Vec<_> = self
            .humans
            .iter()
            .filter(|(e, ..)| belongs(*e))
            .map(|(_, id, p)| Pose {
                label: format!("P{}", id.id),
                joints: p.bone_positions.iter().map(|v| v.to_array()).collect(),
                parents: HUMAN_BONE_PARENTS.to_vec(),
            })
            .collect();
        poses.sort_by(|a, b| a.label.cmp(&b.label));
        let capture_generation = self
            .ready
            .as_ref()
            .and_then(|s| s.ready())
            .filter(|r| r.root == root && r.seed == scene.seed)
            .map(|r| r.generation);
        Ok(SchematicExposure {
            stamp: SchematicStamp {
                root,
                seed: scene.seed,
                capture_generation,
                exposure,
                trajectory_progress: progress,
            },
            room: room.clone(),
            footprints,
            cameras,
            poses,
        })
    }
}
