use super::equipment::DrivePart;
use super::*;
mod gaze;
mod surface;
use surface::SurfaceRest;

#[derive(Component)]
pub(crate) struct Participant {
    activity: Option<SupportedActivity>,
    clip: Clip,
    gaze: Option<Box<gaze::Gaze>>,
    pub(super) face_timeline: Option<Box<facial::Timeline>>,
    sample: Box<pose::Frame>,
    skin: binding::Skin,
    matrices: Vec<SkinTransform>,
    moving_palette: Vec<usize>,
    changing: Vec<bool>,
    surfaces: BTreeMap<HumanSurface, SurfaceRest>,
    last: f32,
}
#[derive(Clone, Copy)]
struct SkinTransform {
    matrix: Mat4,
    normal: Mat3,
    identity: bool,
}
impl SkinTransform {
    const IDENTITY: Self = Self {
        matrix: Mat4::IDENTITY,
        normal: Mat3::IDENTITY,
        identity: true,
    };
    fn from_matrix(matrix: Mat4) -> Self {
        if matrix == Mat4::IDENTITY {
            Self::IDENTITY
        } else {
            Self {
                matrix,
                normal: Mat3::from_mat4(matrix).inverse().transpose(),
                identity: false,
            }
        }
    }
}
impl Participant {
    /// All participating seats and their fitted skin are known at this point.
    /// Synchronize once, before the first exposure or an arbitrary seek.
    pub(crate) fn coordinate(scene: &IndoorManifest, participants: &mut BTreeMap<usize, Self>) {
        facial::exchange::coordinate(scene, participants);
    }

    /// Compact the palette references together with the final mesh before the
    /// first exposure snapshots its bind pose.
    pub(in crate::scene::procedural_indoor) fn prepare_surface(
        &mut self,
        reuse: &mut super::super::vertices::VertexReuse,
        surface: HumanSurface,
        mesh: &mut Mesh,
    ) {
        debug_assert!(self.surfaces.is_empty());
        reuse.compact(surface, mesh, self.skin.parts.get_mut(&surface));
    }

    #[cfg(test)]
    pub(crate) fn fitted_clip(&self) -> &Clip {
        &self.clip
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn hold_fingers_at_rest(&mut self) {
        for frame in &mut self.clip.0 {
            frame.fingers = [None, None];
        }
        self.last = f32::NAN;
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn hold_face_at_rest(&mut self) {
        for f in &mut self.clip.0 {
            f.face = None;
        }
        // Keep the independent eye clock and the cache key in this control.
        if let Some(face) = self.face_timeline.as_mut() {
            face.held = true;
        }
        self.last = f32::NAN;
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn hold_eyes_at_rest(&mut self) {
        self.gaze.as_mut().expect("animated eye charts").held = true;
        self.last = f32::NAN;
    }

    pub fn new(
        action: SupportedActivity,
        body: &mut HumanAssembly,
        h: &IndoorHuman,
    ) -> Option<Self> {
        let clip = body
            .fast_clip
            .take()
            .unwrap_or_else(|| Clip::new(&action, h, body));
        Self::from_clip(action.facial_motion, Some(action), body, clip)
    }
    pub(crate) fn from_clip(
        clock: Option<FacialMotion>,
        activity: Option<SupportedActivity>,
        body: &mut HumanAssembly,
        clip: Clip,
    ) -> Option<Self> {
        let mut skin = body.activity_skin.take()?;
        let face_timeline = activity
            .as_ref()
            .and_then(|a| facial::Timeline::new(a, body).map(Box::new));
        let mut bones = clip.moving_bones();
        if face_timeline.is_some() {
            bones[facial::START..].fill(true);
        }
        let gaze = if bones[4]
            || face_timeline.is_some()
            || body
                .facial_rig
                .as_ref()
                .is_some_and(|r| r.ongoing_attention())
        {
            clock
                .and_then(|motion| {
                    gaze::Gaze::fit(
                        body,
                        motion,
                        face_timeline.as_deref(),
                        !bones[7] && !bones[11],
                    )
                })
                .map(Box::new)
        } else {
            None
        };
        let changing: Vec<bool> = skin
            .palette
            .iter()
            .map(|b| b.first_moving_bone(&bones).is_some())
            .collect();
        // Surfaces with no moving vertices never need an asset write.
        skin.parts.retain(|surface, ids| {
            (*surface == HumanSurface::Eye && gaze.is_some())
                || ids.iter().any(|&i| changing[i as usize])
        });
        let moving_palette = changing
            .iter()
            .enumerate()
            .filter_map(|(i, &moves)| moves.then_some(i))
            .collect();
        let matrices = vec![SkinTransform::IDENTITY; skin.palette.len()];
        Some(Self {
            gaze,
            sample: Box::new(clip.0[0].clone()),
            last: if activity.is_some() && face_timeline.is_none() {
                0.
            } else {
                f32::NAN
            },
            face_timeline,
            activity,
            clip,
            skin,
            matrices,
            moving_palette,
            changing,
            surfaces: default(),
        })
    }
}
pub(crate) fn install(app: &mut App) {
    app.add_systems(
        Update,
        (
            apply
                .after(crate::camera::update_camera_trajectory)
                .run_if(any_with_component::<Participant>),
            fast::pickup::animate
                .after(crate::camera::update_camera_trajectory)
                .run_if(any_with_component::<fast::pickup::LiftedBall>),
            apply_drive
                .after(crate::camera::update_camera_trajectory)
                .run_if(any_with_component::<DrivePart>),
        ),
    );
}
fn apply_drive(time: Res<crate::camera::Playback>, mut q: Query<(&DrivePart, &mut Transform)>) {
    let t = time.trajectory_progress();
    for (part, mut tf) in &mut q {
        tf.set_if_neq(part.transform(t));
    }
}

#[allow(clippy::type_complexity)]
fn apply(
    time: Res<crate::camera::Playback>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut actors: Query<(
        &Children,
        &mut Participant,
        &mut IndoorHumanInstance,
        &mut Aabb,
    )>,
    mut children: Query<(&IndoorHumanSurface, &mut Mesh3d, &mut Aabb), Without<Participant>>,
) {
    let t = time.trajectory_progress();
    for (ids, mut participant, mut instance, mut bounds) in &mut actors {
        let actor = &mut *participant;
        let phase = actor.activity.as_ref().map_or(t, |a| a.phase(t));
        // Two instants can have exactly the same body phase and a different
        // expression. Pausing at an identical exposure still skips every write.
        let key = if actor.face_timeline.is_some() {
            t
        } else {
            phase
        };
        if actor.last == key {
            continue;
        }
        // Deferred mesh uploads can temporarily withhold a surface. Never
        // publish a partial frame or mark it sampled until every part is resident.
        if ids
            .iter()
            .filter_map(|id| children.get(id).ok())
            .any(|(_, m, _)| !meshes.contains(&m.0))
        {
            continue;
        }
        let progress = if actor.activity.is_some() {
            phase / TAU
        } else {
            phase
        };
        let frame = &mut actor.sample;
        actor.clip.sample_into(progress, frame);
        if let Some(face) = &actor.face_timeline {
            face.apply(t, frame);
        }
        for &i in &actor.moving_palette {
            actor.matrices[i] = SkinTransform::from_matrix(actor.skin.palette[i].matrix(frame));
        }
        let matrices = &actor.matrices;
        let mut whole = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for id in ids {
            let Ok((surface, mut handle, mut bb)) = children.get_mut(*id) else {
                continue;
            };
            if let Some(indices) = actor.skin.parts.get(&surface.0) {
                let Some(mut mesh) = meshes.get_mut(&handle.0) else {
                    continue;
                };
                let rest = actor
                    .surfaces
                    .entry(surface.0)
                    .or_insert_with(|| SurfaceRest::new(&mesh, indices, &actor.changing));
                *bb = rest.deform(&mut mesh, indices, matrices);
                if surface.0 == HumanSurface::Eye {
                    if let Some(gaze) = &actor.gaze {
                        let station = actor.face_timeline.as_ref().and(actor.activity.as_ref());
                        gaze.apply(
                            &mut mesh,
                            &actor.clip,
                            if station.is_some() { t } else { progress },
                            frame,
                            station,
                        );
                    }
                }
                handle.set_changed();
            }
            whole.0 = whole.0.min((bb.center - bb.half_extents).into());
            whole.1 = whole.1.max((bb.center + bb.half_extents).into());
        }
        instance.local_joints.copy_from_slice(&frame.joints);
        instance.local_head_rotation = frame.head;
        if whole.0.is_finite() {
            *bounds = Aabb::from_min_max(whole.0, whole.1);
        }
        actor.last = key;
    }
}
