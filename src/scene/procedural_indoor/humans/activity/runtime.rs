use super::equipment::DrivePart;
use super::*;
mod surface;
use surface::SurfaceRest;

#[derive(Component)]
pub(crate) struct Participant {
    activity: Option<SupportedActivity>,
    clip: Clip,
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
        Self::from_clip(Some(action), body, clip)
    }
    pub(crate) fn from_clip(
        activity: Option<SupportedActivity>,
        body: &mut HumanAssembly,
        clip: Clip,
    ) -> Option<Self> {
        let mut skin = body.activity_skin.take()?;
        let bones = clip.moving_bones();
        let changing: Vec<bool> = skin
            .palette
            .iter()
            .map(|b| b.first_moving_bone(&bones).is_some())
            .collect();
        // Surfaces with no moving vertices never need an asset write.
        skin.parts
            .retain(|_, ids| ids.iter().any(|&i| changing[i as usize]));
        let moving_palette = changing
            .iter()
            .enumerate()
            .filter_map(|(i, &moves)| moves.then_some(i))
            .collect();
        let matrices = vec![SkinTransform::IDENTITY; skin.palette.len()];
        Some(Self {
            last: if activity.is_some() { 0. } else { f32::NAN },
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
        if actor.last == phase {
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
        let frame = if actor.activity.is_some() {
            actor.clip.at(phase)
        } else {
            actor.clip.normalized(phase)
        };
        for &i in &actor.moving_palette {
            actor.matrices[i] = SkinTransform::from_matrix(actor.skin.palette[i].matrix(&frame));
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
        actor.last = phase;
    }
}
