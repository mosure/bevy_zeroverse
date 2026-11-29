use super::equipment::DrivePart;
use super::*;
use bevy::mesh::VertexAttributeValues;

#[derive(Component)]
pub(crate) struct Participant {
    action: SupportedActivity,
    clip: Clip,
    skin: binding::Skin,
    matrices: Vec<SkinTransform>,
    moving_palette: Vec<usize>,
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
struct SurfaceRest {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
}
impl Participant {
    pub fn new(
        action: SupportedActivity,
        body: &mut HumanAssembly,
        h: &IndoorHuman,
    ) -> Option<Self> {
        let mut skin = body.activity_skin.take()?;
        let clip = Clip::new(&action, h, &body.local_joints, body.local_head_rotation);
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
            action,
            clip,
            skin,
            matrices,
            moving_palette,
            surfaces: default(),
            last: 0.,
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
        let phase = actor.action.phase(t);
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
        let frame = actor.clip.at(phase);
        for &i in &actor.moving_palette {
            actor.matrices[i] =
                SkinTransform::from_matrix(actor.skin.palette[i].matrix(&frame.bones));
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
                    .or_insert_with(|| SurfaceRest {
                        positions: mesh
                            .attribute(Mesh::ATTRIBUTE_POSITION)
                            .unwrap()
                            .as_float3()
                            .unwrap()
                            .to_vec(),
                        normals: mesh
                            .attribute(Mesh::ATTRIBUTE_NORMAL)
                            .unwrap()
                            .as_float3()
                            .unwrap()
                            .to_vec(),
                        tangents: match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
                            Some(VertexAttributeValues::Float32x4(v)) => v.clone(),
                            _ => vec![],
                        },
                    });
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = -lo;
                if let Some(VertexAttributeValues::Float32x3(points)) =
                    mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
                {
                    for ((out, &p), &i) in points.iter_mut().zip(&rest.positions).zip(indices) {
                        let m = &matrices[i as usize];
                        let p = if m.identity {
                            Vec3::from(p)
                        } else {
                            m.matrix.transform_point3(Vec3::from(p))
                        };
                        *out = p.to_array();
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                }
                if let Some(VertexAttributeValues::Float32x3(normals)) =
                    mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
                {
                    for ((out, &n), &i) in normals.iter_mut().zip(&rest.normals).zip(indices) {
                        *out = if matrices[i as usize].identity {
                            n
                        } else {
                            (matrices[i as usize].normal * Vec3::from(n))
                                .normalize_or(Vec3::Y)
                                .to_array()
                        };
                    }
                }
                if let Some(VertexAttributeValues::Float32x4(tangents)) =
                    mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT)
                {
                    for ((out, &v), &i) in tangents.iter_mut().zip(&rest.tangents).zip(indices) {
                        *out = if matrices[i as usize].identity {
                            v
                        } else {
                            matrices[i as usize]
                                .matrix
                                .transform_vector3(Vec3::new(v[0], v[1], v[2]))
                                .normalize_or(Vec3::X)
                                .extend(v[3])
                                .to_array()
                        };
                    }
                }
                *bb = Aabb::from_min_max(lo, hi);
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
