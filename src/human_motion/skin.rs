//! Prepare dressed Anny geometry once, then update only bone transforms. Baked
//! capture uses the identical four-weight deformation as the interactive GPU.
use super::{planning, validation, MotionPlan};
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    humans::{self, HumanSurface, IndoorHuman},
    layout::IndoorManifest,
};
use bevy::{mesh::VertexAttributeValues, prelude::*};
use burn_human::motion::AnnyMotionBinding;
use burn_human_motion::MotionClip;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

#[derive(Clone)]
pub struct SkinVertices {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tangents: Vec<[f32; 4]>,
    pub indices: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}
pub struct DeformedVertices {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Vec<[f32; 4]>,
}
impl SkinVertices {
    fn attach_to_feet(&mut self, feet: [usize; 2]) {
        let feet = feet.map(|i| u16::try_from(i).expect("foot index exceeds GPU skin format"));
        self.indices = self
            .positions
            .iter()
            .map(|p| [feet[usize::from(p.x > 0.)]; 4])
            .collect();
        self.weights = vec![[1., 0., 0., 0.]; self.positions.len()];
    }
    fn attach_to_joint(&mut self, joint: usize) {
        let joint = u16::try_from(joint).expect("joint index exceeds GPU skin format");
        self.indices = vec![[joint; 4]; self.positions.len()];
        self.weights = vec![[1.0, 0.0, 0.0, 0.0]; self.positions.len()];
    }
    /// Soft-mouth weights precede the rigid maxillary and mandibular arches.
    fn attach_dental_arches(&mut self, lower_start: usize, head: usize, jaw: usize) {
        let [head, jaw] =
            [head, jaw].map(|i| u16::try_from(i).expect("Anny joint exceeds GPU skin format"));
        self.indices.resize(lower_start, [head, 0, 0, 0]);
        self.indices.resize(self.positions.len(), [jaw, 0, 0, 0]);
        self.weights.resize(self.positions.len(), [1., 0., 0., 0.]);
    }
    fn attach_groom(&mut self, head: usize, torso: usize, groom_weights: &[u8]) {
        if groom_weights.is_empty() {
            self.attach_to_joint(head);
            return;
        }
        assert_eq!(groom_weights.len(), self.positions.len());
        self.indices = vec![[head as u16, torso as u16, 0, 0]; self.positions.len()];
        self.weights = groom_weights
            .iter()
            .map(|&w| {
                let t = f32::from(w) / 255.;
                [1. - t, t, 0., 0.]
            })
            .collect();
    }
    pub fn deform(&self, matrices: &[Mat4]) -> DeformedVertices {
        let mut p = Vec::with_capacity(self.positions.len());
        let mut n = Vec::with_capacity(p.capacity());
        let mut tangents = Vec::with_capacity(self.tangents.len());
        for i in 0..self.positions.len() {
            let m = blend(matrices, self.indices[i], self.weights[i]);
            p.push(m.transform_point3(self.positions[i]).to_array());
            n.push(
                (Mat3::from_mat4(m).inverse().transpose() * self.normals[i])
                    .normalize_or(Vec3::Y)
                    .to_array(),
            );
            // Match Bevy's skin_normals and mesh_tangent_local_to_world, including
            // the inverse transpose of the *blended* matrix, not each bone.
            if let Some(&t) = self.tangents.get(i) {
                tangents.push(
                    m.transform_vector3(Vec3::new(t[0], t[1], t[2]))
                        .normalize_or_zero()
                        .extend(t[3])
                        .to_array(),
                );
            }
        }
        DeformedVertices {
            positions: p,
            normals: n,
            tangents,
        }
    }
    pub fn attributes(&self, mesh: &mut Mesh) {
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(self.indices.clone()),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, self.weights.clone());
    }
}
pub fn blend(matrices: &[Mat4], ids: [u16; 4], weights: [f32; 4]) -> Mat4 {
    matrices[ids[0] as usize] * weights[0]
        + matrices[ids[1] as usize] * weights[1]
        + matrices[ids[2] as usize] * weights[2]
        + matrices[ids[3] as usize] * weights[3]
}

#[derive(Clone)]
pub struct MotionFrame {
    pub bones: Vec<Transform>,
    pub joints: Vec<Vec3>,
    pub bounds: (Vec3, Vec3),
}
pub struct MotionRig {
    pub parents: Vec<Option<usize>>,
    pub annotation_indices: [usize; 21],
    pub stature: f32,
    /// Bounds of all render vertices influenced by each bone, in bind space.
    pub local_bounds: Vec<Option<(Vec3, Vec3)>>,
}
impl MotionRig {
    pub(super) fn bounds(&self, bones: &[Transform]) -> Option<(Vec3, Vec3)> {
        let mut result: Option<(Vec3, Vec3)> = None;
        for (bone, bounds) in bones.iter().zip(&self.local_bounds) {
            let Some((lo, hi)) = bounds else { continue };
            let center = bone.transform_point((lo + hi) * 0.5);
            let matrix = Mat3::from_quat(bone.rotation) * Mat3::from_diagonal(bone.scale);
            let half = (hi - lo) * 0.5;
            let extent = matrix.x_axis.abs() * half.x
                + matrix.y_axis.abs() * half.y
                + matrix.z_axis.abs() * half.z;
            let next = (center - extent, center + extent);
            result = Some(result.map_or(next, |old| (old.0.min(next.0), old.1.max(next.1))));
        }
        result
    }

    fn joints(&self, bones: &[Transform]) -> Vec<Vec3> {
        let mut joints: Vec<_> = self
            .annotation_indices
            .iter()
            .map(|&i| bones[i].translation)
            .collect();
        joints[0] = (joints[13] + joints[17]) * 0.5;
        joints[2] = (joints[5] + joints[9]) * 0.5;
        joints[1] = joints[0].lerp(joints[2], 0.48);
        let offset = (joints[4] - joints[3]).normalize_or(Vec3::Y) * 0.055 * self.stature / 1.75;
        joints[4] += offset;
        joints
    }
}
impl MotionFrame {
    pub fn interpolate(&self, next: &Self, t: f32, rig: &MotionRig) -> Self {
        let mut bones: Vec<Transform> = Vec::with_capacity(self.bones.len());
        for (i, (a, b)) in self.bones.iter().zip(&next.bones).enumerate() {
            let transform = if let Some(parent) = rig.parents[i] {
                let pa = self.bones[parent];
                let pb = next.bones[parent];
                let local_a = pa.rotation.inverse() * a.rotation;
                let local_b = pb.rotation.inverse() * b.rotation;
                let offset_a = pa.rotation.inverse() * (a.translation - pa.translation) / pa.scale;
                let offset_b = pb.rotation.inverse() * (b.translation - pb.translation) / pb.scale;
                Transform {
                    translation: bones[parent].transform_point(offset_a.lerp(offset_b, t)),
                    rotation: (bones[parent].rotation * local_a.slerp(local_b, t)).normalize(),
                    scale: a.scale.lerp(b.scale, t),
                }
            } else {
                Transform {
                    translation: a.translation.lerp(b.translation, t),
                    rotation: a.rotation.slerp(b.rotation, t),
                    scale: a.scale.lerp(b.scale, t),
                }
            };
            bones.push(transform);
        }
        Self {
            joints: rig.joints(&bones),
            bounds: rig.bounds(&bones).unwrap_or((
                self.bounds.0.min(next.bounds.0),
                self.bounds.1.max(next.bounds.1),
            )),
            bones,
        }
    }
}
pub struct PreparedActor {
    pub rig: Arc<MotionRig>,
    pub plan: MotionPlan,
    pub parts: BTreeMap<HumanSurface, (Geometry, SkinVertices)>,
    pub inverse_bind: Vec<Mat4>,
    pub frames: Vec<MotionFrame>,
    pub clip: MotionClip,
    pub(super) motion_space: Option<planning::ModelMotionSpace>,
}

pub fn prepare(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    plan: MotionPlan,
    clip: MotionClip,
) -> Result<PreparedActor, String> {
    clip.validate().map_err(|e| e.to_string())?;
    if clip.frames.len() != plan.request.frames {
        return Err("motion frame count mismatch".into());
    }
    validation::validate_behavior(&plan, &clip)?;
    let (assembly, rest) = humans::body::build_rest(person);
    let body = humans::body::installed().ok_or("Anny reference unavailable")?;
    let binding =
        AnnyMotionBinding::new(&body, &rest.phenotype, &clip.rig).map_err(|e| e.to_string())?;
    let inverse_bind: Vec<_> = rest.bones.iter().map(|b| b.inverse()).collect();
    let labels = [
        "root",
        "spine04",
        "spine01",
        "neck01",
        "head",
        "upperarm01.L",
        "lowerarm01.L",
        "wrist.L",
        "finger3-1.L",
        "upperarm01.R",
        "lowerarm01.R",
        "wrist.R",
        "finger3-1.R",
        "upperleg01.L",
        "lowerleg01.L",
        "foot.L",
        "toe3-1.L",
        "upperleg01.R",
        "lowerleg01.R",
        "foot.R",
        "toe3-1.R",
    ];
    let joint_indices = labels.map(|n| binding.target.index(n).expect("Anny joint"));
    let mut rig = MotionRig {
        parents: binding.target.joints.iter().map(|j| j.parent).collect(),
        annotation_indices: joint_indices,
        stature: person.stature,
        local_bounds: Vec::new(),
    };
    let basis = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let mut frames = Vec::with_capacity(clip.frames.len());
    let obstacles = planning::obstacles(scene, person.id, plan.support_chair);
    let support = plan
        .support_chair
        .and_then(|id| scene.objects.iter().find(|o| o.id == id))
        .map(|chair| {
            super::contact::SupportSurface::new(
                &crate::scene::procedural_indoor::objects::build_manifest_object(scene, chair),
                chair.transform(),
            )
        });
    let validate = |vertices: &[Vec3], bounds| {
        validation::validate_positions(scene, vertices, bounds, &obstacles)?;
        if support
            .as_ref()
            .is_some_and(|s| vertices.iter().any(|&p| s.penetrates(p)))
        {
            return Err("body penetrates generated support chair geometry".to_string());
        }
        Ok(())
    };
    let vertex_positions = |bones: &[Transform]| -> Vec<Vec3> {
        let matrices: Vec<_> = bones
            .iter()
            .zip(&inverse_bind)
            .map(|(b, i)| b.to_matrix() * *i)
            .collect();
        rest.positions
            .iter()
            .enumerate()
            .map(|(i, &p)| blend(&matrices, rest.indices[i], rest.weights[i]).transform_point3(p))
            .collect()
    };
    let world_first = scene.fits_world_before_rig();
    let mut cameras: Vec<_> = scene
        .cameras
        .iter()
        .filter(|_| !world_first)
        .map(|c| c.runtime_trajectory())
        .collect();
    let mut posture = validation::WalkingPosture::default();
    let walking_actions = plan
        .prompt_recipe
        .as_ref()
        .filter(|r| r.gait.is_some())
        .map(|r| r.actions.as_slice());
    for (index, source) in clip.frames.iter().enumerate() {
        let expected = validation::expected_position(&plan, index).with_y(0.0);
        if source.root_translation.with_y(0.0).distance(expected) > 0.75 {
            return Err(format!(
                "frame {index}: generated root misses its timed waypoint corridor"
            ));
        }

        if validation::path_distance(source.root_translation, &plan) > 0.60 {
            return Err(
                "generated trajectory deviates more than 0.6 m from navigation corridor".into(),
            );
        }
        let mut source = source.clone();
        source.root_translation.y *= binding.root_height_scale;
        let pose = binding
            .mapping
            .retarget(&clip.rig, &binding.target, &source)
            .map_err(|e| e.to_string())?;
        let (positions, rotations) = binding.target.forward(&pose).map_err(|e| e.to_string())?;
        let offset = Vec3::new(source.root_translation.x, 0.0, source.root_translation.z)
            * (1.0 - rest.scale);
        let mut bones: Vec<_> = positions
            .iter()
            .zip(rotations)
            .map(|(p, q)| Transform {
                translation: basis * *p * rest.scale + offset,
                rotation: basis * q,
                scale: Vec3::splat(rest.scale),
            })
            .collect();
        let mut vertices = vertex_positions(&bones);
        let floor = vertices.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        if (source.foot_contacts.iter().any(|c| *c) && floor.abs() < 0.12)
            || (-0.06..0.0).contains(&floor)
        {
            for bone in &mut bones {
                bone.translation.y -= floor;
            }
            for p in &mut vertices {
                p.y -= floor;
            }
        }
        let frame_bounds = bounds(&vertices);
        validate(&vertices, frame_bounds).map_err(|e| format!("frame {index}: {e}"))?;
        let joints = rig.joints(&bones);
        if let Some(actions) = walking_actions {
            posture.check(actions, index, &joints, person.stature)?;
        }
        let frame = MotionFrame {
            bones,
            joints,
            bounds: frame_bounds,
        };
        if let Some(previous) = frames.last() {
            let previous: &MotionFrame = previous;
            let max_angle = previous
                .bones
                .iter()
                .zip(&frame.bones)
                .map(|(a, b)| a.rotation.angle_between(b.rotation))
                .fold(0.0, f32::max);
            let max_step = previous
                .bones
                .iter()
                .zip(&frame.bones)
                .map(|(a, b)| a.translation.distance(b.translation))
                .fold(0.0, f32::max);
            let steps = ((max_angle / 0.15).max(max_step / 0.08).ceil() as usize).max(2);
            if steps > 8 {
                return Err(format!("frame {index}: discontinuous generated pose"));
            }
            for k in 1..steps {
                let between = previous.interpolate(&frame, k as f32 / steps as f32, &rig);
                let p = vertex_positions(&between.bones);
                validate(&p, bounds(&p))
                    .map_err(|e| format!("between frames {} and {index}: {e}", index - 1))?;
            }
        }
        let time = index as f32 / (clip.frames.len() - 1) as f32;
        if cameras
            .iter_mut()
            .any(|c| validation::point_inside(c.sample(time).translation, frame_bounds, 0.10))
        {
            return Err(format!("frame {index}: camera intersects moving person"));
        }
        frames.push(frame);
    }
    // Transfer the original Anny weights to garment seam vertices and attached
    // details using a rest-space spatial grid; no nearest-neighbour search runs
    // during playback. Identical seam positions receive identical weights.
    let cell = |v: Vec3| {
        (
            (v.x / 0.04).floor() as i32,
            (v.y / 0.04).floor() as i32,
            (v.z / 0.04).floor() as i32,
        )
    };
    let mut grid: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, &p) in rest.positions.iter().enumerate() {
        grid.entry(cell(p)).or_default().push(i);
    }
    let nearest = |p: Vec3| {
        let (x, y, z) = cell(p);
        let mut best = (f32::INFINITY, 0);
        for dx in -2..=2 {
            for dy in -2..=2 {
                for dz in -2..=2 {
                    if let Some(ids) = grid.get(&(x + dx, y + dy, z + dz)) {
                        for &i in ids {
                            let d = p.distance_squared(rest.positions[i]);
                            if d < best.0 {
                                best = (d, i);
                            }
                        }
                    }
                }
            }
        }
        if !best.0.is_finite() {
            for (i, &v) in rest.positions.iter().enumerate() {
                let d = p.distance_squared(v);
                if d < best.0 {
                    best = (d, i);
                }
            }
        }
        best.1
    };
    let parts: BTreeMap<_, (Geometry, SkinVertices)> = assembly
        .parts
        .into_iter()
        .filter(|(_, geometry)| !geometry.indices.is_empty())
        .map(|(surface, g)| {
            let positions: Vec<_> = g.positions.iter().copied().map(Vec3::from_array).collect();
            // Groom roots are attached explicitly to the head. Supported lower
            // lengths blend to the torso; nearest-vertex transfer can accidentally
            // attach a ponytail root to the neck or shoulder.
            let rigid_head = matches!(
                surface,
                HumanSurface::Hair
                    | HumanSurface::Brow
                    | HumanSurface::Eyewear
                    | HumanSurface::Lens
            );
            let rigid_shoes = matches!(
                surface,
                HumanSurface::Shoes | HumanSurface::Sole | HumanSurface::ShoeDetail
            );
            let arches = rest.dental_starts.filter(|_| surface == HumanSurface::Lip);
            let (indices, weights): (Vec<_>, Vec<_>) = if rigid_head || rigid_shoes {
                (Vec::new(), Vec::new())
            } else {
                // Soft surfaces inherit Anny's fitted source weights. A tooth
                // beside the tongue must stay fixed to its own dental arch.
                let soft = arches.map_or(positions.len(), |[upper, _]| upper);
                positions[..soft]
                    .iter()
                    .map(|&p| {
                        let i = nearest(p);
                        (rest.indices[i], rest.weights[i])
                    })
                    .unzip()
            };
            let mut skin = SkinVertices {
                positions,
                normals: g.normals.iter().copied().map(Vec3::from_array).collect(),
                tangents: Vec::new(),
                indices,
                weights,
            };
            if let Some([_, lower]) = arches {
                skin.attach_dental_arches(
                    lower,
                    joint_indices[4],
                    binding.target.index("jaw").expect("Anny mandible"),
                );
            } else if surface == HumanSurface::Hair {
                skin.attach_groom(
                    joint_indices[4],
                    joint_indices[2],
                    &assembly.groom_binding.torso_weights,
                );
            } else if rigid_head {
                skin.attach_to_joint(joint_indices[4]);
            }
            if rigid_shoes {
                skin.attach_to_feet([joint_indices[15], joint_indices[19]]);
            }
            (surface, (g, skin))
        })
        .collect();
    // Linear blend skinning is a convex combination of transformed vertices.
    // The union of their per-bone bounds encloses clothing, hair and accessories
    // at arbitrary interpolated times, without a CPU mesh pass in the viewer.
    rig.local_bounds = vec![None; inverse_bind.len()];
    for (_, skin) in parts.values() {
        for (i, &p) in skin.positions.iter().enumerate() {
            for (&bone, &weight) in skin.indices[i].iter().zip(&skin.weights[i]) {
                if weight <= 0.0 {
                    continue;
                }
                let bone = bone as usize;
                let q = inverse_bind[bone].transform_point3(p);
                let old = rig.local_bounds[bone];
                rig.local_bounds[bone] =
                    Some(old.map_or((q, q), |(lo, hi)| (lo.min(q), hi.max(q))));
            }
        }
    }
    for frame in &mut frames {
        frame.bounds = rig
            .bounds(&frame.bones)
            .ok_or("motion actor has no render vertices")?;
    }
    let reservations: Vec<_> = scene
        .indoor_motion
        .iter()
        .flat_map(|m| m.reservations())
        .collect();
    let motion_space = super::temporal::validate(
        &frames,
        &rig,
        &reservations,
        world_first.then_some(person.id),
    )?;
    // RestSkin is the dressed Anny surface, not its collars, hair, eyewear and
    // seam additions. Test the actual render vertices whenever their expanded
    // bounds could touch an obstacle, support or envelope. This runs only during
    // clip admission; playback still uploads only bone matrices.
    let check_render_geometry = |frame: &MotionFrame| -> Result<(), String> {
        let broad = frame.bounds;
        let touches_envelope = broad.0.y < -0.025
            || broad.1.y > scene.room_size.y - 0.03
            || scene.envelope.as_ref().is_some_and(|e| {
                [
                    Vec2::new(broad.0.x, broad.0.z),
                    Vec2::new(broad.0.x, broad.1.z),
                    Vec2::new(broad.1.x, broad.0.z),
                    Vec2::new(broad.1.x, broad.1.z),
                ]
                .into_iter()
                .any(|p| {
                    p.y < scene.room_size.z * 0.5 - 0.02
                        && (!crate::scene::procedural_indoor::envelope::polygon::contains(
                            &e.footprint,
                            p,
                            0.005,
                        ) || broad.0.y < e.floor_height(p) - 0.025
                            || broad.1.y > scene.ceiling_height(p) - 0.03)
                })
            });
        if !touches_envelope
            && support.is_none()
            && !obstacles
                .iter()
                .any(|&b| validation::bounds_overlap(broad, b))
        {
            return Ok(());
        }
        let matrices: Vec<_> = frame
            .bones
            .iter()
            .zip(&inverse_bind)
            .map(|(b, i)| b.to_matrix() * *i)
            .collect();
        let vertices: Vec<_> = parts
            .values()
            .flat_map(|(_, skin)| {
                skin.positions.iter().enumerate().map(|(i, &p)| {
                    blend(&matrices, skin.indices[i], skin.weights[i]).transform_point3(p)
                })
            })
            .collect();
        validate(&vertices, bounds(&vertices))
    };
    for (i, frame) in frames.iter().enumerate() {
        check_render_geometry(frame)
            .map_err(|e| format!("render attachments at frame {i}: {e}"))?;
        if i == 0 {
            continue;
        }
        let previous = &frames[i - 1];
        let angle = previous
            .bones
            .iter()
            .zip(&frame.bones)
            .map(|(a, b)| a.rotation.angle_between(b.rotation))
            .fold(0.0, f32::max);
        let step = previous
            .bones
            .iter()
            .zip(&frame.bones)
            .map(|(a, b)| a.translation.distance(b.translation))
            .fold(0.0, f32::max);
        let samples = ((angle / 0.15).max(step / 0.08).ceil() as usize).max(2);
        for k in 1..samples {
            let between = previous.interpolate(frame, k as f32 / samples as f32, &rig);
            check_render_geometry(&between)
                .map_err(|e| format!("render attachments between frames {} and {i}: {e}", i - 1))?;
        }
    }
    Ok(PreparedActor {
        motion_space,
        rig: Arc::new(rig),
        plan,
        parts,
        inverse_bind,
        frames,
        clip,
    })
}

fn bounds(vertices: &[Vec3]) -> (Vec3, Vec3) {
    (
        vertices
            .iter()
            .copied()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min),
        vertices
            .iter()
            .copied()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_dental_arches_follow_the_learned_rigs_head_and_jaw() {
        let person = IndoorManifest::generate_with_humans(12, default(), 0.35, 0, 1.)
            .unwrap()
            .humans
            .remove(0);
        let (assembly, rest) = humans::body::build_rest(&person);
        let [upper, lower] = rest.dental_starts.expect("new actor has dentition");
        let body = humans::body::installed().unwrap();
        let (labels, _) = body.bone_hierarchy();
        let [head, jaw] =
            ["head", "jaw"].map(|name| labels.iter().position(|n| n == name).unwrap());
        let mouth = &assembly.parts[&HumanSurface::Lip];
        let mut skin = SkinVertices {
            positions: mouth
                .positions
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            normals: mouth
                .normals
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            tangents: Vec::new(),
            indices: vec![[0; 4]; upper],
            weights: vec![[1., 0., 0., 0.]; upper],
        };
        skin.attach_dental_arches(lower, head, jaw);
        let mut matrices = vec![Mat4::IDENTITY; rest.bones.len()];
        matrices[head] = Mat4::from_rotation_y(0.28);
        let jaw_pivot = rest.bones[jaw].transform_point3(Vec3::ZERO);
        matrices[jaw] = matrices[head]
            * Mat4::from_translation(jaw_pivot)
            * Mat4::from_rotation_x(-0.19)
            * Mat4::from_translation(-jaw_pivot);
        let deformed = skin.deform(&matrices);
        assert!(upper > 0 && lower > upper && skin.positions.len() > lower);
        let mut jaw_travel = 0.0_f32;
        for (i, (&p, &q)) in skin.positions.iter().zip(&deformed.positions).enumerate() {
            let id = if i < upper {
                0
            } else if i < lower {
                head
            } else {
                jaw
            };
            assert!(Vec3::from(q).distance(matrices[id].transform_point3(p)) < 1e-6);
            if i >= lower {
                jaw_travel =
                    jaw_travel.max(Vec3::from(q).distance(matrices[head].transform_point3(p)));
            }
        }
        assert!(jaw_travel > 0.004);
    }
    #[test]
    fn motion_bind_hair_is_grounded_with_the_skin_and_independent_of_the_static_pose() {
        use crate::scene::procedural_indoor::layout::IndoorLayout;
        let room =
            IndoorManifest::generate_with_humans(120, IndoorLayout::Hallway, 0.4, 2, 0.8).unwrap();
        let mut person = room.humans[0].clone();
        person.hairstyle = 8;
        let hair = |person: &IndoorHuman| {
            humans::body::build_rest(person).0.parts[&HumanSurface::Hair]
                .positions
                .clone()
        };
        let original = hair(&person);
        assert!(!original.is_empty());
        assert!(original.iter().all(|p| p[1] < person.stature + 0.20));
        for joint in &mut person.joints {
            *joint += Vec3::new(0.1, -0.30, -0.12);
        }
        assert_eq!(original, hair(&person));
    }
    #[test]
    fn constructed_shoes_keep_their_shape_when_the_toes_bend() {
        let person = IndoorManifest::generate_with_humans(12, default(), 0.35, 0, 1.)
            .unwrap()
            .humans
            .remove(0);
        let (assembly, rest) = humans::body::build_rest(&person);
        let body = humans::body::installed().unwrap();
        let (labels, _) = body.bone_hierarchy();
        let feet =
            ["foot.L", "foot.R"].map(|n| labels.iter().position(|label| label == n).unwrap());
        let mut transforms = vec![Mat4::IDENTITY; rest.bones.len()];
        for (i, name) in labels.iter().enumerate() {
            if name.starts_with("toe") {
                transforms[i] = Mat4::from_rotation_x(1.2);
            }
        }
        for surface in [
            HumanSurface::Shoes,
            HumanSurface::Sole,
            HumanSurface::ShoeDetail,
        ] {
            let g = &assembly.parts[&surface];
            let mut skin = SkinVertices {
                positions: g.positions.iter().copied().map(Vec3::from_array).collect(),
                normals: g.normals.iter().copied().map(Vec3::from_array).collect(),
                tangents: Vec::new(),
                indices: Vec::new(),
                weights: Vec::new(),
            };
            skin.attach_to_feet(feet);
            let deformed = skin.deform(&transforms);
            for (p, q) in skin.positions.iter().zip(&deformed.positions) {
                assert!(p.distance(Vec3::from_array(*q)) < 1e-6);
            }
            assert!(skin
                .indices
                .iter()
                .zip(&skin.positions)
                .all(|(ids, p)| ids[0] as usize == feet[usize::from(p.x > 0.)]));
        }
    }
    #[test]
    fn loose_hair_roots_stay_on_the_shaped_scalp_during_head_motion() {
        use humans::hair::HairStyle;
        let mut person = IndoorManifest::generate_with_humans(3010, default(), 0.65, 0, 0.85)
            .unwrap()
            .humans
            .remove(0);
        for style in [HairStyle::CurlyLong, HairStyle::Locs] {
            person.set_hairstyle(style);
            let program = &mut person.appearance.as_mut().unwrap().hair_program;
            program.drop_m = 0.42;
            if let Some(cut) = &mut program.loc_cut {
                cut.length_fraction = 1.;
            }
            assert_roots_stay_on_scalp(&person, None);
        }
    }

    #[test]
    fn braided_roots_track_the_fitted_head_at_high_and_low_gathers() {
        use humans::hair::HairStyle;
        let mut person = IndoorManifest::generate_with_humans(3011, default(), 0.65, 0, 0.85)
            .unwrap()
            .humans
            .remove(0);
        for (style, roots) in [(HairStyle::Braid, 1), (HairStyle::TwinBraids, 2)] {
            person.set_hairstyle(style);
            for height in [0.06, 0.5, 0.91] {
                let p = &mut person.appearance.as_mut().unwrap().hair_program;
                p.tie_height = height;
                p.drop_m = 0.44;
                assert_roots_stay_on_scalp(&person, Some(roots));
            }
        }
    }

    fn assert_roots_stay_on_scalp(person: &IndoorHuman, braids: Option<usize>) {
        let (mut assembly, rest) = humans::body::build_rest(person);
        let body = humans::body::installed().unwrap();
        let (labels, _) = body.bone_hierarchy();
        let index = |name| labels.iter().position(|label| label == name).unwrap();
        let head = index("head");
        let torso = index("spine01");
        let pivot = rest.bones[head].transform_point3(Vec3::ZERO);
        let g = assembly.parts.remove(&HumanSurface::Hair).unwrap();
        // Loose-cut UVs continue the crown chart. On plaits and individual
        // locs, V is metric distance and identifies every buried root ring.
        let fall = &g.indices[assembly.groom_binding.fall_indices.clone()];
        let top = fall
            .iter()
            .map(|&i| g.positions[i as usize][1])
            .fold(f32::NEG_INFINITY, f32::max);
        let roots: std::collections::BTreeSet<_> = fall
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| {
                if braids.is_some() || person.hairstyle == humans::hair::HairStyle::Locs as u8 {
                    g.uvs[i][1] == 0.
                } else {
                    g.positions[i][1] > top - 0.037 * person.stature / 1.75
                }
            })
            .collect();
        let width = roots
            .iter()
            .map(|&i| g.positions[i][0])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        if let Some(count) = braids {
            // The fitted mesh duplicates vertices at UV seams and sharp caps.
            // Each lock has eight distinct perimeter points and its cap centre.
            let points: std::collections::BTreeSet<_> = roots
                .iter()
                .map(|&i| g.positions[i].map(f32::to_bits))
                .collect();
            assert_eq!(points.len(), count * 3 * 9, "missing a braided root");
            if count == 2 {
                assert!(width.1 - width.0 > 0.045, "twin roots overlap");
            }
        } else {
            assert!(
                roots.len() >= 60 && width.1 - width.0 > 0.075,
                "expected roots on both sides of the crown"
            );
            if person.hairstyle == humans::hair::HairStyle::Locs as u8 {
                let min_y = roots
                    .iter()
                    .map(|&i| g.positions[i][1])
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    top - min_y > 0.044 * person.stature / 1.75,
                    "loc roots collapsed to one row"
                );
            }
        }
        let mut skin = SkinVertices {
            positions: g.positions.iter().copied().map(Vec3::from_array).collect(),
            normals: g.normals.iter().copied().map(Vec3::from_array).collect(),
            tangents: Vec::new(),
            indices: Vec::new(),
            weights: Vec::new(),
        };
        skin.attach_groom(head, torso, &assembly.groom_binding.torso_weights);
        assert!(
            skin.weights.iter().any(|w| w[1] > 0.99),
            "missing shoulder-supported lengths"
        );
        let scalp: Vec<_> = rest
            .positions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                (rest.indices[i][0] as usize == head && rest.weights[i][0] > 0.99).then_some((i, p))
            })
            .collect();
        let nearest: Vec<_> = roots
            .iter()
            .map(|&i| {
                let root = skin.positions[i];
                *scalp
                    .iter()
                    .min_by(|a, b| {
                        root.distance_squared(a.1)
                            .total_cmp(&root.distance_squared(b.1))
                    })
                    .unwrap()
            })
            .collect();
        let turn = Quat::from_rotation_y(1.1) * Quat::from_rotation_x(-0.55);
        let mut max_drift = 0.0_f32;
        for t in [0., 0.25, 0.5, 0.75, 1.] {
            let translate = Mat4::from_translation(Vec3::new(0.8, -0.45, 0.65) * t);
            let mut matrices = vec![translate; rest.bones.len()];
            let head_matrix = translate
                * Mat4::from_translation(pivot)
                * Mat4::from_quat(Quat::IDENTITY.slerp(turn, t))
                * Mat4::from_translation(-pivot);
            matrices[head] = head_matrix;
            let moved = skin.deform(&matrices);
            for (&i, &(j, p)) in roots.iter().zip(&nearest) {
                assert_eq!(skin.weights[i][0], 1., "lock root follows torso");
                let gap = Vec3::from_array(moved.positions[i]).distance(
                    blend(&matrices, rest.indices[j], rest.weights[j]).transform_point3(p),
                );
                max_drift = max_drift.max((gap - skin.positions[i].distance(p)).abs());
                assert!(
                    gap < 0.025,
                    "lock root {i} at {:?} is {gap:.3} m from the shaped head at {p:?}",
                    skin.positions[i]
                );
            }
        }
        assert!(
            max_drift < 0.002,
            "motion changed the root-to-scalp gap by {max_drift:.5} m"
        );
        if braids.is_some() {
            println!(
                "braid roots: {} probes, max gap change {:.3} mm",
                roots.len(),
                max_drift * 1000.
            );
        }
    }
    #[test]
    fn long_hair_roots_follow_the_head_and_supported_ends_follow_the_torso() {
        let scene = crate::scene::procedural_indoor::layout::IndoorManifest::generate_with_humans(
            31,
            crate::scene::procedural_indoor::layout::IndoorLayout::Mixed,
            0.5,
            1,
            0.7,
        )
        .unwrap();
        let mut person = scene.humans[0].clone();
        person.hairstyle = 8;
        let mut vertices = SkinVertices {
            positions: vec![
                Vec3::new(0.08, 1.70, 0.),
                Vec3::new(0.08, 1.48, 0.),
                Vec3::new(0.08, 1.22, 0.),
            ],
            normals: vec![Vec3::Z; 3],
            tangents: Vec::new(),
            indices: Vec::new(),
            weights: Vec::new(),
        };
        let weights: Vec<_> = vertices
            .positions
            .iter()
            .map(|p| {
                (255. * humans::hair::torso_weight(person.hairstyle, 1.62 - p.y, person.stature))
                    .round() as u8
            })
            .collect();
        vertices.attach_groom(0, 1, &weights);
        assert_eq!(vertices.weights[0], [1., 0., 0., 0.]);
        assert_eq!(vertices.weights[2], [0., 1., 0., 0.]);
        assert!(vertices.weights[1][0] > 0. && vertices.weights[1][1] > 0.);
        let turn = Mat4::from_quat(Quat::from_rotation_y(0.8));
        let shifted = vertices.deform(&[turn, Mat4::IDENTITY]);
        assert!(
            Vec3::from_array(shifted.positions[0])
                .distance(turn.transform_point3(vertices.positions[0]))
                < 1e-6
        );
        assert_eq!(
            Vec3::from_array(shifted.positions[2]),
            vertices.positions[2]
        );
        assert!(shifted
            .normals
            .iter()
            .all(|n| Vec3::from_array(*n).is_finite()));
    }
    #[test]
    fn baked_normals_and_tangents_match_bevy_skinning_convention() {
        let source = SkinVertices {
            positions: vec![Vec3::X],
            normals: vec![Vec3::Y],
            tangents: vec![[1.0, 0.0, 0.0, -1.0]],
            indices: vec![[0, 1, 0, 0]],
            weights: vec![[0.35, 0.65, 0.0, 0.0]],
        };
        let matrices = [
            Mat4::IDENTITY,
            Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, 1.8, 0.6),
                Quat::from_rotation_z(1.1),
                Vec3::Z,
            ),
        ];
        let deformed = source.deform(&matrices);
        let m = blend(&matrices, source.indices[0], source.weights[0]);
        assert!(
            Vec3::from_array(deformed.positions[0]).distance(m.transform_point3(Vec3::X)) < 1e-6
        );
        let n = Vec3::from_array(deformed.normals[0]);
        let tangent = Vec4::from_array(deformed.tangents[0]);
        assert!(n.dot(tangent.truncate()).abs() < 1e-6);
        assert!((n.length() - 1.0).abs() < 1e-6);
        assert_eq!(tangent.w, -1.0);
    }
    #[test]
    fn interpolation_has_continuous_endpoints_with_changing_local_offsets() {
        let rig = MotionRig {
            parents: vec![None, Some(0)],
            annotation_indices: [1; 21],
            stature: 1.75,
            local_bounds: vec![None, None],
        };
        let frame = |offset: f32, angle: f32| {
            let rotation = Quat::from_rotation_z(angle);
            MotionFrame {
                bones: vec![
                    Transform::from_rotation(rotation),
                    Transform::from_translation(rotation * Vec3::X * offset)
                        .with_rotation(rotation),
                ],
                joints: vec![],
                bounds: (Vec3::ZERO, Vec3::ZERO),
            }
        };
        let a = frame(0.35, 0.1);
        let b = frame(0.38, 0.5);
        let c = frame(0.36, 0.8);
        for t in [0.0, 0.5, 0.9999, 1.0] {
            let f = a.interpolate(&b, t, &rig);
            assert!((f.bones[1].translation.length() - (0.35 + 0.03 * t)).abs() < 1e-6);
        }
        let before = a.interpolate(&b, 1.0, &rig);
        let after = b.interpolate(&c, 0.0, &rig);
        assert!(
            before.bones[1]
                .translation
                .distance(after.bones[1].translation)
                < 1e-6
        );
        assert!(
            before.bones[1]
                .rotation
                .angle_between(after.bones[1].rotation)
                < 1e-6
        );
    }

    #[test]
    fn interpolation_preserves_bone_lengths_and_encloses_deformed_render_vertices() {
        let rig = MotionRig {
            parents: vec![None, Some(0)],
            annotation_indices: [1; 21],
            stature: 1.75,
            local_bounds: vec![None, Some((Vec3::ZERO, Vec3::Y * 0.2))],
        };
        let frame = |angle| {
            let rotation = Quat::from_rotation_y(angle);
            MotionFrame {
                bones: vec![
                    Transform::from_rotation(rotation),
                    Transform::from_translation(rotation * Vec3::X).with_rotation(rotation),
                ],
                joints: vec![],
                bounds: (Vec3::ZERO, Vec3::ZERO),
            }
        };
        let a = frame(0.0);
        let b = frame(2.7);
        for i in 0..=100 {
            let f = a.interpolate(&b, i as f32 / 100.0, &rig);
            assert!((f.bones[0].translation.distance(f.bones[1].translation) - 1.0).abs() < 1e-5);
            let p = f.bones[1].transform_point(Vec3::Y * 0.2);
            assert!(p.cmpge(f.bounds.0 - Vec3::splat(1e-5)).all());
            assert!(p.cmple(f.bounds.1 + Vec3::splat(1e-5)).all());
        }
    }
}
