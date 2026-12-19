//! Admission against static triangle surfaces and conservative continuous swept
//! bounds. Reservations cover *all* progress values, so reversal and arbitrary
//! capture jumps do not weaken clearance or require runtime collision work.
use super::super::{layout::IndoorManifest, preparation::SceneGeometry};
use super::*;
mod arc;
mod hinge;
mod hull;
mod people;
mod planar;
mod rotor;
mod supported;
use hull::TriangleHull;

const ROTATION_STEP_RADIANS: f32 = 0.04;
const EMPTY_BOUNDS: Bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));

struct Triangle {
    p: [Vec3; 3],
    bounds: Bounds,
    centroid_sum: Vec3,
    part: usize,
}
impl Triangle {
    fn new(p: [Vec3; 3], part: usize) -> Self {
        Self {
            p,
            bounds: (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2])),
            centroid_sum: p[0] + p[1] + p[2],
            part,
        }
    }
}
struct CollisionPart {
    owner: Option<usize>,
    joint: Option<usize>,
    attachment: Option<Box<str>>,
    floor: bool,
    exercise_guard: bool,
}
struct Node {
    bounds: Bounds,
    range: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

#[derive(Clone, Copy)]
struct RestingContact {
    support: usize,
    height: f32,
    slides_on_lower_plane: bool,
}

#[derive(Clone, Copy)]
struct Sweep {
    local: Bounds,
    frame: Transform,
    shape: SweepShape,
}
#[derive(Clone, Copy)]
enum SweepShape {
    Box,
    Hull(TriangleHull),
    Rotor,
}
impl Sweep {
    fn world(self) -> Bounds {
        if matches!(self.shape, SweepShape::Rotor) {
            rotor::world_bounds(self.local, self.frame)
        } else {
            transformed(self.local, self.frame)
        }
    }
    fn intersects(self, triangle: [Vec3; 3]) -> bool {
        match self.shape {
            SweepShape::Box => triangle_box(triangle, self.local),
            SweepShape::Hull(h) => triangle_box(triangle, self.local) && h.intersects(triangle),
            SweepShape::Rotor => rotor::intersects(triangle, self.local),
        }
    }
}
struct Tree {
    triangles: Vec<Triangle>,
    parts: Vec<CollisionPart>,
    nodes: Vec<Node>,
}
fn bounds(points: impl Iterator<Item = Vec3>) -> Bounds {
    points.fold(EMPTY_BOUNDS, |(a, b), p| (a.min(p), b.max(p)))
}
fn union(a: Bounds, b: Bounds) -> Bounds {
    (a.0.min(b.0), a.1.max(b.1))
}
fn overlaps(a: Bounds, b: Bounds) -> bool {
    a.0.cmplt(b.1).all() && a.1.cmpgt(b.0).all()
}
fn transformed(b: Bounds, t: Transform) -> Bounds {
    bounds(corners(b).into_iter().map(|p| t.transform_point(p)))
}
fn corners((lo, hi): Bounds) -> [Vec3; 8] {
    std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        )
    })
}
impl Tree {
    fn new(scene: &IndoorManifest, g: &SceneGeometry) -> Self {
        Self::with_region(scene, g, None)
    }
    fn for_admission(scene: &IndoorManifest, g: &SceneGeometry) -> Self {
        if scene.generator_version < ROTOR_CARGO_VERSION
            || std::iter::once(&g.architecture)
                .chain(&g.objects)
                .flat_map(|a| &a.joints)
                .any(|j| {
                    !j.kind.continuous_rotor()
                        && j.kind != MotionKind::TeachingBoard
                        && j.hinged_panel.is_none()
                        && j.slide_bounds.is_none()
                        && !matches!(j.cloth_motion, Some(ClothMotion::ProjectionScreen { .. }))
                })
        {
            return Self::new(scene, g);
        }
        let assemblies = std::iter::once((Transform::IDENTITY, &g.architecture)).chain(
            scene
                .objects
                .iter()
                .zip(&g.objects)
                .filter(|(_, a)| !a.joints.is_empty())
                .map(|(o, a)| (o.transform(), a)),
        );
        // Bound all retries, including re-admission of a shortened operation.
        let region = assemblies
            .flat_map(|(tf, a)| {
                a.joints.iter().filter_map(move |j| {
                    if j.kind == MotionKind::TeachingBoard || j.hinged_panel.is_some() {
                        return hinge::search_bounds(a, j, tf);
                    }
                    if let Some(bounds) = &j.slide_bounds {
                        return Some(slide_sweep(**bounds, j.translation, tf).world());
                    }
                    let shapes = match j.cloth_motion {
                        Some(ClothMotion::ProjectionScreen { feed, .. }) => {
                            screen_sweeps(a, j, tf, feed, 1.)
                        }
                        _ => sweeps(a, j, tf),
                    };
                    shapes.into_iter().map(Sweep::world).reduce(union)
                })
            })
            .reduce(union);
        Self::with_region(scene, g, region)
    }
    fn with_region(scene: &IndoorManifest, g: &SceneGeometry, region: Option<Bounds>) -> Self {
        let assemblies = std::iter::once((None, Transform::IDENTITY, &g.architecture)).chain(
            scene
                .objects
                .iter()
                .zip(&g.objects)
                .map(|(o, a)| (Some(o.id), o.transform(), a)),
        );
        // People can visit the entire room. Count index triples, without
        // touching vertex data, before allocating the full triangle array.
        // Local mechanism queries retain only nearby triangles and must
        // never reserve space for a whole building.
        let mut triangles = Vec::new();
        if region.is_none() {
            let count = std::iter::once(&g.architecture)
                .chain(g.objects.iter().take(scene.objects.len()))
                .flat_map(|a| a.parts.values())
                .map(|part| part.indices.len() / 3)
                .sum();
            triangles.reserve_exact(count);
        }
        let mut parts = vec![];
        let mut world_vertices = Vec::new();
        for (owner, tf, a) in assemblies {
            let region = region.map(|bb| {
                let inverse = tf.compute_affine().inverse();
                let (lo, hi) = bounds(corners(bb).into_iter().map(|p| inverse.transform_point3(p)));
                // Leave room for roundoff between the local broad phase and
                // the world-to-sweep transform in the triangle narrow phase.
                (lo - 0.0001, hi + 0.0001)
            });
            for ((_, label), g) in &a.parts {
                let first = triangles.len();
                let part = parts.len();
                let faces = g.indices.as_chunks::<3>().0;
                if faces.is_empty() {
                    continue;
                }
                if let Some(bb) = region {
                    for tri in faces {
                        let p = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                        if overlaps((p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2])), bb) {
                            triangles.push(Triangle::new(p.map(|v| tf.transform_point(v)), part));
                        }
                    }
                } else {
                    // Architecture is already in room coordinates. Borrow
                    // those points directly and reuse one transformed vertex
                    // buffer for the remaining, object-local meshes.
                    let vertices: &[Vec3] = if owner.is_none() {
                        bytemuck::cast_slice(&g.positions)
                    } else {
                        world_vertices.clear();
                        world_vertices.extend(
                            g.positions
                                .iter()
                                .map(|&v| tf.transform_point(Vec3::from_array(v))),
                        );
                        &world_vertices
                    };
                    triangles.extend(
                        faces
                            .iter()
                            .map(|tri| Triangle::new(tri.map(|i| vertices[i as usize]), part)),
                    );
                }
                if triangles.len() > first {
                    parts.push(CollisionPart {
                        owner,
                        joint: tag(label),
                        attachment: label
                            .split('#')
                            .find(|s| s.starts_with("portal") || s.starts_with("contact_"))
                            .map(Box::from),
                        exercise_guard: label.contains("#exercise_guard"),
                        floor: matches!(
                            super::super::objects::part_label(label),
                            "floor" | "floormat"
                        ),
                    });
                }
            }
        }
        let mut result = Self {
            triangles,
            parts,
            nodes: vec![],
        };
        if !result.triangles.is_empty() {
            result.add_node(0..result.triangles.len());
        }
        result
    }
    fn add_node(&mut self, range: std::ops::Range<usize>) -> usize {
        let bb = self.triangles[range.clone()]
            .iter()
            .map(|t| t.bounds)
            .fold(EMPTY_BOUNDS, union);
        let id = self.nodes.len();
        self.nodes.push(Node {
            bounds: bb,
            range,
            children: None,
        });
        id
    }

    // Most mechanisms sweep only a small part of the room. Partition that
    // part on its first visit and reuse the children for all later actors.
    fn children(&mut self, id: usize) -> Option<[usize; 2]> {
        let node = &self.nodes[id];
        if node.children.is_some() || node.range.len() <= 12 {
            return node.children;
        }
        let range = node.range.clone();
        let bb = node.bounds;
        let d = bb.1 - bb.0;
        let axis = if d.x > d.y && d.x > d.z {
            0
        } else if d.y > d.z {
            1
        } else {
            2
        };
        let mid = range.start + range.len() / 2;
        self.triangles[range.clone()].select_nth_unstable_by(mid - range.start, |a, b| {
            a.centroid_sum[axis].total_cmp(&b.centroid_sum[axis])
        });
        let children = [
            self.add_node(range.start..mid),
            self.add_node(mid..range.end),
        ];
        self.nodes[id].children = Some(children);
        Some(children)
    }
    #[cfg(test)]
    fn hits(
        &mut self,
        sweep: Sweep,
        owner: Option<usize>,
        ids: &[usize],
        attachment: Option<&str>,
        floor: Option<f32>,
    ) -> bool {
        self.hits_context(
            sweep,
            sweep.world(),
            owner,
            ids,
            attachment,
            floor,
            None,
            &[],
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn hits_context(
        &mut self,
        sweep: Sweep,
        world_bounds: Bounds,
        owner: Option<usize>,
        ids: &[usize],
        attachment: Option<&str>,
        floor: Option<f32>,
        support: Option<RestingContact>,
        carried: &[usize],
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        // The BVH stores triangle bounds in world space. Keep grazing triangles
        // in the narrow phase, including roundoff under the inverse transform.
        let triangle_query = (world_bounds.0 - 0.0001, world_bounds.1 + 0.0001);
        let local_from_world = sweep.frame.compute_affine().inverse();
        // Median-split BVH depth is bounded by the number of bits in usize.
        // Keep the traversal stack local: fallback searches visit this hot path
        // thousands of times and must not allocate once per swept block.
        let mut stack = [0usize; usize::BITS as usize];
        let mut pending = 1;
        while pending > 0 {
            pending -= 1;
            let id = stack[pending];
            if !overlaps(world_bounds, self.nodes[id].bounds) {
                continue;
            }
            if let Some(children) = self.children(id) {
                stack[pending..pending + 2].copy_from_slice(&children);
                pending += 2;
                continue;
            }
            for t in &self.triangles[self.nodes[id].range.clone()] {
                if !overlaps(triangle_query, t.bounds) {
                    continue;
                }
                let part = &self.parts[t.part];
                if (!part.exercise_guard && part.owner.is_some_and(|o| carried.contains(&o)))
                    || support.is_some_and(|contact| {
                        // Slats have exposed edges under an object. A horizontal
                        // slide can touch their bevels without crossing them.
                        // Tray lips, posts and the tabletop still obstruct it.
                        part.owner == Some(contact.support)
                            && t.p.iter().all(|p| {
                                (p.y - contact.height).abs() < 0.0002
                                    || (contact.slides_on_lower_plane && p.y <= contact.height)
                            })
                    })
                    || (part.owner == owner && part.joint.is_some_and(|j| ids.contains(&j)))
                    || (floor.is_some_and(|height| {
                        part.floor && t.p.iter().all(|p| (p.y - height).abs() < 0.002)
                    }))
                    || (owner == part.owner
                        && part.joint.is_none()
                        && attachment.is_some()
                        && part.attachment.as_deref() == attachment)
                {
                    continue;
                }
                let p = t.p.map(|p| local_from_world.transform_point3(p));
                if sweep.intersects(p) {
                    return true;
                }
            }
        }
        false
    }
}
/// Separating axis theorem, including triangle edges and normal. A triangle's
/// large AABB alone must not reject a chair beside a diagonal wall/floor.
fn triangle_box(p: [Vec3; 3], (lo, hi): Bounds) -> bool {
    let center = (lo + hi) * 0.5;
    let half = (hi - lo) * 0.5;
    let p = p.map(|p| p - center);
    let edges = [p[1] - p[0], p[2] - p[1], p[0] - p[2]];
    let separated = |axis: Vec3| {
        let projected = p.map(|p| axis.dot(p));
        let r = half.dot(axis.abs());
        projected.iter().copied().fold(f32::INFINITY, f32::min) > r
            || projected.iter().copied().fold(f32::NEG_INFINITY, f32::max) < -r
    };
    ![Vec3::X, Vec3::Y, Vec3::Z, edges[0].cross(edges[1])]
        .into_iter()
        .chain(
            edges
                .into_iter()
                .flat_map(|e| [e.cross(Vec3::X), e.cross(Vec3::Y), e.cross(Vec3::Z)]),
        )
        .any(separated)
}

/// Fabric points move monotonically on vertical lines. The stock, weighted bar
/// and pull each get their own swept box so the narrow loop does not reserve
/// empty space under the whole rail.
fn screen_sweeps(
    a: &Assembly,
    joint: &Joint,
    tf: Transform,
    feed: RollerFeed,
    fraction: f32,
) -> Vec<Sweep> {
    joint
        .parts
        .iter()
        .map(|key| {
            let extent = |g: &Geometry| bounds(g.positions.iter().map(|p| Vec3::from_array(*p)));
            let (lo, hi) = extent(&a.parts[key]);
            let (end_lo, end_hi) = if let Some(g) = joint.morph.get(key) {
                let (a, b) = extent(g);
                (
                    feed.interpolate(lo, a, fraction),
                    feed.interpolate(hi, b, fraction),
                )
            } else {
                (
                    lo + joint.translation * fraction,
                    hi + joint.translation * fraction,
                )
            };
            Sweep {
                local: (lo.min(end_lo) - 0.0001, hi.max(end_hi) + 0.0001),
                frame: tf,
                shape: SweepShape::Box,
            }
        })
        .collect()
}

fn slide_sweep((lo, hi): Bounds, delta: Vec3, frame: Transform) -> Sweep {
    Sweep {
        local: (
            lo + delta.min(Vec3::ZERO) - 0.0001,
            hi + delta.max(Vec3::ZERO) + 0.0001,
        ),
        frame,
        shape: SweepShape::Box,
    }
}

fn admission_sweeps(a: &Assembly, joint: &Joint, tf: Transform, version: u32) -> Vec<Sweep> {
    if version >= MOBILE_FURNITURE_VERSION
        && (matches!(joint.kind, MotionKind::Chair | MotionKind::Cart)
            || (joint.kind == MotionKind::Prop && joint.contact != Contact::Free))
        && joint.axis == Vec3::Y
        && joint.effective_lift() == 0.
        && joint.morph.is_empty()
    {
        return planar::sweeps(a, joint, tf);
    }
    sweeps(a, joint, tf)
}

fn sweeps(a: &Assembly, joint: &Joint, tf: Transform) -> Vec<Sweep> {
    if let Some(bounds) = &joint.slide_bounds {
        return vec![slide_sweep(**bounds, joint.effective_translation(), tf)];
    }
    if let Some(leaf) = &joint.hinged_panel {
        let mut sweeps = hinge::panel_sweeps(leaf.bounds, joint, tf);
        if let Some(handle) = leaf.handle {
            sweeps.extend(hinge::panel_sweeps(handle, joint, tf));
        }
        return sweeps;
    }
    if let Some(ClothMotion::ProjectionScreen { feed, .. }) = joint.cloth_motion {
        return screen_sweeps(a, joint, tf, feed, joint.adjustment.morph);
    }
    let mut result = vec![];
    if joint.kind.continuous_rotor() {
        if joint.axis != Vec3::Y {
            return rotor::sweep(a, joint, tf).into_iter().collect();
        }
        // Bound the complete rotor at any speed, including many revolutions.
        // AABB vertices at finitely sampled angles cannot certify a fast rotor.
        let mut radius_squared = 0.0_f32;
        let (mut bottom, mut top) = (f32::INFINITY, f32::NEG_INFINITY);
        for vertex in joint.parts.iter().flat_map(|key| &a.parts[key].positions) {
            let point = Vec3::from_array(*vertex);
            radius_squared = radius_squared.max((point - joint.pivot).xz().length_squared());
            bottom = bottom.min(point.y);
            top = top.max(point.y);
        }
        if bottom > top {
            return result;
        }
        let radius = radius_squared.sqrt() + 0.0001;
        return vec![Sweep {
            local: (
                Vec3::new(
                    joint.pivot.x - radius,
                    bottom - 0.0001,
                    joint.pivot.z - radius,
                ),
                Vec3::new(joint.pivot.x + radius, top + 0.0001, joint.pivot.z + radius),
            ),
            frame: tf,
            shape: SweepShape::Box,
        }];
    }
    let local_from_assembly = joint.frame.compute_affine().inverse();
    let mut arc = None;
    let lift = joint.effective_lift();
    let angle = joint.effective_angle();
    let translation = joint.effective_translation();
    for key in &joint.parts {
        // Both projections of a pleat facet are monotone in the opening's
        // frame. Its endpoint bounds contain even a partially admitted draw.
        let cloth = joint
            .cloth_motion
            .filter(|law| law.applies(&key.1))
            .map(|law| law.at(joint.adjustment.morph));
        let g = &a.parts[key];
        // Local triangle blocks keep handles, hinge barrels and separate slats
        // from turning into a fictitious solid slab around the whole mechanism.
        // Thin articulated frames have nearby stationary carcasses. Large
        // triangle batches can enclose empty space and falsely reject every
        // possible angle. Bound each face for these compact mechanisms.
        let block = if matches!(
            joint.kind,
            MotionKind::Cabinet | MotionKind::Appliance | MotionKind::TeachingBoard
        ) || (joint.kind == MotionKind::Prop && joint.contact == Contact::Free)
        {
            3
        } else {
            96
        };
        for indices in g.indices.chunks(block) {
            if let Some(end) = joint.morph.get(key) {
                if indices
                    .iter()
                    .all(|&i| g.positions[i as usize] == end.positions[i as usize])
                {
                    continue;
                }
                let b = bounds(
                    indices
                        .iter()
                        .flat_map(|&i| {
                            let start = Vec3::from_array(g.positions[i as usize]);
                            [
                                start,
                                if let Some(sample) = cloth {
                                    sample.interpolate(
                                        start,
                                        Vec3::from_array(end.positions[i as usize]),
                                        joint.adjustment.morph,
                                    )
                                } else {
                                    start.lerp(
                                        Vec3::from_array(end.positions[i as usize]),
                                        joint.adjustment.morph,
                                    )
                                },
                            ]
                        })
                        .map(|p| local_from_assembly.transform_point3(p)),
                );
                result.push(Sweep {
                    local: b,
                    frame: tf.mul_transform(joint.frame),
                    shape: SweepShape::Box,
                });
            } else {
                if translation == Vec3::ZERO && angle == 0. && lift == 0. {
                    continue;
                }
                let b = bounds(indices.iter().map(|&i| {
                    local_from_assembly.transform_point3(Vec3::from_array(g.positions[i as usize]))
                }));
                if lift > 0. && angle == 0. && translation == Vec3::ZERO {
                    // A vertical pickup retraces the same segment. Its entire swept box
                    // is the rest box extruded to the apex, independent of easing.
                    let delta = local_from_assembly.transform_vector3(Vec3::Y * lift);
                    result.push(Sweep {
                        local: (
                            b.0 + delta.min(Vec3::ZERO) - 0.0001,
                            b.1 + delta.max(Vec3::ZERO) + 0.0001,
                        ),
                        frame: tf.mul_transform(joint.frame),
                        shape: SweepShape::Box,
                    });
                    continue;
                }
                let triangle = (block == 3).then(|| {
                    std::array::from_fn(|k| Vec3::from_array(g.positions[indices[k] as usize]))
                });
                arc.get_or_insert_with(|| arc::Arc::new(tf, joint)).append(
                    &mut result,
                    joint,
                    b,
                    triangle,
                );
            }
        }
    }
    result
}
#[cfg(test)]
fn sweep(a: &Assembly, joint: &Joint, tf: Transform) -> Vec<Bounds> {
    sweeps(a, joint, tf).into_iter().map(Sweep::world).collect()
}

/// Tight continuous path hulls, including cubic curvature between samples and
/// every original waypoint segment (short corners cannot disappear in sampling).
fn camera_reservations(scene: &IndoorManifest) -> Vec<Bounds> {
    use crate::camera::TrajectorySampler;
    let mut result = vec![];
    for c in &scene.cameras {
        if let Some(bounds) = c.ceiling_sweep_bounds() {
            result.push(bounds);
        }
        let mut path = c.runtime_trajectory();
        let clearance = super::super::layout::CAMERA_CLEARANCE.max(
            super::super::cameras::intrinsics::near_clearance(
                c.fov_degrees,
                c.aspect(scene.camera_aspect_ratio),
                c.principal_point_offset
                    .unwrap_or(scene.camera_settings.principal_point_jitter),
            ),
        );
        let (points, error) = match &path {
            TrajectorySampler::CubicBezier { positions, .. } => {
                let curvature = 6.
                    * (positions[0] - 2. * positions[1] + positions[2])
                        .length()
                        .max((positions[1] - 2. * positions[2] + positions[3]).length());
                (
                    (0..=32)
                        .map(|i| path.sample(i as f32 / 32.).translation)
                        .collect::<Vec<_>>(),
                    curvature / (8. * 32. * 32.),
                )
            }
            TrajectorySampler::WaypointPath { positions, .. } => (positions.clone(), 0.),
            _ => (vec![c.start, c.end], 0.),
        };
        let pad = Vec3::splat(clearance + error);
        result.extend(
            points
                .windows(2)
                .map(|p| (p[0].min(p[1]) - pad, p[0].max(p[1]) + pad)),
        );
    }
    result
}

/// Certify the full continuous footprint, including turns, on the existing
/// support. The normal layout gate understands round/cutout tabletops and islands.
fn support_clear(
    scene: &IndoorManifest,
    o: &super::super::layout::IndoorObject,
    shapes: &[Sweep],
) -> bool {
    let Some(support) = o.support.and_then(|id| scene.objects.get(id)) else {
        return false;
    };
    let inverse = support.transform().compute_affine().inverse();
    let (lo, hi) = bounds(shapes.iter().flat_map(|s| {
        corners(s.local).map(|p| inverse.transform_point3(s.frame.transform_point(p)))
    }));
    let mut proxy = o.clone();
    proxy.yaw = support.yaw;
    proxy.size = (hi - lo).with_y(o.size.y);
    proxy.position = support
        .transform()
        .transform_point((lo + hi) * 0.5)
        .with_y(o.position.y);
    scene.prop_clear(&proxy, support, 0.001)
}

pub(crate) fn prepare(scene: &mut IndoorManifest, geometry: &mut SceneGeometry) {
    prepare_fitted(scene, geometry, true);
}

pub(crate) fn prepare_world(scene: &mut IndoorManifest, geometry: &mut SceneGeometry) {
    prepare_fitted(scene, geometry, false);
}

fn prepare_fitted(
    scene: &mut IndoorManifest,
    geometry: &mut SceneGeometry,
    honor_existing_rig: bool,
) {
    let activities = !scene.supported_activities.is_empty()
        || scene
            .fast_human_motion
            .as_ref()
            .is_some_and(|m| !m.actors.is_empty());
    let mechanisms = scene.indoor_motion.is_some()
        && (!geometry.architecture.joints.is_empty()
            || geometry.objects.iter().any(|a| !a.joints.is_empty()));
    let (camera_bounds, mut people) = if activities || mechanisms {
        (
            if honor_existing_rig {
                camera_reservations(scene)
            } else {
                Vec::new()
            },
            scene.humans.iter().map(|p| p.bounds()).collect::<Vec<_>>(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut activity_tree = activities.then(|| Tree::new(scene, geometry));
    let (riders, walkers) = activity_tree
        .as_mut()
        .map_or_else(Default::default, |tree| {
            // Rechecking a fitted room can reject a previously admitted actor.
            // Only the clips admitted in this pass belong to the geometry.
            for body in &mut geometry.humans {
                body.fast_clip = None;
            }
            let riders = supported::admit(scene, geometry, tree, &camera_bounds, &mut people);
            let walkers = people::admit(scene, geometry, tree, &camera_bounds, &mut people);
            (riders, walkers)
        });
    let Some(report) = &scene.indoor_motion else {
        return;
    };
    let limit = report.policy.max_mechanisms;
    let expanded = scene.generator_version >= REPOSITION_RETURN_VERSION;
    let expanded_cycles = expanded
        && (report.policy.reposition_return_fraction > 0.
            || report.policy.covering_return_fraction > 0.);
    let cycles_enabled = scene.generator_version >= OPERATION_CYCLE_VERSION
        && (report.policy.operation_return_fraction > 0. || expanded_cycles);
    let independent_cargo = scene.generator_version >= ROTOR_CARGO_VERSION;
    let appearance = AppearanceTimeline::sample(scene, geometry, &report.policy);
    let report = scene.indoor_motion.as_mut().unwrap();
    if appearance.lights.iter().any(|l| {
        let c = l.curve;
        c.interval[0] == c.interval[1] || c.restore_interval.is_some()
    }) {
        report.version = 12;
    }
    if appearance
        .screens
        .iter()
        .any(|screen| screen.followup.is_some())
    {
        report.version = 15;
    }
    report.appearance = appearance;
    if !mechanisms {
        report.mechanisms.clear();
        return;
    }
    let cargo = mobility::cargo(scene, geometry);
    // Cargo proxies are constructed once, not once per fallback or mesh part.
    let cargo_geometry: Vec<_> = cargo
        .children
        .iter()
        .enumerate()
        .map(|(id, children)| {
            let mut a = Assembly::default();
            if children.is_empty() {
                return a;
            }
            let inverse = scene.objects[id].transform().compute_affine().inverse();
            for &child in children {
                let (lo, hi) = geometry.objects[child].bounds();
                let relative = Transform::from_matrix(
                    Mat4::from(inverse) * scene.objects[child].transform().to_matrix(),
                );
                a.part(Surface::Wood, "cargo").cuboid(
                    hi - lo,
                    0.,
                    relative.mul_transform(Transform::from_translation((lo + hi) * 0.5)),
                );
            }
            a
        })
        .collect();
    // The union is a broad phase. A furnishing, its rider and any cargo
    // must miss the person's rest pose and every section of the fitted path,
    // even when the movement clocks differ. Reuse admission's path indices.
    let walker_takes = scene
        .fast_human_motion
        .as_ref()
        .filter(|_| scene.generator_version >= 459 && !walkers.is_empty())
        .map(|m| m.actors.as_slice());
    let mut tree = activity_tree.unwrap_or_else(|| Tree::for_admission(scene, geometry));
    let mut reports = vec![];
    let mut reserved: Vec<(Bounds, Vec<Bounds>)> = vec![];
    let mut accepted = 0;
    let mut order = vec![];
    for (owner, a) in std::iter::once((None, &geometry.architecture)).chain(
        geometry
            .objects
            .iter()
            .enumerate()
            .map(|(i, a)| (Some(i), a)),
    ) {
        if owner.is_some_and(|id| {
            scene
                .fast_human_motion
                .as_ref()
                .is_some_and(|m| m.lifts(id))
        }) {
            continue;
        }
        if !independent_cargo && owner.and_then(|id| cargo.carrier_for[id]).is_some() {
            continue;
        }
        let mut index = 0;
        while index < a.joints.len() {
            let j = &a.joints[index];
            let count = if j.kind == MotionKind::Chair || j.coupled {
                a.joints[index..]
                    .iter()
                    .take_while(|other| {
                        other.kind == j.kind
                            && other.coupled == j.coupled
                            && other.attachment == j.attachment
                    })
                    .count()
            } else {
                1
            };
            // Stable per-mechanism priority prevents architecture from consuming
            // every slot before chairs/fans.
            let priority: u64 = stream(
                scene.seed ^ owner.map_or(u64::MAX, |i| i as u64),
                0x41444d49 ^ index as u64,
            )
            .random();
            order.push((priority, owner, index, count));
            index += count;
        }
    }
    // Resolve cart travel with all ordinary candidates first, preserving their
    // seeded relative priority. A parked cart then behaves like any other shelf.
    order.sort_by_key(|&(priority, owner, index, _)| {
        (
            owner.and_then(|id| cargo.carrier_for[id]).is_some(),
            priority,
            owner,
            index,
        )
    });
    let policy = &scene.indoor_motion.as_ref().unwrap().policy;
    for (_, owner, index, count) in order {
        if owner
            .and_then(|id| cargo.carrier_for[id])
            .is_some_and(|carrier| {
                geometry.objects[carrier]
                    .joints
                    .iter()
                    .any(|j| matches!(j.kind, MotionKind::Cart | MotionKind::Chair) && j.accepted)
            })
        {
            continue;
        }
        let tf = owner.map_or(Transform::IDENTITY, |i| scene.objects[i].transform());
        let a = match owner {
            None => &mut geometry.architecture,
            Some(i) => &mut geometry.objects[i],
        };
        let ids: Vec<_> = (index..index + count).collect();
        for &id in &ids {
            a.joints[id].adjustment = default();
            a.joints[id].accepted = false;
        }
        let j = &a.joints[index];
        let children = owner.map_or(&[][..], |id| cargo.children[id].as_slice());
        let grounded = j.contact != Contact::Free || j.kind == MotionKind::Chair;
        let connected = grounded
            && owner.is_some_and(|id| {
                scene.objects.iter().any(|o| {
                    o.kind == super::super::layout::ObjectKind::Cable
                        && [o.cable_target, o.interaction_target]
                            .into_iter()
                            .flatten()
                            .any(|target| target == id || children.contains(&target))
                })
            });
        let rider = owner.and_then(|id| {
            riders
                .iter()
                .find(|r| r.chair == id && j.kind == MotionKind::Chair)
        });
        let occupied = owner.is_some_and(|id| {
            scene.humans.iter().any(|h| {
                h.chair == Some(id) && rider.is_none_or(|r| scene.humans[r.index].id != h.id)
            }) || (grounded
                && j.kind != MotionKind::Cart
                && scene
                    .objects
                    .iter()
                    .any(|o| o.support == Some(id) && !children.contains(&o.id)))
        });
        let mut reason = if accepted >= limit {
            Some("mechanism_limit")
        } else if connected {
            Some("connected_cable")
        } else if occupied {
            Some("occupied_support")
        } else {
            None
        };
        let mut attempts = 0;
        let mut adaptation = None;
        let mut compact = vec![];
        if reason.is_none() {
            let resting = owner
                .filter(|_| j.contact == Contact::Surface)
                .and_then(|id| {
                    let o = &scene.objects[id];
                    Some(RestingContact {
                        support: o.support?,
                        height: tf.translation.y,
                        slides_on_lower_plane: j.translation.y == 0.
                            && j.axis.xz() == Vec2::ZERO
                            && matches!(
                                scene.support_plane(o),
                                Some(
                                    super::super::layout::SupportPlane::LowerShelf
                                        | super::super::layout::SupportPlane::Vise
                                        | super::super::layout::SupportPlane::Worktop
                                )
                            ),
                    })
                });
            let choices =
                proposals::candidates(&a.joints[index..index + count], scene.generator_version);
            for (adjustment, name) in choices {
                if rider.is_some_and(|r| !r.can_swivel)
                    && adjustment.rotation != 0.
                    && a.joints[index].angle != 0.
                {
                    reason = Some("rider_base_clearance");
                    continue;
                }
                attempts += 1;
                for &id in &ids {
                    a.joints[id].adjustment = adjustment;
                }
                let joint = &a.joints[index];
                let mut shapes: Vec<_> = ids
                    .iter()
                    .flat_map(|&i| admission_sweeps(a, &a.joints[i], tf, scene.generator_version))
                    .collect();
                if let Some(id) = owner.filter(|_| !children.is_empty()) {
                    let mut proxy = joint.clone();
                    proxy.parts = cargo_geometry[id].parts.keys().cloned().collect();
                    shapes.extend(admission_sweeps(
                        &cargo_geometry[id],
                        &proxy,
                        tf,
                        scene.generator_version,
                    ));
                }
                let seat_shapes = shapes.len();
                if let Some(r) = rider {
                    shapes.extend(planar::bounded_boxes(
                        joint,
                        tf,
                        std::iter::once(r.chair_local),
                    ));
                }
                let swept: Vec<_> = shapes.iter().map(|s| s.world()).collect();
                reason = if swept.is_empty() {
                    Some("no_travel")
                } else if ids.iter().any(|&id| {
                    a.joints[id]
                        .morph
                        .iter()
                        .any(|(k, g)| !validate_morph_to(&a.parts[k], g, adjustment.morph))
                }) {
                    Some("deformation_topology")
                } else if swept.iter().any(|&b| {
                    people.iter().enumerate().any(|(i, &p)| {
                        rider.is_none_or(|r| r.index != i)
                            && overlaps(b, p)
                            && walker_takes.is_none_or(|takes| {
                                !people::clear_of_walker(&walkers, takes, i, b, None)
                            })
                    })
                }) {
                    Some("static_person")
                } else if swept
                    .iter()
                    .any(|&b| camera_bounds.iter().any(|&p| overlaps(b, p)))
                {
                    Some("camera_path")
                } else if swept.iter().any(|&b| {
                    reserved.iter().any(|(all, parts)| {
                        overlaps(b, *all) && parts.iter().any(|&p| overlaps(b, p))
                    })
                }) {
                    Some("other_motion")
                } else if shapes.iter().zip(&swept).enumerate().any(
                    |(n, (&shape, &world_bounds))| {
                        tree.hits_context(
                            shape,
                            world_bounds,
                            owner,
                            &ids,
                            joint.attachment.as_deref(),
                            (joint.kind == MotionKind::Chair || joint.contact == Contact::Floor)
                                .then_some(tf.translation.y),
                            resting,
                            if n >= seat_shapes {
                                owner.as_slice()
                            } else {
                                children
                            },
                        )
                    },
                ) {
                    Some("static_geometry")
                } else if (joint.kind == MotionKind::Chair || joint.contact == Contact::Floor)
                    && swept
                        .iter()
                        .any(|&b| !scene.floor_support_clear(b.0.with_y(tf.translation.y), b.1))
                {
                    Some("uneven_floor")
                } else if owner.is_some_and(|id| {
                    joint.contact == Contact::Surface
                        && !support_clear(scene, &scene.objects[id], &shapes)
                }) {
                    Some("support_edge")
                } else {
                    None
                };
                if reason.is_none() {
                    compact = swept
                        .chunks(swept.len().div_ceil(32).max(1))
                        .map(|s| s.iter().copied().reduce(union).unwrap())
                        .collect();
                    adaptation = (name != "requested").then(|| name.to_owned());
                    break;
                }
            }
        }
        if reason.is_none() {
            accepted += 1;
            // Most independently moving items are far apart. Reject disjoint
            // mechanism bounds before scanning their detailed reservations.
            // This is exactly the same predicate as the flat scan.
            reserved.push((
                compact.iter().copied().reduce(union).unwrap(),
                compact.clone(),
            ));
        }
        let cycle = if reason.is_none() && cycles_enabled {
            OperationCycle::sample(&a.joints[index], policy, scene.generator_version)
        } else {
            None
        };
        for &id in &ids {
            a.joints[id].accepted = reason.is_none();
            a.joints[id].operation_cycle = cycle;
        }
        let j = &a.joints[index];
        reports.push(MechanismReport {
            rider_id: rider
                .filter(|_| reason.is_none())
                .map(|r| scene.humans[r.index].id),
            operation_cycle: cycle,
            locker_compartment: j.hinged_panel.as_ref().and_then(|p| p.source.locker()),
            laundry_pocket: j
                .washer_pocket
                .or_else(|| j.hinged_panel.as_ref().and_then(|p| p.source.laundry())),
            window_sash: j.hinged_panel.as_ref().and_then(|p| p.source.window()),
            object_id: owner,
            carried_object_ids: if reason.is_none() || !independent_cargo {
                children.to_vec()
            } else {
                vec![]
            },
            semantic_labels: ids
                .iter()
                .flat_map(|&i| a.joints[i].parts.iter())
                .map(|(_, label)| super::super::objects::part_label(label).to_owned())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect(),
            joint: index,
            linked_slides: if j.coupled
                && j.kind == MotionKind::Door
                && j.angle.abs() <= 1e-6
                && j.translation.length_squared() > 1e-8
            {
                ids[1..]
                    .iter()
                    .map(|&id| LinkedSlide {
                        joint: id,
                        translation_m: tf.rotation * a.joints[id].effective_translation(),
                        requested_translation_m: tf.rotation * a.joints[id].translation,
                    })
                    .collect()
            } else {
                Vec::new()
            },
            kind: j.kind,
            interval: if let Some(cycle) = cycle {
                [cycle.starts_at, cycle.returns_at]
            } else if j.kind.continuous_rotor() {
                [0., 1.]
            } else {
                j.interval
            },
            rejection: reason.map(str::to_owned),
            swept_bounds: compact,
            translation_m: tf.rotation * j.effective_translation(),
            angle_radians: j.effective_angle(),
            pivot: tf.transform_point(j.pivot),
            axis: tf.rotation * j.axis,
            attempts,
            adaptation,
            requested_translation_m: tf.rotation * j.translation,
            requested_angle_radians: j.angle,
            lift_m: if j.accepted { j.effective_lift() } else { 0. },
            requested_lift_m: j.lift_m,
            projection_screen_travel: match j.cloth_motion {
                Some(ClothMotion::ProjectionScreen { start_drop_m, .. }) => {
                    Some(ProjectionScreenTravel {
                        start_drop_m,
                        requested_end_drop_m: start_drop_m - j.translation.y,
                        end_drop_m: if j.accepted {
                            start_drop_m - j.effective_translation().y
                        } else {
                            start_drop_m
                        },
                    })
                }
                _ => None,
            },
        });
    }
    for report in &mut reports {
        for &child in &report.carried_object_ids {
            report.semantic_labels.extend(
                geometry.objects[child]
                    .parts
                    .keys()
                    .map(|(_, label)| super::super::objects::part_label(label).to_owned()),
            );
        }
        report.semantic_labels.sort();
        report.semantic_labels.dedup();
    }
    mobility::carry(scene, geometry, &cargo.children);
    reports.sort_by_key(|r| (r.object_id, r.joint));
    let report = scene.indoor_motion.as_mut().unwrap();
    if reports.iter().any(|m| m.kind == MotionKind::WasherSpin) {
        report.version = report.version.max(11);
    } else if reports.iter().any(|m| m.laundry_pocket.is_some()) {
        report.version = report.version.max(10);
    }
    if activities {
        report.version = report.version.max(13);
    }
    if expanded_cycles {
        report.version = report.version.max(14);
    }
    report.mechanisms = reports;
}

/// A linear vertex morph gives a quadratic area vector. Its projection onto
/// the original normal has an analytic minimum; positive area certifies that
/// no time between the endpoints contains a collapsed/inverted triangle.
#[cfg(test)]
pub(crate) fn validate_morph(a: &Geometry, b: &Geometry) -> bool {
    validate_morph_to(a, b, 1.)
}
fn validate_morph_to(a: &Geometry, b: &Geometry, amount: f32) -> bool {
    if a.indices != b.indices || a.positions.len() != b.positions.len() {
        return false;
    }
    a.indices.as_chunks::<3>().0.iter().all(|ids| {
        let p: [Vec3; 3] = std::array::from_fn(|i| Vec3::from_array(a.positions[ids[i] as usize]));
        let d: [Vec3; 3] = std::array::from_fn(|i| {
            (Vec3::from_array(b.positions[ids[i] as usize]) - p[i]) * amount
        });
        let u = p[1] - p[0];
        let v = p[2] - p[0];
        let du = d[1] - d[0];
        let dv = d[2] - d[0];
        let normal = u.cross(v);
        let area = normal.length();
        if area < 1e-12 {
            return false;
        }
        let normal = normal / area;
        let linear = (du.cross(v) + u.cross(dv)).dot(normal);
        let quadratic = du.cross(dv).dot(normal);
        let mut minimum = area.min(area + linear + quadratic);
        if quadratic > 0. {
            let t = (-linear / (2. * quadratic)).clamp(0., 1.);
            minimum = minimum.min(area + linear * t + quadratic * t * t);
        }
        minimum > area * 1e-4 && minimum.is_finite()
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mobility_tests;
