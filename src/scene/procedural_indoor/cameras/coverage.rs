//! Cheap first-surface visibility proposals. Rendered labels remain the oracle.
//! Glazing blocks labels, matching the dataset's annotation policy.
use super::super::envelope::EnvelopeProgram;
use crate::scene::procedural_indoor::layout::{IndoorCamera, IndoorManifest};
use bevy::prelude::*;
use std::collections::BTreeMap;
mod admission;
mod content;
mod index;
mod partitions;
mod portals;
mod rays;
mod subjects;
mod triangles;

const MAX_DOMINANT_CONTENT_RAYS: usize = 28;

fn content_guaranteed(
    counts: &BTreeMap<&str, usize>,
    remaining: usize,
    require_person: bool,
    subject: Option<fn(&str) -> bool>,
) -> bool {
    counts.values().filter(|&&n| n >= 2).count() >= 4
        && counts.values().copied().max().unwrap_or(0) + remaining <= MAX_DOMINANT_CONTENT_RAYS
        && (!require_person || counts.get("person").copied().unwrap_or(0) >= 2)
        && subject.is_none_or(|matches| {
            counts
                .iter()
                .filter(|(label, _)| matches(label))
                .map(|(_, n)| n)
                .sum::<usize>()
                >= 2
        })
}

enum ColliderShape {
    Box,
    AxisAlignedBox,
    Partition(super::super::program::PartitionCut),
    Section(super::super::geometry::stock::CutSection),
    Triangle([Vec3; 3]),
    Louver(super::super::architecture::doors::FittedLouver),
}

struct Collider {
    shape: ColliderShape,
    center: Vec3,
    half: Vec3,
    inverse: Quat,
    label: &'static str,
}

pub(crate) struct Coverage {
    rays: rays::LensRays,
    pub(super) clearance: super::clearance::Clearance,
    seed: u64,
    subjects: std::sync::OnceLock<Vec<Vec<usize>>>,
    portal_subjects: std::sync::OnceLock<portals::PortalTargets>,
    // Sorted starts of furnishing proxy ranges. A None entry closes a range.
    portal_owners: Vec<(usize, Option<usize>)>,
    jitter: Vec2,
    aspect: f32,
    colliders: Vec<Collider>,
    index: Option<index::Index>,
    person_proxies: std::ops::Range<usize>,
    body_points: Vec<Vec3>,
    // Current rigs place mounting-room landmarks first. Archived rigs keep their original order.
    primary_body_point_count: Option<usize>,
    shell: Option<(EnvelopeProgram, Vec3, f32, f32, f32)>,
}

/// Pixel-centred proxy rays over the full calibrated frustum, not just its centre.
#[derive(Clone)]
pub(super) struct VisibilityView {
    lens: Option<bevy_zeroverse_capture::calibration::CameraCalibration>,
    pub(super) pose: Transform,
    scale: Vec2,
    offset: Vec2,
    points: Vec<Vec3>,
    pixel_count: usize,
}

fn calibrated_in_frame(
    lens: &bevy_zeroverse_capture::calibration::CameraCalibration,
    local: Vec3,
) -> bool {
    let p = local.to_array();
    (0.1..=50.).contains(&lens.depth(p)) && lens.project(p).is_some_and(|uv| lens.in_image(uv))
}

impl VisibilityView {
    fn in_frame(&self, local: Vec3) -> bool {
        if let Some(lens) = &self.lens {
            calibrated_in_frame(lens, local)
        } else {
            -local.z >= 0.1
                && -local.z <= 50.
                && (local.x / (-local.z * self.scale.x) + 2. * self.offset.x).abs() < 1.
                && (local.y / (-local.z * self.scale.y) - 2. * self.offset.y).abs() < 1.
        }
    }

    pub(super) fn surfaces(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.points.iter().copied()
    }
}

impl Coverage {
    /// Separate deterministic lens stream; zero jitter retains exact legacy
    /// proposals. Final manifests archive the realized value, not just this prior.
    pub(super) fn optical_center(&self, camera: &IndoorCamera) -> Vec2 {
        use rand::Rng;
        camera.principal_point_offset.unwrap_or_else(|| {
            if self.jitter == Vec2::ZERO {
                return Vec2::ZERO;
            }
            let p = camera.start.to_array().map(f32::to_bits);
            let key =
                u64::from(p[0]) ^ u64::from(p[1]).rotate_left(21) ^ u64::from(p[2]).rotate_left(43);
            let mut rng = super::super::layout::stream(self.seed ^ key, 7515);
            Vec2::new(rng.random_range(-1.0..=1.0), rng.random_range(-1.0..=1.0)) * self.jitter
        })
    }

    fn shell_hit(&self, origin: Vec3, ray: Vec3, limit: f32) -> Option<(f32, &'static str)> {
        self.shell
            .as_ref()
            .and_then(|(e, size, door, width, height)| {
                e.ray_hit_before(*size, [*door, *width, *height], origin, ray, limit)
            })
    }
    fn first_hit(&self, origin: Vec3, ray: Vec3, limit: f32) -> Option<f32> {
        let object = self
            .closest_collider(origin, ray, limit, false)
            .map(|(_, d)| d);
        self.shell_hit(origin, ray, object.unwrap_or(limit))
            .map(|h| h.0)
            .or(object)
    }

    fn content_label(&self, origin: Vec3, ray: Vec3) -> &'static str {
        let shell = self
            .shell_hit(origin, ray, f32::INFINITY)
            .unwrap_or((f32::INFINITY, "background"));
        if let Some(index) = &self.index {
            index.first_label(&self.colliders, origin, ray, shell)
        } else {
            self.closest_collider(origin, ray, shell.0, false)
                .map_or(shell.1, |(id, _)| self.colliders[id].label)
        }
    }

    fn closest_collider(
        &self,
        origin: Vec3,
        ray: Vec3,
        limit: f32,
        skip_people: bool,
    ) -> Option<(usize, f32)> {
        if let Some(index) = &self.index {
            return index.closest(&self.colliders, origin, ray, limit, skip_people);
        }
        // The scalar oracle also keeps small test fixtures independent of the
        // acceleration structure. Original collider order resolves equal hits.
        self.colliders
            .iter()
            .enumerate()
            .filter(|(_, c)| !skip_people || c.label != "person")
            .filter_map(|(i, c)| {
                c.hit(origin, ray)
                    .filter(|&distance| distance < limit)
                    .map(|distance| (i, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
    }

    pub(super) fn view(&self, camera: &IndoorCamera, aspect: f32, t: f32) -> VisibilityView {
        self.view_at_pose(camera, aspect, camera.transform_at(t))
    }

    pub(super) fn checkpoints(&self, camera: &IndoorCamera) -> Vec<VisibilityView> {
        super::multiview::checkpoint_views(self, camera, self.aspect)
    }

    /// Calibrated frustum without tracing the overlap grid, for bounded foreground proposals.
    pub(super) fn frustum_at(&self, camera: &IndoorCamera, t: f32) -> VisibilityView {
        let offset = self.optical_center(camera);
        VisibilityView {
            lens: self
                .angular_grid(camera, offset)
                .map(|g| g.calibration.clone()),
            pose: camera.transform_at(t),
            scale: Vec2::new(camera.aspect(self.aspect), 1.)
                * (camera.fov_degrees.to_radians() * 0.5).tan(),
            offset,
            points: Vec::new(),
            pixel_count: 0,
        }
    }

    pub(super) fn view_at_pose(
        &self,
        camera: &IndoorCamera,
        aspect: f32,
        pose: Transform,
    ) -> VisibilityView {
        let aspect = camera.aspect(aspect);
        let scale = Vec2::new(aspect, 1.0) * (camera.fov_degrees.to_radians() * 0.5).tan();
        let offset = self.optical_center(camera);
        let lens = self.angular_grid(camera, offset);
        let directions = lens.as_ref().map(|grid| grid.coverage());
        const WIDTH: usize = 13;
        const HEIGHT: usize = 9;
        let mut points = Vec::with_capacity(WIDTH * HEIGHT);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let local = if let Some(directions) = directions {
                    let Some(ray) = directions[y * WIDTH + x] else {
                        continue;
                    };
                    ray
                } else {
                    Vec3::new(
                        (2.0 * (x as f32 + 0.5) / WIDTH as f32 - 1.0 - 2. * offset.x) * scale.x,
                        (2.0 * (y as f32 + 0.5) / HEIGHT as f32 - 1.0 + 2. * offset.y) * scale.y,
                        -1.0,
                    )
                    .normalize()
                };
                let ray = pose.rotation * local;
                if let Some(d) = self
                    .first_hit(pose.translation, ray, f32::INFINITY)
                    .filter(|&d| {
                        let depth = if lens.is_some() { d } else { -local.z * d };
                        (0.1..=50.).contains(&depth)
                    })
                {
                    points.push(pose.translation + ray * d);
                }
            }
        }
        VisibilityView {
            lens: lens.map(|grid| grid.calibration.clone()),
            pose,
            scale,
            offset,
            points,
            pixel_count: WIDTH * HEIGHT,
        }
    }

    fn visible_direction(
        &self,
        point: Vec3,
        target: &VisibilityView,
        inverse: Quat,
    ) -> Option<Vec3> {
        let delta = point - target.pose.translation;
        let local = inverse * delta;
        if !target.in_frame(local) {
            return None;
        }
        let distance = delta.length();
        let tolerance = 0.002 * distance + 0.005;
        // closest_collider uses an exclusive upper bound. Include the rounded
        // edge of the agreement interval, then apply the original exact test.
        self.first_hit(
            target.pose.translation,
            delta / distance,
            (distance + tolerance).next_up(),
        )
        .filter(|hit| (*hit - distance).abs() <= tolerance)
        .map(|_| delta)
    }

    // Angular cameras exclude the invalid sensor border. Preserve the calibrated
    // denominator and the original integer-to-f32 division at threshold boundaries.
    fn overlap_denominator(view: &VisibilityView) -> f32 {
        if view.lens.is_some() {
            view.points.len().max(1) as f32
        } else {
            view.pixel_count as f32
        }
    }

    /// Fraction of source pixels whose first surface is also visible in target,
    /// and the mean triangulation angle of those correspondences (degrees).
    pub(super) fn shared(&self, source: &VisibilityView, target: &VisibilityView) -> (f32, f32) {
        let mut visible = 0;
        let mut angle = 0.;
        let inverse = target.pose.rotation.inverse();
        for point in &source.points {
            if let Some(delta) = self.visible_direction(*point, target, inverse) {
                visible += 1;
                angle += (delta
                    .normalize()
                    .dot((*point - source.pose.translation).normalize()))
                .clamp(-1., 1.)
                .acos()
                .to_degrees();
            }
        }
        (
            visible as f32 / Self::overlap_denominator(source),
            angle / visible.max(1) as f32,
        )
    }

    pub fn new(scene: &IndoorManifest) -> Self {
        Self::build(
            scene,
            scene.cameras.iter().any(IndoorCamera::is_ceiling_mounted),
        )
    }

    pub(super) fn for_ceiling_search(scene: &IndoorManifest) -> Self {
        Self::build(scene, true)
    }

    fn build(scene: &IndoorManifest, detailed_ceiling: bool) -> Self {
        let detailed_ceiling = detailed_ceiling
            || scene
                .ceiling_installation
                .as_ref()
                .is_some_and(|c| c.framing.as_ref().is_some_and(|f| !f.members.is_empty()));
        let mut colliders = Vec::new();
        let mut bounds = |lo: Vec3, hi: Vec3, label| {
            colliders.push(Collider {
                shape: ColliderShape::Box,
                center: (lo + hi) * 0.5,
                half: (hi - lo) * 0.5,
                inverse: Quat::IDENTITY,
                label,
            })
        };
        // Sparse exposed framing also needs exact optical surfaces for room
        // views. Its conservative I-section/truss boxes are valid collision
        // reserves, but treating their empty space as walls biases view overlap.
        let optical_partitions = scene.program.as_ref().is_some_and(|program| {
            scene.layout == super::super::layout::IndoorLayout::Hallway
                || (scene.generator_version >= 433 && program.has_public_side_room())
                || program.partitions.iter().any(|wall| {
                    wall.door_overlight.is_some()
                        || wall.access == bevy_zeroverse_capture::PartitionAccess::OpenPassage
                })
        });
        let stair_envelope = scene.envelope.as_ref().filter(|e| {
            scene.layout == super::super::layout::IndoorLayout::StairHall && e.mezzanine.is_some()
        });
        let structure = if let Some(e) = stair_envelope {
            // Retain the support prisms for motion, but gaps between open
            // risers and individual balusters transmit optical rays.
            let mut boxes = e.fixed_structure_boxes(scene.room_size);
            scene.append_installed_obstacles(&mut boxes, !detailed_ceiling, false);
            boxes
        } else if optical_partitions {
            scene.column_obstacles(!detailed_ceiling, false)
        } else {
            scene.sight_obstacles(!detailed_ceiling)
        };
        for (lo, hi) in structure {
            bounds(lo, hi, "wall");
        }
        // Ceiling installation reservations include empty suspension volume.
        // Use their rendered triangles for visibility; full conservative boxes
        // still protect mount bodies and the entire rail sweep.
        if scene.envelope.is_none() {
            let half = scene.room_size * 0.5;
            for axis in [0, 2] {
                for sign in [-1.0, 1.0] {
                    let mut lo = -half;
                    let mut hi = half;
                    lo.y = 0.0;
                    hi.y = scene.room_size.y;
                    lo[axis] = sign * half[axis] - 0.02;
                    hi[axis] = sign * half[axis] + 0.02;
                    bounds(lo, hi, "wall");
                }
            }
            bounds(
                Vec3::new(-half.x, -0.02, -half.z),
                Vec3::new(half.x, 0.0, half.z),
                "floor",
            );
            bounds(
                Vec3::new(-half.x, scene.room_size.y, -half.z),
                Vec3::new(half.x, scene.room_size.y + 0.02, half.z),
                "ceiling",
            );
        }
        let mut person_count = 0;
        for h in scene.humans.iter().filter(|h| !h.neighbor) {
            let (lo, hi) = h.bounds();
            bounds(lo, hi, "person");
            person_count += 1;
        }
        let person_proxies = colliders.len() - person_count..colliders.len();
        triangles::append_shades(scene, &mut colliders);
        if let Some(stair) = stair_envelope.and_then(|e| e.mezzanine.as_ref()) {
            triangles::append_stair(stair, &mut colliders);
        }
        if optical_partitions || (stair_envelope.is_some() && scene.program.is_some()) {
            partitions::append(scene, &mut colliders);
        }
        let track_portals = scene.generator_version >= 430
            && scene.program.as_ref().is_some_and(|p| p.zones.len() > 1);
        let mut portal_owners = Vec::new();
        let mut owner = None;
        for o in scene.objects.iter().filter(|o| !o.neighbor) {
            if track_portals {
                let next = portals::is_subject(o.kind, scene.generator_version).then_some(o.id);
                if next != owner {
                    portal_owners.push((colliders.len(), next));
                    owner = next;
                }
            }
            if matches!(
                o.kind,
                super::super::layout::ObjectKind::Cable
                    | super::super::layout::ObjectKind::StringLights
                    | super::super::layout::ObjectKind::CeilingFan
            ) {
                // Leads, suspended strands and fans contain large empty
                // volumes. Trace their component reservations, not a solid box
                // around the installation, especially for ceiling cameras.
                for (lo, hi) in o.obstacle_bounds() {
                    colliders.push(Collider {
                        shape: ColliderShape::Box,
                        center: (lo + hi) * 0.5,
                        half: (hi - lo) * 0.5,
                        inverse: Quat::IDENTITY,
                        label: o.kind.class_name(),
                    });
                }
                continue;
            }
            if o.kind == super::super::layout::ObjectKind::Sculpture
                && o.variant == super::super::objects::public::sculpture::OUTDOOR
                && scene.generator_version >= super::super::envelope::courtyard::OPEN_EDGE_VERSION
            {
                triangles::append_sculpture(scene, o, &mut colliders);
                continue;
            }
            if o.kind == super::super::layout::ObjectKind::PlantingBed {
                let tf = o.transform();
                if super::super::plants::bed::sight_boxes(
                    o,
                    scene.generator_version,
                    |center, half| {
                        colliders.push(Collider {
                            shape: ColliderShape::Box,
                            center: tf.transform_point(center),
                            half,
                            inverse: tf.rotation.inverse(),
                            label: o.kind.class_name(),
                        });
                    },
                ) {
                    continue;
                }
            }
            if o.kind == super::super::layout::ObjectKind::MusicStand
                && scene.generator_version
                    >= super::super::objects::public::music::FITTED_DESK_VERSION
            {
                let tf = o.transform();
                super::super::objects::public::music::Stand::at_version(o, scene.generator_version)
                    .sight_boxes(o, |part, half, label| {
                        colliders.push(Collider {
                            shape: ColliderShape::Box,
                            center: tf.transform_point(part.translation),
                            half,
                            inverse: (tf.rotation * part.rotation).inverse(),
                            label,
                        });
                    });
                continue;
            }
            if o.kind == super::super::layout::ObjectKind::HandwashBasin {
                triangles::append_washbasin(o, &mut colliders);
                continue;
            }
            let till = super::super::objects::public::checkout_station(o);
            let garden = super::super::objects::tables::garden::GardenFurniture::for_object(o);
            if matches!(
                o.kind,
                super::super::layout::ObjectKind::VolleyballNet
                    | super::super::layout::ObjectKind::BasketballGoal
                    | super::super::layout::ObjectKind::BasketStack
                    | super::super::layout::ObjectKind::BleacherBank
                    | super::super::layout::ObjectKind::ExerciseMatRack
                    | super::super::layout::ObjectKind::PowerRack
            ) || till.is_some()
                || garden.is_some()
            {
                use super::super::objects::public::{bleachers::BleacherBank, volleyball::Net};
                let tf = o.transform();
                let inverse = tf.rotation.inverse();
                let emit = |center, half| {
                    colliders.push(Collider {
                        shape: ColliderShape::Box,
                        center: tf.transform_point(center),
                        half,
                        inverse,
                        label: o.kind.class_name(),
                    });
                };
                if let Some(garden) = garden {
                    garden.view_boxes(o.size, emit);
                } else if let Some(till) = till {
                    till.view_boxes(o.size, emit);
                } else if o.kind == super::super::layout::ObjectKind::BasketStack {
                    super::super::objects::public::baskets::BasketStack::for_object(o)
                        .view_boxes(o.size, emit);
                } else if o.kind == super::super::layout::ObjectKind::ExerciseMatRack {
                    super::super::objects::public::mats::MatRack::for_object(o)
                        .view_boxes(o.size, emit);
                } else if o.kind == super::super::layout::ObjectKind::PowerRack {
                    super::super::objects::public::strength::PowerRack::for_object(o)
                        .view_boxes(emit);
                } else if o.kind == super::super::layout::ObjectKind::BasketballGoal {
                    super::super::objects::public::basketball::BasketballGoal::for_object(o)
                        .view_boxes(o.size, emit);
                } else if o.kind == super::super::layout::ObjectKind::VolleyballNet {
                    Net::for_object(o).view_boxes(emit);
                } else {
                    BleacherBank::for_object(o).view_boxes(emit);
                }
                continue;
            }
            if o.kind == super::super::layout::ObjectKind::Chair
                && matches!(o.variant, 6 | 7)
                && scene.generator_version >= super::super::objects::chairs::stool::FIT_VERSION
            {
                let tf = o.transform();
                let inverse = tf.rotation.inverse();
                super::super::objects::chairs::stool::parameters(o).view_boxes(
                    o,
                    scene.generator_version,
                    |center, half| {
                        colliders.push(Collider {
                            shape: ColliderShape::Box,
                            center: tf.transform_point(center),
                            half,
                            inverse,
                            label: "chair",
                        })
                    },
                );
                continue;
            }
            if o.kind == super::super::layout::ObjectKind::Chair && o.variant != 8 {
                // A tall chair's full bounding box hides the seated person's
                // face even when the front of the real chair is completely open.
                // Use its seat/back/headrest structure for view proposals.
                let (headrest, arm_height) =
                    super::super::objects::chairs::view_supports(o, scene.generator_version);
                let lift = super::super::objects::chairs::installed_seat_height(
                    o,
                    scene.generator_version,
                )
                .map_or(0., |seat| seat - 0.47);
                let back_bottom = 0.57 + lift;
                let back_top = o.size.y - if headrest { 0.22 } else { 0.02 };
                let mut parts = vec![
                    (
                        Vec3::new(0.0, 0.43 + lift, -0.015),
                        Vec3::new(0.27, 0.045, 0.25),
                    ),
                    (
                        Vec3::new(0.0, (back_bottom + back_top) * 0.5, 0.24),
                        Vec3::new(0.24, (back_top - back_bottom) * 0.5, 0.055),
                    ),
                    (
                        Vec3::new(0.0, 0.23 + lift * 0.5, 0.0),
                        Vec3::new(0.055, 0.20 + lift * 0.5, 0.055),
                    ),
                ];
                if headrest {
                    parts.push((
                        Vec3::new(0.0, o.size.y - 0.10, 0.22),
                        Vec3::new(0.17, 0.075, 0.055),
                    ));
                }
                if let Some(arm_height) = arm_height {
                    for x in [-0.285, 0.285] {
                        parts.push((
                            Vec3::new(x, arm_height + lift, 0.0),
                            Vec3::new(0.023, 0.025, 0.125),
                        ));
                    }
                }
                for (center, half) in parts {
                    colliders.push(Collider {
                        shape: ColliderShape::Box,
                        center: o.transform().transform_point(center),
                        half,
                        inverse: Quat::from_rotation_y(-o.yaw),
                        label: "chair",
                    });
                }
                continue;
            }
            colliders.push(Collider {
                shape: ColliderShape::Box,
                center: o.position + Vec3::Y * o.size.y * 0.5,
                half: o.size * 0.5,
                inverse: Quat::from_rotation_y(-o.yaw),
                label: o.kind.class_name(),
            });
        }
        if owner.is_some() {
            portal_owners.push((colliders.len(), None));
        }
        // Resolve the local space once per installation. Most wall, rail,
        // glazing and floor boxes have no rotation. Keep even very small
        // nonzero angles on the oriented path and leave IDs in place.
        for collider in &mut colliders {
            if matches!(collider.shape, ColliderShape::Box) && collider.inverse == Quat::IDENTITY {
                collider.shape = ColliderShape::AxisAlignedBox;
            }
        }
        if detailed_ceiling {
            triangles::append_ceiling(scene, &mut colliders);
        }
        let mut body_points = Vec::new();
        let mut other_body_points = Vec::new();
        let scope = (scene.generator_version >= super::POLICY_FRAMING_VERSION)
            .then(|| scene.primary_region());
        for human in scene.humans.iter().filter(|h| !h.neighbor) {
            let points = if scope
                .as_ref()
                .is_none_or(|room| room.contains_projection(human.position.xz(), 0.))
            {
                &mut body_points
            } else if !scene.camera_settings.primary_room {
                &mut other_body_points
            } else {
                continue;
            };
            let transform = human.transform();
            points.extend(
                [
                    human.joints[2],
                    human.joints[4],
                    human.joints[4] + Vec3::Y * 0.08,
                ]
                .map(|p| transform.transform_point(p)),
            );
        }
        let primary_body_point_count = scope.map(|_| body_points.len());
        body_points.append(&mut other_body_points);
        Self {
            seed: scene.seed,
            subjects: Default::default(),
            portal_subjects: Default::default(),
            portal_owners,
            rays: Default::default(),
            clearance: Default::default(),
            jitter: scene.camera_settings.principal_point_jitter,
            aspect: scene.camera_aspect_ratio,
            index: Some(index::Index::new(&colliders)),
            colliders,
            person_proxies,
            body_points,
            primary_body_point_count,
            shell: scene.envelope.clone().map(|e| {
                (
                    e,
                    scene.room_size,
                    scene.door_x,
                    scene.entry_width(),
                    scene.entry_height(),
                )
            }),
        }
    }

    fn body_visible(&self, pose: Transform, scale: f32, offset: Vec2, aspect: f32) -> bool {
        self.body_points.iter().any(|point| {
            let local = pose.rotation.inverse() * (*point - pose.translation);
            // Test anatomical points, not empty corners of a person's envelope.
            // Otherwise two rays through a doorway can hit the padded envelope
            // while the actual person remains behind annotation-opaque glazing.
            if local.z >= -0.1
                || (local.x / (-local.z * scale * aspect.min(1.))
                    + 2. * offset.x * aspect / aspect.min(1.))
                .abs()
                    > 0.8
                || (local.y / (-local.z * scale) - 2. * offset.y).abs() > 0.8
            {
                return false;
            }
            self.body_unobstructed(pose.translation, *point)
        })
    }

    fn body_unobstructed(&self, eye: Vec3, point: Vec3) -> bool {
        let displacement = point - eye;
        let distance = displacement.length();
        let ray = displacement / distance;
        let limit = distance - 0.06;
        self.shell_hit(eye, ray, limit).is_none()
            && !self.index.as_ref().map_or_else(
                || self.closest_collider(eye, ray, limit, true).is_some(),
                |index| index.occluded(&self.colliders, eye, ray, limit),
            )
    }

    fn calibrated_body_visible(
        &self,
        points: &[Vec3],
        pose: Transform,
        in_frame: impl Fn(Vec3) -> bool,
    ) -> bool {
        let inverse = pose.rotation.inverse();
        points.iter().any(|&point| {
            in_frame(inverse * (point - pose.translation))
                && self.body_unobstructed(pose.translation, point)
        })
    }

    pub(super) fn mounted_person_visible(&self, views: &[VisibilityView]) -> bool {
        let end = self
            .primary_body_point_count
            .unwrap_or(self.body_points.len());
        views.iter().all(|view| {
            self.calibrated_body_visible(&self.body_points[..end], view.pose, |local| {
                view.in_frame(local)
            })
        })
    }

    fn angular_grid(
        &self,
        camera: &IndoorCamera,
        offset: Vec2,
    ) -> Option<std::sync::Arc<rays::AngularGrid>> {
        camera.fisheye.map(|lens| {
            self.rays
                .get(lens, camera.sensor_size(self.aspect), offset.to_array())
        })
    }
    pub fn suitable(&self, camera: &IndoorCamera, require_person: bool) -> bool {
        self.suitable_with_subject(camera, require_person, None)
    }

    /// Optional composition uses the same first-surface rays as ordinary
    /// admission. An occluded subject in the nominal frustum does not count.
    pub(super) fn suitable_with_subject(
        &self,
        camera: &IndoorCamera,
        require_person: bool,
        subject: Option<fn(&str) -> bool>,
    ) -> bool {
        let aspect = camera.aspect(self.aspect);
        let scale = (camera.fov_degrees.to_radians() * 0.5).tan();
        let offset = self.optical_center(camera);
        let lens = self.angular_grid(camera, offset);
        let times: &[f32] = if camera.motion.is_none() && camera.start == camera.end {
            &[0.]
        } else {
            &[0., 0.5, 1.]
        };
        let mut path = camera.runtime_trajectory();
        times.iter().copied().all(|t| {
            let pose = path.sample(t);
            let required_subject = if t == 0. { subject } else { None };
            if require_person {
                let visible = match &lens {
                    None => self.body_visible(pose, scale, offset, aspect),
                    Some(grid) if self.primary_body_point_count.is_some() => self
                        .calibrated_body_visible(&self.body_points, pose, |local| {
                            calibrated_in_frame(&grid.calibration, local)
                        }),
                    Some(_) => true, // Archived fisheye roles used the proxy ray count alone.
                };
                if !visible {
                    return false;
                }
            }
            // Central square stays within standard landscape captures, so the
            // policy does not rely on peripheral content just outside the frame.
            let ray = |x: usize, y: usize| {
                let local = if let Some(grid) = lens.as_ref() {
                    grid.content_row(y)[x]?
                } else {
                    Vec3::new(
                        ((x as f32 / 6.0 - 0.5) * 1.6 * aspect.min(1.) - 2. * offset.x * aspect)
                            * scale,
                        ((y as f32 / 4.0 - 0.5) * 1.6 + 2. * offset.y) * scale,
                        -1.0,
                    )
                    .normalize()
                };
                Some(pose.rotation * local)
            };
            let trace = |r| self.content_label(pose.translation, r);
            let mut known = [[None; 7]; 5];
            if require_person
                && (1..=4).contains(&self.person_proxies.len())
                && !content::two_person_hits(
                    &self.colliders[self.person_proxies.clone()],
                    pose.translation,
                    ray,
                    trace,
                    &mut known,
                )
            {
                return false;
            }
            let mut counts = BTreeMap::new();
            for (y, row) in known.into_iter().enumerate() {
                for (x, saved) in row.into_iter().enumerate() {
                    let Some(label) = saved.or_else(|| ray(x, y).map(trace)) else {
                        continue;
                    };
                    let count = counts.entry(label).or_insert(0usize);
                    *count += 1;
                    if *count > MAX_DOMINANT_CONTENT_RAYS {
                        return false;
                    }
                }
                // Remaining rays could all hit the dominant class. Stop only
                // when even that case passes and every lower bound is met.
                let remaining = (4 - y) * 7;
                if content_guaranteed(&counts, remaining, require_person, required_subject) {
                    return true;
                }
            }
            false
        })
    }
}

fn ray_box(origin: Vec3, direction: Vec3, half: Vec3) -> Option<f32> {
    box_interval(origin, direction, half).map(|hit| hit.0)
}

#[inline]
pub(in crate::scene::procedural_indoor) fn box_interval(
    origin: Vec3,
    direction: Vec3,
    half: Vec3,
) -> Option<(f32, f32)> {
    let mut near: f32 = 0.0;
    let mut far: f32 = f32::INFINITY;
    for axis in 0..3 {
        if direction[axis].abs() < 1e-7 {
            if origin[axis].abs() > half[axis] {
                return None;
            }
        } else {
            let a = (-half[axis] - origin[axis]) / direction[axis];
            let b = (half[axis] - origin[axis]) / direction[axis];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if far < near {
                return None;
            }
        }
    }
    (far > 0.0).then_some((near, far))
}

#[cfg(test)]
mod tests {
    #[test]
    fn courtyard_sight_rays_can_pass_beneath_canopies_beside_the_trunk() {
        use crate::scene::procedural_indoor::{
            layout::IndoorLayout, plants::bed::tree_well::TreeWell,
        };
        for seed in [1, 7, 15, 18] {
            let s = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::Courtyard,
                [0., 0.65, 1.][seed as usize % 3],
                0,
                0.,
            )
            .unwrap();
            let (o, well) = s
                .objects
                .iter()
                .find_map(|o| TreeWell::for_object(o, s.generator_version).map(|well| (o, well)))
                .unwrap();
            let tree = well.canopy;
            let y = tree.root.y + tree.height * tree.clear_stem * 0.70;
            let tf = o.transform();
            let ray = tf.rotation * Vec3::Z;
            let limit = 2. * tree.radius + 0.002;
            let start = |x| tf.transform_point(Vec3::new(x, y, -tree.radius - 0.001));
            let current = Coverage::new(&s);
            let hits = |x| current.closest_collider(start(x), ray, limit, false);
            let (i, _) = hits(0.).expect("the stem is in the ray");
            assert_eq!(current.colliders[i].label, "plant");
            assert!(
                hits(0.62 * tree.radius).is_none(),
                "seed {seed}: blocked air under crown"
            );
        }
    }

    #[test]
    fn music_stand_sight_uses_the_mast_and_the_actual_stocked_desk() {
        use crate::scene::procedural_indoor::{
            layout::{IndoorLayout, ObjectKind},
            objects::public::music::{Stand, FITTED_DESK_VERSION},
        };
        let mut tested = [0_usize; 3];
        for seed in 20..44 {
            let mut scene = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::RehearsalRoom,
                0.65,
                0,
                0.,
            )
            .unwrap();
            let current = Coverage::new(&scene);
            scene.generator_version = FITTED_DESK_VERSION - 1;
            let old = Coverage::new(&scene);
            for o in scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::MusicStand && !o.neighbor)
            {
                let s = Stand::sample(o);
                let tf = o.transform();
                let eye = tf.transform_point(Vec3::new(
                    o.size.x * 0.29,
                    s.lip_height_m * 0.69,
                    -o.size.z * 0.5 - 0.055,
                ));
                let ray = tf.rotation * Vec3::Z;
                let hit = |c: &Coverage, origin, dir, limit| {
                    c.closest_collider(origin, dir, limit, false)
                        .map(|(i, _)| c.colliders[i].label)
                };
                assert_eq!(hit(&old, eye, ray, 0.14), Some("music_stand"));
                assert_eq!(hit(&current, eye, ray, 0.14), None);
                tested[0] += 1;
                let Some(p) = s.punches else { continue };
                let w = o.size.x - 0.008;
                let panel = tf.mul_transform(s.desk_transform());
                let pitch = Vec2::new(w / p.columns as f32, s.desk_height_m / p.rows as f32);
                for col in 0..p.columns {
                    for row in 0..p.rows {
                        let center = pitch
                            * Vec2::new(
                                col as f32 + 0.5 - p.columns as f32 * 0.5,
                                row as f32 + 0.5,
                            );
                        let stocked = s.pages.is_some_and(|f| {
                            center.x > f.bearing_x_m - f.wings_m[0]
                                && center.x < f.bearing_x_m + f.wings_m[1]
                                && center.y < 0.006 + f.height_m
                        });
                        let origin = panel.transform_point(center.extend(-0.035));
                        let ray = panel.rotation * Vec3::Z;
                        assert_eq!(
                            hit(&current, origin, ray, 0.065),
                            stocked.then_some("paper")
                        );
                        tested[1 + usize::from(stocked)] += 1;
                    }
                }
            }
            if tested.iter().all(|&n| n >= 12) {
                break;
            }
        }
        assert!(tested.iter().all(|&n| n >= 12), "{tested:?}");
    }

    #[test]
    fn content_prefix_cannot_hide_dominance_or_missing_subjects() {
        let mut counts = BTreeMap::from([("wall", 15), ("desk", 2), ("chair", 3), ("person", 1)]);
        let furnishings: Option<fn(&str) -> bool> = Some(|s| matches!(s, "desk" | "chair"));
        assert!(!content_guaranteed(&counts, 14, false, furnishings));
        counts.insert("floor", 5);
        // Too many unknown rays could still become wall. A second person or
        // requested subject must actually have appeared before accepting.
        assert!(!content_guaranteed(&counts, 14, false, furnishings));
        assert!(content_guaranteed(&counts, 7, false, furnishings));
        assert!(!content_guaranteed(&counts, 7, true, furnishings));
        assert!(!content_guaranteed(
            &counts,
            7,
            false,
            Some(|s| s == "stove")
        ));
        counts.insert("person", 2);
        counts.insert("wall", 28);
        assert!(content_guaranteed(&counts, 0, true, furnishings));
        counts.insert("wall", 29);
        assert!(!content_guaranteed(&counts, 0, true, furnishings));
    }

    #[test]
    fn fisheye_overlap_excludes_invalid_sensor_pixels_but_preserves_pinhole_policy() {
        use crate::calibration::{Fisheye, FisheyeFit};
        let coverage = super::Coverage {
            seed: 0,
            subjects: Default::default(),
            portal_subjects: Default::default(),
            portal_owners: Vec::new(),
            rays: Default::default(),
            clearance: Default::default(),
            jitter: Vec2::ZERO,
            aspect: 1.,
            index: None,
            person_proxies: 0..0,
            body_points: vec![],
            primary_body_point_count: Some(0),
            shell: None,
            colliders: vec![super::Collider {
                shape: super::ColliderShape::Box,
                center: Vec3::new(0., 0., -2.05),
                half: Vec3::new(1., 1., 0.05),
                inverse: Quat::IDENTITY,
                label: "wall",
            }],
        };
        let mut view = super::VisibilityView {
            lens: Some(
                Fisheye {
                    coefficients: [0.; 4],
                    max_angle: 1.8,
                }
                .calibration([100; 2], FisheyeFit::Circular, [0.; 2], 1.)
                .unwrap(),
            ),
            pose: Transform::IDENTITY,
            scale: Vec2::ONE,
            offset: Vec2::ZERO,
            points: vec![Vec3::new(0., 0., -2.)],
            pixel_count: 4,
        };
        assert_eq!(coverage.shared(&view, &view).0, 1.);
        view.lens = None;
        assert_eq!(coverage.shared(&view, &view).0, 0.25);
    }

    use super::*;
    #[test]
    fn admission_rays_match_reported_directed_overlap_at_exact_float_boundaries() {
        use crate::calibration::{Fisheye, FisheyeFit};
        let scene = IndoorManifest::generate_with_humans(
            17,
            crate::scene::procedural_indoor::layout::IndoorLayout::Conference,
            0.65,
            3,
            0.,
        )
        .unwrap();
        let coverage = Coverage::new(&scene);
        let mut views: Vec<_> = scene
            .cameras
            .iter()
            .flat_map(|c| [0., 0.5, 1.].map(|t| coverage.view(c, 1., t)))
            .collect();
        let circular = Fisheye {
            coefficients: [0.; 4],
            max_angle: 1.8,
        }
        .calibration([300; 2], FisheyeFit::Circular, [0.; 2], 1.)
        .unwrap();
        let mut partial = views[0].clone();
        partial.lens = Some(circular);
        partial.points = partial
            .points
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| (i % 3 != 0).then_some(p))
            .collect();
        views.push(partial);
        for a in &views {
            for b in &views {
                let fraction = coverage.shared(a, b).0;
                let reverse = coverage.shared(b, a).0;
                let min = fraction.min(reverse);
                let max = fraction.max(reverse);
                for (floor, containment) in [
                    (min, max),
                    (min.next_up(), max),
                    (min, max.next_up()),
                    (0., 0.),
                    (0.03, 0.40),
                    (0.9, 0.5),
                ] {
                    assert_eq!(
                        coverage.mutual_support(a, b, floor, containment),
                        min >= floor && max >= containment
                    );
                }
                for floor in [
                    0.,
                    0.15,
                    0.8,
                    1.,
                    fraction,
                    fraction.next_down(),
                    fraction.next_up(),
                ] {
                    assert_eq!(coverage.reaches_overlap(a, b, floor), fraction >= floor);
                    if (0.0..=1.).contains(&floor) {
                        assert_eq!(
                            coverage.overlap_in_range(a, b, [0., floor]),
                            fraction <= floor
                        );
                        assert_eq!(
                            coverage.overlap_in_range(a, b, [floor, floor]),
                            fraction == floor
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shared_surfaces_require_visibility_and_actual_frustum() {
        let point = Vec3::new(0.0, 0.0, -4.0);
        let a = VisibilityView {
            lens: None,
            offset: Vec2::ZERO,
            pose: Transform::IDENTITY,
            scale: Vec2::ONE,
            points: vec![point],
            pixel_count: 1,
        };
        let mut b = VisibilityView {
            lens: None,
            offset: Vec2::ZERO,
            pose: Transform::from_xyz(2.0, 0.0, 0.0).looking_at(point, Vec3::Y),
            scale: Vec2::ONE,
            points: vec![point],
            pixel_count: 1,
        };
        let mut coverage = Coverage {
            seed: 0,
            subjects: Default::default(),
            portal_subjects: Default::default(),
            portal_owners: Vec::new(),
            rays: Default::default(),
            clearance: Default::default(),
            jitter: Vec2::ZERO,
            aspect: 1.,
            index: None,
            colliders: vec![Collider {
                shape: ColliderShape::Box,
                center: point - Vec3::Z * 0.01,
                half: Vec3::new(10.0, 10.0, 0.01),
                inverse: Quat::IDENTITY,
                label: "wall",
            }],
            person_proxies: 0..0,
            body_points: Vec::new(),
            primary_body_point_count: Some(0),
            shell: None,
        };
        let (fraction, angle) = coverage.shared(&a, &b);
        assert_eq!(fraction, 1.0);
        assert!((angle - 26.56505).abs() < 0.001);
        coverage.colliders.push(Collider {
            shape: ColliderShape::Box,
            center: Vec3::new(1.0, 0.0, -2.0),
            half: Vec3::splat(0.2),
            inverse: Quat::IDENTITY,
            label: "wall",
        });
        assert_eq!(
            coverage.shared(&a, &b).0,
            0.0,
            "a common target behind an occluder is not shared geometry"
        );
        coverage.colliders.pop();
        b.pose.rotation = Quat::IDENTITY;
        b.scale.x = 0.1; // narrow horizontal / portrait view excludes point
        assert_eq!(coverage.shared(&a, &b).0, 0.0);
        b.scale.x = 1.0;
        assert_eq!(coverage.shared(&a, &b).0, 1.0);
        b.pose.rotation = Quat::from_rotation_y(std::f32::consts::PI);
        assert_eq!(coverage.shared(&a, &b).0, 0.0);
    }

    #[test]
    fn body_points_behind_annotation_opaque_glazing_are_hidden() {
        let mut coverage = Coverage {
            seed: 0,
            subjects: Default::default(),
            portal_subjects: Default::default(),
            portal_owners: Vec::new(),
            rays: Default::default(),
            clearance: Default::default(),
            jitter: Vec2::ZERO,
            aspect: 1.,
            index: None,
            colliders: vec![Collider {
                shape: ColliderShape::Box,
                center: Vec3::new(0.0, 1.0, -2.0),
                half: Vec3::new(2.0, 2.0, 0.01),
                inverse: Quat::IDENTITY,
                label: "window",
            }],
            person_proxies: 0..0,
            body_points: vec![Vec3::new(0.0, 1.5, -3.0)],
            primary_body_point_count: Some(1),
            shell: None,
        };
        let pose = Transform::from_xyz(0.0, 1.5, 0.0);
        assert!(!coverage.body_visible(pose, 1.0, Vec2::ZERO, coverage.aspect));
        // The free fisheye and the downward-mounted role use the same calibrated
        // sensor support. Only landmarks in the mounting room qualify a mount.
        let lens = crate::calibration::Fisheye {
            coefficients: [0.; 4],
            max_angle: 1.8,
        }
        .calibration(
            [224, 176],
            crate::calibration::FisheyeFit::Circular,
            [0.08, -0.03],
            1.,
        )
        .unwrap();
        let view = super::VisibilityView {
            lens: Some(lens.clone()),
            pose,
            scale: Vec2::ONE,
            offset: Vec2::ZERO,
            points: vec![],
            pixel_count: 0,
        };
        coverage.body_points.push(Vec3::new(0., 1.5, -1.));
        assert!(
            coverage.calibrated_body_visible(&coverage.body_points, pose, |p| {
                super::calibrated_in_frame(&lens, p)
            })
        );
        assert!(!coverage.mounted_person_visible(std::slice::from_ref(&view)));
        coverage.body_points.pop();
        assert!(
            !coverage.calibrated_body_visible(&coverage.body_points, pose, |p| {
                super::calibrated_in_frame(&lens, p)
            })
        );
        assert!(!super::calibrated_in_frame(&lens, Vec3::Z));
        assert!(super::calibrated_in_frame(&lens, Vec3::NEG_Z));
        coverage.body_points[0].z = -1.0;
        assert!(coverage.body_visible(pose, 1.0, Vec2::ZERO, coverage.aspect));
        coverage.body_points[0].x = 2.0;
        assert!(!coverage.body_visible(pose, 1.0, Vec2::ZERO, coverage.aspect));
    }

    #[test]
    fn a_free_circular_fisheye_needs_visible_anatomy_as_well_as_person_proxy_hits() {
        use super::super::{super::layout::IndoorLayout, CameraSettings};
        let mut scene =
            IndoorManifest::generate_with_humans(109429, IndoorLayout::Mixed, 0.65, 0, 1.).unwrap();
        let settings = CameraSettings::parse(r#"{"primary_room":false,"multiview":null,"motion_fraction":0,"lenses":{"probability":1,"circular_probability":1,"fov_degrees":[150,150]}}"#).unwrap();
        scene.resample_cameras(1, settings, 224. / 176.).unwrap();
        assert_eq!(scene.camera_diagnostics.person_framing_camera, Some(0));
        let camera = &scene.cameras[0];
        assert!(camera.fisheye.is_some() && !camera.is_ceiling_mounted());
        let mut coverage = Coverage::new(&scene);
        assert!(coverage.suitable(camera, true));
        // Keep every rendered proxy and every coarse ray unchanged. A visible
        // proxy alone used to qualify this role, even without visible anatomy.
        let behind = camera.transform_at(0.).transform_point(Vec3::Z);
        coverage.body_points.fill(behind);
        assert!(!coverage.suitable(camera, true));
        coverage.primary_body_point_count = None;
        assert!(coverage.suitable(camera, true));
    }

    #[test]
    fn requesting_a_visible_subject_reuses_the_existing_first_surface_samples() {
        use super::super::super::layout::IndoorLayout;
        let scene = IndoorManifest::generate(2631, IndoorLayout::Kitchen, 0.65, 3).unwrap();
        let coverage = Coverage::new(&scene);
        let reference = &scene.cameras[0];
        assert!(coverage.suitable(reference, true));
        assert!(coverage.suitable_with_subject(reference, true, Some(|_| true)));
        assert!(!coverage.suitable_with_subject(reference, true, Some(|_| false)));
    }

    #[test]
    fn walls_occlude_content_and_rays_handle_parallel_faces() {
        assert_eq!(
            ray_box(Vec3::new(0.0, 0.0, 2.0), Vec3::NEG_Z, Vec3::ONE),
            Some(1.0)
        );
        assert_eq!(
            ray_box(Vec3::new(2.0, 0.0, 2.0), Vec3::NEG_Z, Vec3::ONE),
            None
        );
        let scene = IndoorManifest::generate_with_humans(
            10,
            super::super::super::layout::IndoorLayout::Mixed,
            0.65,
            0,
            0.0,
        )
        .unwrap();
        let wall_view = IndoorCamera {
            output_extent: None,
            roll_radians: 0.,
            ceiling_mount: None,
            fisheye: None,
            principal_point_offset: None,
            start: Vec3::new(0.0, 1.5, 0.0),
            end: Vec3::new(0.0, 1.5, 0.0),
            target: Vec3::new(0.0, 1.5, 1.0),
            fov_degrees: 2.0,
            motion: None,
        };
        assert!(!Coverage::new(&scene).suitable(&wall_view, false));
    }
}
