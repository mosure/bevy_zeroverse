//! Optical proposals through a real opening, from inside the requested primary room.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorObject, ObjectKind},
    objects::{chairs, computers},
};
use rand::Rng;

#[derive(Clone, Copy)]
struct Opening {
    zone: usize,
    opening: Vec2,
    along: usize,
    half_width: f32,
}

#[derive(Default)]
pub(super) struct PortalTargets {
    openings: Vec<Opening>,
    subjects: Vec<PortalSubject>,
    preferred: usize,
    only_additional: bool,
}

struct PortalSubject {
    passage: Opening,
    center: Vec3,
    right: Vec3,
    depth: Vec3,
    object: usize,
    work_surface: bool,
}

#[derive(Clone, Copy)]
pub(in super::super) struct PortalFraming {
    pub eye: Vec2,
    pub target: Vec3,
    subject: usize,
}

pub(super) fn is_subject(kind: ObjectKind, version: u32) -> bool {
    matches!(
        kind,
        ObjectKind::Desk
            | ObjectKind::Laptop
            | ObjectKind::Monitor
            | ObjectKind::Table
            | ObjectKind::Sofa
            | ObjectKind::Banquette
            | ObjectKind::Workbench
            | ObjectKind::ExhibitPlinth
    ) || (version >= 433 && additional_subject(kind))
}

fn additional_subject(kind: ObjectKind) -> bool {
    use ObjectKind::*;
    matches!(
        kind,
        Chair | Bench | CoffeeTable | SideTable | Ottoman | StorageBox | Locker
    )
}

/// A small patch on a solid panel facing the opening, including the side of a
/// carton with open flaps. Its second tangent runs vertically up the panel.
fn facing_panel(size: Vec3, toward: Vec3) -> (Vec3, Vec3, Vec3) {
    let (face, tangent) = if toward.x.abs() > toward.z.abs() {
        (Vec3::X * toward.x.signum(), Vec3::Z)
    } else {
        (Vec3::Z * toward.z.signum(), Vec3::X)
    };
    (
        face * size * 0.49 + Vec3::Y * size.y * 0.55,
        tangent * size * 0.32,
        Vec3::Y * size.y * 0.24,
    )
}

impl VisibilityView {
    /// The same metric patch serves the visibility and resolution tests.
    /// This is a proxy for the torso, not an estimate of a person's mask.
    fn body_patch(&self, point: Vec3) -> [Vec3; 4] {
        let across = (point - self.pose.translation)
            .cross(Vec3::Y)
            .normalize_or_zero()
            * 0.09;
        [
            point,
            point + across,
            point - across,
            point + Vec3::Y * 0.08,
        ]
    }

    /// Area of the horizontal and vertical tangents, in units of the
    /// shorter sensor dimension squared. Projection incorporates the angular
    /// lens at this bearing. Translation of the principal point cancels.
    pub(in super::super) fn body_patch_area(&self, point: Vec3) -> f32 {
        let inverse = self.pose.rotation.inverse();
        let project = |p: Vec3| {
            let p = inverse * (p - self.pose.translation);
            if let Some(lens) = &self.lens {
                let [w, h] = lens.image_size;
                Some(Vec2::from(lens.project(p.to_array())?) / w.min(h) as f32)
            } else {
                (p.z < -0.1).then(|| p.xy() / (-2. * p.z * self.scale.min_element()))
            }
        };
        let [Some(center), Some(right), Some(left), Some(upper)] =
            self.body_patch(point).map(project)
        else {
            return 0.;
        };
        (right - left).perp_dot(upper - center).abs()
    }
}

impl Coverage {
    fn collect_portal_subjects(scene: &IndoorManifest) -> PortalTargets {
        let Some(program) = &scene.program else {
            return PortalTargets::default();
        };
        let Some(primary) = program.primary_zone else {
            return PortalTargets::default();
        };
        let topology = scene.room_topology();
        let mut targets = PortalTargets::default();
        let mut additional = Vec::new();
        let mut reserve = Vec::new();
        let mut add = |pair: [usize; 2], opening: Vec2, along: usize, width: f32| {
            let other = match pair {
                [a, b] if a == primary => b,
                [a, b] if b == primary => a,
                _ => return,
            };
            let passage = Opening {
                zone: other,
                opening,
                along,
                half_width: width * 0.5,
            };
            targets.openings.push(passage);
            let zone = &program.zones[other];
            let start = targets.subjects.len();
            let extra_start = additional.len();
            for (index, o) in scene.objects.iter().enumerate() {
                if o.neighbor
                    || !is_subject(o.kind, scene.generator_version)
                    || !o.position.xz().cmpgt(zone.min).all()
                    || !o.position.xz().cmplt(zone.max).all()
                {
                    continue;
                }
                let size = o.size;
                let transform = o.transform();
                if additional_subject(o.kind) {
                    let (center, right, depth) = match o.kind {
                        ObjectKind::StorageBox | ObjectKind::Locker => {
                            let toward = opening - o.position.xz();
                            facing_panel(
                                size,
                                transform.rotation.inverse() * Vec3::new(toward.x, 0., toward.y),
                            )
                        }
                        _ => {
                            let height = if o.kind == ObjectKind::Chair {
                                if chairs::is_folded(o) {
                                    continue;
                                }
                                chairs::seat_surface_height(o, scene.generator_version)
                            } else if o.kind == ObjectKind::Bench {
                                crate::scene::procedural_indoor::objects::services::bench::parameters(o).seat_height
                            } else {
                                size.y
                            };
                            (
                                Vec3::Y * (height - 0.012),
                                Vec3::X * size.x * 0.29,
                                Vec3::Z * size.z * 0.23,
                            )
                        }
                    };
                    additional.push(PortalSubject {
                        center: transform.transform_point(center),
                        right: transform.rotation * right,
                        depth: transform.rotation * depth,
                        passage,
                        object: index,
                        work_surface: false,
                    });
                    continue;
                }
                let (point, depth) = match o.kind {
                    ObjectKind::Monitor => {
                        let panel = computers::displays::geometry_at_version(
                            o,
                            &computers::display_parameters(o),
                            scene.generator_version,
                        );
                        (panel.panel_transform.translation, 0.)
                    }
                    ObjectKind::Laptop => (computers::laptop_screen_center(o), 0.),
                    ObjectKind::Sofa | ObjectKind::Banquette => {
                        (Vec3::new(0., size.y * 0.48, size.z * 0.15), size.z * 0.10)
                    }
                    _ => (Vec3::Y * (size.y - 0.005), size.z * 0.29),
                };
                targets.subjects.push(PortalSubject {
                    center: transform.transform_point(point),
                    right: transform.rotation * Vec3::X * (size.x * 0.32),
                    depth: transform.rotation * Vec3::Z * depth,
                    passage,
                    object: index,
                    work_surface: matches!(
                        o.kind,
                        ObjectKind::Desk | ObjectKind::Laptop | ObjectKind::Monitor
                    ),
                });
            }
            // A bank of chairs must not crowd its own desk or screen out of a
            // fixed proposal budget. Use these surfaces in otherwise unserved bays.
            if targets.subjects.len() > start {
                reserve.extend(additional.drain(extra_start..));
            }
        };
        for portal in topology.portals {
            let wall = &program.partitions[portal.partition];
            // The first-surface ray below handles the actual partly open leaf.
            if wall.door.as_ref().is_none_or(|door| door.opening > 0.15) {
                add(
                    portal.regions,
                    portal.center.xz(),
                    1 - wall.axis,
                    portal.width_m,
                );
            }
        }
        for open in topology.open_connections {
            let span = (open.end - open.start).abs();
            add(
                open.regions,
                (open.start + open.end) * 0.5,
                usize::from(span.y > span.x),
                span.max_element(),
            );
        }
        targets.only_additional = targets.subjects.is_empty() && !additional.is_empty();
        if targets.subjects.is_empty()
            || (!additional.is_empty()
                && super::super::super::layout::stream(
                    scene.seed,
                    u64::from_le_bytes(*b"BaySeats"),
                )
                .random_bool(0.30))
        {
            targets.subjects.append(&mut additional);
        }
        targets.preferred = targets.subjects.len();
        targets.subjects.append(&mut additional);
        targets.subjects.append(&mut reserve);
        targets
    }

    fn portal_targets(&self, scene: &IndoorManifest) -> &PortalTargets {
        self.portal_subjects
            .get_or_init(|| Self::collect_portal_subjects(scene))
    }

    pub(super) fn adjoining_aim(
        &self,
        scene: &IndoorManifest,
        eye: Vec3,
        local_count: usize,
        rng: &mut impl Rng,
    ) -> Option<Vec3> {
        let subjects = &self.portal_targets(scene).subjects;
        if subjects.is_empty() {
            return None;
        }
        let start = rng
            .random_range(0..local_count + subjects.len())
            .checked_sub(local_count)?;
        // A corridor can have several furnished bays. The first randomly
        // drawn bay is often behind the wall from this particular eye.
        let mut rays = 0;
        for offset in 0..subjects.len().min(12) {
            let subject = &subjects[(start + offset) % subjects.len()];
            let point = subject.target(rng);
            if !subject.passage.crosses(eye, point) {
                continue;
            }
            if subject.seen_from(self, &scene.objects[subject.object], eye, point) {
                return Some(point);
            }
            rays += 1;
            if rays == 3 {
                break;
            }
        }
        None
    }

    /// Keep projected area and occlusion tied to the same physical subject. A ray
    /// through the doorway hitting the back wall cannot qualify a desk or screen.
    pub(in super::super) fn foreground_framing(
        &self,
        scene: &IndoorManifest,
        parent: Option<&VisibilityView>,
        rng: &mut impl Rng,
    ) -> Option<PortalFraming> {
        let targets = self.portal_targets(scene);
        let subjects = &targets.subjects[..targets.preferred];
        if subjects.is_empty() {
            return None;
        }
        let start = rng.random_range(0..subjects.len());
        let prefer_work = rng.random_bool(0.78);
        let limit = subjects.len().min(12);
        for priority in [true, false] {
            for offset in 0..limit {
                let index = (start + offset) % subjects.len();
                let subject = &subjects[index];
                if (subject.work_surface == prefer_work) != priority {
                    continue;
                }
                let object = &scene.objects[subject.object];
                let point = subject.center
                    + subject.right * rng.random_range(-0.62..0.62)
                    + subject.depth * rng.random_range(-0.70..0.70);
                let edge = point + subject.right * 0.30;
                if let Some(view) = parent {
                    let eye = view.pose.translation;
                    let inverse = view.pose.rotation.inverse();
                    if !subject.passage.crosses(eye, point)
                        || ![point, edge].into_iter().all(|p| {
                            view.in_frame(inverse * (p - eye))
                                && subject.seen_from(self, object, eye, p)
                        })
                    {
                        continue;
                    }
                }
                let Some(eye) = subject.passage.eye(scene, point, rng) else {
                    continue;
                };
                let probe = Vec3::new(eye.x, scene.floor_height(eye) + 1.5, eye.y);
                if [point, edge]
                    .into_iter()
                    .all(|p| subject.seen_from(self, object, probe, p))
                {
                    return Some(PortalFraming {
                        eye,
                        target: point,
                        subject: index,
                    });
                }
            }
        }
        None
    }

    pub(in super::super) fn sees_body_point(&self, view: &VisibilityView, point: Vec3) -> bool {
        view.in_frame(view.pose.rotation.inverse() * (point - view.pose.translation))
            && self.body_unobstructed(view.pose.translation, point)
    }

    pub(in super::super) fn sees_body_patch(&self, view: &VisibilityView, point: Vec3) -> bool {
        view.body_patch(point)
            .into_iter()
            .all(|p| self.sees_body_point(view, p))
    }

    /// Shared body landmark and, if both landmarks are unobstructed, a
    /// second composition at the head of that same person. Select the person
    /// using the original landmark, including for recorded camera policies.
    pub(in super::super) fn person_in_view(
        &self,
        view: &VisibilityView,
    ) -> Option<(Vec3, Option<Vec3>)> {
        let eye = view.pose.translation;
        let inverse = view.pose.rotation.inverse();
        let (people, _) = self.body_points.as_chunks::<3>();
        people
            .iter()
            .filter_map(|&[torso, head, upper_head]| {
                let visible =
                    |p| view.in_frame(inverse * (p - eye)) && self.body_unobstructed(eye, p);
                match (visible(torso), visible(head)) {
                    (true, true) => Some((torso.lerp(head, 0.4), Some(head))),
                    (true, false) => Some((torso, None)),
                    (false, true) => Some((head, None)),
                    _ => visible(upper_head).then_some((upper_head, None)),
                }
            })
            .min_by(|a, b| {
                eye.distance_squared(a.0)
                    .total_cmp(&eye.distance_squared(b.0))
            })
    }

    pub(in super::super) fn portal_framing(
        &self,
        scene: &IndoorManifest,
        secondary: bool,
        rng: &mut impl Rng,
    ) -> Option<PortalFraming> {
        let targets = self.portal_targets(scene);
        let first = if secondary && targets.preferred < targets.subjects.len() {
            targets.preferred
        } else {
            0
        };
        let end = if first > 0 {
            targets.subjects.len()
        } else {
            targets.preferred
        };
        let subjects = &targets.subjects[first..end];
        if subjects.is_empty() {
            return None;
        }
        // Some furniture sits behind a return wall or an open door leaf. Use a
        // small stratified scan before spending a camera proposal on that bay.
        let start = rng.random_range(0..subjects.len());
        for offset in 0..subjects.len().min(6) {
            let index = (start + offset) % subjects.len();
            let subject = &subjects[index];
            let target = subject.target(rng);
            let Some(eye) = subject.passage.eye(scene, target, rng) else {
                continue;
            };
            let probe = Vec3::new(eye.x, scene.floor_height(eye) + 1.5, eye.y);
            if subject.seen_from(self, &scene.objects[subject.object], probe, target) {
                return Some(PortalFraming {
                    eye,
                    target,
                    subject: first + index,
                });
            }
        }
        None
    }

    pub(in super::super) fn has_portal_subjects(&self, scene: &IndoorManifest) -> bool {
        !self.portal_targets(scene).subjects.is_empty()
    }

    pub(in super::super) fn only_small_portal_subjects(&self, scene: &IndoorManifest) -> bool {
        self.portal_targets(scene).only_additional
    }

    /// Use only a passage already crossed by the sightline into the occupied bay.
    pub(in super::super) fn occupied_opening(
        &self,
        scene: &IndoorManifest,
        eye: Vec3,
        point: Vec3,
    ) -> Option<(Vec2, f32)> {
        let plan = scene.program.as_ref()?;
        self.portal_targets(scene)
            .openings
            .iter()
            .find(|p| {
                let z = &plan.zones[p.zone];
                point.xz().cmpge(z.min).all()
                    && point.xz().cmple(z.max).all()
                    && p.crosses(eye, point)
            })
            .map(|p| (p.opening, p.half_width))
    }

    /// An unrestricted rig can retain shared hallway geometry while framing
    /// someone sitting in a side bay. Use the opening of that actual bay.
    pub(in super::super) fn person_doorway_eye(
        &self,
        scene: &IndoorManifest,
        point: Vec3,
        rng: &mut impl Rng,
    ) -> Option<Vec2> {
        use rand::seq::IteratorRandom;
        let plan = scene.program.as_ref()?;
        if plan.zones.len() < 2 || scene.in_primary_room(point, 0.) {
            return None;
        }
        let passage = self
            .portal_targets(scene)
            .openings
            .iter()
            .filter(|p| {
                let z = &plan.zones[p.zone];
                point.xz().cmpge(z.min).all() && point.xz().cmple(z.max).all()
            })
            .choose(rng)?;
        passage.eye(scene, point, rng)
    }

    pub(in super::super) fn portal_subject_visible(
        &self,
        scene: &IndoorManifest,
        eye: Vec3,
        view: PortalFraming,
    ) -> bool {
        let subject = &self.portal_targets(scene).subjects[view.subject];
        subject.seen_from(self, &scene.objects[subject.object], eye, view.target)
    }

    /// Frame the same visible carton or seat face from a second bearing through
    /// the opening. Hitting opposite sides of a single object does not count.
    fn share_center_surface(
        &self,
        scene: &IndoorManifest,
        parent: &VisibilityView,
        camera: &mut IndoorCamera,
        attempt: usize,
        rng: &mut impl Rng,
    ) -> bool {
        let eye = parent.pose.translation;
        let ray = *parent.pose.forward();
        let Some((id, distance)) = self.closest_collider(eye, ray, 30., false) else {
            return false;
        };
        let owner = self
            .portal_owners
            .partition_point(|&(start, _)| start <= id);
        let owner = owner.checked_sub(1).and_then(|i| self.portal_owners[i].1);
        let point = eye + ray * distance;
        let Some(subject) =
            self.portal_targets(scene).subjects.iter().find(|s| {
                owner == Some(scene.objects[s.object].id) && s.passage.crosses(eye, point)
            })
        else {
            return false;
        };
        let across = ray.cross(Vec3::Y).normalize_or_zero();
        let step = (camera.start - eye).length().clamp(0.6, 3.2);
        let sign = if attempt.is_multiple_of(2) { -1. } else { 1. };
        let next = eye + ray * (sign * step) + across * rng.random_range(-0.38..0.38);
        let delta = point - next;
        if !scene.in_primary_room(next, 0.15)
            || !subject.passage.crosses(next, point)
            || self.shell_hit(eye, ray, distance).is_some()
            || !self
                .closest_collider(
                    next,
                    delta.normalize_or_zero(),
                    delta.length() + 0.025,
                    false,
                )
                .is_some_and(|(other, hit)| other == id && (hit - delta.length()).abs() < 0.025)
        {
            return false;
        }
        camera.offset_path(next - camera.start);
        camera.aim_at(point);
        true
    }

    /// A reference can look straight through a doorway while its proposed peer
    /// sees a jamb. Test both sightlines to the same furnishing before offering
    /// a shared aim. This uses only the existing CPU visibility index.
    pub(in super::super) fn shared_portal_aim(
        &self,
        scene: &IndoorManifest,
        parent: &VisibilityView,
        camera: &mut IndoorCamera,
        attempt: usize,
        rng: &mut impl Rng,
    ) -> bool {
        if scene.generator_version < 431 || scene.program.as_ref().is_none_or(|p| p.zones.len() < 2)
        {
            return false;
        }
        let targets = self.portal_targets(scene);
        if targets.only_additional
            && scene.cameras.len() <= 2
            && attempt < 8
            && self.share_center_surface(scene, parent, camera, attempt, rng)
        {
            return true;
        }
        // Use some late proposals on lower furniture in furnished bays. A wide
        // bank of chairs must not overwhelm a visible desk during the first attempts.
        let subjects = if attempt >= 8 && targets.preferred < targets.subjects.len() {
            &targets.subjects[targets.preferred..]
        } else {
            &targets.subjects[..targets.preferred]
        };
        if subjects.is_empty() {
            return false;
        }
        let start = rng.random_range(0..subjects.len());
        let mut alternate = None;
        for offset in 0..subjects.len().min(6) {
            let subject = &subjects[(start + offset) % subjects.len()];
            let point = subject.target(rng);
            let eye = parent.pose.translation;
            let o = &scene.objects[subject.object];
            if subject.passage.crosses(eye, point)
                && parent.in_frame(parent.pose.rotation.inverse() * (point - eye))
                && subject.seen_from(self, o, eye, point)
            {
                if !subject.seen_from(self, o, camera.start, point) {
                    let Some(eye) = subject.passage.eye(scene, point, rng) else {
                        continue;
                    };
                    let shift = Vec3::new(eye.x - camera.start.x, 0., eye.y - camera.start.z);
                    if !subject.seen_from(self, o, camera.start + shift, point) {
                        continue;
                    }
                    camera.offset_path(shift);
                }
                camera.aim_at(point);
                return false;
            }
            // A peer can introduce a second doorway. Later peers may share its
            // furnishing while the usual graph still links them to the anchor.
            if alternate.is_none()
                && subject.passage.crosses(camera.start, point)
                && subject.seen_from(self, o, camera.start, point)
            {
                alternate = Some(point);
            }
        }
        if let Some(point) = alternate {
            camera.aim_at(point);
        }
        false
    }
}

impl PortalSubject {
    fn target(&self, rng: &mut impl Rng) -> Vec3 {
        self.center
            + self.right * rng.random_range(-1.0..1.0)
            + self.depth * rng.random_range(-1.0..1.0)
    }

    fn seen_from(&self, coverage: &Coverage, o: &IndoorObject, eye: Vec3, target: Vec3) -> bool {
        let delta = target - eye;
        let distance = delta.length();
        let Some(ray) = delta.try_normalize() else {
            return false;
        };
        // At a grazing angle the lining and moving leaf can expose a single
        // carton edge to one eye. A storage subject needs an aperture with
        // useful width from a second bearing as well.
        if matches!(o.kind, ObjectKind::StorageBox | ObjectKind::Locker)
            && ray.xz()[1 - self.passage.along].abs() < 0.60 * ray.xz().length()
        {
            return false;
        }
        // Reject grazing or distant fallback patches before tracing. This is a
        // solid-angle threshold, independent of sensor resolution and projection.
        if additional_subject(o.kind)
            && 4. * self.right.cross(self.depth).dot(ray).abs() < 0.0006 * delta.length_squared()
        {
            return false;
        }
        let Some((id, hit)) = coverage.closest_collider(eye, ray, distance + 0.025, false) else {
            return false;
        };
        let end = coverage
            .portal_owners
            .partition_point(|&(start, _)| start <= id);
        end > 0
            && coverage.portal_owners[end - 1].1 == Some(o.id)
            && coverage.shell_hit(eye, ray, hit).is_none()
    }
}

impl Opening {
    fn eye(&self, scene: &IndoorManifest, target: Vec3, rng: &mut impl Rng) -> Option<Vec2> {
        let mut opening = self.opening;
        opening[self.along] += rng.random_range(-0.84..0.84) * self.half_width;
        let direction = (opening - target.xz()).try_normalize()?;
        let (lo, hi) = scene.primary_room_bounds();
        // The ray starts at the boundary. Fit its available run in the actual
        // room before drawing a camera distance, including in narrow corridors.
        let mut far = 3.4_f32;
        let mut near = 0.80_f32;
        for axis in 0..2 {
            let component = direction[axis];
            if component.abs() < 1e-5 {
                if !(lo[axis] + 0.28..=hi[axis] - 0.28).contains(&opening[axis]) {
                    return None;
                }
                continue;
            }
            let first = (lo[axis] + 0.28 - opening[axis]) / component;
            let last = (hi[axis] - 0.28 - opening[axis]) / component;
            near = near.max(first.min(last));
            far = far.min(first.max(last));
        }
        (near < far).then(|| opening + direction * rng.random_range(near..far))
    }

    fn crosses(&self, eye: Vec3, target: Vec3) -> bool {
        let normal = 1 - self.along;
        let ray = target.xz() - eye.xz();
        let t = (self.opening[normal] - eye.xz()[normal]) / ray[normal];
        (0.0..1.0).contains(&t)
            && (eye.xz()[self.along] + t * ray[self.along] - self.opening[self.along]).abs()
                < self.half_width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_detail_accounts_for_lens_magnification_pose_and_sensor_aspect() {
        use bevy_zeroverse_capture::calibration::{Fisheye, FisheyeFit, FisheyeSensor};
        let mut v = VisibilityView {
            lens: None,
            pose: Transform::IDENTITY,
            scale: Vec2::new(1.3, 1.),
            offset: Vec2::ZERO,
            points: vec![],
            pixel_count: 0,
        };
        let p = Vec3::NEG_Z * 2.;
        let area = v.body_patch_area(p);
        assert!((area - 0.18 * 0.08 / 16.).abs() < 1e-8);
        assert!((v.body_patch_area(2. * p) * 4. - area).abs() < 1e-8);
        v.pose.rotation = Quat::from_rotation_z(0.62);
        v.offset = Vec2::new(0.04, -0.025);
        assert!((v.body_patch_area(p) - area).abs() < 1e-8);
        v.scale *= 0.5;
        assert!((v.body_patch_area(p) - 4. * area).abs() < 1e-8);
        assert_eq!(v.body_patch_area(-p), 0.);
        let sensor = FisheyeSensor {
            lens: Fisheye {
                coefficients: [0.017, -0.001, 0., 0.],
                max_angle: 1.72,
            },
            fit: FisheyeFit::Circular,
            anisotropy: 1.,
        };
        v.lens = Some(sensor.calibration([1250, 1000], [0., 0.]).unwrap());
        let angular = v.body_patch_area(p);
        assert!(angular > 0. && angular < area);
        v.lens = Some(sensor.calibration([400, 500], [0., 0.]).unwrap());
        assert!((angular - v.body_patch_area(p)).abs() < 1e-8);
    }

    #[test]
    fn stockroom_targets_use_the_visible_carton_face_and_actual_door_opening() {
        use crate::scene::procedural_indoor::layout::{stream, IndoorLayout};
        let mut scene =
            IndoorManifest::generate_with_humans(910011, IndoorLayout::Mixed, 0.65, 0, 0.25)
                .unwrap();
        let coverage = Coverage::new(&scene);
        assert!(coverage.only_small_portal_subjects(&scene));
        let targets = coverage.portal_targets(&scene);
        let ids: std::collections::BTreeSet<_> =
            targets.subjects.iter().map(|s| s.object).collect();
        assert!(ids.len() >= 2);
        for s in &targets.subjects {
            let carton = &scene.objects[s.object];
            assert!(matches!(
                carton.kind,
                ObjectKind::StorageBox | ObjectKind::Locker
            ));
            let local = carton.transform().rotation.inverse() * (s.center - carton.position);
            assert!((local.y - carton.size.y * 0.55).abs() < 1e-5);
            assert!(((local.xz() / carton.size.xz()).abs().max_element() - 0.49).abs() < 1e-4);
        }
        let mut rng = stream(scene.seed, 117);
        let proposal = (0..32)
            .find_map(|_| coverage.foreground_framing(&scene, None, &mut rng))
            .expect("a staged carton or locker should present a visible face through the stockroom opening");
        let eye = Vec3::new(
            proposal.eye.x,
            scene.floor_height(proposal.eye) + 1.5,
            proposal.eye.y,
        );
        assert!(targets.subjects[proposal.subject]
            .passage
            .crosses(eye, proposal.target));
        assert!(coverage.portal_subject_visible(&scene, eye, proposal));
        scene.generator_version = 432;
        assert!(!Coverage::new(&scene).has_portal_subjects(&scene));
    }

    #[test]
    fn a_clear_doorway_with_a_hidden_desk_is_rejected() {
        let scene = IndoorManifest::generate(
            910093,
            super::super::super::super::layout::IndoorLayout::Hallway,
            0.65,
            0,
        )
        .unwrap();
        let mut desk = scene
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Desk)
            .unwrap()
            .clone();
        desk.position = Vec3::new(0., 0., -3.);
        desk.size = Vec3::new(1.2, 0.76, 0.6);
        desk.yaw = 0.;
        let point = desk.position + Vec3::Y * (desk.size.y - 0.005);
        let eye = Vec3::new(0., 1.45, 2.);
        let subject = PortalSubject {
            passage: Opening {
                zone: 1,
                opening: Vec2::ZERO,
                along: 0,
                half_width: 0.55,
            },
            center: point,
            right: Vec3::X,
            depth: Vec3::ZERO,
            object: desk.id,
            work_surface: true,
        };
        let mut coverage = Coverage::new(&scene);
        coverage.shell = None;
        coverage.colliders = vec![Collider {
            center: desk.position + Vec3::Y * desk.size.y * 0.5,
            half: desk.size * 0.5,
            inverse: Quat::IDENTITY,
            shape: ColliderShape::Box,
            label: "desk",
        }];
        coverage.portal_owners = vec![(0, Some(desk.id)), (1, None)];
        coverage.index = Some(index::Index::new(&coverage.colliders));
        assert!(subject.passage.crosses(eye, point));
        assert!(subject.seen_from(&coverage, &desk, eye, point));
        coverage.colliders.push(Collider {
            center: Vec3::new(0., 1., -1.4),
            half: Vec3::splat(0.32),
            inverse: Quat::IDENTITY,
            shape: ColliderShape::Box,
            label: "desk",
        });
        coverage.index = Some(index::Index::new(&coverage.colliders));
        assert!(!subject.seen_from(&coverage, &desk, eye, point));
    }
    #[test]
    fn portrait_retry_uses_the_same_visible_person_and_never_a_hidden_head() {
        use crate::scene::procedural_indoor::layout::IndoorLayout;
        let scene = IndoorManifest::generate(910093, IndoorLayout::Hallway, 0.65, 0).unwrap();
        let mut coverage = Coverage::new(&scene);
        coverage.shell = None;
        coverage.colliders.clear();
        coverage.index = None;
        let view = VisibilityView {
            lens: None,
            pose: Transform::IDENTITY,
            scale: Vec2::ONE,
            offset: Vec2::ZERO,
            points: vec![],
            pixel_count: 0,
        };
        let torso = Vec3::new(0., 0., -2.);
        let head = torso + Vec3::Y * 0.5;
        let upper_head = head + Vec3::Y * 0.08;
        let away = Vec3::new(-1.5, 0., -1.);
        coverage.body_points = vec![
            torso + away,
            head + away,
            upper_head + away,
            torso,
            head,
            upper_head,
        ];
        assert_eq!(
            coverage.person_in_view(&view),
            Some((torso.lerp(head, 0.4), Some(head)))
        );
        coverage.colliders.push(Collider {
            center: Vec3::new(0., 0.25, -1.),
            half: Vec3::splat(0.08),
            inverse: Quat::IDENTITY,
            shape: ColliderShape::Box,
            label: "partition",
        });
        assert_eq!(coverage.person_in_view(&view), Some((torso, None)));
        coverage.colliders[0].center.y = 0.;
        assert_eq!(coverage.person_in_view(&view), Some((head, None)));
        coverage.colliders[0].half.y = 0.4;
        assert_eq!(
            coverage.person_in_view(&view),
            Some(((torso + away).lerp(head + away, 0.4), Some(head + away)))
        );
    }
}
