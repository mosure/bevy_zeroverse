//! Seeded work-area transforms and mixed clustered/uniform surface proposals.
//! All proposals still pass the same true-outline and peer-overlap checks.
use super::super::objects::computers::displays::stock as monitor_stock;
use super::*;
pub(super) mod accents;
mod desk_fans;
mod workstations;
pub(super) use workstations::OfficeFitout;

/// Preserve a user's comfortable viewing cone without imposing exact optical
/// convergence on their seat. Reuse the same adjustment when seating settles.
pub(super) fn screen_facing_yaw(screen: &IndoorObject, viewer: Vec3) -> f32 {
    let delta = viewer - screen.position;
    let range = if screen.kind == ObjectKind::Laptop {
        0.18
    } else {
        0.19
    };
    delta.x.atan2(delta.z) + stream(screen.seed, 0x5343_5245_454e_5941).random_range(-range..range)
}
/// An edge station has room for an articulated head, a writing patch and
/// either a left- or right-handed seated user. Work in the support's own frame.
pub(super) fn desk_lamp_placement(
    desk: &IndoorObject,
    seat: Option<Vec3>,
    handed: f32,
    height: f32,
) -> (Vec3, Vec3) {
    let mut r = stream(desk.seed, 0x4453_4b4c_5354_4154);
    let diameter: f32 = r.random_range(0.15..0.29);
    let aspect = r.random_range(0.76_f32..1.36).sqrt();
    let size = Vec3::new(diameter * aspect, height, diameter / aspect);
    let along = seat
        .and_then(|p| {
            let local = desk.transform().rotation.inverse() * (p - desk.position);
            (local.xz() / desk.size.xz()).try_normalize()
        })
        .unwrap_or(Vec2::Y);
    let side = Vec2::new(along.y, -along.x) * handed;
    let bearing: f32 = r.random_range(0.22..1.70);
    let axis = side * bearing.sin() - along * bearing.cos();
    let available =
        (desk.size.xz() * 0.5 - Vec2::splat(size.xz().length() * 0.5 + 0.016)).max(Vec2::ZERO);
    let edge_fraction = 0.40 + 0.56 * r.random_range(0.0_f32..1.).sqrt();
    let offset = available * axis / axis.abs().max_element() * edge_fraction;
    (Vec3::new(offset.x, 0., offset.y), size)
}

/// A desk's equipment and paper use vary continuously before any item is
/// proposed. Display geometry and every accepted footprint remain independent.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct WorkspaceProgram {
    pub screen_affinity: f32,
    pub monitor_affinity: f32,
    pub companion_affinity: f32,
    pub docking_affinity: f32,
    pub paper_affinity: f32,
    pub display_span_fraction: f32,
    pub rear_fraction: f32,
    pub asymmetry_fraction: f32,
    pub accessory_affinity: f32,
    pub monitor_gap_m: f32,
    pub monitor_depth_scatter_m: f32,
    pub monitor_size_scatter: f32,
    pub workstation_heading: f32,
    pub laptop_depth_fraction: f32,
    pub docking_side: f32,
}

impl WorkspaceProgram {
    fn monitor_width(&self, width: f32, rng: &mut ChaCha8Rng) -> f32 {
        // Zero scatter is a valid coherent workstation, including when a
        // tiny sampled spread rounds both floating-point endpoints to 1.
        width * rng.random_range(1. - self.monitor_size_scatter..=1. + self.monitor_size_scatter)
    }
}

pub(crate) fn workspace_parameters(support: &IndoorObject) -> WorkspaceProgram {
    let mut rng = stream(support.seed, 907);
    let mut arrangement = stream(support.seed, 0x574f524b504f5345);
    WorkspaceProgram {
        screen_affinity: rng.random_range(0.38..0.98),
        monitor_affinity: rng.random_range(0.14..0.92),
        companion_affinity: rng.random_range(0.04..0.82),
        docking_affinity: rng.random_range(0.06..0.76),
        paper_affinity: rng.random_range(0.18..0.98),
        display_span_fraction: rng.random_range(0.34..0.66),
        rear_fraction: rng.random_range(0.11..0.27),
        asymmetry_fraction: rng.random_range(-0.09..0.09),
        accessory_affinity: rng.random_range(0.20..0.95),
        monitor_gap_m: arrangement.random_range(0.025..0.16),
        monitor_depth_scatter_m: arrangement.random_range(0.0..0.065),
        monitor_size_scatter: arrangement.random_range(0.0..0.16),
        workstation_heading: arrangement.random_range(-0.16..0.16),
        laptop_depth_fraction: arrangement.random_range(-0.20..0.13),
        docking_side: if arrangement.random_bool(0.5) {
            -1.
        } else {
            1.
        },
    }
}

impl IndoorManifest {
    /// A portable computer belongs to a particular chair. Use the installed
    /// top, the ordinary optical facing convention, and the caller's area budget.
    pub(super) fn place_study_laptop(
        &mut self,
        table: &IndoorObject,
        seat_id: usize,
        available_area: f32,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        use super::super::{objects::tables, placement::rotated_half};
        use super::dining_places::{nearest_edge, MAX_DINING_REACH_M};
        let seat = &self.objects[seat_id];
        if seat.kind != ObjectKind::Chair || seat.interaction_target != Some(table.id) {
            return false;
        }
        let width = rng.random_range(0.27..0.38);
        let size = Vec3::new(
            width,
            width * rng.random_range(0.61..0.79),
            width * rng.random_range(0.71..0.92),
        );
        if size.x * size.z > available_area {
            return false;
        }

        let top = table.transform();
        let operator = seat.position;
        let local = top
            .compute_affine()
            .inverse()
            .transform_point3(operator)
            .xz();
        let outline = tables::outline(table);
        let Some((edge, tangent)) = nearest_edge(&outline, local) else {
            return false;
        };
        let inward = tangent.perp();
        let mut laptop = self.candidate(ObjectKind::Laptop, table.position, size, table.yaw, rng);
        laptop.interaction_target = Some(seat_id);
        let id = laptop.id;
        let jitter = rng.random_range(-0.06..0.06);
        let setback = rng.random_range(0.035..0.075);
        // Use the edge at the operator, including on long rows or tapered tops.
        // Try either hand if an installed fitting occupies their first choice.
        let placed = [jitter, jitter + 0.13, jitter - 0.13]
            .into_iter()
            .any(|side| {
                let mut center = edge + tangent * side + inward * (size.z * 0.5 + setback);
                let world = |p: Vec2| top.transform_point(Vec3::new(p.x, table.size.y, p.y));
                laptop.position = world(center);
                let yaw = screen_facing_yaw(&laptop, operator) - table.yaw;
                let half = rotated_half(size.xz(), yaw);
                center += inward * (inward.abs().dot(half) - size.z * 0.5);
                laptop.position = world(center);
                if local.distance_squared(center) > MAX_DINING_REACH_M.powi(2) {
                    return false;
                }
                self.admit_supported_prop_with_outline(table, laptop.clone(), Some(&outline))
            });
        if !placed {
            return false;
        }
        if let Some(program) = self
            .assembly_diagnostics
            .programs
            .iter_mut()
            .find(|p| p.members.contains(&table.id))
        {
            program.members.push(id);
        }
        true
    }

    fn admit_monitor(
        &mut self,
        support: &IndoorObject,
        mut o: IndoorObject,
        portrait: bool,
    ) -> bool {
        if self.generator_version >= monitor_stock::VERSION {
            monitor_stock::install(&mut o, portrait);
        }
        self.admit_supported_prop(support, o)
    }

    /// Aim edge-mounted adjustable lamps toward a usable part of a worktop.
    /// Each heading still has to pass full support, peer and cable clearance.
    pub(super) fn orient_and_check_prop(
        &self,
        prop: &mut IndoorObject,
        support: &IndoorObject,
        tabletop: Option<&[Vec2]>,
    ) -> bool {
        let clear = |prop: &IndoorObject| match tabletop {
            Some(poly) => self.prop_clear_on(prop, support, 0.012, PropSurface::Top(Some(poly))),
            None => self.prop_clear(prop, support, 0.012),
        };
        if prop.kind == ObjectKind::DeskLamp
            && matches!(
                support.kind,
                ObjectKind::Desk
                    | ObjectKind::Table
                    | ObjectKind::CoffeeTable
                    | ObjectKind::SideTable
            )
        {
            let lamp = super::super::objects::accessories::lamp_parameters(prop);
            let offset =
                support.transform().rotation.inverse() * (prop.position - support.position);
            let distance_from_center = (offset.xz() / support.size.xz()).length();
            if lamp.head_tilt_radians > 0.06 && distance_from_center > 0.15 {
                let mut r = stream(prop.seed, 0x574f_524b_4c49_4748);
                let target = support.transform().transform_point(Vec3::new(
                    support.size.x * r.random_range(-0.13..0.13),
                    0.,
                    support.size.z * r.random_range(-0.13..0.13),
                ));
                let toward = target - prop.position;
                let proposed = prop.yaw;
                prop.yaw = toward.x.atan2(toward.z) - lamp.head_swivel_radians
                    + r.random_range(-0.21..0.21);
                if clear(prop) {
                    return true;
                }
                prop.yaw = proposed;
            }
        }
        clear(prop)
    }

    /// Functional work areas vary within every room activity, rather than
    /// restricting desktop displays to one named office profile. Proposals
    /// reference the actual chair and all use the unchanged support/peer gate.
    pub(super) fn decorate_workspace(
        &mut self,
        support: &IndoorObject,
        office: Option<OfficeFitout>,
    ) {
        let p = workspace_parameters(support);
        let mut rng = stream(support.seed, 908);
        if let Some(fitout) =
            office.filter(|_| support.kind == ObjectKind::Desk && !support.neighbor)
        {
            self.fit_office_stations(support, &p, fitout);
        } else {
            let screen = rng.random_bool(p.screen_affinity as f64);
            let monitor = screen
                && support.kind == ObjectKind::Desk
                && support.size.y >= 0.65
                && rng.random_bool(p.monitor_affinity as f64);
            let twin = monitor
                && support.size.x >= 1.18
                && support.size.z >= 0.62
                && rng.random_bool(p.companion_affinity as f64);
            let docked = monitor && !twin && rng.random_bool(p.docking_affinity as f64);
            let rear = -support.size.z * p.rear_fraction;
            let centre = p.asymmetry_fraction * support.size.x;
            if monitor {
                let count = if twin { 2 } else { 1 };
                let span = (support.size.x * p.display_span_fraction).min(1.12);
                let width = if twin {
                    ((span - p.monitor_gap_m) * 0.5).clamp(0.34, 0.53)
                } else {
                    rng.random_range(0.39_f32..0.83).min(support.size.x * 0.58)
                };
                for i in 0..count {
                    let side = if twin { i as f32 * 2. - 1. } else { 0. };
                    let width = p.monitor_width(width, &mut rng);
                    let x = centre + side * (width * 0.5 + p.monitor_gap_m * 0.5)
                        - if docked {
                            p.docking_side * support.size.x * 0.12
                        } else {
                            0.
                        };
                    // Portrait and broad displays reserve their true dimensions,
                    // including stand and tilt; there is no post-placement scale.
                    let portrait = rng.random_bool(0.17);
                    let (width, height) =
                        if portrait && self.generator_version >= monitor_stock::VERSION {
                            // The product sets the installed height before admission.
                            (monitor_stock::portrait_width(width, rng.random()), 0.)
                        } else if portrait {
                            (width.min(0.36), rng.random_range(0.44..0.60))
                        } else {
                            (width, rng.random_range(0.33..0.49))
                        };
                    let z = rear
                        + rng.random_range(-p.monitor_depth_scatter_m..=p.monitor_depth_scatter_m);
                    let pos = support
                        .transform()
                        .transform_point(Vec3::new(x, support.size.y, z));
                    let size = Vec3::new(width, height, rng.random_range(0.19..0.28));
                    let yaw = p.workstation_heading + side * rng.random_range(0.08..0.25);
                    let o =
                        self.candidate(ObjectKind::Monitor, pos, size, support.yaw + yaw, &mut rng);
                    self.admit_monitor(support, o, portrait);
                }
            }
            if screen && (!monitor || docked) {
                let x = if docked {
                    p.docking_side * support.size.x * rng.random_range(0.24..0.32)
                } else {
                    centre
                };
                self.supported_prop(
                    support,
                    ObjectKind::Laptop,
                    Vec3::new(x, 0., support.size.z * p.laptop_depth_fraction),
                    Vec3::new(
                        rng.random_range(0.27..0.40),
                        rng.random_range(0.23..0.32),
                        rng.random_range(0.30..0.39),
                    ),
                    p.workstation_heading + rng.random_range(-0.16..0.16),
                    &mut rng,
                );
            }
            if self
                .objects
                .iter()
                .any(|o| o.support == Some(support.id) && o.kind == ObjectKind::Monitor)
            {
                self.place_prop(
                    support,
                    ObjectKind::Keyboard,
                    Vec3::ZERO,
                    super::super::items::sizing::loose(ObjectKind::Keyboard, &mut rng).unwrap(),
                    0.,
                    &mut rng,
                );
                self.place_prop(
                    support,
                    ObjectKind::Mouse,
                    Vec3::ZERO,
                    super::super::items::sizing::loose(ObjectKind::Mouse, &mut rng).unwrap(),
                    0.,
                    &mut rng,
                );
            }
        }
        // A personal device is a workstation companion, not only a rare draw
        // from the general accessory catalog. It uses the same support gate.
        if rng.random_bool((0.42 + p.accessory_affinity * 0.42) as f64) {
            self.place_prop(
                support,
                ObjectKind::Phone,
                Vec3::new(
                    support.size.x * rng.random_range(-0.32..0.32),
                    0.,
                    support.size.z * rng.random_range(0.05..0.30),
                ),
                super::super::items::sizing::loose(ObjectKind::Phone, &mut rng).unwrap(),
                rng.random_range(-1.1..1.1),
                &mut rng,
            );
        }
        if rng.random_bool(p.paper_affinity as f64) {
            let paper_size =
                super::super::items::sizing::loose(ObjectKind::Notepad, &mut rng).unwrap();
            let side = if rng.random_bool(0.5) { -1. } else { 1. };
            self.place_prop(
                support,
                if rng.random_bool(0.42) {
                    ObjectKind::Notepad
                } else {
                    ObjectKind::Notebook
                },
                Vec3::new(side * support.size.x * 0.27, 0., support.size.z * 0.10),
                paper_size,
                rng.random_range(-0.30..0.30),
                &mut rng,
            );
        }
        if rng.random_bool(p.accessory_affinity as f64) {
            let (kind, size) = super::decor::drink(&mut rng);
            self.place_prop(
                support,
                kind,
                Vec3::new(support.size.x * 0.32, 0., support.size.z * 0.12),
                size,
                rng.random_range(-1.2..1.2),
                &mut rng,
            );
        }
        if rng.random_bool((p.accessory_affinity * 0.55) as f64) {
            self.place_prop(
                support,
                ObjectKind::PenHolder,
                Vec3::new(-support.size.x * 0.34, 0., -support.size.z * 0.24),
                Vec3::new(0.08, rng.random_range(0.13..0.20), 0.08),
                rng.random_range(-0.3..0.3),
                &mut rng,
            );
        }
    }
}

impl IndoorManifest {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn place_prop(
        &mut self,
        support: &IndoorObject,
        kind: ObjectKind,
        offset: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) {
        let size = super::super::items::sizing::loose(kind, rng).unwrap_or(size);
        let mut program = stream(support.seed, 906);
        let handed = if program.random_bool(0.5) { -1. } else { 1. };
        let angle = program.random_range(-0.32..0.32);
        let spread = program.random_range(0.78..1.05);
        let disorder = program.random_range(0.025..0.16);
        let shift = Vec3::new(
            program.random_range(-0.12..0.12) * support.size.x.min(1.8),
            0.,
            program.random_range(-0.12..0.10) * support.size.z.min(1.0),
        );
        let mut offset = shift
            + Quat::from_rotation_y(angle)
                * Vec3::new(offset.x * handed * spread, 0., offset.z * spread);
        offset += Vec3::new(
            rng.random_range(-disorder..disorder),
            0.,
            rng.random_range(-disorder..disorder),
        );
        let mut yaw = angle + yaw * handed + rng.random_range(-disorder * 2.5..disorder * 2.5);
        // Handles, bottle labels and loose personal items should not all face
        // the same seat/room axis. Keep screens and inputs coupled to the user.
        if matches!(
            kind,
            ObjectKind::Mug
                | ObjectKind::CoffeeCup
                | ObjectKind::WaterBottle
                | ObjectKind::SodaCan
                | ObjectKind::PenHolder
                | ObjectKind::Dishware
        ) {
            yaw = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        } else if matches!(
            kind,
            ObjectKind::Notebook | ObjectKind::Notepad | ObjectKind::Phone
        ) {
            yaw += rng.random_range(-0.55..0.55);
        }
        if matches!(kind, ObjectKind::Keyboard | ObjectKind::Mouse) {
            let (position, facing, count) = self
                .objects
                .iter()
                .filter(|o| o.support == Some(support.id) && o.kind == ObjectKind::Monitor)
                .fold(
                    (Vec3::ZERO, Vec3::ZERO, 0_u32),
                    |(position, facing, count), monitor| {
                        (
                            position + monitor.position,
                            facing + Quat::from_rotation_y(monitor.yaw) * Vec3::Z,
                            count + 1,
                        )
                    },
                );
            if count > 0 {
                // A dual-screen workstation has one user's keyboard between
                // the screens, rather than one input device at each monitor.
                let facing_yaw = facing.x.atan2(facing.z);
                // A shared user's reach couples input devices to the screen,
                // without erasing all the previously sampled placement noise.
                let mut reach = stream(support.seed, 0x494e_5055_5450_4f53);
                let reach_z = reach.random_range(0.22..0.36);
                let lateral = reach.random_range(-0.065..0.065);
                let mouse_spacing = reach.random_range(0.22..0.34);
                let local = Vec3::new(
                    lateral
                        + if kind == ObjectKind::Mouse {
                            handed * mouse_spacing
                        } else {
                            0.
                        }
                        + rng.random_range(-0.025..0.025),
                    0.,
                    reach_z + rng.random_range(-0.035..0.035),
                );
                let world = position / count as f32 + Quat::from_rotation_y(facing_yaw) * local;
                offset = support
                    .transform()
                    .compute_affine()
                    .inverse()
                    .transform_point3(world)
                    .with_y(0.);
                yaw = facing_yaw - support.yaw + rng.random_range(-0.18..0.18);
            }
        }

        self.prop(support, kind, offset, size, yaw, rng);
    }
}

pub(super) fn scatter_proposal(
    objects: &[IndoorObject],
    support: &IndoorObject,
    kind: ObjectKind,
    size: Vec3,
    rng: &mut ChaCha8Rng,
) -> (Vec3, f32) {
    use rand::seq::IteratorRandom;
    let mut offset = Vec3::new(
        rng.random_range(-0.47..0.47) * support.size.x,
        0.,
        rng.random_range(-0.47..0.47) * support.size.z,
    );
    let mut yaw = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
    // Accessories form loose, variably rotated clusters around an existing
    // work item; the uniform component still explores the entire usable top.
    if rng.random_bool(0.48) {
        if let Some(anchor) = objects
            .iter()
            .filter(|o| {
                o.support == Some(support.id)
                    && matches!(
                        o.kind,
                        ObjectKind::Notebook
                            | ObjectKind::Notepad
                            | ObjectKind::Laptop
                            | ObjectKind::Books
                    )
            })
            .choose(rng)
        {
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            let r = 0.5 * (anchor.size.xz().length() + size.xz().length())
                + rng.random_range(0.025..0.15);
            let local = support
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(anchor.position);
            offset = (local + Vec3::new(angle.cos() * r, 0., angle.sin() * r)).with_y(0.);
            if matches!(
                kind,
                ObjectKind::Pencil | ObjectKind::Phone | ObjectKind::Notepad
            ) {
                yaw = anchor.yaw - support.yaw + rng.random_range(-0.45..0.45);
            }
        }
    }
    (offset, yaw)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn desk_lamp_stations_vary_metric_footprints_and_seated_side_without_edge_clipping() {
        let mut desk = super::super::super::objects::audit::fixture(ObjectKind::Desk, 0);
        desk.yaw = 0.83;
        desk.size = Vec3::new(1.50, 0.74, 0.78);
        let seat = desk.transform().transform_point(Vec3::new(0., 0., 1.20));
        let opposite = desk.transform().transform_point(Vec3::new(0., 0., -1.20));
        let mut patches = std::collections::BTreeSet::new();
        let mut sizes = std::collections::BTreeSet::new();
        for seed in 0..128 {
            desk.seed = seed;
            let (p, s) = desk_lamp_placement(&desk, Some(seat), 1., 0.4);
            assert_eq!((p, s), desk_lamp_placement(&desk, Some(seat), 1., 0.4));
            let (q, qs) = desk_lamp_placement(&desk, Some(opposite), 1., 0.4);
            assert_eq!(s, qs);
            assert!((p + q).length() < 1e-6);
            let (left, _) = desk_lamp_placement(&desk, Some(seat), -1., 0.4);
            assert!(p.x > 0. && left.x < 0.);
            assert!((p.xz().abs() + Vec2::splat(s.xz().length() * 0.5 + 0.012))
                .cmple(desk.size.xz() * 0.5)
                .all());
            patches.insert(((p.x * 20.).round() as i32, (p.z * 20.).round() as i32));
            sizes.insert(((s.x * 100.).round() as i32, (s.z * 100.).round() as i32));
        }
        assert!(patches.len() > 35 && sizes.len() > 32);
    }

    #[test]
    fn task_lamp_targets_an_interior_work_area_and_preserves_blocked_pose_fallback() {
        use super::super::super::objects::{accessories, audit};
        let mut room =
            IndoorManifest::generate_with_humans(42, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        room.objects.clear();
        let mut desk = audit::fixture(ObjectKind::Desk, 0);
        desk.id = 0;
        desk.position = Vec3::ZERO;
        desk.yaw = 0.72;
        desk.size = Vec3::new(2.0, 0.75, 1.2);
        room.objects.push(desk.clone());
        let mut count = 0;
        for seed in 0..32 {
            let mut lamp = audit::fixture(ObjectKind::DeskLamp, seed);
            lamp.id = 1;
            lamp.support = Some(desk.id);
            lamp.solid = false;
            lamp.size = Vec3::new(0.26, 0.44, 0.19);
            lamp.position = desk
                .transform()
                .transform_point(Vec3::new(0.63, 0.75, 0.26));
            lamp.yaw = desk.yaw + 1.2;
            if accessories::lamp_parameters(&lamp).head_tilt_radians < 0.08 {
                continue;
            }
            assert!(room.orient_and_check_prop(&mut lamp, &desk, None));
            assert!(room.prop_clear(&lamp, &desk, 0.012));
            let beam = accessories::lamps::beam(&lamp);
            let intercept = beam.position
                + beam.direction * ((lamp.position.y - beam.position.y) / beam.direction.y);
            let toward = (desk.position - lamp.position).xz().normalize();
            assert!((intercept - beam.position).xz().normalize().dot(toward) > 0.71);
            assert!(
                intercept.xz().distance(desk.position.xz())
                    < beam.position.xz().distance(desk.position.xz())
            );
            count += 1;
        }
        assert!(count > 12);
        // On a narrow top only the original lengthwise reservation can fit.
        desk.size = Vec3::new(1.4, 0.75, 0.23);
        room.objects[0] = desk.clone();
        let mut lamp = audit::fixture(ObjectKind::DeskLamp, 89);
        lamp.seed = (0..99)
            .find(|&s| {
                lamp.seed = s;
                accessories::lamp_parameters(&lamp).head_tilt_radians > 0.1
            })
            .unwrap();
        lamp.id = 1;
        lamp.support = Some(0);
        lamp.size = Vec3::new(0.32, 0.44, 0.14);
        lamp.position = desk.transform().transform_point(Vec3::new(0.38, 0.75, 0.));
        lamp.yaw = desk.yaw;
        assert!(room.orient_and_check_prop(&mut lamp, &desk, None));
        assert_eq!(lamp.yaw, desk.yaw);
    }

    #[test]
    fn coherent_monitor_widths_accept_zero_and_sub_ulp_spread() {
        let support = super::super::super::objects::audit::fixture(ObjectKind::Desk, 7);
        let mut p = workspace_parameters(&support);
        for spread in [0., f32::EPSILON * 0.1, 0.05, 0.16] {
            p.monitor_size_scatter = spread;
            for seed in 0..32 {
                let actual = p.monitor_width(0.5, &mut stream(seed, 42));
                assert_eq!(actual, p.monitor_width(0.5, &mut stream(seed, 42)));
                assert!(actual.is_finite());
                assert!((actual - 0.5).abs() <= spread * 0.5 + f32::EPSILON);
                if spread < f32::EPSILON * 0.25 {
                    assert_eq!(actual, 0.5);
                }
            }
        }
    }
    use crate::scene::procedural_indoor::validation::validate_layout;
    use std::collections::BTreeSet;

    #[test]
    fn functional_screens_do_not_depend_on_loose_clutter_thinning() {
        let mut checked = 0;
        for seed in 0..32 {
            let mut base =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                    .unwrap();
            let Some(mut support) = base
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::Desk)
                .cloned()
            else {
                continue;
            };
            support.id = 0;
            base.objects = vec![support.clone()];
            let screens = |clutter| {
                let mut scene = base.clone();
                scene
                    .program
                    .as_mut()
                    .unwrap()
                    .domain
                    .as_mut()
                    .unwrap()
                    .clutter = clutter;
                let fitout = OfficeFitout::sample(&scene);
                scene.decorate_workspace(&support, fitout);
                let screens: Vec<_> = scene
                    .objects
                    .iter()
                    .filter(|o| matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop))
                    .cloned()
                    .collect();
                for screen in &screens {
                    assert!(scene.prop_clear(screen, &support, 0.012));
                }
                screens
            };
            let sparse = screens(0.);
            checked += sparse.len();
            assert_eq!(sparse, screens(1.), "workspace seed={seed}");
        }
        assert!(checked >= 8);
    }

    #[test]
    fn workspaces_accept_multiple_screen_arrangements_without_support_or_facing_regressions() {
        let mut programme_cells = BTreeSet::new();
        let mut arrangements = BTreeSet::new();
        let mut desks_with_monitors = 0;
        let mut dual_desks = 0;
        let mut facing_angles = Vec::new();
        for seed in 0..96 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.)
                    .unwrap();
            validate_layout(&scene).unwrap();
            for support in scene.objects.iter().filter(|s| s.kind == ObjectKind::Desk) {
                let p = workspace_parameters(support);
                assert_eq!(
                    serde_json::to_value(&p).unwrap(),
                    serde_json::to_value(workspace_parameters(support)).unwrap()
                );
                programme_cells.insert([
                    (p.monitor_affinity * 20.) as u8,
                    (p.companion_affinity * 20.) as u8,
                    (p.paper_affinity * 20.) as u8,
                ]);
                let screens: Vec<_> = scene
                    .objects
                    .iter()
                    .filter(|o| {
                        o.support == Some(support.id)
                            && matches!(o.kind, ObjectKind::Laptop | ObjectKind::Monitor)
                    })
                    .collect();
                let monitors = screens
                    .iter()
                    .filter(|s| s.kind == ObjectKind::Monitor)
                    .count();
                let laptops = screens
                    .iter()
                    .filter(|s| s.kind == ObjectKind::Laptop)
                    .count();
                arrangements.insert((monitors, laptops));
                desks_with_monitors += usize::from(monitors > 0);
                dual_desks += usize::from(monitors >= 2);
                for screen in screens {
                    assert!(scene.prop_clear(screen, support, 0.012));
                    if let Some(chair) = screen.interaction_target.map(|i| &scene.objects[i]) {
                        let forward = Quat::from_rotation_y(screen.yaw) * Vec3::Z;
                        let delta = (chair.position - screen.position).with_y(0.).normalize();
                        assert!(forward.dot(delta) >= 0.19_f32.cos() - 1e-5);
                        facing_angles.push(forward.dot(delta).clamp(-1., 1.).acos());
                    }
                }
            }
        }
        assert!(programme_cells.len() > 96);
        assert!(
            desks_with_monitors >= 24,
            "accepted monitor desks: {desks_with_monitors}"
        );
        assert!(dual_desks >= 3, "accepted dual desks: {dual_desks}");
        assert!(facing_angles.len() > 32);
        assert!(facing_angles.iter().filter(|&&a| a > 0.04).count() > facing_angles.len() / 2);
        assert!(arrangements.contains(&(0, 0)) && arrangements.contains(&(0, 1)));
        assert!(arrangements.contains(&(1, 0)) && arrangements.contains(&(2, 0)));
    }
}
