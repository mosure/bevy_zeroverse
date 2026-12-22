//! Joint chair/person placement, after furniture, props and static poses exist.
use super::super::{
    footprint::Footprint,
    humans,
    objects::{chairs, tables},
};
use super::*;
use std::cell::OnceCell;

/// One insertion search changes the chair transform and occupant pose, never
/// the local product geometry. Keep these lazily built shapes for that search
/// only. Other desks in reach of the occupant still need their own solids.
pub(crate) struct SeatFit {
    chair_id: usize,
    table_id: usize,
    solid: OnceCell<tables::Clearance>,
    boxes: OnceCell<Vec<(Vec3, Vec3)>>,
}

impl SeatFit {
    pub(crate) fn new(chair_id: usize, table_id: usize) -> Self {
        Self {
            chair_id,
            table_id,
            solid: OnceCell::new(),
            boxes: OnceCell::new(),
        }
    }

    /// A deep insertion often fails at its table. Check it before unrelated
    /// furniture. Cycling the slices still visits every object exactly once.
    pub(crate) fn visit<'a>(
        objects: &'a [IndoorObject],
        fit: Option<&Self>,
    ) -> impl Iterator<Item = &'a IndoorObject> {
        let pivot = fit.map_or(0, |s| s.table_id).min(objects.len());
        let (left, right) = objects.split_at(pivot);
        right.iter().chain(left)
    }

    pub(crate) fn worktop(&self, table: &IndoorObject, version: u32) -> Option<&tables::Clearance> {
        (table.id == self.table_id).then(|| {
            self.solid
                .get_or_init(|| tables::Clearance::at_version(table, version))
        })
    }
}

/// Pair-specific clearance is symmetric, including when a later floor detail
/// is inserted beside furniture that has already been admitted.
pub(super) fn furniture_margin(a: &IndoorObject, b: &IndoorObject, margin: f32) -> f32 {
    if super::super::objects::kitchen::is_island(a) || super::super::objects::kitchen::is_island(b)
    {
        margin.max(0.90)
    } else if tables::classroom_mates(a, b)
        || super::super::objects::public::elevator::shared_facade(a, b)
    {
        margin.min(0.001)
    } else if a.kind == ObjectKind::Plant || b.kind == ObjectKind::Plant {
        margin.max(0.06)
    } else if matches!(
        (a.kind, b.kind),
        (ObjectKind::Chair, ObjectKind::FloorOutlet | ObjectKind::Rug)
            | (ObjectKind::FloorOutlet | ObjectKind::Rug, ObjectKind::Chair)
    ) {
        // A final posture adjustment can move the chair after floor
        // installation. Preserve the same clearance in either order.
        margin.max(super::floor::DETAIL_CLEARANCE_M)
    } else {
        margin
    }
}

#[cfg(test)]
pub(crate) fn furniture_overlap(a: &IndoorObject, b: &IndoorObject, margin: f32) -> bool {
    furniture_overlap_at(a, b, margin, super::GENERATOR_VERSION)
}

pub(crate) fn furniture_overlap_at(
    a: &IndoorObject,
    b: &IndoorObject,
    margin: f32,
    version: u32,
) -> bool {
    furniture_overlap_fitting(a, b, margin, version, None)
}

pub(super) fn furniture_overlap_fitting(
    a: &IndoorObject,
    b: &IndoorObject,
    margin: f32,
    version: u32,
    fit: Option<&SeatFit>,
) -> bool {
    // The vertical bounds are exact support-plane endpoints. The horizontal
    // test below already builds the rotated footprints, so do not also compute
    // two yawed world boxes just to read their heights.
    if a.position.y >= b.position.y + b.size.y
        || a.position.y + a.size.y <= b.position.y
        || !Footprint::object(a).overlaps(Footprint::object(b), margin)
    {
        return false;
    }
    let pair = if a.kind == ObjectKind::Chair {
        Some((a, b))
    } else if b.kind == ObjectKind::Chair {
        Some((b, a))
    } else {
        None
    };
    if let Some((chair, table)) = pair {
        if chair.interaction_target == Some(table.id)
            && matches!(table.kind, ObjectKind::Table | ObjectKind::Desk)
        {
            let scratch = SeatFit::new(chair.id, table.id);
            let fit = fit
                .filter(|f| f.chair_id == chair.id && f.table_id == table.id)
                .unwrap_or(&scratch);
            let solid = fit
                .solid
                .get_or_init(|| tables::Clearance::at_version(table, version));
            let tf =
                table.transform().compute_affine().inverse() * chair.transform().compute_affine();
            return fit
                .boxes
                .get_or_init(|| chairs::clearance_boxes_at(chair, version))
                .iter()
                .any(|&(lo, hi)| {
                    // Both frames are yaw-only. Four corners span the entire
                    // footprint and include both independent height limits.
                    let (a, b) = part_bounds(tf, lo, hi);
                    solid.hits_box(a, b, margin.max(0.008))
                });
        }
    }
    true
}

fn part_bounds(tf: bevy::math::Affine3A, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    debug_assert_eq!(tf.matrix3.y_axis.xz(), Vec2::ZERO);
    let a = tf.transform_point3(lo);
    let b = tf.transform_point3(hi);
    let c = tf.transform_point3(lo.with_z(hi.z));
    let d = tf.transform_point3(hi.with_z(lo.z));
    (a.min(b).min(c).min(d), a.max(b).max(c).max(d))
}

/// Keep every centred depth. A movable occupied chair can also slide or turn
/// slightly to fit its occupant's knees around a pedestal or table leg.
/// Near the front lip, try both at once. A corner of the pan can pass a
/// support where a square approach would leave the guest out of reach.
fn insertion_placements(
    movement: Vec3,
    edge_distance: f32,
    seat_depth: f32,
    lateral: Vec3,
    pivot: f32,
    pan_front: Option<f32>,
) -> impl Iterator<Item = (Vec3, f32)> {
    // Centre the extra trials just outside the worktop. Restrict the
    // search to two steps on either side even for a short insertion.
    let stride = movement.length() / 24.;
    let rim = pan_front.filter(|_| stride > 0.).map(|lip| {
        let along = edge_distance - lip - 0.014;
        (along / stride, along)
    });
    (1..=24).rev().flat_map(move |step| {
        let offset = movement * (step as f32 / 24.);
        let gap = edge_distance - offset.length();
        let at_edge = (-0.03..seat_depth * 0.60).contains(&gap);
        let diagonal = pivot != 0.
            && lateral != Vec3::ZERO
            && rim.is_some_and(|(near_step, along)| {
                (-2.0..2.0).contains(&(near_step - step as f32))
                    && (along - offset.length()).abs() < 0.060
            });
        let sideways = lateral != Vec3::ZERO && step % 3 == 0 && at_edge;
        let can_turn = diagonal || (pivot != 0. && step % 4 == 0 && at_edge);
        [offset, offset + lateral, offset - lateral]
            .into_iter()
            .take(if sideways { 3 } else { 1 })
            .map(|p| (p, 0.))
            .chain(
                [(offset, pivot), (offset, -pivot)]
                    .into_iter()
                    .take(if can_turn { 2 } else { 0 }),
            )
            .chain(
                [
                    (offset + lateral, pivot),
                    (offset + lateral, -pivot),
                    (offset - lateral, pivot),
                    (offset - lateral, -pivot),
                ]
                .into_iter()
                .take(if diagonal { 4 } else { 0 }),
            )
    })
}

impl IndoorManifest {
    pub(super) fn settle_seating(&mut self) {
        let structure = PlacementStructure::new();
        let bay = OnceCell::new();
        let chairs: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                o.kind == ObjectKind::Chair
                    && o.interaction_target.is_some_and(|target| {
                        !o.neighbor
                            || (self.generator_version >= 518
                                && o.support.is_none()
                                && self.objects[target].kind == ObjectKind::Desk)
                    })
            })
            .map(|o| o.id)
            .collect();
        for id in chairs {
            let chair = self.objects[id].clone();
            let table = self.objects[chair.interaction_target.unwrap()].clone();
            if !matches!(table.kind, ObjectKind::Table | ObjectKind::Desk) {
                continue;
            }
            let mut rng = stream(chair.seed, 905);
            // Retain pulled-out chairs as part of the distribution.
            if rng.random_bool(0.18) {
                continue;
            }
            let p = table
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(chair.position)
                .xz();
            // The insertion direction, supporting palms and subsequent
            // collision trials all use the same table in local coordinates.
            let fit = SeatFit::new(id, table.id);
            let outline = fit
                .worktop(&table, self.generator_version)
                .unwrap()
                .outline();
            let nearest = outline
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    let edge = outline[(i + 1) % outline.len()] - a;
                    a + edge * ((p - a).dot(edge) / edge.length_squared().max(1e-12)).clamp(0., 1.)
                })
                .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
                .unwrap();
            let delta =
                table.transform().rotation * Vec3::new(nearest.x - p.x, 0., nearest.y - p.y);
            let distance = delta.length();
            if distance < 0.01 {
                continue;
            }
            let occupant = self.humans.iter().position(|h| h.chair == Some(id));
            // Occupied workstations aim toward a usable reach; empty chairs also
            // sample partial insertion. Clearance, not the prior, sets the limit.
            let depth = if occupant.is_some() {
                rng.random_range(0.85..1.10)
            } else {
                let low = if self.generator_version >= humans::poses::PAN_VERSION {
                    0.455
                } else {
                    0.35
                };
                rng.random_range(low..1.05)
            };
            let movement = delta / distance * (distance + 0.15) * depth;
            let desired_yaw = (-delta.x).atan2(-delta.z);
            // Keep the meeting seat's original angle on the first trial.
            // Workstations initially turn toward the desk. Any further turn at
            // the rim also has to clear the occupant, screens and neighbours.
            let turn = if table.kind == ObjectKind::Table {
                0.
            } else {
                (desired_yaw - chair.yaw)
                    .sin()
                    .atan2((desired_yaw - chair.yaw).cos())
                    * rng.random_range(0.45..0.95)
            };
            // Fixed, folding auditorium bases are bolted to their row.
            let lateral = if occupant.is_some()
                && chair.variant != 11
                && chairs::installed_seat_height(&chair, self.generator_version).is_some()
            {
                let clearance = (chair.size.x * rng.random_range(0.14..0.31)).min(0.18);
                Vec3::new(-delta.z, 0., delta.x) / distance
                    * if rng.random_bool(0.5) {
                        clearance
                    } else {
                        -clearance
                    }
            } else {
                Vec3::ZERO
            };
            let pivot = if lateral == Vec3::ZERO {
                0.
            } else {
                let angle = rng.random_range(7_f32..17.).to_radians();
                angle.copysign((desired_yaw - chair.yaw - turn).sin())
            };
            let mut screens = Vec::new();
            let mut settings = Vec::new();
            for o in self
                .objects
                .iter()
                .filter(|o| o.interaction_target == Some(id))
            {
                match o.kind {
                    ObjectKind::Laptop | ObjectKind::Monitor => screens.push(o.clone()),
                    ObjectKind::Notepad
                    | ObjectKind::Notebook
                    | ObjectKind::Dishware
                    | ObjectKind::TableNapkin => settings.push(o.id),
                    _ => {}
                }
            }
            // Bounded backtracking retains a sampled insertion depth, never
            // forces a collision or changes the person's body dimensions to make it fit.
            // A bay has a different outline and a reserved passage. Reuse
            // that space for all proposals, retaining its stricter furniture
            // margins even when the main room allows an under-desk fit.
            let clear_chair = |scene: &IndoorManifest, moved: &IndoorObject| {
                if moved.neighbor {
                    bay.get_or_init(|| furnishing::neighbor::Bay::sample(scene).0)
                        .chair_clear(scene, moved)
                } else {
                    scene.placement_clear_fitting(moved, 0.014, false, &structure, Some(&fit))
                }
            };
            let clear_person = |scene: &IndoorManifest, h: &humans::IndoorHuman| {
                humans::placement_clear_at_seat(scene, h, &structure, Some(&fit))
            };
            let mut gestures = humans::SeatPoses::default();
            let mut reaches = humans::EdgeReaches::default();
            let feet_back = std::cell::OnceCell::new();
            let clear_frame = std::cell::OnceCell::new();
            let pan_front = occupant
                .filter(|_| self.generator_version >= 498)
                .and_then(|i| Some(self.humans[i].pose_program.as_ref()?.pan_posture?.front_m));
            for (offset, pivot) in
                insertion_placements(movement, distance, chair.size.z, lateral, pivot, pan_front)
            {
                let mut moved = chair.clone();
                moved.position += offset;
                moved.yaw += turn + pivot;
                // A sideways adjustment must leave the original place setting
                // within reach, including a napkin on the far side of a plate.
                if settings
                    .iter()
                    .any(|&i| !self.chair_item_in_reach(&self.objects[i], &moved))
                    || !clear_chair(self, &moved)
                {
                    continue;
                }
                self.objects[id] = moved.clone();
                for screen in &screens {
                    self.objects[screen.id].yaw =
                        surfaces::screen_facing_yaw(screen, moved.position);
                }
                let clear_screens = screens.iter().all(|s| {
                    self.prop_clear(
                        &self.objects[s.id],
                        &self.objects[s.support.unwrap()],
                        0.012,
                    )
                });
                // Empty chairs and rotating screens can also enter a standing
                // person's space or another occupied seat. Check affected people
                // before accepting the whole placement transaction.
                let others_clear = clear_screens
                    && self
                        .humans
                        .iter()
                        .filter(|h| Some(h.id) != occupant.map(|i| self.humans[i].id))
                        .all(|h| {
                            let person = h.bounds();
                            let affected = std::iter::once(&self.objects[id])
                                .chain(screens.iter().map(|s| &self.objects[s.id]))
                                .any(|o| humans::near_furniture(person, o.bounds()));
                            !affected || clear_person(self, h)
                        });
                let moved_person = occupant.and_then(|i| {
                    if !clear_screens || !others_clear {
                        return None;
                    }
                    let ordinary = gestures.first_clear(
                        self,
                        &self.humans[i],
                        &moved,
                        &table,
                        &structure,
                        &fit,
                    );
                    ordinary
                        .or_else(|| {
                            let edge = distance - offset.dot(delta / distance);
                            if self.generator_version < humans::poses::PAN_VERSION
                                || !(0.158..=0.32).contains(&edge)
                                || self.humans[i].fitted_pan_height().is_none()
                            {
                                return None;
                            }
                            reaches.find(&self.humans[i], &moved, &table, |h| clear_person(self, h))
                        })
                        .or_else(|| {
                            // Only a chair at the edge of the worktop needs this
                            // pose. Its undercarriage and the legs move together,
                            // so their geometry is checked at most once per seat.
                            if distance - offset.dot(delta / distance) > chair.size.z * 0.5 {
                                return None;
                            }
                            let mut h = feet_back
                                .get_or_init(|| {
                                    humans::drawn_feet_at_worktop(
                                        &self.humans[i],
                                        &table,
                                        self.generator_version,
                                    )
                                })
                                .clone()?;
                            h.position = moved.position;
                            h.yaw = moved.yaw;
                            (clear_person(self, &h)
                                && *clear_frame.get_or_init(|| {
                                    humans::drawn_feet_clear_chair(
                                        &h,
                                        &chair,
                                        self.generator_version,
                                    )
                                }))
                            .then_some(h)
                        })
                });
                if clear_screens && others_clear && (occupant.is_none() || moved_person.is_some()) {
                    if let (Some(i), Some(h)) = (occupant, moved_person) {
                        self.humans[i] = h;
                    }
                    break;
                }
                self.objects[id] = chair.clone();
                for screen in &screens {
                    self.objects[screen.id] = screen.clone();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tucking_an_empty_chair_keeps_the_adjacent_standing_person_clear() {
        use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};
        for (seed, density, people) in [(22_513, 0.95, 0.85), (236_538, 0.65, 0.55)] {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, density, 0, people)
                    .unwrap();
            assert!(room.humans.iter().any(|p| !p.neighbor && p.chair.is_none()));
            assert!(room
                .humans
                .iter()
                .all(|p| humans::placement_clear(&room, p)));
            validate_layout(&room).unwrap();
            validate_geometry(&room).unwrap();
        }
    }

    #[test]
    fn chair_in_worktop_frame_matches_all_eight_corners() {
        let mut r = stream(31683, 745);
        for _ in 0..4096 {
            let mut frame = || {
                Transform::from_xyz(
                    r.random_range(-8.0..8.),
                    r.random_range(-0.35..0.35),
                    r.random_range(-8.0..8.),
                )
                .with_rotation(Quat::from_rotation_y(
                    r.random_range(-std::f32::consts::PI..std::f32::consts::PI),
                ))
                .compute_affine()
            };
            let tf = frame().inverse() * frame();
            let lo = Vec3::new(-0.23, 0.10, -0.31);
            let hi = Vec3::new(0.15, 0.46, 0.28);
            let mut a = Vec3::splat(f32::INFINITY);
            let mut b = Vec3::splat(f32::NEG_INFINITY);
            for x in [lo.x, hi.x] {
                for y in [lo.y, hi.y] {
                    for z in [lo.z, hi.z] {
                        let q = tf.transform_point3(Vec3::new(x, y, z));
                        a = a.min(q);
                        b = b.max(q);
                    }
                }
            }
            assert_eq!(part_bounds(tf, lo, hi), (a, b));
        }
    }

    #[test]
    fn fitting_reuses_only_local_solids_and_retests_each_pose() {
        let mut trials = 0;
        let mut outcomes = [false; 2];
        for (layout, seed) in [
            (IndoorLayout::Cafeteria, 487_313),
            (IndoorLayout::Cafeteria, 487_861),
            (IndoorLayout::Coworking, 100_016),
        ] {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.75, 0, 1.).unwrap();
            let structure = PlacementStructure::new();
            for person in &room.humans {
                let Some(id) = person.chair else { continue };
                let chair = &room.objects[id];
                let Some(table_id) = chair.interaction_target else {
                    continue;
                };
                let table = &room.objects[table_id];
                if chair.kind != ObjectKind::Chair
                    || !matches!(table.kind, ObjectKind::Desk | ObjectKind::Table)
                {
                    continue;
                }
                let fit = SeatFit::new(id, table_id);
                assert!(fit.worktop(chair, room.generator_version).is_none());
                assert_eq!(
                    fit.worktop(table, room.generator_version)
                        .unwrap()
                        .outline(),
                    tables::outline(table)
                );
                // Move the chair through the table, not just through valid poses.
                for t in [0., 0.2, 0.45, 1.0, 0.] {
                    let mut moved = chair.clone();
                    moved.position = chair.position.lerp(table.position, t);
                    moved.yaw += 0.45 * t;
                    let hit = furniture_overlap_at(&moved, table, 0.014, room.generator_version);
                    assert_eq!(
                        hit,
                        furniture_overlap_fitting(
                            table,
                            &moved,
                            0.014,
                            room.generator_version,
                            Some(&fit)
                        )
                    );
                    outcomes[usize::from(hit)] = true;
                    let mut pose = person.clone();
                    pose.position += moved.position - chair.position;
                    pose.yaw += moved.yaw - chair.yaw;
                    assert_eq!(
                        humans::placement_clear_with_columns(&room, &pose, &structure),
                        humans::placement_clear_at_seat(&room, &pose, &structure, Some(&fit))
                    );
                }
                assert!(fit.solid.get().is_some() && fit.boxes.get().is_some());
                trials += 1;
            }
        }
        assert!(trials >= 5, "{trials} seat fits");
        assert_eq!(outcomes, [true, true]);
    }

    #[test]
    fn occupied_workstations_fit_the_final_shared_chair_frame() {
        use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};
        // In this room the individual frame cleared a tucked heel, but
        // the matching frame selected for the desk set obstructed it.
        let room =
            IndoorManifest::generate_with_humans(100_016, IndoorLayout::Coworking, 0.65, 3, 0.15)
                .unwrap();
        assert!(room.humans.iter().any(|person| {
            person.chair.is_some_and(|id| {
                let seat = &room.objects[id];
                seat.kind == ObjectKind::Chair && seat.finish_seed.is_some()
            })
        }));
        validate_layout(&room).unwrap();
        validate_geometry(&room).unwrap();
    }

    #[test]
    fn seated_insertion_keeps_all_centred_depths_and_bounds_the_knee_bay_search() {
        let travel = Vec3::Z * 0.85;
        let side = Vec3::X * 0.14;
        let pivot = 12_f32.to_radians();
        let straight: Vec<_> =
            insertion_placements(travel, 0.72, 0.60, Vec3::ZERO, 0., None).collect();
        let all: Vec<_> = insertion_placements(travel, 0.72, 0.60, side, pivot, None).collect();
        assert_eq!(straight.len(), 24);
        assert!((29..=52).contains(&all.len()));
        assert_eq!(
            all.iter()
                .copied()
                .filter(|(p, yaw)| p.x == 0. && *yaw == 0.)
                .collect::<Vec<_>>(),
            straight
        );
        for &(p, yaw) in &all {
            if yaw != 0. {
                assert!(yaw.abs() == pivot && p.x == 0. && (-0.03..0.36).contains(&(0.72 - p.z)));
                assert!(all.contains(&(p, -yaw)));
            }
            if p.x == 0. {
                continue;
            }
            assert!(p.y == 0. && p.x.abs() == side.x && (-0.03..0.36).contains(&(0.72 - p.z)));
            assert!(all.contains(&(p.with_x(-p.x), 0.)));
        }
        for motion in [0.16, 0.29, 0.48, 0.72, 0.85, 1.35] {
            let movement = Vec3::Z * motion;
            let mut old = insertion_placements(movement, 0.72, 0.60, side, pivot, None);
            let both: Vec<_> =
                insertion_placements(movement, 0.72, 0.60, side, pivot, Some(0.226)).collect();
            assert!(old.all(|trial| both.contains(&trial)));
            let mut count = 0;
            for &(p, a) in &both {
                if p.x == 0. || a == 0. {
                    continue;
                }
                count += 1;
                assert!((0.72 - p.z - 0.226 - 0.014).abs() <= 0.060);
                assert_eq!((p.x.abs(), a.abs()), (side.x, pivot));
                assert!(both.contains(&(p, -a)) && both.contains(&(p.with_x(-p.x), a)));
            }
            assert!(count <= 16 && (motion < 0.5 || count > 0));
        }
    }
}
