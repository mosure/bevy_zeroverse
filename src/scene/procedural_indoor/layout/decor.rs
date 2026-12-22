//! Wall displays and supported clutter use free-space rejection, not fixed anchors.
use super::super::architecture::facade::{self, FacadeSide};
use super::*;
mod clocks;
mod displays;
pub use displays::TelevisionMount;
mod electrical;
pub(super) use electrical::electrical_standard;
pub use electrical::{electrical_parameters, ElectricalProgram};
mod entry;
mod frontage;
mod thermostat;

pub(super) fn drink(rng: &mut ChaCha8Rng) -> (ObjectKind, Vec3) {
    let kind = [
        ObjectKind::Mug,
        ObjectKind::CoffeeCup,
        ObjectKind::WaterBottle,
        ObjectKind::SodaCan,
    ][rng.random_range(0..4)];
    (
        kind,
        super::super::items::sizing::loose(kind, rng).expect("drink size"),
    )
}

impl IndoorManifest {
    /// Reserve an aligned service appliance before small accessories compete for
    /// its space. Sampling a big appliance as late uniform clutter almost never
    /// fits a realistic narrow cart, even when its geometry is perfectly valid.
    pub(super) fn appliance_group(&mut self, support: &IndoorObject) {
        let mut rng = stream(support.seed, 5530);
        let program = super::super::items::parameters(self, support);
        if support.size.x < 0.52
            || support.size.z < 0.35
            || !rng.random_bool((0.38 + program.task_weights[2] * 0.55) as f64)
        {
            return;
        }
        // Preserve the domain's optional-clutter thinning when choosing the
        // assembly. Functional kitchen/cafe stations use a separate entry point.
        if self
            .domain()
            .is_some_and(|d| !rng.random_bool((0.12 + 0.88 * d.clutter) as f64))
        {
            return;
        }
        self.dress_refreshment_counter(support, super::refreshments::CounterService::Drinks(None));
    }

    pub(super) fn attachment_wall(&self, rng: &mut ChaCha8Rng) -> (Transform, f32) {
        if let Some(e) = &self.envelope {
            let wall = &e.walls[rng.random_range(0..e.walls.len())];
            let a = e.footprint[wall.edge];
            let b = e.footprint[(wall.edge + 1) % e.footprint.len()];
            (e.wall_transform(wall.edge), a.distance(b))
        } else {
            let side = FacadeSide::ALL[rng.random_range(0..FacadeSide::ALL.len())];
            (side.transform(self.room_size), side.span(self.room_size))
        }
    }
    fn attachment_clear(&self, tf: Transform, span: f32, obj: &IndoorObject) -> bool {
        let local = tf.rotation.inverse() * (obj.position - tf.translation);
        let (lo, hi) = obj.bounds();
        let trim = super::super::architecture::trim::TrimProgram::for_scene(self);
        let base = trim
            .and_then(|t| t.base.as_ref().map(|s| s.height_m + t.joint_m + 0.01))
            .unwrap_or(0.);
        let crown = trim
            .and_then(|t| t.crown.as_ref().map(|s| s.height_m + t.joint_m + 0.01))
            .unwrap_or(0.08);
        local.x.abs() + obj.size.x * 0.5 < span * 0.5 - 0.05
            && lo.y > base
            && [
                lo.xz(),
                hi.xz(),
                Vec2::new(lo.x, hi.z),
                Vec2::new(hi.x, lo.z),
            ]
            .into_iter()
            .all(|p| hi.y < self.ceiling_height(p) - crown)
            && !(self.envelope.is_none()
                && super::super::architecture::details::overlaps_niche(self, lo, hi))
            && !facade::overlaps_opening(self, lo, hi, 0.05)
            && !self.storage_covers_wall_patch(tf, local.x, obj.size.x, lo.y, hi.y)
            && !self.covers_cooktop_splashback(obj)
    }

    /// A wall fixture can fit in the gap behind a fitted bank yet be completely
    /// concealed from the classroom. Protect only the occupied wall elevation.
    fn storage_covers_wall_patch(
        &self,
        wall: Transform,
        x: f32,
        width: f32,
        bottom: f32,
        top: f32,
    ) -> bool {
        use super::super::objects::{public::education, storage};
        let lockers = self.layout == IndoorLayout::Classroom
            && self.generator_version >= education::FITTED_VERSION;
        let cases = self.generator_version >= storage::WALL_VERSION && !self.layout.is_public();
        if !lockers && !cases {
            return false;
        }
        let inward = wall.rotation * Vec3::Z;
        let across = wall.rotation * Vec3::X;
        self.objects.iter().any(|bank| {
            let locker =
                lockers && bank.kind == ObjectKind::Locker && bank.variant == education::WALL_BANK;
            if !(locker || (cases && storage::wall_unit(bank)))
                || bank.neighbor
                || bank.position.y >= top
                || bank.position.y + bank.size.y <= bottom
            {
                return false;
            }
            let offset = bank.position - wall.translation;
            let normal = bank.transform().rotation * Vec3::Z;
            let cos = normal.dot(inward);
            if locker {
                // Locker banks are mounted square to their wall.
                let gap = offset.dot(inward) - bank.size.z * 0.5;
                return (0.0..0.30).contains(&gap)
                    && (x - offset.dot(across)).abs() < (width + bank.size.x) * 0.5 + 0.01
                    && cos > 0.9999;
            }
            // Wall cases allow slight yaw. Test their projected corners,
            // including the forward edge of the nearer side panel.
            let sin = normal.dot(across).abs();
            let gap = offset.dot(inward) - (cos * bank.size.z + sin * bank.size.x) * 0.5;
            cos > 0.998
                && (0.0..0.30).contains(&gap)
                && (x - offset.dot(across)).abs()
                    < (width + cos * bank.size.x + sin * bank.size.z) * 0.5 + 0.01
        })
    }

    /// Same mounted-wall contract for generation and archived-manifest audits.
    pub(crate) fn wall_attachment_clear(&self, obj: &IndoorObject) -> bool {
        let entry_control = matches!(
            obj.kind,
            ObjectKind::Thermostat | ObjectKind::FireExtinguisher
        ) || (obj.kind == ObjectKind::FirePullStation
            && self.generator_version >= equipment::services::ENTRY_APPROACH_VERSION);
        if entry_control
            && self
                .entry_door
                .as_ref()
                .is_some_and(|d| entry::on_entry_face(d, obj))
        {
            self.entry_wall_attachment_clear(obj)
        } else if obj.kind == ObjectKind::Display {
            self.television_mount(obj).is_some()
        } else if obj.kind == ObjectKind::ConferenceCamera {
            self.conference_camera_mounted(obj)
        } else if obj.kind == ObjectKind::VideoBar {
            self.video_bar_mounted(obj)
        } else {
            (obj.kind == ObjectKind::LightSwitch && self.entry_wall_attachment_clear(obj))
                || self.perimeter_attachment_clear(obj)
                || self.partition_art_backed(obj)
        }
    }

    fn perimeter_attachment_clear(&self, obj: &IndoorObject) -> bool {
        self.perimeter_attachment_face(obj).is_some()
    }

    pub(super) fn perimeter_attachment_face(&self, obj: &IndoorObject) -> Option<(Transform, f32)> {
        let offset = super::super::objects::wall::mount_offset(obj)?;
        let normal = Quat::from_rotation_y(obj.yaw) * Vec3::Z;
        let clear = |tf: Transform, span: f32| {
            let local = tf.rotation.inverse() * (obj.position - tf.translation);
            normal.dot(tf.rotation * Vec3::Z) > 0.99999
                && (local.z - offset).abs() < 0.001
                && self.attachment_clear(tf, span, obj)
        };
        if let Some(e) = &self.envelope {
            e.walls.iter().find_map(|wall| {
                let a = e.footprint[wall.edge];
                let b = e.footprint[(wall.edge + 1) % e.footprint.len()];
                let tf = e.wall_transform(wall.edge);
                let span = a.distance(b);
                clear(tf, span).then_some((tf, span))
            })
        } else {
            FacadeSide::ALL.into_iter().find_map(|side| {
                let tf = side.transform(self.room_size);
                let span = side.span(self.room_size);
                clear(tf, span).then_some((tf, span))
            })
        }
    }

    /// Independent category streams keep decor counts from predicting one another.
    pub(super) fn wall_decoration_count(&self, kind: ObjectKind) -> usize {
        let public = self.layout.is_public()
            && !matches!(
                self.layout,
                IndoorLayout::Classroom | IndoorLayout::LectureHall
            );
        let (domain, probability) = match kind {
            ObjectKind::WallArt => {
                // A change of venue name alone shouldn't triple picture
                // demand. The same collection can dress a foyer or a cafe.
                let exhibits = self
                    .objects
                    .iter()
                    .filter(|o| {
                        !o.neighbor
                            && matches!(
                                o.kind,
                                ObjectKind::ArtistEasel
                                    | ObjectKind::ExhibitionPanel
                                    | ObjectKind::ExhibitPlinth
                            )
                    })
                    .take(8)
                    .count() as f64;
                let chance = 0.04 + 0.32 * self.art_interest() + 0.42 * exhibits / (2. + exhibits);
                (sampling::Domain::WallArt, chance)
            }
            ObjectKind::Display => return self.display_demand(),
            ObjectKind::Whiteboard => (
                sampling::Domain::Whiteboards,
                if public { 0.0 } else { 0.4 },
            ),
            ObjectKind::Clock => (sampling::Domain::Clocks, 0.2),
            _ => unreachable!("not standalone wall decor"),
        };
        let mut r = domain.rng(self.seed);
        let opportunities = r.random_range(1..=13);
        (0..opportunities)
            .filter(|_| r.random_bool(probability))
            .count()
    }

    fn mount_height_at(
        &self,
        anchor: Vec3,
        kind: ObjectKind,
        size: Vec3,
        rng: &mut ChaCha8Rng,
    ) -> Option<f32> {
        let floor = self.floor_height(anchor.xz());
        let roof = self.ceiling_height(anchor.xz());
        if kind == ObjectKind::Clock && self.generator_version >= clocks::VERSION {
            return clocks::mount(floor, roof, size, rng);
        }
        Some(if kind == ObjectKind::WallArt {
            let lo = (floor + 1.15).max(floor + 0.25 + size.y * 0.5);
            let hi = (floor + 2.05).min(roof - 0.25 - size.y * 0.5);
            if lo >= hi {
                return None;
            }
            rng.random_range(lo..hi) - size.y * 0.5
        } else {
            let high = (roof - size.y - 0.30).min(floor + 2.15);
            if high <= floor + 0.95 {
                return None;
            }
            rng.random_range(floor + 0.95..high)
        })
    }

    pub(super) fn wall_decoration_kind(&mut self, kind: ObjectKind) {
        let domain = match kind {
            ObjectKind::WallArt => sampling::Domain::WallArt,
            ObjectKind::Whiteboard => sampling::Domain::Whiteboards,
            ObjectKind::Clock => sampling::Domain::Clocks,
            _ => unreachable!("not standalone wall decor"),
        };
        let count = self.wall_decoration_count(kind);
        if count == 0 {
            return;
        }
        let columns = self.columns();
        let mut occupied: Vec<_> = self
            .objects
            .iter()
            .map(IndoorObject::bounds)
            .chain(columns.iter().copied())
            .collect();
        for ordinal in 0..count {
            let mut local = domain.proposal(self.seed, ordinal);
            let rng = &mut local;
            let (tf, span) = self.attachment_wall(rng);
            let size = if kind == ObjectKind::Clock {
                super::super::objects::clocks::dimensions(rng)
            } else {
                super::wall_composition::standalone_size(kind, rng)
            };
            if span < size.x + 0.72 {
                continue;
            }
            let along = rng
                .random_range(-span * 0.5 + size.x * 0.5 + 0.35..span * 0.5 - size.x * 0.5 - 0.35);
            let anchor = tf.transform_point(Vec3::new(along, 0., 0.));
            let Some(y) = self.mount_height_at(anchor, kind, size, rng) else {
                continue;
            };
            let position = tf.transform_point(Vec3::new(along, y, 0.));
            let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
            let mut object = self.candidate(kind, position, size, yaw, rng);
            object.solid = false;
            object.position +=
                tf.rotation * Vec3::Z * super::super::objects::wall::mount_offset(&object).unwrap();
            let fits = |o: &IndoorObject, wall, length| {
                let (lo, hi) = o.bounds();
                self.attachment_clear(wall, length, o)
                    && !occupied.iter().copied().any(|(a, b)| {
                        lo.cmplt(b + Vec3::splat(0.06)).all()
                            && hi.cmpgt(a - Vec3::splat(0.06)).all()
                    })
            };
            if !fits(&object, tf, span) {
                continue;
            }
            // If only the view was blocked, keep this print or instrument
            // and try another site. Each ordinal has its own proposal stream.
            if self.blocked_front(&object) {
                let mut other = object.clone();
                other.position.y += self.mount_height_at(anchor, kind, size, rng).unwrap_or(y) - y;
                if fits(&other, tf, span) && !self.blocked_front(&other) {
                    object = other;
                } else if !self.resite_panels(
                    &wall_runs::installation_walls(self),
                    &columns,
                    std::slice::from_mut(&mut object),
                ) {
                    continue;
                }
            }
            if kind == ObjectKind::Clock
                && self.generator_version >= clocks::VERSION
                && !clocks::serves_new_space(self, &object)
            {
                continue;
            }
            occupied.push(object.bounds());
            self.objects.push(object);
        }
    }
}

#[cfg(test)]
mod tests;
