//! A participant-facing pan/tilt head, either perched on the fitted TV panel
//! or carried by its own wall shelf. Neither mount adds a dataset view.
use super::{video_bar::Backing, *};
use crate::scene::procedural_indoor::objects::{
    computers::{self, displays},
    equipment::conferencing as av,
    wall,
};

/// Midline of the top casing land, in the installed TV's frame. The outer
/// collision box can extend well above a short panel in a taller reservation.
fn perch(tv: &IndoorObject, x: f32, version: u32) -> Option<Vec3> {
    let d = displays::geometry_at_version(tv, &computers::display_parameters(tv), version);
    let section = displays::enclosure::PanelSection::sample(tv, &d);
    let front = d.panel_m * 0.5 - section.edge_bevel_m;
    let rear = d.panel_m * (0.5 - section.front_shell_fraction);
    if d.curvature_radius_m > 0. || front - rear < 0.0035 || x.abs() > d.width_m * 0.22 {
        return None;
    }
    Some(
        tv.transform()
            .transform_point(d.panel_transform.transform_point(Vec3::new(
                x,
                d.height_m * 0.5,
                (front + rear) * 0.5,
            ))),
    )
}

fn backing(scene: &IndoorManifest, o: &IndoorObject) -> Option<Backing> {
    if o.kind != ObjectKind::ConferenceCamera
        || o.solid
        || o.neighbor
        || o.support.is_some()
        || !o
            .size
            .abs_diff_eq(av::dimensions(o.kind, o.seed, o.variant), 1e-5)
        || !scene
            .primary_region()
            .contains_projection(o.position.xz(), 0.)
    {
        return None;
    }
    match (o.variant, o.interaction_target) {
        (av::DISPLAY_TOP, Some(id)) => {
            let tv = scene.objects.get(id)?;
            let b = Backing::for_display(scene, tv)?;
            let x = (tv.transform().rotation.inverse() * (o.position - tv.position)).x;
            let (_, hi) = o.bounds();
            (o.position
                .abs_diff_eq(perch(tv, x, scene.generator_version)?, 0.0004)
                && (o.yaw - tv.yaw).sin().abs() < 0.0001
                && (o.yaw - tv.yaw).cos() > 0.9999
                && (b.tf.rotation.inverse() * (o.position - b.tf.translation)).z >= o.size.z * 0.5
                && hi.y + 0.035 < scene.minimum_ceiling_height(o.bounds().0.xz(), hi.xz()))
            .then_some(b)
        }
        (av::WALL, None) => {
            let height = o.position.y - scene.floor_height(o.position.xz());
            if !(1.30..=2.65).contains(&height) {
                return None;
            }
            Backing::perimeter(scene, o)
        }
        _ => None,
    }
}

fn clear(
    scene: &IndoorManifest,
    o: &IndoorObject,
    space: &MountSpace,
    host: Option<Bounds>,
) -> bool {
    let (lo, hi) = o.bounds();
    space.clear_with_contact(o, host, o.interaction_target)
        && scene.humans.iter().all(|h| {
            let (a, b) = h.bounds();
            !(lo.cmplt(b + Vec3::splat(0.035)).all() && hi.cmpgt(a - Vec3::splat(0.035)).all())
        })
        && scene.objects.iter().all(|p| match p.kind {
            ObjectKind::VideoBar => p.position.distance_squared(o.position) > 1.2_f32.powi(2),
            ObjectKind::Thermostat
                if !p.neighbor && p.position.xz().distance_squared(o.position.xz()) < 1. =>
            {
                scene.thermostat_accessible_with(p, &space.structure, Some(o))
            }
            _ => true,
        })
}

impl IndoorManifest {
    pub(crate) fn conference_camera_mounted(&self, o: &IndoorObject) -> bool {
        backing(self, o).is_some_and(|b| clear(self, o, &MountSpace::sample(self), b.host))
    }

    pub(in crate::scene::procedural_indoor::layout) fn furnish_conference_camera(&mut self) {
        if self.generator_version < av::VERSION || self.density <= 0. {
            return;
        }
        use IndoorLayout::*;
        let rate = match self.layout {
            Conference => 0.70,
            Training => 0.65,
            LectureHall => 0.74,
            Classroom => 0.49,
            Coworking => 0.40,
            OpenOffice => 0.24,
            _ => return,
        };
        let mut r = stream(self.seed, u64::from_le_bytes(*b"MeetHead"));
        if !r.random_bool(rate)
            || (self.objects.iter().any(|o| o.kind == ObjectKind::VideoBar) && !r.random_bool(0.28))
        {
            return;
        }
        let audience = Audience::seated(self);
        if audience.eyes.is_empty() {
            return;
        }
        let space = MountSpace::sample(self);
        let mut o = self.candidate(
            ObjectKind::ConferenceCamera,
            Vec3::ZERO,
            Vec3::ONE,
            0.,
            &mut r,
        );
        o.solid = false;
        let head = av::Head::fit(&o);
        let score = |o: &IndoorObject| {
            let host = backing(self, o)?.host;
            if !clear(self, o, &space, host) {
                return None;
            }
            let tf = o.transform();
            audience.score_facing(
                self,
                o,
                &space,
                host,
                tf.transform_point(head.lens(o)),
                tf.rotation * head.forward(),
            )
        };
        let prefer_tv = r.random_bool(0.63);
        let mut best = None;
        for tv_mount in [prefer_tv, !prefer_tv] {
            o.variant = if tv_mount { av::DISPLAY_TOP } else { av::WALL };
            o.size = av::dimensions(o.kind, o.seed, o.variant);
            let mut consider = |o: &IndoorObject| {
                if let Some(value) = score(o) {
                    if best.as_ref().is_none_or(|(previous, _)| value > *previous) {
                        best = Some((value, o.clone()));
                    }
                }
            };
            if tv_mount {
                for tv in self.objects.iter().filter(|tv| {
                    tv.kind == ObjectKind::Display && !tv.neighbor && tv.size.x > tv.size.y
                }) {
                    let Some(location) = perch(
                        tv,
                        r.random_range(-0.14..0.14) * tv.size.x,
                        self.generator_version,
                    ) else {
                        continue;
                    };
                    o.position = location;
                    o.yaw = tv.yaw;
                    o.interaction_target = Some(tv.id);
                    consider(&o);
                }
            } else {
                o.interaction_target = None;
                for _ in 0..16 {
                    let (wall, span) = self.attachment_wall(&mut r);
                    let x = span * r.random_range(-0.43..0.43);
                    o.yaw = wall.rotation.to_euler(EulerRot::YXZ).0;
                    o.position =
                        wall.transform_point(Vec3::new(x, 0., wall::mount_offset(&o).unwrap()));
                    o.position.y = self.floor_height(o.position.xz()) + r.random_range(1.32..2.62);
                    consider(&o);
                }
            }
            if best.is_some() {
                break;
            }
        }
        if let Some((_, chosen)) = best {
            self.objects.push(chosen);
        }
    }
}

#[cfg(test)]
mod tests;
