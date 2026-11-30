//! Fit one room conferencing appliance to an audience-facing display. Its
//! wall plate must have independent backing above or below the television.
use super::*;
use crate::scene::procedural_indoor::objects::{equipment::video_bar as bar, wall};

struct Backing {
    tf: Transform,
    span: f32,
    host: Option<Bounds>,
}

impl Backing {
    fn for_display(s: &IndoorManifest, tv: &IndoorObject) -> Option<Self> {
        if tv.kind != ObjectKind::Display
            || tv.neighbor
            || tv.support.is_some()
            || tv.size.x <= tv.size.y
        {
            return None;
        }
        if let Some((tf, span)) = s.perimeter_attachment_face(tv) {
            return Some(Self {
                tf,
                span,
                host: None,
            });
        }
        s.partition_faces()
            .find(|f| f.supports(s, tv))
            .map(|f| Self {
                tf: f.tf,
                span: f.span,
                host: Some(f.bounds),
            })
    }

    fn fits(
        &self,
        s: &IndoorManifest,
        tv: &IndoorObject,
        o: &IndoorObject,
        space: &MountSpace,
    ) -> bool {
        let delta = self.tf.rotation.inverse() * (o.position - tv.position);
        let local = self.tf.rotation.inverse() * (o.position - self.tf.translation);
        let gap = if o.variant == bar::ABOVE_DISPLAY {
            delta.y - tv.size.y
        } else {
            -delta.y - o.size.y
        };
        let center = o.position.y + o.size.y * 0.5 - s.floor_height(o.position.xz());
        let (lo, hi) = o.bounds();
        (0.035..=0.17).contains(&gap)
            && delta.x.abs() <= 0.10_f32.min(tv.size.x * 0.09)
            && o.size.x < tv.size.x * 0.91
            && (0.86..=2.68).contains(&center)
            && (self.tf.rotation * Vec3::Z).dot(o.transform().rotation * Vec3::Z) > 0.99999
            && (local.z - wall::mount_offset(o).unwrap()).abs() < 0.001
            && s.primary_region().contains_projection(o.position.xz(), 0.)
            && s.attachment_clear(self.tf, self.span, o)
            && space.clear(o, self.host)
            && s.humans.iter().all(|h| {
                let (a, b) = h.bounds();
                !(lo.cmplt(b + Vec3::splat(0.035)).all() && hi.cmpgt(a - Vec3::splat(0.035)).all())
            })
            && s.objects
                .iter()
                .filter(|p| p.kind == ObjectKind::Thermostat && !p.neighbor)
                .all(|p| {
                    p.position.xz().distance_squared(o.position.xz()) > 1.
                        || s.thermostat_accessible_with(p, &space.structure, Some(o))
                })
    }
}

impl IndoorManifest {
    pub(crate) fn video_bar_mounted(&self, o: &IndoorObject) -> bool {
        if o.kind != ObjectKind::VideoBar
            || o.solid
            || o.neighbor
            || o.support.is_some()
            || o.variant > bar::ABOVE_DISPLAY
            || !o.size.abs_diff_eq(bar::dimensions(o.seed), 1e-5)
        {
            return false;
        }
        let Some(tv) = o.interaction_target.and_then(|id| self.objects.get(id)) else {
            return false;
        };
        Backing::for_display(self, tv)
            .is_some_and(|b| b.fits(self, tv, o, &MountSpace::sample(self)))
    }

    pub(in crate::scene::procedural_indoor::layout) fn furnish_video_bar(&mut self) {
        if self.generator_version < bar::VERSION || self.density <= 0. {
            return;
        }
        use IndoorLayout::*;
        let rate = match self.layout {
            Conference => 0.76,
            Training => 0.49,
            Coworking => 0.34,
            Classroom | LectureHall => 0.23,
            OpenOffice => 0.17,
            _ => return,
        };
        let mut r = stream(self.seed, u64::from_le_bytes(*b"MeetRoom"));
        if !r.random_bool(rate) {
            return;
        }
        let mut displays = self
            .objects
            .iter()
            .filter_map(|tv| Some((tv, Backing::for_display(self, tv)?)))
            .peekable();
        if displays.peek().is_none() {
            return;
        }
        let mut audience = Audience::sample(self);
        audience.eyes.retain(|(id, _)| {
            id.and_then(|i| self.objects.get(i)).is_some_and(|s| {
                matches!(
                    s.kind,
                    ObjectKind::Chair | ObjectKind::Bench | ObjectKind::Sofa
                )
            })
        });
        if audience.eyes.is_empty() {
            return;
        }
        let space = MountSpace::sample(self);
        let mut o = self.candidate(ObjectKind::VideoBar, Vec3::ZERO, Vec3::ONE, 0., &mut r);
        o.size = bar::dimensions(o.seed);
        o.solid = false;
        let prefer_above = r.random_bool(0.27);
        let mut best = None;
        for (tv, backing) in displays {
            let across = r.random_range(-0.09..0.09) * tv.size.x.min(1.);
            let gap = r.random_range(0.042..0.15);
            let offset = wall::mount_offset(&o).unwrap() - wall::mount_offset(tv).unwrap();
            for above in [false, true] {
                o.yaw = tv.yaw;
                o.variant = u32::from(above);
                o.interaction_target = Some(tv.id);
                o.position = tv.transform().transform_point(Vec3::new(
                    across,
                    if above {
                        tv.size.y + gap
                    } else {
                        -o.size.y - gap
                    },
                    offset,
                ));
                if !backing.fits(self, tv, &o, &space) {
                    continue;
                }
                let p = bar::Program::fit(&o);
                let tf = o.transform();
                let lens = tf.transform_point(p.primary_lens(&o));
                let forward = tf.rotation * p.transform(&o).rotation * Vec3::Z;
                if let Some(sight) =
                    audience.score_facing(self, &o, &space, backing.host, lens, forward)
                {
                    let score = sight + if above == prefer_above { 0.35 } else { 0. };
                    if best.as_ref().is_none_or(|(prev, _)| score > *prev) {
                        best = Some((score, o.clone()));
                    }
                }
            }
        }
        if let Some((_, accepted)) = best {
            self.objects.push(accepted);
        }
    }
}

#[cfg(test)]
mod tests;
