//! Pick a pickup location from the furnished meeting area. A ceiling array
//! can serve a row of seats even when the room has no shared work surface.
use super::*;
use crate::scene::procedural_indoor::objects::{equipment::conferencing as av, tables};

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_meeting_microphones(
        &mut self,
        structure: &PlacementStructure,
    ) {
        if self.generator_version < av::VERSION || self.density <= 0. {
            return;
        }
        use IndoorLayout::*;
        let (rate, overhead) = match self.layout {
            Conference => (0.89, 0.26),
            Training => (0.77, 0.54),
            LectureHall => (0.77, 0.84),
            Classroom => (0.54, 0.69),
            Coworking => (0.46, 0.43),
            OpenOffice => (0.27, 0.39),
            _ => return,
        };
        let mut r = stream(self.seed, u64::from_le_bytes(*b"MeetMics"));
        if !r.random_bool(rate) {
            return;
        }
        let region = self.primary_region();
        let mut seats = Vec::new();
        let mut tables = Vec::new();
        for o in &self.objects {
            if o.neighbor || !region.contains_projection(o.position.xz(), 0.) {
                continue;
            }
            match o.kind {
                ObjectKind::Chair | ObjectKind::Bench | ObjectKind::Sofa => {
                    seats.push(o.position.xz())
                }
                ObjectKind::Table | ObjectKind::Desk if o.size.x.max(o.size.z) >= 1.0 => {
                    tables.push(o.id)
                }
                _ => {}
            }
        }
        if seats.is_empty() {
            return;
        }
        let ceiling_first = r.random_bool(overhead);
        for ceiling in [ceiling_first, !ceiling_first] {
            let kind = if ceiling {
                ObjectKind::CeilingMicrophoneArray
            } else {
                ObjectKind::TableMicrophoneArray
            };
            let mut o = self.candidate(kind, Vec3::ZERO, Vec3::ONE, 0., &mut r);
            o.size = av::dimensions(kind, o.seed, 0);
            o.variant = 0;
            o.solid = false;
            if ceiling {
                let center = seats.iter().copied().sum::<Vec2>() / seats.len() as f32;
                for _ in 0..16 {
                    let anchor = seats[r.random_range(0..seats.len())];
                    let at = anchor.lerp(center, r.random_range(0.20..0.78))
                        + Vec2::new(r.random_range(-0.56..0.56), r.random_range(-0.56..0.56));
                    let Some(top) = devices::support(self, at, o.size) else {
                        continue;
                    };
                    o.position = Vec3::new(at.x, top - o.size.y, at.y);
                    o.yaw = r.random_range(-PI..PI);
                    if mounted_clear_against(
                        self,
                        &o,
                        structure.get_or_init(|| self.camera_obstacles()),
                    ) {
                        self.objects.push(o);
                        return;
                    }
                }
            } else {
                // Prefer a shared table with actual participants, rather than a vacant
                // sideboard or a student's individual desk across the room.
                tables.retain(|&id| {
                    let o = &self.objects[id];
                    let inv = o.transform().rotation.inverse();
                    seats
                        .iter()
                        .filter(|&&seat| {
                            let delta = seat - o.position.xz();
                            ((inv * Vec3::new(delta.x, 0., delta.y)).xz().abs() - o.size.xz() * 0.5)
                                .max(Vec2::ZERO)
                                .length_squared()
                                < 1.10_f32.powi(2)
                        })
                        .take(2)
                        .count()
                        >= 2
                });
                tables.sort_by(|&i, &j| {
                    self.objects[j]
                        .size
                        .xz()
                        .element_product()
                        .total_cmp(&self.objects[i].size.xz().element_product())
                });
                for &id in tables.iter().take(3) {
                    let table = self.objects[id].clone();
                    if !self.permits_table_item(&table, kind) {
                        continue;
                    }
                    let outline = tables::outline(&table);
                    for _ in 0..8 {
                        let pos = Vec3::new(
                            r.random_range(-0.28..0.28) * table.size.x,
                            table.size.y,
                            r.random_range(-0.20..0.20) * table.size.z,
                        );
                        o.position = table.transform().transform_point(pos);
                        o.yaw = table.yaw + r.random_range(-PI..PI);
                        let (lo, hi) = o.bounds();
                        if self.humans.iter().any(|h| {
                            let (a, b) = h.bounds();
                            lo.cmplt(b + Vec3::splat(0.02)).all()
                                && hi.cmpgt(a - Vec3::splat(0.02)).all()
                        }) {
                            continue;
                        }
                        if self.admit_supported_prop_with_outline(&table, o.clone(), Some(&outline))
                        {
                            return;
                        }
                    }
                }
            }
        }
    }
}
