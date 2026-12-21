//! Art can hang on the inside of a real office, shop or passage too.
//! A panel finishes at its junctions and door reveals. Never assume the
//! whole partition is opaque, or that the other face is usable as well.
use super::*;
use crate::scene::procedural_indoor::program;
use rand::seq::SliceRandom;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Pier {
    face: Transform,
    width: f32,
    low: f32,
    high: f32,
    // Match only the specific conservative obstacle of the backing slab.
    backing: (Vec3, Vec3),
}

fn visit(scene: &IndoorManifest, mut f: impl FnMut(Pier)) {
    let Some(program) = &scene.program else {
        return;
    };
    let height = scene.room_size.y;
    for wall in &program.partitions {
        let (fitted, _) = wall.fitted_to_junctions(&program.partitions, scene.generator_version);
        let glass = fitted.glazing_height(height);
        // Keep the bottom of the work above ordinary guards and skirting,
        // clear of the head rail if there is glazing under it.
        let (bottom, top) = if glass > 0.01 {
            let upper = fitted.sill + glass + 0.12;
            if upper > 2.38 || height - upper < 0.69 {
                continue;
            }
            (upper.max(1.21), height.min(3.45) - 0.14)
        } else {
            (1.21, height.min(2.98) - 0.14)
        };
        if top - bottom < 0.53 {
            continue;
        }
        for (index, ((lo, hi), (a, b))) in fitted
            .panel_spans()
            .into_iter()
            .zip(wall.spans())
            .enumerate()
        {
            // A suite number may be fitted on either jamb later. Leave its
            // maximum reveal, plate and clear margin free on the door side.
            let plaque = if wall.door.is_some() { 0.64 } else { 0.16 };
            let (lo, hi) = if index == 0 {
                (lo + 0.16, hi - plaque)
            } else {
                (lo + plaque, hi - 0.16)
            };
            let width = hi - lo;
            if width < 0.69 {
                continue;
            }
            let backing = wall.span_obstacle(a, b, height);
            for sign in [-1., 1.] {
                let face = fitted.face_at((lo + hi) * 0.5, sign);
                f(Pier {
                    face,
                    width,
                    low: bottom,
                    high: top,
                    backing,
                });
            }
        }
    }
}

impl Pier {
    fn supports(&self, scene: &IndoorManifest, o: &IndoorObject) -> bool {
        let Some(offset) = wall::mount_offset(o) else {
            return false;
        };
        let normal = self.face.rotation * Vec3::Z;
        let local = self.face.rotation.inverse() * (o.position - self.face.translation);
        if (local.z - offset).abs() > 0.001
            || normal.dot(o.transform().rotation * Vec3::Z) < 0.99999
            || local.x.abs() + 0.5 * o.size.x > self.width * 0.5 + 0.0001
            || local.y < self.low
            || local.y + o.size.y > self.high + 0.0001
        {
            return false;
        }
        let (lo, hi) = o.bounds();
        if scene.minimum_ceiling_height(lo.xz(), hi.xz()) < hi.y + 0.12 {
            return false;
        }
        let Some(e) = &scene.envelope else {
            return false;
        };
        for x in [lo.x, hi.x] {
            for z in [lo.z, hi.z] {
                let at = Vec2::new(x, z);
                if !polygon::contains(&e.footprint, at, 0.04) || e.floor_height(at) + 0.61 > lo.y {
                    return false;
                }
            }
        }
        true
    }

    fn clear(&self, s: &IndoorManifest, o: &IndoorObject, structure: &[(Vec3, Vec3)]) -> bool {
        let (lo, hi) = o.bounds();
        let normal = self.face.rotation * Vec3::Z;
        // Check an extra band in front so a cabinet cannot hide the work
        // and a living wall has space for its fronds. The supporting plane
        // is padded for navigation, not for wall hardware.
        let reach = if garden::stock(o).is_some() {
            0.59
        } else {
            0.29
        };
        let pad = normal * reach;
        let a = lo + pad.min(Vec3::ZERO) - Vec3::splat(0.065);
        let b = hi + pad.max(Vec3::ZERO) + Vec3::splat(0.065);
        let blocked = |(min, max): (Vec3, Vec3)| min.cmplt(b).all() && max.cmpgt(a).all();
        !s.entry_approach_overlaps(a, b)
            && !s.blocked_front(o)
            && !s
                .functional_programs()
                .iter()
                .flat_map(|p| &p.reservations)
                .any(|r| r.overlaps(a, b))
            && !s.objects.iter().any(|v| blocked(v.bounds()))
            && !structure
                .iter()
                .any(|&other| other != self.backing && blocked(other))
    }
}

impl IndoorManifest {
    pub(crate) fn partition_art_backed(&self, o: &IndoorObject) -> bool {
        if self.generator_version < 498
            || o.neighbor
            || o.support.is_some()
            || (o.kind != ObjectKind::WallArt && garden::stock(o).is_none())
        {
            return false;
        }
        let mut found = false;
        visit(self, |pier| found = found || pier.supports(self, o));
        found
    }

    pub(in crate::scene::procedural_indoor::layout) fn furnish_partition_art(
        &mut self,
        structure: &[(Vec3, Vec3)],
    ) {
        if self.generator_version < 498
            || self
                .program
                .as_ref()
                .is_none_or(|p| p.partitions.is_empty())
        {
            return;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"PierHang"));
        let chance = f64::from(0.38 + 0.4 * self.density);
        let draw = r.random::<f64>();
        if draw >= chance {
            return;
        }
        // Use the room's collecting preference only for pictures and
        // reliefs. Quiet rooms can still have a planted divider.
        let pictures = draw < chance * f64::from(self.commission_fraction());
        let mut sites = Vec::new();
        visit(self, |pier| sites.push(pier));
        sites.shuffle(&mut r);
        // Either side may host a work. Prefer the side opening into the
        // principal zone without reserving every installation for it.
        if r.random_bool(0.68) {
            if let Some((center, extent)) = program::primary_zone(self) {
                sites.sort_by_key(|p| {
                    let inside = p.face.transform_point(Vec3::new(0., 0., 0.56));
                    (inside - center).xz().abs().cmpgt(extent * 0.5).any()
                });
            }
        }
        let mut left = 1 + usize::from(sites.len() > 3 && r.random_bool(0.42));
        for pier in sites.into_iter().take(7) {
            let clearance = pier.high - pier.low;
            let plant = clearance >= 1.12 && pier.width > 1.52 && r.random_bool(0.17);
            let height = r.random_range((if plant { 0.96 } else { 0.48 })..clearance);
            let limit = pier.width.min(3.85).min(height * 3.35);
            let width = r.random_range((limit * 0.46).max(0.46)..limit);
            if plant && width < 1.37 {
                continue;
            }
            let depth = if plant {
                r.random_range(0.27..0.36)
            } else {
                r.random_range(0.032..0.065)
            };
            let kind = if plant {
                ObjectKind::PlantingBed
            } else {
                ObjectKind::WallArt
            };
            let size = Vec3::new(width, height, depth);
            let yaw = pier.face.rotation.to_euler(EulerRot::YXZ).0;
            let mut o = self.candidate(kind, Vec3::ZERO, size, yaw, &mut r);
            if plant {
                o.variant = garden::variant(Collection::sample(&mut r));
            } else if width >= 1.46 && height >= 0.64 && depth >= 0.054 && r.random_bool(0.36) {
                o.variant = relief::variant(o.seed);
            }
            let x = (pier.width - width) * r.random_range(-0.47..0.47);
            let y = pier.low + (clearance - height) * r.random_range(0.0..0.55);
            o.solid = false;
            o.position =
                pier.face
                    .transform_point(Vec3::new(x, y, wall::mount_offset(&o).unwrap()));
            // Keep the proposal stream for subsequent planters intact.
            if (plant || pictures) && pier.supports(self, &o) && pier.clear(self, &o, structure) {
                self.objects.push(o);
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
    }
}
