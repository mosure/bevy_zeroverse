//! Wall speakers and alarms. Sample one product per installation and fit it
//! to the available architecture, independent of camera or occupant choices.
use super::*;
use crate::scene::procedural_indoor::{layout::wall_runs, objects::wall};
use rand::seq::IteratorRandom;

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_wall_service(
        &mut self,
        kind: ObjectKind,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
    ) {
        let domain = match kind {
            ObjectKind::FireAlarm => sampling::Domain::Alarms,
            ObjectKind::Speaker => sampling::Domain::Speakers,
            _ => unreachable!("not a wall service"),
        };
        let Some(install) = Installation::sample(self, kind, domain) else {
            return;
        };
        let first = self.objects.len();
        let count = install.count;
        if install.paired {
            // Proposal 3 is disjoint from the three individual channels.
            let mut r = domain.proposal(self.seed, 3);
            if let Some(pair) = install.pair(self, walls, structure, &mut r) {
                self.objects.extend(pair);
                if count == 2 {
                    return;
                }
            }
        }
        let size = install.model.size;
        let runs = wall_runs::courses(
            self,
            walls,
            install.nominal_height(self, install.level) + size.y * 0.5,
            size.y * 0.5 + 0.02,
            size.x * 0.5 + 0.10,
        );
        let length: f32 = runs.iter().map(|run| run.length).sum();
        for ordinal in self.objects.len() - first..count {
            let mut r = domain.proposal(self.seed, ordinal);
            // Distributed units can serve different heights. Keep a common
            // course for a matched installation, with a small fit tolerance.
            let level = if ordinal != 0 && r.random_bool(0.44) {
                r.random_range(0.04..0.96)
            } else {
                install.level
            };
            // Reserve the last trials for stepped floors and sloped ceilings
            // where a site outside the nominal band can still be valid.
            let budget = if install.paired && ordinal < 2 {
                12
            } else {
                16
            };
            for attempt in 0..budget {
                let (frame, along) = if attempt < budget - 4 && length > 0. {
                    let (i, x) = wall_runs::site(&runs, r.random_range(0.0..length));
                    (walls[i].0, x)
                } else {
                    let (frame, span) = self.attachment_wall(&mut r);
                    let end = (span - size.x) * 0.5 - 0.10;
                    if end <= 0. {
                        continue;
                    }
                    (frame, r.random_range(-end..end))
                };
                let Some(o) = install.at(self, frame, along, level + r.random_range(-0.020..0.020))
                else {
                    continue;
                };
                if self.objects[first..].iter().any(|p| {
                    p.position.xz().distance_squared(o.position.xz()) < install.pitch_squared
                }) {
                    continue;
                }
                if mounted_clear_against(self, &o, structure) {
                    self.objects.push(o);
                    break;
                }
            }
        }
    }
}

struct Installation {
    model: IndoorObject,
    offset: f32,
    level: f32,
    count: usize,
    paired: bool,
    pitch_squared: f32,
}

impl Installation {
    fn sample(scene: &IndoorManifest, kind: ObjectKind, domain: sampling::Domain) -> Option<Self> {
        let mut product = domain.rng(scene.seed);
        let meeting = scene.generator_version
            >= crate::scene::procedural_indoor::objects::equipment::conferencing::VERSION
            && matches!(
                scene.layout,
                IndoorLayout::Conference
                    | IndoorLayout::Training
                    | IndoorLayout::Classroom
                    | IndoorLayout::LectureHall
            );
        if kind == ObjectKind::Speaker && !product.random_bool(if meeting { 0.86 } else { 0.72 }) {
            return None;
        }
        let channels = if kind == ObjectKind::Speaker {
            product.random_range(1..=3)
        } else {
            1
        };
        // Matched speakers are an intentional installation. Neither their
        // product nor the alarm changes when an unrelated exit sign retries.
        let size = if kind == ObjectKind::FireAlarm {
            Vec3::new(
                product.random_range(0.10..0.18),
                product.random_range(0.13..0.24),
                product.random_range(0.035..0.07),
            )
        } else if product.random_bool(if meeting { 0.54 } else { 0.35 }) {
            Vec3::new(
                product.random_range(0.50..1.10),
                product.random_range(0.09..0.18),
                product.random_range(0.07..0.13),
            )
        } else {
            Vec3::new(
                product.random_range(0.14..0.32),
                product.random_range(0.23..0.65),
                product.random_range(0.10..0.25),
            )
        };
        let mut model = scene.candidate(kind, Vec3::ZERO, size, 0., &mut product);
        model.solid = false;
        if kind == ObjectKind::FireAlarm {
            model.variant = product.random_range(0..4);
            if model.variant == 3 {
                model.size.y = model.size.x;
            }
        }

        // Demand varies continuously with the actual floor area. A small room
        // need not contain a visible wall alarm. Pulls, exit signs and ceiling
        // detectors retain their own independent installation policies.
        let area = architecture::fixture_floor_area(scene);
        let bar = size.x > size.y * 1.6;
        let count = if kind == ObjectKind::FireAlarm {
            if !product.random_bool(f64::from(0.50 + 0.46 * (area / 135.).min(1.))) {
                return None;
            }
            1 + usize::from(product.random_bool(f64::from(((area - 55.) / 210.).clamp(0., 0.68))))
        } else if bar {
            1 + usize::from(
                channels > 1
                    && product.random_bool(f64::from(((area - 85.) / 190.).clamp(0., 0.62))),
            )
        } else if channels == 3 && product.random_range(40.0..145.) > area {
            // Leave room for a third, distributed cabinet in a larger space.
            2
        } else {
            channels
        };
        let pitch = if kind == ObjectKind::FireAlarm || bar {
            (area.sqrt() * product.random_range(0.38..0.62)).clamp(3.0, 8.0)
        } else {
            (area.sqrt() * product.random_range(0.18..0.34)).clamp(1.55, 4.2)
        };
        let level = product.random_range(0.04..0.96);
        let paired = kind == ObjectKind::Speaker
            && !bar
            && count >= 2
            && product.random_bool(if meeting { 0.85 } else { 0.57 });
        Some(Self {
            offset: wall::mount_offset(&model).expect("wall service has a mounting plane"),
            model,
            level,
            count,
            paired,
            pitch_squared: pitch * pitch,
        })
    }

    /// Keep a sports hall PA above the players. Use the same elevation
    /// to look up usable wall runs and to fit to the local floor and roof.
    fn nominal_height(&self, scene: &IndoorManifest, level: f32) -> f32 {
        if self.model.kind == ObjectKind::Speaker && scene.layout == IndoorLayout::Gymnasium {
            2.95 + level * (scene.room_size.y * 0.70 - 2.95).clamp(0., 2.4)
        } else {
            1.80 + level * 0.35
        }
    }

    fn at(
        &self,
        scene: &IndoorManifest,
        frame: Transform,
        along: f32,
        level: f32,
    ) -> Option<IndoorObject> {
        let mut o = self.model.clone();
        o.id = scene.objects.len();
        o.yaw = frame.rotation.to_euler(EulerRot::YXZ).0;
        o.position = frame.transform_point(Vec3::new(along, 0., self.offset));
        let floor = scene.floor_height(o.position.xz());
        let roof = scene.ceiling_height(o.position.xz());
        if o.kind == ObjectKind::Speaker && scene.layout == IndoorLayout::Gymnasium {
            o.position.y = floor + self.nominal_height(scene, level);
            return (o.position.y + o.size.y <= roof - 0.28).then_some(o);
        }
        let rise = ((roof - floor - 2.80) * 0.32).clamp(0., 0.65);
        let high = (floor + 2.15 + rise).min(roof - o.size.y - 0.28);
        let low = (floor + 1.80).min(high - 0.05).max(floor + 1.55);
        if high <= low {
            return None;
        }
        o.position.y = low + level * (high - low);
        Some(o)
    }

    // Admit both cabinets together. A screen on a pillar or partition cannot
    // sponsor a perimeter installation. The central gap can contain glazing
    // or a display, but each end must pass its own backing and clearance test.
    fn pair(
        &self,
        scene: &IndoorManifest,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
        r: &mut ChaCha8Rng,
    ) -> Option<[IndoorObject; 2]> {
        let half = self.model.size.x * 0.5;
        let screen = scene
            .objects
            .iter()
            .filter(|o| {
                matches!(o.kind, ObjectKind::Display | ObjectKind::ProjectionScreen)
                    && !o.neighbor
                    && o.support.is_none()
            })
            .filter_map(|o| {
                let (frame, span) = scene.perimeter_attachment_face(o)?;
                let center = frame.rotation.inverse() * (o.position - frame.translation);
                let available = span * 0.5 - center.x.abs() - half - 0.12;
                let minimum = (o.size.x * 0.5 + half + 0.14).max(0.84);
                (available > minimum).then_some((
                    frame,
                    span,
                    center.x,
                    minimum,
                    available.min(minimum + 0.48),
                ))
            })
            .choose(r);
        for attempt in 0..4 {
            let (frame, span, center, spread) =
                if let Some((frame, span, center, minimum, available)) =
                    screen.filter(|_| attempt < 2)
                {
                    let spread = r.random_range(minimum..available);
                    (frame, span, center, spread)
                } else {
                    let spread = r.random_range(0.86..2.75);
                    let Some((frame, span, center)) = pair_center(walls, spread + half + 0.12, r)
                    else {
                        continue;
                    };
                    (frame, span, center, spread)
                };
            let left = center - spread;
            let right = center + spread + r.random_range(-0.07..0.07);
            if left.abs().max(right.abs()) + half + 0.05 >= span * 0.5 {
                continue;
            }
            let (Some(a), Some(mut b)) = (
                self.at(scene, frame, left, self.level),
                self.at(
                    scene,
                    frame,
                    right,
                    self.level + r.random_range(-0.012..0.012),
                ),
            ) else {
                continue;
            };
            if (a.position.y - b.position.y).abs() > 0.035 {
                continue;
            }
            b.id += 1;
            if mounted_clear_against(scene, &a, structure)
                && mounted_clear_against(scene, &b, structure)
            {
                return Some([a, b]);
            }
        }
        None
    }
}

// The distance between two wall cabinets is sampled before the centre.
// Every fitting metre can host it, regardless of edge subdivision.
fn pair_center(
    walls: &[(Transform, f32)],
    margin: f32,
    r: &mut ChaCha8Rng,
) -> Option<(Transform, f32, f32)> {
    let length = |span: f32| (span - 2. * margin).max(0.);
    let width: f32 = walls.iter().map(|&(_, span)| length(span)).sum();
    if width <= 0. {
        return None;
    }
    let mut x = r.random_range(0.0..width);
    for &(frame, span) in walls {
        let available = length(span);
        if x < available {
            return Some((frame, span, x - available * 0.5));
        }
        x -= available;
    }
    None
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;
