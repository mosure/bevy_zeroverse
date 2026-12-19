//! Larger works are commissioned to suit a particular bay. Plants, activity,
//! daylight and the remaining wall area influence demand continuously. The
//! room name is deliberately absent from both the demand and the fit tests.
use super::*;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(in crate::scene::procedural_indoor) mod optical;
mod partitions;
#[cfg(test)]
mod tests;
use crate::scene::procedural_indoor::{
    envelope::polygon,
    objects::{presentation::artwork::relief, wall},
    plants::bed::{wall as garden, Collection},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Planting,
    Print,
    Relief,
    LargePrint,
}

struct Bay {
    lower: f32,
    height: f32,
    depth: f32,
    width: f32,
    span: f32,
}

impl Work {
    fn measure(self, ceiling: f32, sport: bool, r: &mut ChaCha8Rng) -> Option<Bay> {
        let plant = self == Self::Planting;
        // In high halls the upper register can take a large work above
        // lockers, spectators or a shop floor, without a fragile planter
        // projecting into the playing space.
        let raised = !plant && ceiling > 3.82 && r.random_bool(if sport { 0.87 } else { 0.23 });
        let (short, tall, shallow, deep, width, span): (f32, f32, f32, f32, f32, f32) = match self {
            Work::Planting => (0.94, 2.46, 0.275, 0.427, 1.42, 4.45),
            Work::Relief => (0.63, 2.22, 0.054, 0.118, 1.46, 5.6),
            Work::Print => (0.72, 2.36, 0.027, 0.061, 0.91, 3.95),
            Work::LargePrint => (1.03, 2.77, 0.037, 0.074, 1.32, 5.12),
        };
        let lower = if raised {
            r.random_range(2.18..(ceiling - 1.21).min(3.66))
        } else if plant {
            r.random_range(0.46..1.24)
        } else {
            r.random_range(0.48..1.32)
        };
        let top = if raised || plant {
            ceiling - 0.29
        } else {
            (ceiling - 0.25).min(4.18 - lower)
        };
        let high = (top - lower).min(tall);
        if high <= short {
            return None;
        }
        let height = r.random_range(short..high);
        let depth = r.random_range(shallow..deep);
        Some(Bay {
            lower,
            height,
            depth,
            width,
            span,
        })
    }
}

impl IndoorManifest {
    /// One continuous appetite for decorating this space. Installation,
    /// subject, wall, and hardware draws still use independent streams.
    pub(super) fn art_interest(&self) -> f64 {
        stream(self.seed, u64::from_le_bytes(*b"WallHang")).random_range(0.0..1.0)
    }

    /// Several independent searches for spare walls can all but guarantee
    /// a commission in a long corridor. Taper the extra passes for the
    /// quietest quarter, leaving a chance of a statement piece anywhere.
    fn commission_fraction(&self) -> f32 {
        0.08 + 0.92 * (4. * self.art_interest() as f32).min(1.)
    }

    pub(super) fn furnish_wall_features(
        &mut self,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
    ) {
        let mut botanical = stream(self.seed, u64::from_le_bytes(*b"LiveWall"));
        let mut art = stream(self.seed, u64::from_le_bytes(*b"RoomFrcs"));
        let mut order = stream(self.seed, u64::from_le_bytes(*b"BayOrder"));
        let mut gallery = 0.;
        let mut lounge = 0.;
        let mut leaves = 0.;
        let mut sport = false;
        let mut existing = 0.;
        for o in self.objects.iter().filter(|o| !o.neighbor) {
            use ObjectKind::*;
            match o.kind {
                ReceptionDesk | Sofa | ServiceCounter | CoffeeTable | Bench => lounge += 1.,
                Chair => lounge += 0.075,
                Plant => leaves += o.size.y.min(1.8),
                Sculpture | ArtistEasel | ExhibitPlinth | ExhibitionPanel => gallery += 1.,
                WallArt => existing += o.size.x * o.size.y,
                BasketballGoal | VolleyballNet | BleacherBank => sport = true,
                _ => {}
            }
        }
        let glazing: usize = self
            .envelope
            .iter()
            .flat_map(|e| &e.walls)
            .filter_map(|w| w.facade.as_ref())
            .map(|f| f.openings.len())
            .sum();
        let lounge = lounge / (lounge + 1.8);
        let green = leaves / (leaves + 4.);
        let daylight = glazing as f32 / (glazing as f32 + 3.);
        let display = gallery / (gallery + 1.5);
        let sparse = 1. / (1. + 0.48 * existing);
        let occupancy = 0.59 + 0.41 * self.density;
        let planting = (0.14 + 0.25 * lounge + 0.15 * daylight + 0.13 * green)
            * occupancy
            * if sport { 0.19 } else { 1. };
        // A dedicated display fit-out can still use the walls even when
        // ordinary picture demand is low. Keep bare space around floor work.
        let commission = self.commission_fraction();
        let commission = commission + (1. - commission) * 0.62 * display;
        let picture =
            (0.25 + 0.13 * display + 0.42 * sparse + 0.06 * lounge) * occupancy * commission;
        let mut works = [
            Work::Planting,
            if art.random_bool(0.31) {
                Work::Relief
            } else {
                Work::Print
            },
        ];
        if order.random_bool(0.5) {
            works.reverse();
        }
        for work in works {
            let (r, chance) = if work == Work::Planting {
                (&mut botanical, planting)
            } else {
                (&mut art, picture)
            };
            if r.random_bool(f64::from(chance)) {
                self.fit_wall_feature(walls, structure, work, sport, r);
            }
        }
        self.furnish_spare_walls(
            walls,
            structure,
            sport,
            occupancy * (1. + 0.55 * display),
            commission,
        );
        self.fit_larger_editions(structure, display);
    }

    // A row of postcards barely covers the space of a single poster.
    // Scale demand with usable elevation, discounting the installed visual
    // field. Keep some walls completely bare even when ample space remains.
    fn furnish_spare_walls(
        &mut self,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
        sport: bool,
        occupancy: f32,
        commission: f32,
    ) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"WideHang"));
        if !r.random_bool(0.71 * f64::from(commission)) {
            return;
        }
        let run = walls.iter().map(|(_, width)| *width).sum::<f32>();
        let mut need = run * r.random_range(0.024..0.166) * occupancy;
        for o in self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.support.is_none())
        {
            use ObjectKind::*;
            let fraction = match o.kind {
                WallArt => 1.,
                PlantingBed if garden::stock(o).is_some() => 0.88,
                Display | ProjectionScreen | Whiteboard | NoticeBoard => 0.43,
                _ => continue,
            };
            need -= fraction * o.size.x * o.size.y;
        }
        for _ in 0..2 {
            if need < 0.85 {
                break;
            }
            let hung = self.fit_wall_feature(walls, structure, Work::LargePrint, sport, &mut r);
            if hung == 0. {
                break;
            }
            need -= hung;
        }
    }

    fn has_composition(&self, (tf, width): (Transform, f32), except: Option<usize>) -> bool {
        let inward = tf.rotation * Vec3::Z;
        let across = tf.rotation * Vec3::X;
        self.objects.iter().any(|o| {
            use ObjectKind::*;
            if Some(o.id) == except
                || o.neighbor
                || o.support.is_some()
                || !matches!(
                    o.kind,
                    WallArt | Display | Whiteboard | ProjectionScreen | PlantingBed
                )
            {
                return false;
            }
            let d = o.position - tf.translation;
            d.dot(inward).abs() < 0.3
                && d.dot(across).abs() <= width * 0.5
                && inward.dot(o.transform().rotation * Vec3::Z) > 0.98
        })
    }

    /// Return the installed area in square metres, zero on a failed fit.
    fn fit_wall_feature(
        &mut self,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
        work: Work,
        sport: bool,
        r: &mut ChaCha8Rng,
    ) -> f32 {
        let Some(bay) = work.measure(self.room_size.y, sport, r) else {
            return 0.;
        };
        let Bay {
            lower,
            height,
            depth,
            width,
            span,
        } = bay;
        let plant = work == Work::Planting;
        let mut runs = wall_runs::vacant(
            self,
            walls,
            structure,
            lower,
            height,
            depth + 0.16,
            width + 0.04,
        );
        if work == Work::LargePrint {
            // Prefer a different orientation and wall, even if the biggest
            // gap in a room sits immediately beside an existing gallery.
            // Runs for each wall are contiguous until the first draw.
            let mut last = None;
            let mut clear = false;
            runs.retain(|run| {
                if last != Some(run.wall) {
                    last = Some(run.wall);
                    clear = !self.has_composition(walls[run.wall], None);
                }
                clear
            });
        }
        let mut total = runs.iter().map(|v| v.length).sum::<f32>();
        // Leave space for unadorned walls. A small leftover bay is less
        // likely to attract a commission than a generous stretch of wall.
        if total == 0. || !r.random_bool(f64::from(total / (total + if plant { 5. } else { 3. }))) {
            return 0.;
        }
        for _ in 0..3 {
            if runs.is_empty() {
                break;
            }
            let (index, at) = wall_runs::locate(&runs, r.random_range(0.0..total));
            let run = runs.swap_remove(index);
            total = runs.iter().map(|v| v.length).sum();
            let tf = walls[run.wall].0;
            let widest = span.min(run.length).min(
                height
                    * match work {
                        Work::Print | Work::LargePrint => 3.42,
                        Work::Relief => 5.2,
                        Work::Planting => 4.7,
                    },
            );
            let fraction = if work == Work::LargePrint {
                r.random_range(0.48..0.88)
            } else {
                r.random_range(0.29..0.65)
            };
            let narrowest = width.max(widest * fraction);
            if widest <= narrowest {
                continue;
            }
            let w = r.random_range(narrowest..widest);
            let x = run.start + w * 0.5 + (at - run.start) * (run.length - w) / run.length;
            let floor = self.floor_height(tf.transform_point(Vec3::new(x, 0., depth)).xz());
            let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
            let kind = if plant {
                ObjectKind::PlantingBed
            } else {
                ObjectKind::WallArt
            };
            let mut o = self.candidate(kind, Vec3::ZERO, Vec3::new(w, height, depth), yaw, r);
            if plant {
                o.variant = garden::variant(Collection::sample(r));
            } else if work == Work::Relief {
                o.variant = relief::variant(o.seed);
            }
            o.solid = false;
            let z = wall::mount_offset(&o).unwrap();
            o.position = tf.transform_point(Vec3::new(x, floor + lower, z));
            if !self.installation_clear(structure, tf, x, &o) {
                continue;
            }
            self.objects.push(o);
            return w * height;
        }
        0.
    }

    fn installation_clear(
        &self,
        structure: &[(Vec3, Vec3)],
        tf: Transform,
        x: f32,
        o: &IndoorObject,
    ) -> bool {
        let (lo, hi) = o.bounds();
        if self.entry_approach_overlaps(lo, hi)
            || self
                .functional_programs()
                .iter()
                .flat_map(|p| &p.reservations)
                .any(|v| v.overlaps(lo, hi))
            || !wall_runs::clear(self, structure, o)
        {
            return false;
        }
        // The front corners can cross a return on an acute wall.
        self.envelope.as_ref().is_none_or(|e| {
            [-0.5, 0., 0.5].into_iter().all(|side| {
                let p = tf
                    .transform_point(Vec3::new(x + side * o.size.x, 0., o.size.z + 0.03))
                    .xz();
                polygon::contains(&e.footprint, p, 0.) && e.floor_height(p) + 0.21 <= lo.y
            })
        })
    }

    /// A small print on an otherwise empty wall can take a larger edition.
    /// Wait until the other installations are known. Keep the hanging
    /// centre, aspect and frame thickness and never crowd a companion.
    fn fit_larger_editions(&mut self, structure: &[(Vec3, Vec3)], display: f32) {
        if self.generator_version < 498 {
            return;
        }
        let chance = 0.46 + 0.31 * f64::from(display) + 0.18 * self.art_interest();
        for id in 0..self.objects.len() {
            let o = &self.objects[id];
            if o.kind != ObjectKind::WallArt || o.support.is_some() || o.neighbor {
                continue;
            }
            let area = o.size.x * o.size.y;
            if area >= 0.75 {
                continue;
            }
            let mut rng = stream(o.seed, u64::from_le_bytes(*b"Edition "));
            let small = ((0.75 - area) / 0.40).min(1.);
            if !rng.random_bool(chance * f64::from(small)) {
                continue;
            }
            let Some((wall, span)) = self.perimeter_attachment_face(o) else {
                continue;
            };
            let centre = o.position.y + 0.5 * o.size.y;
            let x = (o.position - wall.translation).dot(wall.rotation * Vec3::X);
            // Even a narrow pier can take a tall print. Limit the width
            // by the nearer end and vary the amount of wall left visible.
            let width = (span - 2. * x.abs() - rng.random_range(0.18..0.43))
                .min(span * rng.random_range(0.43..0.74))
                .min(rng.random_range(2.1..3.0));
            let target = rng.random_range(0.57..1.86) * (1. + display * 0.55);
            let scale = (target / area)
                .sqrt()
                .min(rng.random_range(1.52..1.94) / o.size.y)
                .min(width / o.size.x);
            if scale < 1.23 || self.has_composition((wall, span), Some(id)) {
                continue;
            }
            // Try the main size and one smaller edition. A tight bay
            // keeps the original work without another placement search.
            for factor in [scale, scale.sqrt()] {
                if factor < 1.23 {
                    break;
                }
                let mut next = o.clone();
                next.size.x *= factor;
                next.size.y *= factor;
                next.position.y = centre - 0.5 * next.size.y;
                if self.installation_clear(structure, wall, x, &next) {
                    self.objects[id] = next;
                    break;
                }
            }
        }
    }
}
