//! Coherent installations on real opaque walls. A group is accepted atomically,
//! with the same reveal, opening, ceiling and occupied-space tests as wall props.
use super::super::architecture::facade::FacadeSide;
use super::*;
mod art;
mod presentation;
pub(crate) use art::{mounted_art_walls, ArtWallStats};
pub(super) use presentation::standalone_size;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WallComposition {
    /// Gallery, presentation and mixed media weights, normalized per room.
    pub weights: [f32; 3],
    pub coverage: f32,
    pub picture_aspect: f32,
    pub spacing_m: f32,
    pub eye_height_m: f32,
    pub asymmetry: f32,
    pub size_variation: f32,
    pub height_variation_m: f32,
    pub aligned_fraction: f32,
    pub stacked_fraction: f32,
}

impl WallComposition {
    pub(crate) fn sample(scene: &IndoorManifest) -> Self {
        let mut rng = stream(scene.seed, 5810);
        let mut weights = [0, 1, 2].map(|_| rng.random_range(0.12..1.0));
        if scene.generator_version >= 498 {
            // A reading corner or an art display can coexist with teaching or
            // meeting areas. Listen to each use of the space independently.
            // Only count fixed furnishings that predate *all* wall passes.
            let mut display = 0.;
            let mut teaching = 0.;
            for o in scene
                .objects
                .iter()
                .filter(|o| !o.neighbor && o.support.is_none())
            {
                use ObjectKind::*;
                match o.kind {
                    ExhibitPlinth | ExhibitionPanel | ArtistEasel => display += 2.5,
                    Sofa | ReceptionDesk | CoffeeTable => display += 0.85,
                    Lectern | TeachingBoard => teaching += 2.5,
                    Desk => teaching += 0.10,
                    Table if o.size.x * o.size.z > 3. => teaching += 1.45,
                    _ => {}
                }
            }
            weights[0] *= 1. + 1.86 * display / (display + 1.6);
            weights[1] *= 1. + 1.86 * teaching / (teaching + 1.6);
        } else if scene.layout.prefers_soft_seating()
            || matches!(
                scene.layout,
                IndoorLayout::Studio | IndoorLayout::Gallery | IndoorLayout::Showroom
            )
        {
            weights[0] *= 2.5;
        } else if matches!(
            scene.layout,
            IndoorLayout::Conference
                | IndoorLayout::Training
                | IndoorLayout::Classroom
                | IndoorLayout::LectureHall
        ) {
            weights[1] *= 2.5;
        }
        let sum = weights.iter().sum::<f32>();
        Self {
            weights: weights.map(|w| w / sum),
            coverage: rng.random_range(0.16..0.88),
            picture_aspect: rng.random_range(0.35_f32.ln()..3.2_f32.ln()).exp(),
            spacing_m: rng.random_range(0.055..0.32),
            eye_height_m: rng.random_range(1.35..1.85),
            asymmetry: rng.random_range(0.15..1.0),
            size_variation: rng.random_range(0.40..1.20),
            height_variation_m: rng.random_range(0.16..0.50),
            aligned_fraction: rng.random_range(0.10..0.30),
            stacked_fraction: rng.random_range(0.20..0.60),
        }
    }

    fn choose(&self, rng: &mut ChaCha8Rng) -> usize {
        let mut p = rng.random::<f32>();
        for (i, weight) in self.weights.iter().enumerate() {
            p -= weight;
            if p <= 0. {
                return i;
            }
        }
        2
    }

    /// Installation offsets in wall coordinates. Z is supplied by the actual
    /// mounting contract; Y is the lower edge of each independently framed panel.
    fn panels(
        &self,
        family: usize,
        span: f32,
        rng: &mut ChaCha8Rng,
    ) -> Vec<(ObjectKind, Vec2, Vec3)> {
        let limit = (span - 0.24).min(5.8);
        if limit < 0.65 {
            return Vec::new();
        }
        // Condition the run on the usable span. Clipping the entire draw to
        // the wall width repeated the same span on small walls and long bays.
        let target = (span * self.coverage).clamp(0.80, limit.max(0.80));
        let lower = (0.65 * target).max(0.65);
        let upper = (1.25 * target).min(limit);
        let width = lower + (upper - lower) * rng.random::<f32>();
        let gap = self.spacing_m * rng.random_range(0.8..1.2);
        if family == 0 {
            self.art_panels(width, gap, rng)
        } else {
            presentation::panels(width, gap, family == 2, rng)
        }
    }
}

impl IndoorManifest {
    pub(super) fn compose_wall_groups(&mut self) {
        let program = WallComposition::sample(self);
        let mut count_rng = sampling::Domain::WallGroups.rng(self.seed);
        let groups = (count_rng.random_range(0.5..5.5) * (0.40 + self.density)).round() as usize;
        if groups == 0 {
            return;
        }
        // Bounds and architectural reservations are immutable during this pass.
        // Only accepted groups extend occupancy; failed proposals leave no trace.
        let mut occupied: Vec<_> = self.objects.iter().map(IndoorObject::bounds).collect();
        let columns = self.columns();
        let walls: Vec<_> = if let Some(e) = &self.envelope {
            e.walls
                .iter()
                .map(|w| {
                    let a = e.footprint[w.edge];
                    let b = e.footprint[(w.edge + 1) % e.footprint.len()];
                    (e.wall_transform(w.edge), a.distance(b))
                })
                .collect()
        } else {
            FacadeSide::ALL
                .into_iter()
                .map(|side| (side.transform(self.room_size), side.span(self.room_size)))
                .collect()
        };
        // A TV in a presentation/art group is still an installed display.
        // Both passes share demand, regardless of their shuffled execution order.
        let tv_budget = self.display_demand();
        let mut installed_tvs = self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::Display)
            .count();
        for ordinal in 0..groups {
            let mut rng = sampling::Domain::WallGroups.proposal(self.seed, ordinal);
            let family = program.choose(&mut rng);
            for _ in 0..20 {
                let (tf, span) = walls[rng.random_range(0..walls.len())];
                let panels = program.panels(family, span, &mut rng);
                let has_tv = panels
                    .iter()
                    .any(|&(kind, _, _)| kind == ObjectKind::Display);
                if has_tv && installed_tvs >= tv_budget {
                    // Skip this optional media group. Substituting another item
                    // would make artwork/board counts reveal the room's TV count.
                    break;
                }
                if panels.is_empty() {
                    continue;
                }
                let min = panels
                    .iter()
                    .map(|(_, p, s)| p.x - s.x * 0.5)
                    .fold(f32::INFINITY, f32::min);
                let max = panels
                    .iter()
                    .map(|(_, p, s)| p.x + s.x * 0.5)
                    .fold(f32::NEG_INFINITY, f32::max);
                let range = (span - (max - min)) * 0.5 - 0.08;
                if range <= 0. {
                    continue;
                }
                let along = rng.random_range(-range..range) - (min + max) * 0.5;
                let anchor = tf.transform_point(Vec3::new(along, 0., 0.));
                let bottom = panels
                    .iter()
                    .map(|(_, p, _)| p.y)
                    .fold(f32::INFINITY, f32::min);
                let top = panels
                    .iter()
                    .map(|(_, p, s)| p.y + s.y)
                    .fold(f32::NEG_INFINITY, f32::max);
                let floor = self.floor_height(anchor.xz());
                let low = floor + 0.30 - bottom;
                let high = self.ceiling_height(anchor.xz()) - 0.25 - top;
                if low >= high {
                    continue;
                }
                // Fit the complete arrangement, then retain independent group
                // heights. Clamping each picture would recreate shared edges.
                let target = floor + program.eye_height_m;
                let from = (target - 0.30).max(low);
                let to = (target + 0.30).min(high);
                let eye = if from < to {
                    rng.random_range(from..to)
                } else {
                    rng.random_range(low..high)
                };
                let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
                let frame_style = rng.random_range(0..6);
                let frame_coherence = rng.random_range(0.45..0.95);
                let mut group = Vec::with_capacity(panels.len());
                for (kind, p, size) in panels {
                    let mut o = self.candidate(
                        kind,
                        tf.transform_point(Vec3::new(along + p.x, eye + p.y, 0.)),
                        size,
                        yaw,
                        &mut rng,
                    );
                    o.id += group.len();
                    o.solid = false;
                    if rng.random_bool(frame_coherence) {
                        o.variant = frame_style;
                    }
                    o.position += tf.rotation
                        * Vec3::Z
                        * super::super::objects::wall::mount_offset(&o).unwrap();
                    let (lo, hi) = o.bounds();
                    if lo.y <= self.floor_height(o.position.xz()) + 0.12
                        || !self.wall_attachment_clear(&o)
                        || occupied
                            .iter()
                            .copied()
                            .chain(group.iter().map(IndoorObject::bounds))
                            .chain(columns.iter().copied())
                            .any(|(a, b)| {
                                lo.cmplt(b + Vec3::splat(0.025)).all()
                                    && hi.cmpgt(a - Vec3::splat(0.025)).all()
                            })
                    {
                        group.clear();
                        break;
                    }
                    group.push(o);
                }
                if !group.is_empty() {
                    occupied.extend(group.iter().map(IndoorObject::bounds));
                    self.objects.extend(group);
                    installed_tvs += usize::from(has_tv);
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod optical;
