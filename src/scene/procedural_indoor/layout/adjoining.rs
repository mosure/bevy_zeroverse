//! Metric floor plan on the far side of the shared entry wall. Coordinates are
//! room-local X/Z metres. The primary reconstruction region ends at the entry.
use super::*;
mod elevation;
mod panels;
pub(crate) use panels::AdjoiningPanels;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
mod sampling;
pub use elevation::{AdjoiningElevation, AdjoiningWindows};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdjoiningFloor {
    #[default]
    Continuous,
    Concrete,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdjoiningReturn {
    pub split_x_m: f32,
    pub positive_x: bool,
    pub extra_depth_m: f32,
}

/// Occupied recess in the far wall, with a wall on each side of its mouth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdjoiningAlcove {
    pub min_x_m: f32,
    pub max_x_m: f32,
    pub extra_depth_m: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdjoiningSpace {
    /// Uninterrupted depth across the entire shared wall, before any extension.
    pub depth_m: f32,
    pub side_return: Option<AdjoiningReturn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alcove: Option<AdjoiningAlcove>,
    pub floor: AdjoiningFloor,
}

impl Default for AdjoiningSpace {
    fn default() -> Self {
        Self {
            depth_m: NEIGHBOR_DEPTH,
            side_return: None,
            alcove: None,
            floor: AdjoiningFloor::Continuous,
        }
    }
}

impl AdjoiningSpace {
    pub(crate) fn validate(self, width: f32) -> Result<(), String> {
        if !width.is_finite()
            || width <= 0.
            || !(2.0..=6.0).contains(&self.depth_m)
            || (self.side_return.is_some() && self.alcove.is_some())
            || self.alcove.is_some_and(|a| {
                !a.min_x_m.is_finite()
                    || !a.max_x_m.is_finite()
                    || a.min_x_m < -width * 0.5 + 0.8
                    || a.max_x_m > width * 0.5 - 0.8
                    || a.max_x_m - a.min_x_m < 1.6
                    || !(0.5..=3.0).contains(&a.extra_depth_m)
            })
            || self.side_return.is_some_and(|r| {
                !r.split_x_m.is_finite()
                    || r.split_x_m.abs() + 0.8 >= width * 0.5
                    || !(0.5..=3.0).contains(&r.extra_depth_m)
            })
        {
            return Err("invalid adjoining floor dimensions".into());
        }
        Ok(())
    }

    // Bounds at which the far wall steps back. A missing bound continues to
    // the outside wall, so a one-sided return has just one clipping plane.
    pub(crate) fn step_limits(self) -> (Option<f32>, Option<f32>) {
        if let Some(a) = self.alcove {
            (Some(a.min_x_m), Some(a.max_x_m))
        } else {
            match self.side_return {
                Some(r) if r.positive_x => (Some(r.split_x_m), None),
                Some(r) => (None, Some(r.split_x_m)),
                None => (None, None),
            }
        }
    }

    fn extra_depth(self) -> f32 {
        self.alcove.map_or_else(
            || self.side_return.map_or(0., |r| r.extra_depth_m),
            |a| a.extra_depth_m,
        )
    }

    pub fn max_depth(self) -> f32 {
        self.depth_m + self.extra_depth()
    }

    pub fn area(self, width: f32) -> f32 {
        let (left, right) = self.step_limits();
        let extension_width = right.unwrap_or(width * 0.5) - left.unwrap_or(-width * 0.5);
        width * self.depth_m + extension_width * self.extra_depth()
    }

    /// Shortest available depth across a closed X interval. Straddling
    /// either inside corner requires clearing the nearer wall.
    pub fn depth_over(self, left: f32, right: f32) -> f32 {
        let (min, max) = self.step_limits();
        if min.is_some_and(|x| left < x) || max.is_some_and(|x| right > x) {
            self.depth_m
        } else {
            self.max_depth()
        }
    }

    pub fn contains_bounds(self, size: Vec3, lo: Vec2, hi: Vec2, margin: f32) -> bool {
        let lo = lo - Vec2::splat(margin);
        let hi = hi + Vec2::splat(margin);
        let half = size.xz() * 0.5;
        lo.x >= -half.x
            && hi.x <= half.x
            && lo.y >= half.y
            && hi.y <= half.y + self.depth_over(lo.x, hi.x)
    }

    /// Counterclockwise polygon, starting along the shared wall. Remaining
    /// edges form the exterior walls in their construction order.
    pub fn footprint(self, size: Vec3) -> Vec<Vec2> {
        let h = size.xz() * 0.5;
        let far_z = h.y + self.max_depth();
        let near_z = h.y + self.depth_m;
        let (left, right) = self.step_limits();
        let mut p = Vec::with_capacity(
            4 + 2 * (usize::from(left.is_some()) + usize::from(right.is_some())),
        );
        p.extend([Vec2::new(-h.x, h.y), Vec2::new(h.x, h.y)]);
        if let Some(x) = right {
            p.extend([Vec2::new(h.x, near_z), Vec2::new(x, near_z)]);
        }
        p.extend([
            Vec2::new(right.unwrap_or(h.x), far_z),
            Vec2::new(left.unwrap_or(-h.x), far_z),
        ]);
        if let Some(x) = left {
            p.extend([Vec2::new(x, near_z), Vec2::new(-h.x, near_z)]);
        }
        p
    }

    /// All exterior rectangles omitted from the bounding box of the floor.
    pub fn recesses(self, size: Vec3) -> impl Iterator<Item = (Vec2, Vec2)> {
        let half = size.xz() * 0.5;
        let (left, right) = self.step_limits();
        let z0 = half.y + self.depth_m;
        let z1 = half.y + self.max_depth();
        [
            left.map(|x| (Vec2::new(-half.x, z0), Vec2::new(x, z1))),
            right.map(|x| (Vec2::new(x, z0), Vec2::new(half.x, z1))),
        ]
        .into_iter()
        .flatten()
    }

    /// The exterior corner of a one-sided return. Use `recesses` for all plans.
    pub fn recess(self, size: Vec3) -> Option<(Vec2, Vec2)> {
        self.side_return?;
        self.recesses(size).next()
    }
}

impl IndoorManifest {
    /// Legacy envelopes with no archived adjoining plan used a full-width 3.2 m bay.
    pub fn adjoining_space(&self) -> AdjoiningSpace {
        self.adjoining
            .filter(|_| self.envelope.is_some())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::envelope::polygon;

    #[test]
    fn footprint_queries_match_independent_polygon_and_replay() {
        let mut depths = std::collections::BTreeSet::new();
        let mut returns = [0; 2];
        let mut concrete = 0;
        let mut alcoves = 0;
        for seed in 0..512 {
            let width = 5.8 + (seed % 57) as f32 * 0.18;
            let size = Vec3::new(width, 3., 10.);
            let bay = AdjoiningSpace::sample(seed, width, IndoorLayout::OpenOffice, 0.);
            bay.validate(width).unwrap();
            assert_eq!(
                bay,
                AdjoiningSpace::sample(seed, width, IndoorLayout::OpenOffice, 0.)
            );
            let polygon = bay.footprint(size);
            assert!((polygon::area(&polygon) - bay.area(width)).abs() < 0.0001);
            depths.insert((bay.depth_m * 100.).round() as u32);
            if let Some(r) = bay.side_return {
                returns[usize::from(r.positive_x)] += 1;
            }
            alcoves += usize::from(bay.alcove.is_some());
            concrete += usize::from(bay.floor == AdjoiningFloor::Concrete);
            let mut rng = stream(seed, 9304);
            for _ in 0..96 {
                let center = Vec2::new(
                    rng.random_range(-0.55..0.55) * width,
                    5. + rng.random_range(-0.5..bay.max_depth() + 0.5),
                );
                let h = Vec2::new(rng.random_range(0.1..0.8), rng.random_range(0.1..0.8));
                let lo = center - h;
                let hi = center + h;
                assert_eq!(
                    bay.contains_bounds(size, lo, hi, 0.),
                    polygon::box_inside(&polygon, lo, hi, 0.)
                );
            }
        }
        assert!(
            depths.len() > 180
                && returns.iter().all(|v| (52..125).contains(v))
                && (85..170).contains(&alcoves)
                && (105..196).contains(&concrete),
            "depths={}, returns={returns:?}, alcoves={alcoves}, concrete={concrete}",
            depths.len()
        );
    }

    #[test]
    fn archived_and_invalid_plans_have_explicit_behavior() {
        let room = IndoorManifest::generate(86, IndoorLayout::Mixed, 0.6, 0).unwrap();
        let mut archived = serde_json::to_value(room).unwrap();
        let fields = archived.as_object_mut().unwrap();
        fields.remove("adjoining");
        fields.remove("adjoining_elevation");
        let replay: IndoorManifest = serde_json::from_value(archived).unwrap();
        assert_eq!(replay.adjoining_space(), AdjoiningSpace::default());
        assert_eq!(replay.adjoining_space().depth_m, 3.2);
        assert!(replay.adjoining_elevation.is_none());
        let damaged = AdjoiningSpace {
            side_return: Some(AdjoiningReturn {
                split_x_m: f32::NAN,
                positive_x: false,
                extra_depth_m: 1.,
            }),
            ..Default::default()
        };
        assert!(damaged.validate(8.).is_err());
    }

    #[test]
    fn alcoves_admit_direct_and_offset_arrivals_and_preserve_legacy_plans() {
        let mut incidences = Vec::new();
        for layout in [
            IndoorLayout::Reception,
            IndoorLayout::OpenOffice,
            IndoorLayout::LockerRoom,
        ] {
            let mut shapes = [0; 3];
            let mut alignments = [0; 3];
            for seed in 0..2048 {
                let entry_x = if seed % 2 == 0 { 1.5 } else { -1.5 };
                let bay = AdjoiningSpace::sample(seed, 12., layout, entry_x);
                bay.validate(12.).unwrap();
                let Some(a) = bay.alcove else {
                    shapes[usize::from(bay.side_return.is_some())] += 1;
                    continue;
                };
                shapes[2] += 1;
                let i = if a.max_x_m < entry_x {
                    0
                } else if a.min_x_m > entry_x {
                    2
                } else {
                    1
                };
                alignments[i] += 1;
                let size = Vec3::new(12., 3., 10.);
                let missing: f32 = bay
                    .recesses(size)
                    .map(|(lo, hi)| (hi - lo).element_product())
                    .sum();
                assert!((12. * bay.max_depth() - missing - bay.area(12.)).abs() < 2e-5);
                assert_eq!(bay.depth_over(a.min_x_m, a.max_x_m), bay.max_depth());
                assert_eq!(
                    bay.depth_over(a.min_x_m - 0.01, a.min_x_m + 0.01),
                    bay.depth_m
                );
                assert_eq!(
                    bay.depth_over(a.max_x_m - 0.01, a.max_x_m + 0.01),
                    bay.depth_m
                );
            }
            assert!(
                shapes.iter().all(|n| *n > 100) && alignments.iter().all(|n| *n > 5),
                "{layout:?} {shapes:?} {alignments:?}"
            );
            incidences.push(shapes[2]);
        }
        assert!(incidences[0] > incidences[1] * 3 / 2 && incidences[1] > incidences[2] * 3 / 2);
        let legacy = serde_json::json!({"depth_m":3.0,"side_return":{"split_x_m":1.0,
            "positive_x":false,"extra_depth_m":1.5},"floor":"Concrete"});
        let historical: AdjoiningSpace = serde_json::from_value(legacy.clone()).unwrap();
        assert!(historical.alcove.is_none());
        assert_eq!(serde_json::to_value(historical).unwrap(), legacy);
        let alcove = AdjoiningAlcove {
            min_x_m: -2.,
            max_x_m: 1.5,
            extra_depth_m: 2.,
        };
        assert!(AdjoiningSpace {
            alcove: Some(alcove),
            ..historical
        }
        .validate(10.)
        .is_err());
        for invalid in [
            AdjoiningAlcove {
                min_x_m: f32::NAN,
                ..alcove
            },
            AdjoiningAlcove {
                max_x_m: -3.,
                ..alcove
            },
            AdjoiningAlcove {
                min_x_m: -4.6,
                ..alcove
            },
            AdjoiningAlcove {
                extra_depth_m: 0.,
                ..alcove
            },
        ] {
            assert!(AdjoiningSpace {
                alcove: Some(invalid),
                ..Default::default()
            }
            .validate(10.)
            .is_err());
        }
    }

    #[test]
    fn adjoining_architecture_and_occupants_replay_with_a_different_camera_count() {
        use crate::scene::procedural_indoor::architecture::interior_glazing::{
            partition_height, shared_facade,
        };
        let room = |views| {
            IndoorManifest::generate_with_humans(41, IndoorLayout::Reception, 0.65, views, 0.45)
                .unwrap()
        };
        let reference = room(0);
        let observed = room(2);
        assert!(reference.adjoining_space().alcove.is_some());
        assert_eq!(observed.adjoining, reference.adjoining);
        assert_eq!(observed.adjoining_elevation, reference.adjoining_elevation);
        assert_eq!(observed.envelope, reference.envelope);
        assert_eq!(
            shared_facade(&observed, partition_height(&observed)),
            shared_facade(&reference, partition_height(&reference))
        );
        assert_eq!(observed.humans, reference.humans);
        assert_eq!(observed.objects, reference.objects);
        assert_eq!(observed.entry_door, reference.entry_door);
        assert_eq!(observed.cameras.len(), 2);
        assert!(observed
            .cameras
            .iter()
            .all(|c| observed.camera_curve_clear(c)));
        super::super::super::validation::validate_layout(&observed).unwrap();
    }

    #[test]
    fn adjoining_windows_replay_in_their_recorded_wall_and_reject_invalid_installations() {
        let room = IndoorManifest::generate(44316, IndoorLayout::Mixed, 0.65, 0).unwrap();
        let sampled = AdjoiningElevation::sample(&room);
        assert_eq!(Some(&sampled), room.adjoining_elevation.as_ref());
        let encoded = serde_json::to_vec(&room).unwrap();
        let replay: IndoorManifest = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(replay.adjoining_elevation.as_ref(), Some(&sampled));
        let mut window = sampled.windows.unwrap();
        window.validate(&replay).unwrap();
        let installed = window.edge;
        for invalid in [0, usize::MAX] {
            window.edge = invalid;
            assert!(window.validate(&replay).is_err());
        }
        window.edge = installed;
        window.facade.recess += 1.;
        assert!(window.validate(&replay).is_err());
    }
}
