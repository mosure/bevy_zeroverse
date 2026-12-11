//! Sample a window installation in wall coordinates before fitting its frame and hardware.
use super::*;
use crate::scene::procedural_indoor::{layout::IndoorLayout, materials::glazing::GlazingProgram};

#[derive(Clone, Copy)]
pub(crate) struct WindowFrontage {
    solid_fraction: f32,
    left_share: f32,
}

impl WindowFrontage {
    const FULL: Self = Self {
        solid_fraction: 0.,
        left_share: 0.5,
    };

    pub(crate) fn sample(seed: u64, activity: IndoorLayout, building_bias: f64) -> Self {
        use IndoorLayout::*;
        let probability = match activity {
            Gallery | Classroom | LectureHall | LockerRoom | Kitchen | GroceryStore => 0.80,
            Cafe | Showroom | ClothingStore | Reception | Courtyard => 0.32,
            _ => 0.56,
        };
        let mut r = stream(seed, u64::from_le_bytes(*b"win-pier"));
        if !r.random_bool(probability + building_bias) {
            return Self::FULL;
        }
        let solid_fraction = r.random_range(0.14..0.56);
        let left_share = if r.random_bool(0.22) {
            0.5
        } else {
            let near_end = r.random_range(0.0..0.36);
            if r.random_bool(0.5) {
                near_end
            } else {
                1. - near_end
            }
        };
        Self {
            solid_fraction,
            left_share,
        }
    }

    fn extra_piers(self, clear_width: f32) -> Vec2 {
        let solid = (clear_width * self.solid_fraction)
            .min(7.)
            .min((clear_width - 1.2).max(0.));
        Vec2::new(solid * self.left_share, solid * (1. - self.left_share))
    }
}

fn exposed_sides(seed: u64) -> (f32, impl Iterator<Item = FacadeSide>) {
    let mut r = stream(seed, 3090);
    let probability = r.random_range(0.35..0.85);
    let mut sides = FacadeSide::ALL.map(|side| r.random_bool(probability).then_some(side));
    if sides.iter().all(Option::is_none) {
        sides[0] = Some(FacadeSide::ALL[r.random_range(0..3)]);
    }
    (probability as f32, sides.into_iter().flatten())
}

impl ExteriorProgram {
    pub fn sample(seed: u64, size: Vec3, column_width: f32) -> Self {
        let (exposure_probability, sides) = exposed_sides(seed);
        let thickness = reveal::wall_thickness(seed);
        let facades = sides
            .map(|side| {
                Facade::sample_installation(
                    seed,
                    side,
                    size,
                    column_width,
                    thickness,
                    WindowFrontage::FULL,
                )
            })
            .collect();
        Self {
            exposure_probability,
            facades,
        }
    }
}

impl Facade {
    /// A polygon edge uses local +Z into the room. Keep the selected installation's
    /// identity for all seeded joinery, without constructing the other elevations.
    pub(crate) fn sample_edge(
        seed: u64,
        span: f32,
        height: f32,
        thickness: f32,
        frontage: WindowFrontage,
    ) -> Self {
        let side = exposed_sides(seed).1.next().unwrap();
        let mut facade = Self::sample_installation(
            seed,
            side,
            Vec3::new(span, height, span),
            thickness,
            thickness,
            frontage,
        );
        facade.side = FacadeSide::Rear;
        facade
    }

    fn sample_installation(
        seed: u64,
        side: FacadeSide,
        size: Vec3,
        column_width: f32,
        wall_thickness: f32,
        frontage: WindowFrontage,
    ) -> Self {
        let mut r = stream(seed, 3091 + side as u64);
        let span = side.span(size);
        let edge = column_width + r.random_range(0.04..0.24);
        let run_width = span - 2. * edge;
        let extra = frontage.extra_piers(run_width);
        let usable = run_width - extra.x - extra.y;
        let count = (usable / r.random_range(1.1..5.8)).round().clamp(1., 8.) as usize;
        let gap = (usable / count as f32 * r.random_range(0.035..0.38)).clamp(0.08, 0.9);
        let weights: Vec<f32> = (0..count).map(|_| r.random_range(0.72..1.30)).collect();
        let scale = (usable - gap * (count - 1) as f32) / weights.iter().sum::<f32>();
        // Continuous skew gives both low sills/full-height glazing and high
        // punched/clerestory openings, without choosing one of a few sizes.
        let bottom = 0.018 + size.y * 0.60 * r.random_range(0.0_f32..1.0).powf(3.2);
        let top = (size.y - 0.035 - size.y * 0.22 * r.random_range(0.0_f32..1.0).powf(3.0))
            .max(bottom + 0.50);
        let mut bands = vec![(bottom, top)];
        if top - bottom > 1.7 && r.random_bool(0.22) {
            let spandrel = r.random_range(0.12..0.34);
            let split = (bottom + (top - bottom) * r.random_range(0.54..0.72))
                .clamp(bottom + 0.45 + spandrel * 0.5, top - 0.45 - spandrel * 0.5);
            bands = vec![
                (bottom, split - spandrel * 0.5),
                (split + spandrel * 0.5, top),
            ];
        }
        let frame_width = r.random_range(0.028..0.075);
        let mullion_pitch = r.random_range(0.65..2.6);
        let mut openings = Vec::with_capacity(count * bands.len());
        let mut u = -span * 0.5 + edge + extra.x;
        for weight in weights {
            let width = weight * scale;
            for &(bottom, top) in &bands {
                openings.push(WindowOpening {
                    glazing: None,
                    min: Vec2::new(u, bottom),
                    max: Vec2::new(u + width, top),
                    columns: (width / mullion_pitch).ceil().clamp(1., 6.) as u32,
                    transom: if top - bottom > 1.25 && r.random_bool(0.52) {
                        r.random_range(0.27..0.78)
                    } else {
                        0.
                    },
                    operable: r.random_bool(0.35),
                    transoms: Vec::new(),
                });
            }
            u += width + gap;
        }
        let mut facade = Facade {
            joinery: None,
            side,
            openings,
            frame: [Surface::Metal, Surface::WoodEdge, Surface::Plastic][r.random_range(0..3)],
            frame_width,
            frame_depth: r.random_range(0.065..0.12),
            recess: r.random_range(0.04..0.12),
            sill_projection: r.random_range(0.05..0.18),
            treatment: None,
            shade: [
                Shade::None,
                Shade::None,
                Shade::None,
                Shade::Venetian,
                Shade::Roller,
            ][r.random_range(0..5)],
            shade_coverage: r.random_range(0.0..0.95),
            shade_tilt: r.random_range(-1.0..0.8),
        };
        facade.fit_installation(seed, span, wall_thickness);
        facade
    }

    fn fit_installation(&mut self, seed: u64, span: f32, wall_thickness: f32) {
        let identity = seed.wrapping_add(self.side as u64 * 13007);
        self.joinery = Some(WindowJoinery::sample(identity));
        let (reveal, recess) = reveal::RevealProgram::sample(
            identity,
            wall_thickness,
            self.frame_depth,
            self.frame_width,
        );
        self.recess = recess;
        self.joinery.as_mut().unwrap().reveal = Some(reveal);
        let mut articulation = stream(identity, 3162);
        let relief = if articulation.random_bool(0.45) {
            articulation.random_range(0.04..0.38)
        } else {
            0.
        };
        let phase = articulation.random_range(-1.0..1.0_f32);
        let (shade, program) = treatments::ShadeProgram::sample(identity);
        if program.vertical.is_some() {
            self.shade_tilt = treatments::VerticalStock::sample_tilt(identity);
        } else if program.slats.is_some() {
            self.shade_tilt =
                stream(identity, u64::from_le_bytes(*b"SlatWand")).random_range(-1.2..1.2);
        }
        self.shade = shade;
        self.treatment = Some(program);
        for (index, opening) in self.openings.iter_mut().enumerate() {
            // An installation can share a datum, alternate punched lights,
            // or progress vertically along the wall. Only shrink apertures:
            // existing pier/spandrel thickness and roof clearances survive.
            let x = (opening.min.x + opening.max.x) / span;
            let available = ((opening.max.y - opening.min.y) - 0.6).max(0.);
            let shift = relief * available.min(1.4);
            opening.min.y += shift * (0.5 + 0.5 * (x * 2.5 + phase).sin());
            opening.max.y -= shift * (0.5 + 0.5 * (x * 1.7 - phase).sin());
            let clear_height = opening.max.y - opening.min.y - 2. * self.frame_width;
            if clear_height > 1.2 && articulation.random_bool(0.32) {
                let count = if clear_height > 2.1 && articulation.random_bool(0.4) {
                    3
                } else {
                    2
                };
                opening.transom = 0.;
                opening.transoms = (1..=count)
                    .map(|i| {
                        (i as f32 + articulation.random_range(-0.16..0.16)) / (count + 1) as f32
                    })
                    .collect();
            }
            opening.glazing = Some(GlazingProgram::sample(identity, index, opening.operable));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_polygon_edge_preserves_the_selected_rectangular_installation() {
        let size = Vec3::new(14., 4., 14.);
        for seed in 0..96 {
            let thickness = reveal::wall_thickness(seed);
            let mut reference = ExteriorProgram::sample(seed, size, thickness)
                .facades
                .remove(0);
            reference.side = FacadeSide::Rear;
            assert_eq!(
                Facade::sample_edge(seed, size.x, size.y, thickness, WindowFrontage::FULL),
                reference
            );
        }
    }

    #[test]
    fn grouped_bays_fit_corner_caps_and_vary_with_activity_and_either_end() {
        let mut alignments = [0; 3];
        let mut grouped = [0; 2];
        for seed in 0..256 {
            for (i, activity) in [IndoorLayout::Showroom, IndoorLayout::Gallery]
                .into_iter()
                .enumerate()
            {
                let frontage = WindowFrontage::sample(seed, activity, 0.);
                grouped[i] += usize::from(frontage.solid_fraction > 0.);
                let t = reveal::wall_thickness(seed);
                for span in [2. * t + 1.21, 7., 24.] {
                    let f = Facade::sample_edge(seed, span, 3.6, t, frontage);
                    f.validate_span(span, 3.6).unwrap();
                    let left = f.openings.first().unwrap().min.x + span * 0.5;
                    let right = span * 0.5 - f.openings.last().unwrap().max.x;
                    assert!(left >= t && right >= t);
                    if span == 24. {
                        alignments[if (left - right).abs() < 0.05 {
                            1
                        } else if left > right {
                            2
                        } else {
                            0
                        }] += 1;
                    }
                }
            }
        }
        assert!(alignments.into_iter().all(|n| n >= 35), "{alignments:?}");
        assert!(
            grouped[1] > grouped[0] + 55 && grouped[0] > 30,
            "{grouped:?}"
        );
    }
}
