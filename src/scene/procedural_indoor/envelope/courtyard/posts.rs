//! Sections ordered together for a gallery share a shaft, shoe and joint
//! height. An occasional second section marks a return or a run of bays.
use super::*;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

struct Section {
    sides: u32,
    profile: ColumnProfile,
}

impl Section {
    fn sample(common: &ColumnProfile, r: &mut impl Rng) -> Self {
        let mut profile = common.clone();
        let sides = match r.random::<f32>() {
            n if n < 0.27 => {
                // Four vertices on a circle give a square. Turn the corners
                // to the diagonals so the flats face the building axes.
                profile.aspect = 1.;
                profile.roundness = 2.;
                profile.rotation = FRAC_PI_4;
                profile.taper = r.random_range(0.954..=1.);
                4
            }
            n if n < 0.51 => {
                profile.aspect = 1.;
                profile.roundness = 2.;
                profile.rotation = 0.;
                profile.taper = r.random_range(0.82..=1.);
                24
            }
            n => {
                profile.aspect = r.random_range(0.63..1.);
                profile.roundness = if n < 0.75 {
                    r.random_range(2.0..3.4)
                } else {
                    r.random_range(4.6..7.9)
                };
                profile.rotation = if r.random_bool(0.17) {
                    r.random_range(0.0..FRAC_PI_2)
                } else {
                    0.
                };
                profile.taper = r.random_range(0.84..=1.);
                32
            }
        };
        Self { sides, profile }
    }
}

pub(super) struct Colonnade {
    typical: Section,
    accent: Option<Section>,
    period: usize,
}

impl Colonnade {
    pub fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"PierGrid"));
        let common = ColumnProfile::for_layout(seed, 0, IndoorLayout::Courtyard);
        Self {
            typical: Section::sample(&common, &mut r),
            accent: r
                .random_bool(0.42)
                .then(|| Section::sample(&common, &mut r)),
            // Zero singles out only the terminal columns.
            period: if r.random_bool(0.52) {
                0
            } else {
                r.random_range(2..=4)
            },
        }
    }

    pub fn at(&self, edge: usize, bay: usize) -> (u32, ColumnProfile) {
        let accent = bay == 0 || (self.period > 0 && bay.is_multiple_of(self.period));
        let section = self
            .accent
            .as_ref()
            .filter(|_| accent)
            .unwrap_or(&self.typical);
        let mut shape = section.profile.clone();
        // Align elliptical posts with their gallery. Keep corner posts on
        // the site axes, including those shared by perpendicular runs.
        if section.sides == 32 && bay != 0 && edge % 2 == 1 {
            shape.rotation += FRAC_PI_2;
        }
        (section.sides, shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn courtyard_post_orders_share_sections_without_moving_the_bearings() {
        let mut counts = [0; 3];
        let mut accents = 0;
        let mut old = 0;
        let mut new = 0;
        for seed in 0..512 {
            let size = room_size(seed);
            let roof = CourtyardRoof::sample(seed, size, OPEN_EDGE_VERSION);
            let before = roof.columns(seed, size, OPEN_EDGE_VERSION - 1);
            let after = roof.columns(seed, size, OPEN_EDGE_VERSION);
            assert_eq!(after, roof.columns(seed, size, OPEN_EDGE_VERSION));
            assert_eq!(after.len(), before.len());
            let first = after[0].profile.as_ref().unwrap();
            let mut profiles = Vec::new();
            for (i, (a, b)) in before.iter().zip(&after).enumerate() {
                assert_eq!(a.center, b.center);
                assert_eq!(a.radius, b.radius);
                assert_eq!(a.sides, 32);
                assert_eq!(
                    a.profile.as_ref().unwrap(),
                    &ColumnProfile::for_layout(seed, i, IndoorLayout::Courtyard)
                );
                let shape = b.profile.as_ref().unwrap();
                shape.validate().unwrap();
                assert_eq!(shape.construction, first.construction);
                assert_eq!(shape.collar_height, first.collar_height);
                for j in 0..b.sides {
                    let point = shape.section_vertex(j, b.sides);
                    assert!(point.length() <= 1.00001);
                    if b.sides == 4 {
                        assert!(
                            (point.abs() - Vec2::splat(std::f32::consts::FRAC_1_SQRT_2))
                                .abs()
                                .max_element()
                                < 1e-5
                        );
                    }
                }
                old += a.sides;
                new += b.sides;
                counts[match b.sides {
                    4 => 0,
                    24 => 1,
                    32 => 2,
                    _ => panic!("unexpected section"),
                }] += 1;
                let shape = (b.sides, shape.aspect, shape.roundness, shape.taper);
                if !profiles.contains(&shape) {
                    profiles.push(shape);
                }
            }
            assert!(profiles.len() <= 2);
            accents += usize::from(profiles.len() == 2);
        }
        eprintln!("512 courtyard plans, square/round/rounded posts {counts:?}, {accents} accent profiles, section segments {old} -> {new}");
        assert!(counts.into_iter().all(|n| n > 500));
        assert!((70..280).contains(&accents));
        assert!(new * 10 < old * 8);
    }
}
