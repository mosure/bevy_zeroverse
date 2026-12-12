//! The lower lengths of one haircut can be waved, layered and combed separately.
//! Choose sections once in rest space. Both sides of a part share its release row.
use super::{smooth, surface::Guide, Groom, HairStyle};
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::TAU;

#[derive(Debug, PartialEq)]
pub(super) struct Section {
    pub start: usize,
    pub end: usize,
    pub left_join: usize,
    pub right_join: usize,
    pub flyaway_m: f32,
    pitch: f32,
    phase: f32,
    drift: f32,
    hand: f32,
    radius: f32,
    roundness: f32,
    taper: f32,
    graduation: f32,
}

impl Section {
    pub fn sample(
        groom: &Groom,
        style: HairStyle,
        region: usize,
        locks: usize,
        rows: usize,
    ) -> Vec<Self> {
        let mut rng = stream(groom.seed, u64::from_le_bytes(*b"CutFalls") + region as u64);
        let curly = style == HairStyle::CurlyLong;
        let p = &groom.program;
        let (mut join, radius, pitch, roundness) = match style {
            HairStyle::CurlyLong => (0.34..0.63, 1.25, 0.60, 0.27),
            HairStyle::WavyLong => (0.49..0.76, 0.82, 0.96, 0.19),
            HairStyle::LayeredLong => (0.43..0.74, 0.31, 1.21, 0.15),
            _ => (0.62..0.86, 0.18, 1.36, 0.13),
        };
        if region != 0 {
            // The shorter face-framing pieces usually separate by the cheek.
            join = join.start * 0.69..join.end * 0.84;
        }
        let mut left_join = (rng.random_range(join.clone()) * (rows - 1) as f32) as usize;
        let mut sections = Vec::new();
        let mut start = 0;
        while start < locks {
            // The narrower temple sections taper alongside the cheek.
            let span = if region == 0 {
                if curly {
                    2..=4
                } else {
                    3..=6
                }
            } else {
                2..=3
            };
            let mut end = locks.min(start + rng.random_range(span));
            if region == 0 && locks - end == 1 {
                if end - start > 2 {
                    end -= 1;
                } else {
                    end += 1;
                }
            }
            let right_join = (rng.random_range(join.clone()) * (rows - 1) as f32) as usize;
            sections.push(Self {
                start,
                end,
                left_join,
                right_join,
                flyaway_m: if matches!(style, HairStyle::WavyLong | HairStyle::CurlyLong)
                    && rng.random::<f32>() < p.flyaways * if curly { 1.35 } else { 0.65 }
                {
                    (0.002 + 0.014 * p.flyaways) * rng.random_range(0.62..1.2)
                } else {
                    0.
                },
                pitch: p.wave_length_m * pitch * rng.random_range(0.77..1.22),
                phase: rng.random_range(0.0..TAU),
                drift: rng.random_range(-1.15..1.15),
                hand: if rng.random_bool(0.5) { 1. } else { -1. },
                radius: p.curl_radius_m * radius * rng.random_range(0.66..1.26),
                roundness: roundness * rng.random_range(0.76..1.18),
                taper: rng.random_range(0.36..0.78),
                graduation: rng.random_range(0.12..0.85) * (0.45 + p.layers),
            });
            start = end;
            left_join = right_join;
        }
        sections
    }

    /// The free shape is shared along each row of a section. Keep lateral curl
    /// inside its footprint and take the rest of the turn in depth, so two
    /// neighbouring locks do not exchange places when their phases differ.
    pub fn row(&self, guides: &[Guide], row: usize) -> Row {
        let (left, right) = (&guides[self.start].path, &guides[self.end].path);
        let last = (left.len() - 1) as f32;
        let t = row as f32 / last;
        let drop = 0.5 * ((left[0].y - left[row].y) + (right[0].y - right[row].y));
        let width = left[row].xz().distance(right[row].xz());
        let emerge = smooth(0.052, 0.140, drop);
        let a = self.phase + drop * (TAU / self.pitch) + self.drift * t * t;
        let (s, c) = a.sin_cos();
        let open = |join: usize| smooth(0., 0.29, (row as f32 - join as f32) / last);
        Row {
            left_open: open(self.left_join),
            right_open: open(self.right_join),
            curl: self.radius.min(width * self.taper * 0.42) * self.hand * s * emerge,
            loft: self.radius.min(0.024) * (0.55 + 0.45 * c) * emerge,
            convex: width.min(0.070) * self.roundness * emerge,
            narrow: width * self.taper,
            lift: (width * 0.65).min(0.042) * self.graduation * smooth(0.56, 1., t),
        }
    }
}

pub(super) struct Row {
    left_open: f32,
    right_open: f32,
    curl: f32,
    loft: f32,
    convex: f32,
    narrow: f32,
    lift: f32,
}

impl Row {
    pub fn offset(&self, u: f32, across: Vec3, outward: Vec3) -> Vec3 {
        let open = self.left_open.lerp(self.right_open, u);
        let arch = 4. * u * (1. - u);
        // Above the fork, the displacement is exactly zero at its shared edge.
        // The outside of each section rises smoothly into a rounded cross-section.
        let bend = open + (1. - open) * arch * 0.48;
        across * ((0.5 - u) * self.narrow * open + self.curl * bend)
            + outward * (self.loft * bend + self.convex * arch)
            + Vec3::Y * (self.lift * (1. - 0.73 * arch) * open)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

    #[test]
    fn seeded_curl_groups_change_phase_without_crossing_or_parting_at_the_scalp() {
        let guides: Vec<_> = (0..=24)
            .map(|i| Guide {
                path: (0..=44)
                    .map(|r| Vec3::new(i as f32 * 0.009, -0.01 * r as f32, 0.))
                    .collect(),
                ridge: 0.0015,
                tip: 0.002,
            })
            .collect();
        let mut opposite = 0;
        let mut independent = 0;
        let mut wisps = 0;
        let mut counts = std::collections::BTreeSet::new();
        for seed in 0..128 {
            let mut h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            h.set_hairstyle(HairStyle::CurlyLong);
            let ext = Vec3::new(0.08, 0.13, 0.10);
            let groom = Groom::new(&h, -ext, ext);
            let plan = Section::sample(&groom, HairStyle::CurlyLong, 0, 24, 45);
            assert_eq!(
                plan,
                Section::sample(&groom, HairStyle::CurlyLong, 0, 24, 45)
            );
            counts.insert(plan.len());
            wisps += plan.iter().filter(|s| s.flyaway_m > 0.).count();
            for pair in plan.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                assert_eq!((a.end, a.right_join), (b.start, b.left_join));
                for r in 0..=44 {
                    let off = |s: &Section, u| s.row(&guides, r).offset(u, Vec3::X, Vec3::Z);
                    let (left, right) = (off(a, 1.), off(b, 0.));
                    if r <= a.right_join {
                        assert_eq!(left, Vec3::ZERO);
                        assert_eq!(right, Vec3::ZERO);
                    } else {
                        assert!(
                            right.x > left.x,
                            "crossed seam at {seed}/{r}: {left} {right}"
                        );
                    }
                }
                let (dx, dy) = (a.row(&guides, 39).curl, b.row(&guides, 39).curl);
                if dx.abs() > 0.001 && dy.abs() > 0.001 {
                    independent += 1;
                    opposite += usize::from(dx * dy < 0.);
                }
            }
        }
        assert!(counts.len() >= 3 && wisps > 30 && independent > 350);
        assert!((0.35..0.65).contains(&(opposite as f32 / independent as f32)));
        println!("adjacent late-curl displacements over 128 seeded cuts: {opposite}/{independent} opposed; section counts {counts:?}");
    }
}
