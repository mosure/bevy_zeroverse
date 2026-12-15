//! Three flattened bundles leave the fitted scalp, cross in alternation, and
//! converge into a short length of unbraided hair below the last crossing.
use super::{gather, plait_course, sweep, Geometry, Groom, Root};
use crate::scene::procedural_indoor::humans::hair::{cut::smooth, BraidPattern};
use bevy::prelude::*;
use std::f32::consts::{FRAC_PI_2, TAU};

#[cfg(test)]
mod tests;

struct Plait {
    width: f32,
    length: f32,
    woven: f32,
    turns: f32,
    phase: f32,
    gradient: f32,
    hand: f32,
}

impl Plait {
    fn new(pattern: BraidPattern, side: f32, width: f32, length: f32, pitch: f32) -> Self {
        let share = if side < 0. {
            pattern.left_share
        } else if side > 0. {
            1. - pattern.left_share
        } else {
            1.
        };
        // Split cross-sectional area, then derive the radius of each bundle.
        let scale = share.sqrt();
        let length = length * (1. + side * pattern.twin_stagger);
        let tail = (pattern.loose_end_m * (1. - side * pattern.twin_stagger))
            .clamp(length * 0.055, length * 0.22);
        let woven = length - tail;
        Self {
            width: width * pattern.fullness * scale,
            length,
            woven,
            turns: woven / (2. * pitch * scale),
            phase: pattern.starting_angle + side * 0.77,
            gradient: pattern.pitch_gradient,
            hand: if pattern.reverse ^ (side < 0.) {
                -1.
            } else {
                1.
            },
        }
    }

    // Integrate the linearly changing crossing frequency. Its derivative stays
    // positive throughout the plait, including on loosely woven ends.
    fn angle(&self, q: f32) -> f32 {
        self.phase + self.hand * TAU * self.turns * (q + self.gradient * q * (q - 1.))
    }

    fn radius(&self, q: f32) -> f32 {
        let root = smooth(q * self.woven / (self.width * 1.65));
        let bind = smooth((1. - q) * self.woven / (self.width * 1.1));
        (0.25 + 0.75 * root) * (1. - 0.32 * q * q) * (0.42 + 0.58 * bind)
    }
}

pub(super) fn build(
    g: &mut Geometry,
    groom: &Groom,
    root: &Root,
    side: f32,
    width: f32,
    pitch: f32,
    pattern: BraidPattern,
) {
    let p = &groom.program;
    let cut = Plait::new(pattern, side, width, p.drop_m + groom.size.y * 0.38, pitch);
    let launch = root.normal.lerp(Vec3::Z, 0.32).normalize_or(Vec3::Z);
    let bend = (cut.width * (2.6 + p.tie_height * 1.25)).min(cut.woven * 0.40);
    let radius = bend / FRAC_PI_2;
    let buried = (cut.width * 0.46).clamp(0.006, 0.014);
    let axis = |d: f32| {
        let (s, c) = (FRAC_PI_2 * (d / bend).min(1.)).sin_cos();
        let t = d / cut.length;
        let drape = smooth((d - bend * 0.40) / (cut.woven * 0.78));
        root.point + launch * (radius * s - buried)
            - Vec3::Y * (radius * (1. - c) + (d - bend).max(0.))
            + drape
                * Vec3::new(
                    p.sweep * 0.037 * t + side * width * 0.68,
                    0.,
                    0.035 + cut.width * 0.28 * (cut.phase + t * 3.).sin(),
                )
    };
    let frame = |d: f32| {
        let tangent = (axis(d + 0.0005) - axis((d - 0.0005).max(0.))).normalize_or(Vec3::NEG_Y);
        let x = gather::lateral(tangent);
        let roll = 0.24 * (cut.phase + 2. * d / cut.length).sin();
        let (s, c) = roll.sin_cos();
        let wide = c * x + s * tangent.cross(x);
        (wide, tangent.cross(wide))
    };

    // Reuse the carrier curve, frame and crossing profile for all three locks.
    // Extra rings at the pinch keep short bindings intact even on a loose plait.
    let rows = (cut.turns * 16.).ceil().clamp(20., 112.) as usize;
    let pinch = 1. - cut.width * 1.1 / cut.woven;
    let angle_at = |q: f32| {
        let u = ((q - pinch) / (1. - pinch)).max(0.);
        cut.angle(q - (1. - pinch) * 0.5 * u * u)
    };
    let offsets = |angle: f32| -> [Vec2; 3] {
        std::array::from_fn(|k| {
            let a = plait_course(angle + k as f32 * (TAU / 3.));
            Vec2::new(0.65 * a.x, 0.53 * a.z)
        })
    };
    let mut sections = Vec::with_capacity(rows + 13);
    sections.extend((0..=rows + 3).map(|i| {
        let q = if i <= rows {
            pinch * i as f32 / rows as f32
        } else {
            pinch + (1. - pinch) * (i - rows) as f32 / 3.
        };
        let d = cut.woven * q;
        let (wide, deep) = frame(d);
        let centre = axis(d);
        let scale = cut.radius(q);
        let span = cut.width * scale;
        let locks = offsets(angle_at(q)).map(|o| centre + span * (wide * o.x + deep * o.y));
        (locks, scale)
    }));

    // Keep the very same strands and UVs through the binding. The last
    // crossing straightens there. Free tips open into a small fan and stop
    // at staggered lengths, like the uneven ends of a real tied plait.
    let free = cut.length - cut.woven;
    let curl = cut.phase.sin() * free * (0.10 + 0.08 * groom.curl);
    let (wide, deep) = frame(cut.woven);
    let bind = cut.radius(1.);
    let ends = offsets(angle_at(1.));
    let fan = [0., TAU / 3., 2. * TAU / 3.].map(|a| (cut.phase + a).sin_cos());
    let longest = fan.iter().map(|(_, c)| *c).fold(-1., f32::max);
    sections.extend((1..=9).map(|i| {
        let t = i as f32 / 9.;
        let open = smooth(t / 0.60);
        let locks = std::array::from_fn(|k| {
            let (s, c) = fan[k];
            let d = cut.woven + free * t * (1. - (longest - c) * 0.12);
            let offset = (ends[k] * bind).lerp(Vec2::new(0.22 * c, 0.13 * s), open);
            axis(d) + wide * (offset.x * cut.width + curl * t * t) + deep * (offset.y * cut.width)
        });
        let scale = (bind + 0.20 * open) * (1. - 0.91 * smooth((t - 0.36) / 0.69));
        (locks, scale)
    }));
    for k in 0..3 {
        let samples = sections.iter().enumerate().map(|(i, (row, _))| {
            let next = sections[(i + 1).min(sections.len() - 1)].0[k];
            let prev = sections[i.saturating_sub(1)].0[k];
            (row[k], (next - prev).normalize_or(Vec3::NEG_Y))
        });
        sweep(
            g,
            samples,
            8,
            cut.width * Vec2::new(0.60, 0.44),
            |_, _| Vec3::X,
            |i, _| sections[i].1,
            k as f32 * 0.009,
        );
    }
}
