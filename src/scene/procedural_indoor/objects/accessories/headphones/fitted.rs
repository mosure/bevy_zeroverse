//! Cups pivot below the ends of the bow. The textile grille replaces the
//! inside cap and the two edges of the cushion seat on that exact face.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline;

#[derive(serde::Serialize)]
pub(super) struct Frame {
    split_rail: bool,
    divided_pad: bool,
    pad_start: f32,
    neck: f32,
    rear_fraction: f32,
}

pub(super) fn program(o: &IndoorObject) -> (HeadphoneProgram, Frame) {
    let mut p = stock(o);
    let mut r = stream(o.seed, u64::from_le_bytes(*b"EarSwvl1"));
    // In the flat pose the reserved vertical dimension limits shell depth,
    // not ear width. Both poses should still fit the same ears.
    let on_ear = r.random_bool(0.36);
    let height = if on_ear {
        r.random_range(0.058..0.082)
    } else {
        r.random_range(0.082..0.112)
    };
    let width = height
        * if on_ear {
            r.random_range(0.88..1.03)
        } else {
            r.random_range(0.71..0.91)
        };
    let depth = p.cup_size.x.clamp(0.024, 0.046);
    p.cup_size = Vec3::new(depth, height, width);
    p.padding = height * r.random_range(0.115..0.21);
    p.pad_opening = if on_ear {
        r.random_range(0.31..0.49)
    } else {
        r.random_range(0.53..0.70)
    };
    p.band_width = (p.band_width * r.random_range(0.95..1.35)).clamp(0.014, depth * 0.89);
    let stem = r.random_range(0.009..0.026);
    p.rise = (p.rise - stem - height * 0.28).max(p.span * 0.53);
    let frame = Frame {
        split_rail: r.random_bool(0.31),
        divided_pad: r.random_bool(0.38),
        pad_start: r.random_range(0.16..0.34),
        neck: height * 0.5 + stem,
        rear_fraction: r.random_range(0.60..0.87),
    };
    (p, frame)
}

impl Frame {
    pub(super) fn build(&self, a: &mut Assembly, l: &str, p: &HeadphoneProgram) {
        let w = p.band_width;
        let t = p.band_thickness;
        let bow = a.part(p.finish, l);
        if self.split_rail {
            for side in [-1., 1.] {
                band(bow, p, 0.0..PI, side * 0.37 * w, 0., 0.26 * w, t);
            }
        } else {
            band(bow, p, 0.0..PI, 0., 0., w, t);
        }
        let mut pad = |start, end| {
            band(
                a.part(p.cushion, l),
                p,
                start * PI..end * PI,
                0.,
                -0.87 * t,
                w * 0.94,
                t * 0.94,
            );
        };
        if self.divided_pad {
            pad(self.pad_start, 0.473);
            pad(0.527, 1. - self.pad_start);
        } else {
            pad(self.pad_start, 1. - self.pad_start);
        }

        let outline = housing_outline(p.roundness);
        let half = p.cup_size.yz() * 0.5;
        let h = p.cup_size.x * 0.5;
        let d = p.padding;
        let hole = p.pad_opening;
        let mut grille = Geometry::default();
        for (side, swivel) in [(-1., p.cup_turn[0]), (1., p.cup_turn[1])] {
            let end = Vec3::X * (side * p.span * 0.5);
            let center = end - Vec3::Y * self.neck;
            let joint = center + Vec3::Y * (half.x * 0.85);
            a.part(p.finish, l).tube(&[joint, end], 0.0034, 10);
            a.box_part(
                p.finish,
                l,
                end,
                Vec3::new(t + 0.005, 0.010, w + 0.002),
                0.0015,
            );

            // Local +Y points into the ear. Both swivel backs lie on the
            // support in flat storage, even for split bands and narrow cups.
            let tf = Transform::from_translation(center).with_rotation(
                Quat::from_rotation_y(side * swivel) * Quat::from_rotation_z(side * FRAC_PI_2),
            );
            a.part(p.finish, l).housing_sections(
                &[
                    (-h, half * self.rear_fraction),
                    (-0.56 * h, half * 0.94),
                    (0., half),
                    (h, half * 0.97),
                ],
                &outline,
                tf,
                true,
                Some(&mut grille),
                |_, _| true,
            );
            a.part(p.cushion, l).housing_sections(
                &[
                    (h, half * 0.97),
                    (h + d * 0.66, half),
                    (h + d, half * 0.91),
                    (h + d, half * (hole + 0.06)),
                    (h + d * 0.74, half * hole),
                    (h, half * hole),
                ],
                &outline,
                tf,
                false,
                None,
                |_, _| true,
            );
        }
        a.append_part(Surface::Fabric, l.to_owned(), grille);
    }
}
