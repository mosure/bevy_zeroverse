//! A thin, grippy mat sole with a shaped, close-fitting knit upper. The two
//! pieces share a boundary. The cuff and patches replace faces in the upper
//! so the coloured yarn follows the same normals and motion as the fabric.
mod cuff;
use super::{loft, FootwearProgram, Geometry, Last, Section, SIDES};
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
pub(in super::super) use cuff::Cuffs;
use rand::Rng;

pub(super) const MIN_SOLE: f32 = 0.002;

impl FootwearProgram {
    /// The flexible construction occupies a separate physical range. All
    /// previously valid soles (8–40 mm) retain their exact old geometry.
    pub fn is_grip_sock(&self) -> bool {
        (MIN_SOLE..=0.006).contains(&self.sole_height)
    }

    /// Some classes favour trainers, others almost exclusively use soft
    /// footwear. Participants still choose their own style and colours.
    pub(in super::super) fn for_mat(&mut self, room: u64, seed: u64) {
        let mut class = stream(room, u64::from_le_bytes(*b"MatClass"));
        let preference = 0.97 - 0.90 * class.random::<f64>().powi(2);
        let mut r = stream(seed, u64::from_le_bytes(*b"MatKnits"));
        let Some(last) = &mut self.construction else {
            return;
        };
        if !r.random_bool(preference) {
            return;
        }
        self.leather = 0.;
        self.laces = 0;
        self.sole_height = r.random_range(0.0024..0.0052);
        self.toe_room = r.random_range(0.0014..0.0048);
        self.toe_roundness = r.random_range(2.10..2.94);
        self.heel_width = r.random_range(0.67..0.89);
        self.collar_raise = if r.random_bool(0.56) {
            r.random_range(0.001..0.017)
        } else {
            r.random_range(0.018..0.047)
        };
        self.vamp = r.random_range(0.17..0.83);
        last.toe_spring = r.random_range(0.0008..0.0055);
        last.instep_scoop = r.random_range(0.12..0.24);
        last.toe_bias = r.random_range(0.08..0.22);
        last.apron = r.random_bool(0.46);

        // Use the original sportswear dye as one option, with heathered
        // neutrals more common here than the high-contrast rubber of runners.
        let yarn = match r.random_range(0..10) {
            0..=2 => Vec3::new(0.12, 0.13, 0.15),
            3..=4 => Vec3::new(0.75, 0.72, 0.66),
            _ => Vec3::from_array(self.upper_color),
        } * r.random_range(0.65..1.0);
        let trim = match r.random_range(0..10) {
            0..=3 => yarn * r.random_range(0.46..0.83),
            4..=6 => Vec3::new(0.86, 0.84, 0.80),
            _ => Vec3::from_array(self.upper_color).lerp(Vec3::new(0.43, 0.22, 0.29), r.random()),
        };
        self.upper_color = yarn.to_array();
        self.sole_color = (yarn * r.random_range(0.44..0.84)).to_array();
        last.fastening_color = trim.to_array();
    }
}

pub(super) fn build(
    program: &FootwearProgram,
    last: &Last,
    base: Section,
    bottom: f32,
    collar_top: f32,
    collar: Vec2,
    join: Option<&mut cuff::Cuff>,
) -> (Geometry, Geometry, Geometry) {
    let contact = Section {
        y: bottom,
        radii: base.radii * 0.965,
        ..base
    };
    let mut sole = loft(&[contact, base], program.toe_roundness, 1, last, false);
    last.cap(&mut sole, contact, program.toe_roundness, false);

    // The ankle is the local origin. Lengthening the ribbed part must not
    // inflate the toe box or lift the instep along with it.
    let height = (collar_top - program.collar_raise - base.y).max(0.055);
    // Fit the heel pocket from the last itself. A symmetric circle using
    // the furthest point on the front of the shin can extend far behind
    // the heel. Keep the back edge continuous and carry the extra depth
    // on the instep side instead.
    let rear = |rise: f32| last.back - height * rise * (0.011 + 0.154 * rise);
    let foot = |rise: f32, scale: Vec2, heel: f32| Section {
        y: base.y + height * rise,
        centre: rear(rise) - base.radii.y * scale.y,
        radii: base.radii * scale,
        heel,
    };
    let ankle = |y, extra| Section {
        y,
        centre: 0.,
        radii: collar + Vec2::splat(extra),
        heel: 1.,
    };
    let high = rear(0.611).max(0.021);
    let instep = (last.length * 0.248 + program.vamp * 0.006).max(high);
    let band = Section {
        y: base.y + height * 0.611,
        centre: (high - instep) * 0.5,
        radii: Vec2::new(
            collar.x.clamp(0.63 * last.width, 0.77 * last.width),
            (high + instep) * 0.5,
        ),
        heel: 1.,
    };
    let stripe = (0.011 + program.collar_raise * 0.32).min(0.024);
    let cuff = collar_top - stripe;
    let rings = [
        base,
        foot(0.135, Vec2::new(1.0, 1.0), base.heel),
        foot(0.26, Vec2::new(0.98, 0.965), base.heel),
        foot(0.36 + 0.08 * program.vamp, Vec2::new(0.89, 0.74), base.heel),
        // The vamp ends below the flexion crease. In a deep squat
        // the front of the moving cuff can drop almost two centimetres.
        foot(0.524, Vec2::new(0.81, 0.54), 0.91),
        Section {
            y: band.y.min(cuff - 0.004),
            ..band
        },
        ankle(cuff, 0.),
        ankle(cuff + stripe * 0.26, 0.0012),
        ankle(collar_top - 0.002, 0.0012),
        ankle(collar_top, 0.),
        ankle(collar_top - 0.0015, -0.004),
        ankle(collar_top - 0.009, -0.007),
    ];
    let profiles = if join.is_some() {
        &rings[..6]
    } else {
        &rings[..]
    };
    let knit = loft(profiles, program.toe_roundness, 1, last, true);
    if let Some(cuff) = join {
        let n = knit.positions.len();
        cuff.bottom
            .extend_from_slice(&knit.positions[n - SIDES - 1..n]);
    }
    let (upper, trim) = yarns(knit, last.construction.is_some_and(|c| c.apron));
    (sole, upper, trim)
}

// Loft emits one strip of SIDES quads per pair of rings. Three rows form a
// curved toe panel and five rows form the heel pocket. Circumference UVs
// wind the weave around the shrinking rings on the instep. Instead, cut
// each panel in foot space, with the knit running along the top of the foot
// and up the sides. Dropping the dominant normal axis keeps at least
// 1/sqrt(3) of the surface area, even at the heel and the ankle crease.
fn yarns(knit: Geometry, patches: bool) -> (Geometry, Geometry) {
    let mut parts = [Geometry::default(), Geometry::default()];
    let mut remap = vec![None; knit.positions.len()];
    for (quad, indices) in knit.indices.as_chunks::<6>().0.iter().enumerate() {
        let (row, col) = (quad / SIDES, quad % SIDES);
        let toe = col
            .abs_diff(SIDES * 3 / 4)
            .min((col + 1).abs_diff(SIDES * 3 / 4));
        let heel = col.abs_diff(SIDES / 4).min((col + 1).abs_diff(SIDES / 4));
        let contrast = row >= 7 || (patches && ((row < 3 && toe < 4) || (row < 5 && heel < 4)));
        let part = &mut parts[usize::from(contrast)];
        for triangle in indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| Vec3::from_array(knit.positions[i as usize]));
            let axis = (b - a).cross(c - a).abs().max_position() as u8;
            let panel = (contrast, axis);
            for &index in triangle {
                let src = index as usize;
                if let Some((_, dst)) = remap[src].filter(|(old, _)| *old == panel) {
                    part.indices.push(dst);
                    continue;
                }
                let dst = part.positions.len() as u32;
                remap[src] = Some((panel, dst));
                let [x, y, z] = knit.positions[src];
                part.positions.push([x, y, z]);
                part.normals.push(knit.normals[src]);
                part.uvs.push(match axis {
                    0 => [z, y],
                    1 => [x, -z],
                    _ => [x, y],
                });
                part.indices.push(dst);
            }
        }
    }
    let [upper, trim] = parts;
    (upper, trim)
}

#[cfg(test)]
mod tests;
