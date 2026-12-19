//! Dimensioned shoe lasts and separate soles. Built once in Anny's rest frame,
//! then attached to each foot. Only a soft ankle cuff follows the shin.
use super::{HumanAssembly, HumanSurface};
use crate::scene::procedural_indoor::{geometry::Geometry, layout::stream};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, TAU};
mod construction;
mod flex;
mod knit;
use construction::Last;
pub use construction::ShoeConstruction;
pub(super) use knit::Cuffs;

pub(super) const MAT_KNITS_VERSION: u32 = 515;
pub(super) const SOLE_CLEARANCE_VERSION: u32 = 235;

/// The anatomical toe joint stops before the toe box. Reserve the full sole
/// on its actual support plane, including when a stool carries both feet.
pub(super) fn seated_soles(human: &super::IndoorHuman) -> [(Vec3, Vec3, f32); 2] {
    let scale = human.stature / 1.75;
    [15, 19].map(|i| {
        let support = human.exercise_support().map_or_else(
            || human.foot_support_height(),
            |v| v.sole_heights()[(i - 15) / 4],
        );
        let height = support + 0.043 * scale;
        let ankle = human.joints[i].with_y(height);
        // The back of a pitched last rises farther than the ankle centre.
        // Retain the nominal toe-box length as a conservative floor reserve.
        let heel_lift = if human
            .pose_program
            .as_ref()
            .is_some_and(|p| p.pan_posture.is_some())
        {
            (human.joints[i].y - 0.105) * 1.30
        } else {
            0.
        };
        let forward = (human.joints[i + 1] - human.joints[i])
            .with_y(0.)
            .normalize_or(Vec3::NEG_Z);
        (
            ankle - forward * (0.045 * scale) + Vec3::Y * heel_lift,
            ankle + forward * (0.223 * scale),
            0.090 * scale,
        )
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FootwearProgram {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub construction: Option<ShoeConstruction>,
    pub sole_height: f32,
    pub toe_room: f32,
    pub toe_roundness: f32,
    pub collar_raise: f32,
    pub heel_width: f32,
    pub vamp: f32,
    pub laces: u8,
    pub leather: f32,
    pub upper_color: [f32; 3],
    pub sole_color: [f32; 3],
}
impl Default for FootwearProgram {
    fn default() -> Self {
        Self {
            construction: None,
            sole_height: 0.015,
            toe_room: 0.008,
            toe_roundness: 3.1,
            collar_raise: 0.006,
            heel_width: 0.82,
            vamp: 0.45,
            laces: 5,
            leather: 0.7,
            upper_color: [0.08, 0.07, 0.06],
            sole_color: [0.10, 0.09, 0.08],
        }
    }
}
impl FootwearProgram {
    pub fn validate(&self) -> Result<(), String> {
        if self.is_grip_sock()
            && (self.construction.is_none() || self.laces != 0 || self.leather != 0.)
        {
            return Err(
                "a flexible knit sole requires a textile upper, shaped last and no laces".into(),
            );
        }
        for (value, lo, hi) in [
            (
                self.sole_height,
                if self.is_grip_sock() {
                    knit::MIN_SOLE
                } else {
                    0.008
                },
                0.04,
            ),
            (self.toe_room, 0.001, 0.025),
            (self.toe_roundness, 2., 5.),
            (self.collar_raise, 0., 0.08),
            (self.heel_width, 0.6, 1.),
            (self.vamp, 0., 1.),
            (self.leather, 0., 1.),
        ] {
            if !value.is_finite() || !(lo..=hi).contains(&value) {
                return Err("invalid shoe last or finish parameter".into());
            }
        }
        if self.laces > 8
            || self.construction.as_ref().is_some_and(|c| !c.valid())
            || self
                .upper_color
                .iter()
                .chain(&self.sole_color)
                .any(|v| !v.is_finite() || !(0.0..=1.).contains(v))
        {
            return Err("invalid shoe detail count or color".into());
        }
        Ok(())
    }
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x53484f454c415354);
        let leather: f32 = rng.random_range(0.0..1.0);
        let value: f32 = if rng.random_bool(0.78) {
            rng.random_range(0.025..0.32)
        } else {
            rng.random_range(0.52..0.85)
        };
        let warm = rng.random_range(0.0..0.30);
        let rubber: f32 = if leather < 0.45 && rng.random_bool(0.75) {
            rng.random_range(0.60..0.88)
        } else {
            rng.random_range(0.025..0.15)
        };
        let upper_color = [value, value * (1. - warm), value * (1. - warm * 1.5)];
        let sole_color = [rubber, rubber * 0.98, rubber * 0.95];
        Self {
            construction: Some(ShoeConstruction::sample(seed, upper_color, sole_color)),
            sole_height: rng.random_range(0.010..0.026),
            toe_room: rng.random_range(0.005..0.016),
            toe_roundness: rng.random_range(2.3..4.2),
            collar_raise: rng.random_range(0.0..0.050),
            heel_width: rng.random_range(0.72..0.95),
            vamp: rng.random_range(0.25..0.75),
            laces: if rng.random_bool(0.72) {
                rng.random_range(3..8)
            } else {
                0
            },
            leather,
            upper_color,
            sole_color,
        }
    }

    /// Dye an athletic textile upper, molded sole and cord on the existing last.
    pub(super) fn dye_trainers(&mut self, seed: u64) {
        let mut r = stream(seed, u64::from_le_bytes(*b"ShoeDyes"));
        let upper = match r.random_range(0..100) {
            0..32 => Vec3::new(0.20, 0.21, 0.23),
            32..56 => Vec3::new(0.83, 0.82, 0.79),
            _ => {
                let swatches = [
                    Vec3::new(0.16, 0.26, 0.42),
                    Vec3::new(0.31, 0.44, 0.39),
                    Vec3::new(0.49, 0.23, 0.27),
                    Vec3::new(0.38, 0.33, 0.53),
                    Vec3::new(0.61, 0.34, 0.21),
                ];
                swatches[r.random_range(0..swatches.len())]
            }
        } * r.random_range(0.65..1.12);
        let sole = match r.random_range(0..100) {
            0..55 => Vec3::new(0.87, 0.86, 0.83),
            55..84 => Vec3::new(0.21, 0.22, 0.23),
            _ => Vec3::new(0.68, 0.48, 0.29),
        } * r.random_range(0.70..1.12);
        self.upper_color = upper.to_array();
        self.sole_color = sole.to_array();
        if let Some(c) = &mut self.construction {
            let cord = match r.random_range(0..10) {
                0..5 => upper,
                5..8 => Vec3::splat(0.87),
                _ => Vec3::splat(0.16),
            };
            c.fastening_color = (cord * r.random_range(0.82..1.06)).to_array();
        }
    }
}

#[derive(Clone, Copy)]
struct Section {
    y: f32,
    centre: f32,
    radii: Vec2,
    heel: f32,
}
impl Section {
    fn point(self, angle: f32, roundness: f32) -> Vec3 {
        let power = 2. / roundness;
        let x = angle.cos().signum() * angle.cos().abs().powf(power);
        let z = angle.sin().signum() * angle.sin().abs().powf(power);
        let heel = 1. - (1. - self.heel) * angle.sin().max(0.);
        Vec3::new(
            x * self.radii.x * heel,
            self.y,
            self.centre + z * self.radii.y,
        )
    }
    fn lerp(self, next: Self, t: f32) -> Self {
        Self {
            y: self.y + (next.y - self.y) * t,
            centre: self.centre + (next.centre - self.centre) * t,
            radii: self.radii.lerp(next.radii, t),
            heel: self.heel + (next.heel - self.heel) * t,
        }
    }
}

/// Ankle and toe landmarks describe the pitch of an anatomical foot.
/// The undeformed last has a horizontal sole. Level its bearing surface
/// about the ankle so it can carry weight on a narrow rail under the arch.
/// Basing the contact on the lowest toe alone leaves the heel in the air.
pub(super) fn level_sole(transform: Mat4, ankle: Vec3) -> Mat4 {
    let normal = transform
        .z_axis
        .truncate()
        .cross(transform.x_axis.truncate())
        .normalize_or(Vec3::Y);
    let level = Quat::from_rotation_arc(normal, Vec3::Y);
    let mut aligned = Mat4::from_quat(level) * transform;
    let offset = transform.transform_point3(ankle) - aligned.transform_point3(ankle);
    aligned.w_axis += offset.extend(0.);
    aligned
}

/// The source points are foot/ankle vertices only, in the unscaled Anny frame.
pub(super) struct FootFrame {
    pub heel_pitch: f32,
    pub ankle: Vec3,
    pub toe: Vec3,
    pub posed_from_rest: Mat4,
    /// Height of this posed anatomical foot above the body's support plane.
    pub contact_height: f32,
    pub shoe_top: f32,
}

pub(super) fn append(
    program: &FootwearProgram,
    points: &[Vec3],
    frame: FootFrame,
    mesh: &mut HumanAssembly,
    cuffs: Option<&mut Cuffs>,
) {
    let FootFrame {
        heel_pitch,
        ankle,
        toe,
        posed_from_rest,
        contact_height,
        shoe_top,
    } = frame;
    let back = (ankle - toe).with_y(0.).normalize_or(Vec3::Z);
    let right = Vec3::Y.cross(back);
    let basis = Mat4::from_cols(
        right.extend(0.),
        Vec3::Y.extend(0.),
        back.extend(0.),
        ankle.extend(1.),
    );
    let inverse = basis.inverse();
    let local = || points.iter().map(|p| inverse.transform_point3(*p));
    let (lo, hi) = local().filter(|p| p.y <= shoe_top - ankle.y).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    );
    if !lo.is_finite() || !hi.is_finite() {
        return;
    }
    let knit = program.is_grip_sock();
    let width = lo.x.abs().max(hi.x.abs()) + if knit { 0.0015 } else { 0.005 };
    let front = lo.z - program.toe_room;
    let back = hi.z + if knit { 0.002 } else { 0.006 };
    let centre = (front + back) * 0.5;
    let radii = Vec2::new(width, (back - front) * 0.5);
    let sole_top = lo.y + program.sole_height;
    let collar_top = (shoe_top - ankle.y + program.collar_raise).max(sole_top + 0.075);
    let collar = local()
        .filter(|p| p.y > collar_top - 0.025)
        .fold(Vec2::new(width * 0.50, width * 0.55), |radius, p| {
            radius.max(Vec2::new(p.x.abs() + 0.004, p.z.abs() + 0.004))
        });
    let last = Last {
        construction: program.construction.as_ref(),
        medial: if ankle.x * right.x >= 0. { -1. } else { 1. },
        width,
        back,
        length: back - front,
    };
    let base = Section {
        y: sole_top,
        centre,
        radii,
        heel: program.heel_width,
    };
    let mut join = cuffs.and_then(|c| c.at(ankle));
    let (mut sole, mut upper, mut laces) = if knit {
        knit::build(
            program,
            &last,
            base,
            lo.y,
            collar_top,
            collar,
            join.as_deref_mut(),
        )
    } else {
        shoe(program, &last, base, lo.y, collar_top, collar)
    };
    let mut transform = posed_from_rest * basis;
    // Ground the measured outsole. A raised heel at a chair rolls through
    // the forefoot. A lifted foot in a moving gait retains its posed gap.
    let y = transform.row(1);
    let bottom = sole
        .positions
        .iter()
        .map(|p| y.dot(Vec3::from_array(*p).extend(1.)))
        .fold(f32::INFINITY, f32::min);
    let bottom = if heel_pitch > 0. {
        flex::Forefoot::fit(&last, heel_pitch, transform, sole_top, collar_top)
            .map_or(bottom, |flex| {
                flex.support(&mut sole, &mut upper, &mut laces, transform, bottom)
            })
    } else {
        bottom
    };
    transform.w_axis.y += contact_height - bottom;
    let normal = Mat3::from_mat4(transform).inverse().transpose();
    for g in [&mut upper, &mut sole, &mut laces] {
        for p in &mut g.positions {
            *p = transform.transform_point3(Vec3::from_array(*p)).to_array();
        }
        for n in &mut g.normals {
            *n = (normal * Vec3::from_array(*n))
                .normalize_or(Vec3::Y)
                .to_array();
        }
    }
    mesh.part(HumanSurface::Shoes).append(upper);
    mesh.part(HumanSurface::Sole).append(sole);
    mesh.part(HumanSurface::ShoeDetail).append(laces);
    if let Some(cuff) = join {
        cuff.connect(mesh, inverse, transform);
    }
}

fn shoe(
    program: &FootwearProgram,
    last: &Last,
    base: Section,
    bottom: f32,
    collar_top: f32,
    collar: Vec2,
) -> (Geometry, Geometry, Geometry) {
    let Section {
        y: sole_top,
        centre,
        radii,
        ..
    } = base;
    let height = collar_top - sole_top;
    let profiles = [
        base,
        Section {
            y: sole_top + height * 0.24,
            centre,
            radii: radii * Vec2::new(0.99, 0.99),
            heel: program.heel_width,
        },
        Section {
            y: sole_top + height * (0.43 + program.vamp * 0.14),
            centre: centre * 0.75,
            radii: radii * Vec2::new(0.97, 0.77),
            heel: program.heel_width,
        },
        Section {
            y: sole_top + height * 0.80,
            centre: centre * 0.20,
            radii: radii.lerp(collar, 0.70),
            heel: 0.70 + program.heel_width * 0.30,
        },
        Section {
            y: collar_top,
            centre: 0.,
            radii: collar,
            heel: 1.,
        },
        Section {
            y: collar_top,
            centre: 0.,
            radii: collar - Vec2::splat(0.003),
            heel: 1.,
        },
        Section {
            y: collar_top - 0.018,
            centre: 0.,
            radii: collar - Vec2::splat(0.003),
            heel: 1.,
        },
    ];
    let sole_profile = [
        Section {
            y: bottom,
            centre,
            radii: radii * 0.94,
            heel: program.heel_width,
        },
        Section {
            y: bottom + 0.0025,
            centre,
            radii: radii * 1.014,
            heel: program.heel_width,
        },
        Section {
            y: sole_top - 0.002,
            centre,
            radii: radii * 1.014,
            heel: program.heel_width,
        },
        profiles[0],
    ];
    let modern = program.construction.is_some();
    let mut sole = loft(&sole_profile, program.toe_roundness, 1, last, false);
    for (section, top) in [(sole_profile[0], false), (sole_profile[3], true)] {
        if modern {
            last.cap(&mut sole, section, program.toe_roundness, top);
        } else {
            cap(&mut sole, section, program.toe_roundness, top);
        }
    }
    let upper = loft(
        &profiles,
        program.toe_roundness,
        if modern { 2 } else { 3 },
        last,
        true,
    );
    let mut laces = Geometry::default();
    if modern {
        last.fastenings(&profiles, program.toe_roundness, program.laces, &mut laces);
    } else {
        for row in 0..program.laces {
            let t = (row as f32 + 1.) / (program.laces as f32 + 1.);
            let at = t * 1.7;
            let section = if at < 1. {
                profiles[2].lerp(profiles[3], at)
            } else {
                profiles[3].lerp(profiles[4], at - 1.)
            };
            let points: Vec<_> = (0..=8)
                .map(|step| {
                    let angle = -FRAC_PI_2 + (step as f32 / 8. - 0.5) * 0.85;
                    section.point(angle, program.toe_roundness)
                        + Vec3::new(angle.cos(), 0.2, angle.sin()) * 0.0018
                })
                .collect();
            laces.tube(&points, 0.0012, 6);
        }
    }
    (sole, upper, laces)
}

const SIDES: usize = 40;
fn loft(
    profiles: &[Section],
    roundness: f32,
    subdivisions: usize,
    last: &Last,
    upper: bool,
) -> Geometry {
    let mut g = Geometry::default();
    let metric = last.construction.is_some();
    let mut previous = [Vec3::ZERO; SIDES + 1];
    let mut v = [0.; SIDES + 1];
    let angles: [_; SIDES + 1] = std::array::from_fn(|i| (i % SIDES) as f32 * TAU / SIDES as f32);
    // The circumferential powers are identical for every row of this last.
    let ring = angles.map(|a| {
        let (sin, cos) = a.sin_cos();
        let power = 2. / roundness;
        (
            cos.signum() * cos.abs().powf(power),
            sin.signum() * sin.abs().powf(power),
            sin.max(0.),
        )
    });
    for (band, pair) in profiles.windows(2).enumerate() {
        let base = g.positions.len() as u32;
        let first_index = g.indices.len();
        for row in 0..=subdivisions {
            // A single step must copy both rings exactly. a + (b - a)
            // can round away from b and open the adjoining dye boundary.
            let section = if subdivisions == 1 && upper {
                pair[row]
            } else {
                pair[0].lerp(pair[1], row as f32 / subdivisions as f32)
            };
            let mut u = 0.;
            let mut preceding = Vec3::ZERO;
            for side in 0..=SIDES {
                let (x, z, heel) = ring[side];
                let p = last.shape(Vec3::new(
                    x * section.radii.x * (1. - (1. - section.heel) * heel),
                    section.y,
                    section.centre + z * section.radii.y,
                ));
                g.positions.push(p.to_array());
                g.normals.push([0.; 3]);
                if metric {
                    if side != 0 {
                        u += p.distance(preceding);
                    }
                    if band != 0 || row != 0 {
                        v[side] += p.distance(previous[side]);
                    }
                    g.uvs.push([u, v[side]]);
                    preceding = p;
                    previous[side] = p;
                } else {
                    g.uvs.push([angles[side] * section.radii.x, section.y]);
                }
            }
        }
        for row in 0..subdivisions {
            for side in 0..SIDES {
                let a = base + (row * (SIDES + 1) + side) as u32;
                let b = a + (SIDES + 1) as u32;
                g.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        // Each construction crease has its own averaged shading field.
        for ids in g.indices[first_index..].as_chunks::<3>().0 {
            let [a, b, c] = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
            let n = (b - a).cross(c - a);
            for &i in ids {
                g.normals[i as usize] = (Vec3::from_array(g.normals[i as usize]) + n).to_array();
            }
        }
        for row in 0..=subdivisions {
            let first = base as usize + row * (SIDES + 1);
            let n = Vec3::from_array(g.normals[first]) + Vec3::from_array(g.normals[first + SIDES]);
            g.normals[first] = n.to_array();
            g.normals[first + SIDES] = n.to_array();
        }
        if metric && upper && (1..=3).contains(&band) {
            for side in 0..=SIDES {
                let current = base as usize + side;
                let before = current - (SIDES + 1);
                let n = (Vec3::from_array(g.normals[before])
                    + Vec3::from_array(g.normals[current]))
                .to_array();
                g.normals[before] = n;
                g.normals[current] = n;
            }
        }
    }
    for n in &mut g.normals {
        *n = Vec3::from_array(*n).normalize_or(Vec3::Y).to_array();
    }
    g
}
fn cap(g: &mut Geometry, section: Section, roundness: f32, top: bool) {
    let base = g.positions.len() as u32;
    g.positions.push([0., section.y, section.centre]);
    g.normals
        .push((if top { Vec3::Y } else { Vec3::NEG_Y }).to_array());
    g.uvs.push([0., 0.]);
    for i in 0..SIDES {
        let p = section.point(i as f32 * TAU / SIDES as f32, roundness);
        g.positions.push(p.to_array());
        g.normals.push(g.normals[base as usize]);
        g.uvs.push([p.x, p.z]);
    }
    for i in 0..SIDES as u32 {
        let a = base + 1 + i;
        let b = base + 1 + (i + 1) % SIDES as u32;
        g.indices
            .extend(if top { [base, b, a] } else { [base, a, b] });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn textile_trainer_dyes_replay_and_vary_independently_of_the_last() {
        let mut mix = [[0; 3]; 3];
        for seed in 0..2048 {
            let base = FootwearProgram::sample(seed);
            let mut shoe = base.clone();
            shoe.dye_trainers(seed);
            shoe.validate().unwrap();
            let mut replay = shoe.clone();
            replay.dye_trainers(seed);
            assert_eq!(replay, shoe);
            let upper = Vec3::from_array(shoe.upper_color);
            let sole = Vec3::from_array(shoe.sole_color);
            let upper_group = if upper.max_element() - upper.min_element() > 0.08 {
                2 // coloured textile
            } else {
                usize::from(upper.min_element() > 0.5)
            };
            let sole_group = if sole.x - sole.z > 0.15 {
                2 // gum rubber
            } else {
                usize::from(sole.min_element() > 0.5)
            };
            mix[upper_group][sole_group] += 1;
            shoe.upper_color = base.upper_color;
            shoe.sole_color = base.sole_color;
            shoe.construction.as_mut().unwrap().fastening_color =
                base.construction.as_ref().unwrap().fastening_color;
            assert_eq!(shoe, base);
        }
        println!("trainer dark, light and coloured uppers by dark, light and gum soles: {mix:?}");
        assert!(mix.iter().flatten().all(|&n| n > 35));
    }
    #[test]
    fn toe_boxes_are_handed_and_grain_continues_across_the_uv_wrap() {
        let p = FootwearProgram::sample(17);
        let left = Last {
            construction: p.construction.as_ref(),
            medial: 1.,
            width: 0.05,
            back: 0.055,
            length: 0.25,
        };
        let right = Last {
            medial: -1.,
            ..left
        };
        let toe = Vec3::new(0., 0., -0.195);
        assert!(left.shape(toe).x > 0.002 && left.shape(toe).y > 0.001);
        for q in [
            toe,
            Vec3::new(0.048, 0., -0.045),
            Vec3::new(0.02, 0.02, 0.055),
        ] {
            let mirror = Vec3::new(-1., 1., 1.);
            assert!(left.shape(q).distance(mirror * right.shape(q * mirror)) < 1e-6);
        }
        assert_eq!(left.shape(Vec3::Z * 0.055).y, 0.);
        let a = Section {
            y: 0.003,
            centre: -0.06,
            radii: Vec2::new(0.05, 0.12),
            heel: 0.78,
        };
        let b = Section {
            y: 0.022,
            radii: a.radii * 0.99,
            ..a
        };
        let g = loft(&[a, b], 3.1, 1, &left, true);
        for row in 0..2 {
            let start = row * (SIDES + 1);
            assert_eq!(g.positions[start], g.positions[start + SIDES]);
            for uv in g.uvs[start..=start + SIDES].windows(2) {
                assert!(uv[1][0] > uv[0][0]);
            }
            assert!(g.uvs[start + SIDES][0] > 0.5);
        }
    }
    #[test]
    fn shoe_programs_replay_and_solids_have_outward_finite_triangles() {
        let points = [Vec3::new(-0.045, 0., -0.18), Vec3::new(0.045, 0.09, 0.04)];
        for seed in 0..64 {
            let p = FootwearProgram::sample(seed);
            assert_eq!(p, FootwearProgram::sample(seed));
            assert!(p.validate().is_ok());
            let mut mesh = HumanAssembly::default();
            let height = if seed % 2 == 0 { 0. } else { 0.084 };
            let pitch = (seed as f32 / 63. - 0.5) * 0.72;
            append(
                &p,
                &points,
                FootFrame {
                    heel_pitch: 0.,
                    ankle: Vec3::new(0., 0.09, 0.),
                    toe: Vec3::new(0., 0.015, -0.14),
                    posed_from_rest: Mat4::from_rotation_x(pitch),
                    contact_height: height,
                    shoe_top: 0.105,
                },
                &mut mesh,
                None,
            );
            let sole = &mesh.parts[&HumanSurface::Sole];
            let bottom = sole
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min);
            assert!((bottom - height).abs() < 1e-6, "{bottom} != {height}");
            for (surface, g) in &mesh.parts {
                for ids in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
                    let n = (b - a).cross(c - a);
                    assert!(
                        n.is_finite() && n.length_squared() > 1e-16,
                        "collapsed {surface:?}"
                    );
                    for &i in ids {
                        assert!(
                            n.dot(Vec3::from_array(g.normals[i as usize])) >= -1e-10,
                            "inverted {surface:?}"
                        );
                    }
                }
                assert!(g.indices.len() / 3 < 4000, "unbounded shoe complexity");
            }
        }
    }
    #[test]
    fn malformed_shoe_programs_are_rejected_before_geometry() {
        let mut p = FootwearProgram {
            toe_roundness: f32::NAN,
            ..Default::default()
        };
        assert!(p.validate().is_err());
        p = FootwearProgram {
            laces: 200,
            ..Default::default()
        };
        assert!(p.validate().is_err());
    }
}
