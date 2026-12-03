//! Combed sections on the scalp of a tied style, fitted to its gather locations.
use super::{cut::Part, HairStyle, HairTie, TieCombing};
use bevy::prelude::*;

/// Fractions of the fitted head extent. Both the comb field and the bundle
/// root search use this target; the final root is snapped to the actual scalp.
pub(super) fn target(style: HairStyle, height: f32, tie: Option<HairTie>, side: f32) -> Vec3 {
    let height = if style == HairStyle::HighPonytail {
        tie.map_or(0.76, |_| 0.635 + 0.30 * height)
    } else {
        height
    };
    let x = tie.map_or(side * 0.30, |t| {
        if side == 0. {
            t.offset
        } else {
            t.offset.clamp(-0.025, 0.025) + side * t.twin_half_span
        }
    });
    Vec3::new(
        x,
        height + tie.map_or(0., |t| side * t.twin_rise) - 0.5,
        0.5,
    )
}

/// A chart with its pole below the chin. A polar coordinate in this chart
/// converges only at the gather itself, including when seen from the front.
fn scalp_chart(p: Vec3) -> Vec2 {
    let d = p.normalize_or(Vec3::Y);
    d.xz() / (1. + d.y).max(0.20)
}

pub(super) struct CombedCrown {
    guides: [Vec2; 2],
    twin: bool,
    relief: TieCombing,
    sweep: f32,
}

impl CombedCrown {
    pub(super) fn new(style: HairStyle, tie: HairTie, height: f32, sweep: f32) -> Option<Self> {
        let relief = tie.combing.filter(|_| style.tied())?;
        let twin = style == HairStyle::TwinBraids;
        Some(Self {
            guides: [-1., 1.]
                .map(|s| scalp_chart(target(style, height, Some(tie), if twin { s } else { 0. }))),
            twin,
            relief,
            sweep,
        })
    }

    pub(super) fn sample(&self, local: Vec3, half_width: f32, part: Option<Part>) -> (Vec2, f32) {
        let p = scalp_chart(local);
        let signed = part.map_or(local.x, |cut| cut.coordinates(local, 1.).x);
        let mut d = p - self.guides[usize::from(signed >= 0.)];
        // Mirror the two banks. The small blend at the division keeps the
        // metric chart continuous even for unevenly placed twin gathers.
        if self.twin {
            let blend = super::cut::smooth(0.5 + signed / 0.18);
            let left = p - self.guides[0];
            let right = p - self.guides[1];
            d = Vec2::new(-left.x, left.y).lerp(right, blend);
        }
        let radius = d.length();
        let angle = d.x.atan2(-d.y);
        let bend = self.sweep * 0.18 * (1. - (-radius).exp());
        let heading = angle + bend + 0.064 * (3. * angle + 1.6 * radius).sin();
        let phase = heading * f32::from(self.relief.sections);
        let locks = (0.5 + 0.5 * phase.cos()).powi(2);
        // Narrow sections disappear into the tie. Limit their surface slope
        // in metric head space as the chart compresses behind the crown.
        let pitch_m = std::f32::consts::TAU * 2. * half_width * radius
            / ((1. + p.length_squared()) * f32::from(self.relief.sections));
        let relief = self.relief.relief_m.min(0.095 * pitch_m)
            * locks
            * super::cut::smooth((pitch_m - 0.006) / 0.014);
        (
            Vec2::new(heading * half_width, 2. * half_width * radius.atan()),
            relief,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{
        hair::groom::Groom, sample_person, HumanPoseKind,
    };

    #[test]
    fn crown_fibres_converge_on_the_gather_and_split_at_the_twin_part() {
        let size = Vec3::new(0.164, 0.231, 0.191);
        let mut parted_single = 0;
        let mut single = 0;
        let mut sections = std::collections::BTreeSet::new();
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
            for style in [
                HairStyle::Bun,
                HairStyle::Braid,
                HairStyle::Ponytail,
                HairStyle::HighPonytail,
                HairStyle::TwinBraids,
            ] {
                h.hairstyle = style as u8;
                let program = &mut h.appearance.as_mut().unwrap().hair_program;
                program.fit_style(seed, style);
                let tie = program.tie.unwrap();
                let c = tie.combing.unwrap();
                sections.insert(c.sections);
                let mut old = program.clone();
                old.tie.as_mut().unwrap().combing = None;
                let decoded: super::super::HairProgram =
                    serde_json::from_str(&serde_json::to_string(&old).unwrap()).unwrap();
                assert!(decoded.tie.unwrap().combing.is_none());
                assert!(program.validate().is_ok());
                let groom = Groom::new(&h, -size * 0.5, size * 0.5);
                let dir =
                    |s: f32| target(style, groom.program.tie_height, Some(tie), s).normalize();
                if style == HairStyle::TwinBraids {
                    let bank = groom.part_coordinates(Vec3::Y * size.y * 0.5);
                    assert!(bank.y > 0.0005);
                    assert!(groom.parting.unwrap().start_x.abs() < 0.14);
                } else {
                    single += 1;
                    parted_single += usize::from(groom.parting.is_some());
                }
                for side in if style == HairStyle::TwinBraids {
                    [-1., 1.]
                } else {
                    [0., 0.]
                } {
                    let root = dir(side);
                    let front = Vec3::new(side * 0.72, 0.66, -0.51).normalize();
                    let mut last = f32::INFINITY;
                    for k in 0..=12 {
                        let p = front.lerp(root, k as f32 / 12.).normalize() * size * 0.5;
                        let (height, _, uv) = groom.sample(p);
                        assert!(uv.is_finite() && height.is_finite());
                        assert!(
                            uv.y <= last + 0.002,
                            "gather {style:?} {seed} {side} {k}: {uv:?} last {last}"
                        );
                        last = uv.y;
                    }
                    assert!(last < 0.001, "did not reach gather {last}");
                }
            }
        }
        println!("640 gathered styles, {parted_single}/{single} single ties parted, 128/128 twin parts, {} sampled section counts",sections.len());
        assert!(sections.len() >= 14 && (100..245).contains(&parted_single));
    }
}
