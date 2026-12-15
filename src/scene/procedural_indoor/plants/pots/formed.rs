//! Section of an installed, filled planter. A separate drip tray touches
//! the vessel along a closed loop. Nothing can see the two contact disks.
use super::*;
use std::sync::OnceLock;
mod tray;

// Only ordinary factory outlines are shared. Flutes depend on the product
// and are built locally. No cache key contains a seed or dimension.
fn plain_outline(sides: u32) -> &'static RevolvedOutline {
    static STOCK: [OnceLock<RevolvedOutline>; 41] = [const { OnceLock::new() }; 41];
    STOCK[sides as usize].get_or_init(|| {
        if sides < 16 {
            RevolvedOutline::polygon(sides)
        } else {
            RevolvedOutline::round(sides, 0., 0)
        }
    })
}

/// Construction below the shoulder. Upper dimensions, soil and rooting radius
/// are independent of these choices so the same plant fits every section.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) enum Body {
    Straight,
    Swell,
    Waisted,
    Stepped,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) enum Rim {
    Plain,
    Rolled,
    Collar,
}

#[derive(serde::Serialize)]
pub(crate) struct Tray {
    pub independent_round: bool,
    pub radius_m: f32,
    pub seat_m: f32,
    pub height_m: f32,
    pub inner_radius_m: f32,
    base_radius_m: f32,
    rail_m: f32,
}

/// All radii are measured at the stock outline before the inward cuts
/// of the flutes. The fluted and polygonal versions share the seat exactly.
#[derive(serde::Serialize)]
pub(crate) struct Vessel {
    pub body: Body,
    pub rim: Rim,
    pub tray: Option<Tray>,
    pub relief: f32,
    pub contact_radius_m: f32,
    pub foot_radius_m: f32,
    heel_radius_m: f32,
    waist_radius_m: f32,
    heel_height_m: f32,
    turn_height_m: f32,
    radius: f32,
    height: f32,
}

impl Vessel {
    pub(crate) fn fit(seed: u64, p: &PotProfile, taper: f32, radius: f32, height: f32) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"PotWheel"));
        let body = match rng.random_range(0..10) {
            0..=3 => Body::Straight,
            4..=6 => Body::Swell,
            7..=8 => Body::Waisted,
            _ => Body::Stepped,
        };
        let rim = match rng.random_range(0..3) {
            0 => Rim::Plain,
            1 => Rim::Rolled,
            _ => Rim::Collar,
        };
        let relief = if p.sides >= 16 && rng.random_bool(0.61) {
            p.flute_depth
        } else {
            0.
        };
        let belly = radius * p.belly;
        let limit = radius * p.outer_radius_factor();
        let heel_radius_m = (radius * taper).min(limit);
        let foot_radius_m = heel_radius_m - radius * p.base_rounding;
        let turn: f32 = rng.random_range(0.28..0.72);
        let waist_radius_m = match body {
            Body::Swell => (belly.max(heel_radius_m) * rng.random_range(1.01..1.16)).min(limit),
            Body::Waisted => belly.min(heel_radius_m) * rng.random_range(0.72..0.93),
            Body::Stepped => heel_radius_m.min(belly * rng.random_range(0.72..0.90)),
            Body::Straight => heel_radius_m,
        };
        let tray = p.saucer.then(|| {
            let seat_m = height * p.pedestal_fraction;
            // Fit a little clearance around the widest point *at the seat*.
            // The wall cannot flare past the heel until above the tray rim.
            let radius_m = (heel_radius_m + radius * rng.random_range(0.10..0.36))
                .min(radius * p.saucer_radius);
            let margin = radius_m - heel_radius_m;
            let rail_m = (radius * rng.random_range(0.024..0.069)).min(margin * 0.40);
            Tray {
                radius_m,
                seat_m,
                height_m: seat_m + height * rng.random_range(0.028..0.079),
                inner_radius_m: radius_m - rail_m - margin * rng.random_range(0.08..0.31),
                base_radius_m: radius_m - margin * rng.random_range(0.10..0.78),
                rail_m,
                independent_round: (p.sides < 16 || relief > 0.) && rng.random_bool(0.38),
            }
        });
        let heel_height_m = tray
            .as_ref()
            .map_or(height * 0.105, |t| t.height_m + height * 0.026);
        let rise = height * p.shoulder_height_fraction - heel_height_m;
        // Sample the bend relative to the straight taper. On a very low bowl
        // a tall foot can leave only millimetres for the bulge to turn back.
        // Gradually flatten that bend instead of forming a horizontal flange.
        let waist_radius_m = if matches!(body, Body::Swell | Body::Waisted) {
            let linear = heel_radius_m + (belly - heel_radius_m) * turn;
            let offset = waist_radius_m - linear;
            let span = rise * turn.min(1. - turn);
            linear + offset * span / span.hypot(offset)
        } else {
            waist_radius_m
        };
        Self {
            body,
            rim,
            contact_radius_m: tray.as_ref().map_or(foot_radius_m, |t| t.base_radius_m),
            tray,
            relief,
            foot_radius_m,
            heel_radius_m,
            waist_radius_m,
            heel_height_m,
            turn_height_m: heel_height_m + rise * turn,
            radius,
            height,
        }
    }

    pub(in crate::scene::procedural_indoor::plants) fn build(
        &self,
        a: &mut Assembly,
        finish: Surface,
        pot: &PotProfile,
        soil_label: &str,
    ) -> Fill {
        let (r, h) = (self.radius, self.height);
        let fill = Fill::new(r, h, pot);
        let fluted;
        let outline = if self.relief > 0. {
            fluted = RevolvedOutline::round(pot.sides, self.relief, pot.flute_count);
            &fluted
        } else {
            plain_outline(pot.sides)
        };
        let shell = a.part(finish, "other_prop");
        let (mut section, mut len) = ([(0., 0.); 17], 0);
        let mut add = |knots: &[(f32, f32)]| {
            section[len..len + knots.len()].copy_from_slice(knots);
            len += knots.len();
        };
        if let Some(t) = &self.tray {
            if !t.independent_round {
                add(&t.outer_section());
            }
            add(&[(self.foot_radius_m, t.seat_m)]);
        } else {
            add(&[(0., 0.), (self.foot_radius_m, 0.)]);
        }
        let heel = self.heel_radius_m;
        let low = self.heel_height_m;
        let shoulder = h * pot.shoulder_height_fraction;
        let turn = self.turn_height_m;
        let belly = r * pot.belly;
        let waist = self.waist_radius_m;
        add(&[(heel, low)]);
        let joints = match self.body {
            Body::Straight => ProfileJoints::Creased,
            Body::Swell | Body::Waisted => {
                // Ease towards the waist on both sides. The extra rings stay
                // inside the original extrema. Smooth along the section only,
                // retaining the hard edges of polygonal stock and planar rims.
                add(&[
                    (heel + 0.75 * (waist - heel), (low + turn) * 0.5),
                    (waist, turn),
                    (belly + 0.75 * (waist - belly), (turn + shoulder) * 0.5),
                ]);
                ProfileJoints::Smooth
            }
            Body::Stepped => {
                add(&[(waist, turn), (belly, turn)]);
                ProfileJoints::Creased
            }
        };
        let under = h * (1. - pot.lip_height_fraction);
        let neck = r * pot.neck;
        let mouth = r * (pot.neck - pot.wall_fraction);
        add(&[(belly, shoulder), (neck, under)]);
        match self.rim {
            Rim::Plain => {}
            Rim::Rolled => add(&[(neck + 0.025 * r, (h + under) * 0.5)]),
            Rim::Collar => add(&[(neck + 0.025 * r, under), (neck + 0.025 * r, h)]),
        }
        if !matches!(self.rim, Rim::Collar) {
            add(&[(neck, h)]);
        }
        // The upper part of the wall retains the original section. Its lower
        // edge is the exact perimeter of the soil, without an embedded skirt.
        let joint = (fill.mouth_radius, fill.level);
        add(&[(mouth, h), (mouth, under), joint]);
        if let Some(tray) = self.tray.as_ref().filter(|t| t.independent_round) {
            tray.round_dish(shell, outline, pot.sides, self.foot_radius_m, len - 1);
        } else if joints == ProfileJoints::Smooth {
            // Each internal join can share a ring. Reserve the upper bound
            // even when the rim is sharp enough to split every normal.
            shell.reserve_mesh(
                2 * (len - 1) * outline.meridians().len(),
                (2 * len - 3) * 3 * pot.sides as usize,
            );
        }
        outline.sweep(shell, &section[..len], joints, Transform::IDENTITY);
        outline.sweep(
            a.part(Surface::Soil, soil_label),
            &[joint, (0., fill.level)],
            ProfileJoints::Creased,
            Transform::IDENTITY,
        );
        fill
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bend_preserves_taper_in_shallow_bowls_and_height_above_the_tray() {
        let mut shallow = 0;
        let mut full = 0;
        for seed in 0..2048 {
            let p = PotProfile::sample(seed);
            let g = Growth::sample(seed);
            let r = 0.08;
            for h in [0.03, 0.24] {
                let v = Vessel::fit(seed, &p, g.pot_taper, r, h);
                let low = v.heel_height_m;
                let high = h * p.shoulder_height_fraction;
                let turn = v.turn_height_m;
                assert!(0. < low && low < turn && turn < high);
                if let Some(t) = &v.tray {
                    assert!(low > t.height_m && v.heel_radius_m < t.inner_radius_m);
                }
                if matches!(v.body, Body::Swell | Body::Waisted) {
                    let fraction = (turn - low) / (high - low);
                    let straight = v.heel_radius_m + fraction * (r * p.belly - v.heel_radius_m);
                    let bend = v.waist_radius_m - straight;
                    let span = (high - turn).min(turn - low);
                    assert!(bend.abs() <= span + 1e-6);
                    assert!(v.waist_radius_m <= r * p.outer_radius_factor() + 1e-6);
                    if span < r * 0.05 {
                        shallow += 1;
                    } else if bend.abs() > r * 0.10 {
                        full += 1;
                    }
                }
            }
        }
        assert!(shallow > 32 && full > 200, "{shallow} {full}");
    }
}
