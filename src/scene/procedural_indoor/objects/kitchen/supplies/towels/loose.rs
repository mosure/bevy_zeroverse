use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fold {
    Half,
    Thirds,
    Accordion,
    Roll,
}

impl Fold {
    fn plies(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Thirds => 3,
            Self::Accordion => 4,
            Self::Roll => unreachable!("a roll has a continuous winding"),
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Towel {
    pub fold: Fold,
    pub weave: LinenWeave,
    pub ply_m: f32,
    pub free_edge_fraction: f32,
    pub skew_fraction: f32,
    pub end_bias: f32,
    pub turns: f32,
    flip: bool,
}
impl Towel {
    pub fn for_object(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"TowlFold"));
        let fold = if o.variant & ROLLED != 0 {
            Fold::Roll
        } else {
            match r.random_range(0..10) {
                0..=3 => Fold::Half,
                4..=7 => Fold::Thirds,
                _ => Fold::Accordion,
            }
        };
        let turns = if fold == Fold::Roll {
            r.random_range(2.8..4.1)
        } else {
            0.
        };
        let ply_m = if fold == Fold::Roll {
            0.46 * o.size.z / (turns + 1.) * r.random_range(0.77..0.91)
        } else {
            (o.size.y / fold.plies() as f32 * r.random_range(0.41..0.67))
                .clamp(0.0008, 0.0065)
                .min(o.size.y / (fold.plies() + 1) as f32)
        };
        Self {
            fold,
            weave: weave(o),
            ply_m,
            turns,
            free_edge_fraction: r.random_range(0.57..0.96),
            skew_fraction: r.random_range(-0.07..0.07),
            end_bias: r.random_range(-0.75..0.75),
            flip: r.random_bool(0.5),
        }
    }

    pub(crate) fn build(&self, a: &mut Assembly, o: &IndoorObject, version: u32) {
        let size = o.size;
        let g = a.part(Surface::Fabric, self.weave.towel_label());
        let start = g.positions.len();
        if self.fold == Fold::Roll {
            self.roll(g, size)
        } else {
            self.folded(g, size)
        }
        sheet::rest(g, start, size.y);
        if version >= LinenWeave::DYE_VERSION {
            // One rigid cut of the roll, including all the return folds.
            // Keep the repeat in metres and the yarn close to the selvage.
            let mut r = stream(o.seed, u64::from_le_bytes(*b"towelCut"));
            let offset = Vec2::new(r.random_range(-0.40..0.40), r.random_range(-0.40..0.40));
            let angle = if r.random_bool(0.32) { PI * 0.5 } else { 0. };
            let warp = Vec2::from_angle(angle + r.random_range(-0.021..0.021));
            for uv in &mut g.uvs[start..] {
                *uv = (offset + warp.rotate(Vec2::from_array(*uv))).to_array();
            }
        }
    }

    fn folded(&self, g: &mut Geometry, s: Vec3) {
        let plies = self.fold.plies();
        let rise = (s.y - self.ply_m) / (plies - 1) as f32;
        let bend = (rise * 0.5).min(s.z * 0.12);
        let depth = s.z * (0.47 - self.skew_fraction.abs()) - bend;
        let mut rows = Vec::with_capacity(plies * 8);
        // Loose air belongs at the rounded returns. Away from them each
        // panel settles onto the layer below, including the shortened top hem.
        let settled = ((self.ply_m * 1.13 + 0.00035) / rise).min(1.);
        let first_return = if self.flip { -1. } else { 1. };
        let mut row = |z: f32, y: f32, register: f32| {
            let distance = if plies == 2 {
                z * first_return / depth
            } else {
                z.abs() / depth
            };
            let lift = ((distance - 0.55) / 0.45).clamp(0., 1.);
            let loft = settled + (1. - settled) * lift * lift * (3. - 2. * lift);
            rows.push(std::array::from_fn::<_, 5, _>(|j| {
                let u = j as f32 * 0.5 - 1.;
                let bow = (1. - u * u) * (0.25 + self.end_bias.abs() * 0.45);
                Vec3::new(
                    s.x * (u * (0.45 - 0.023 * register) + self.skew_fraction * 0.4 * register),
                    loft * y * (1. + 0.04 * (bow + self.end_bias * u)),
                    z + s.z * (self.skew_fraction * u + 0.012 * bow) * register,
                )
            }));
        };
        for i in 0..plies {
            let sgn = if (i % 2 == 0) ^ self.flip { 1. } else { -1. };
            let y = i as f32 * rise;
            let start = -sgn * depth;
            let end = if i + 1 == plies {
                start + 2. * sgn * depth * self.free_edge_fraction
            } else {
                sgn * depth
            };
            // Registration changes along the broad panel. Both adjoining
            // faces wrap one common return axis even on thin, skewed cuts.
            let from = ((i as f32 - 0.5) / (plies - 1) as f32).max(0.);
            let to = ((i as f32 + 0.5) / (plies - 1) as f32).min(1.);
            if i == 0 {
                row(start, y, from);
            }
            for t in [0.16, 0.5, 0.84] {
                row(
                    start + (end - start) * t,
                    y,
                    from + (to - from) * t * t * (3. - 2. * t),
                );
            }
            row(end, y, to);
            if i + 1 < plies {
                for step in 1..=4 {
                    let angle = PI * step as f32 / 4.;
                    let (sn, cs) = angle.sin_cos();
                    let t = 0.5 * (1. - cs);
                    row(end + sgn * bend * sn, y + rise * t, to);
                }
            }
        }
        sheet::cut(g, &rows, self.ply_m);
    }

    fn roll(&self, g: &mut Geometry, s: Vec3) {
        let steps = (self.turns * 14.).ceil() as usize;
        let pitch = 0.46 * s.z / (self.turns + 1.);
        let dir = if self.flip { 1. } else { -1. };
        let rows: Vec<[_; 3]> = (0..=steps)
            .map(|k| {
                // Spend more angular samples on the visible outer winding.
                let unit = k as f32 / steps as f32;
                let t = unit * (1.45 - 0.45 * unit);
                std::array::from_fn(|j| {
                    let u = j as f32 - 1.;
                    let angle = TAU * (t - 1.) * self.turns
                        + 0.62
                        + self.end_bias * 0.42
                        + self.skew_fraction * u;
                    let (sn, cs) = angle.sin_cos();
                    // The wrap can telescope towards either end. The preceding layers
                    // share a crown and compression axis, so they stay nested.
                    let tip = ((t - 0.84) / 0.16).clamp(0., 1.);
                    let crown =
                        1. - (0.055 + 0.031 * self.end_bias) * u * u + 0.018 * self.end_bias * u;
                    let squeeze = 1. + 0.023 * (cs * cs - sn * sn) + 0.022 * u * sn * cs;
                    let r = pitch * ((0.54 + t * self.turns) * crown * squeeze + 0.14 * tip * tip);
                    let axial =
                        0.014 * (TAU * t * 0.77 + self.end_bias).sin() + 0.010 * cs * (0.4 + t);
                    let edge = u * (0.460 + axial) + self.skew_fraction * t * 0.13;
                    Vec3::new(s.x * edge, -r * cs, dir * r * sn)
                })
            })
            .collect();
        sheet::cut(g, &rows, self.ply_m);
    }
}
