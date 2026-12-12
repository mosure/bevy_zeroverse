//! Continuous groom coordinates, relief and closed, curved tied-hair bundles.
use super::{HairProgram, HairStyle, IndoorHuman};
use bevy::prelude::*;
use noise::NoiseFn;
use std::f32::consts::TAU;

pub(super) struct Groom {
    pub(super) seed: u64,
    pub(super) loose_fibres: Option<super::curtain::Fibres>,
    pub centre: Vec3,
    pub size: Vec3,
    pub(super) length: f32,
    pub(super) part: f32,
    pub(super) curl: f32,
    style: HairStyle,
    pub(super) volume: f32,
    pub(super) program: HairProgram,
    pub(super) parting: Option<super::cut::Part>,
    pub(super) coverage: Option<super::ScalpCoverage>,
    pub(super) clipper: Option<super::ClipperTaper>,
    temples: Option<[super::temple::TempleLine; 2]>,
    gathered: Option<super::tied::CombedCrown>,
    // sin and cos of the comb heading, shared by all samples on this scalp.
    comb: Option<(f32, f32)>,
    hairline: f32,
    clusters: noise::OpenSimplex,
}
impl Groom {
    pub fn new(h: &IndoorHuman, lo: Vec3, hi: Vec3) -> Self {
        let style = HairStyle::from_id(h.hairstyle).expect("validated groom");
        let program = h
            .appearance
            .as_ref()
            .map_or_else(HairProgram::default, |a| a.hair_program.clone());
        let part = h.appearance.as_ref().map_or(0.2, |a| a.hair_part);
        let parting = program.scalp_cut.and_then(|cut| {
            if let Some(c) = program.tie.and_then(|t| t.combing).filter(|_| style.tied()) {
                let twin = style == HairStyle::TwinBraids;
                return (c.part_end > 0.).then_some(super::cut::Part {
                    width: cut.part_width_m,
                    crown: c.part_end,
                    start_x: part * if twin { 0.12 } else { 0.67 },
                    curve: program.part_curve * if twin { 0.22 } else { 0.82 },
                });
            }
            let width = cut.part_width(style);
            (width > 0.).then_some(super::cut::Part {
                width,
                crown: cut.part_end,
                start_x: part * 0.76,
                curve: program.part_curve,
            })
        });
        let centre = (lo + hi) * 0.5;
        let size = hi - lo;
        Self {
            seed: h.seed,
            loose_fibres: super::curtain::Fibres::for_cut(style, centre, size, part, &program),
            gathered: program.tie.and_then(|t| {
                super::tied::CombedCrown::new(style, t, program.tie_height, program.sweep)
            }),
            comb: program.comb_heading(style).map(f32::sin_cos),
            centre,
            size,
            length: h.appearance.as_ref().map_or(0.015, |a| a.hair_length),
            part,
            curl: h.appearance.as_ref().map_or(0.0, |a| a.hair_curl / 0.06),
            style,
            volume: h.appearance.as_ref().map_or(1.0, |a| a.hair_volume),
            coverage: program.worn_coverage(style),
            clipper: program.worn_clipper(style),
            temples: None,
            program,
            parting,
            hairline: h.appearance.as_ref().map_or(0.0, |a| a.hairline_raise),
            clusters: noise::OpenSimplex::new((h.seed ^ (h.seed >> 32)) as u32),
        }
    }
    pub fn uv_period(&self) -> f32 {
        TAU * self.size.x * 0.5
    }
    pub(super) fn fit_temples(&mut self, rest: &[Vec3]) {
        self.temples = self.program.worn_temple_cut(self.style).and_then(|cut| {
            super::temple::TempleLine::fit(rest, self.centre, self.size, cut, self.style)
        });
    }
    pub(super) fn gathered(&self) -> bool {
        self.gathered.is_some()
    }
    pub(super) fn periodic_axis(&self) -> usize {
        usize::from(self.comb.is_none() && self.gathered.is_none())
    }
    pub(super) fn part_coordinates(&self, p: Vec3) -> Vec2 {
        self.parting.map_or(Vec2::ZERO, |cut| {
            let local = (p - self.centre) / (self.size * 0.5);
            let mut bank = cut.coordinates(local, self.size.x * 0.5);
            if let Some(c) = self.coverage.filter(|_| bank.y > 0.) {
                let d = c.distance(super::ScalpCoverage::project(local));
                bank.y *= super::cut::smooth(d / c.feather);
            }
            bank
        })
    }
    pub fn hairline_field(&self, p: Vec3) -> f32 {
        let local = (p - self.centre) / (self.size * 0.5);
        let base =
            p.y - self.hairline_height(local, (-local.z).clamp(0., 1.), local.x.abs().min(1.));
        self.coverage.map_or(base, |c| {
            let distance = c.distance(super::ScalpCoverage::project(local));
            base.min(self.coverage_edge(c, distance))
        })
    }

    fn coverage_edge(&self, c: super::ScalpCoverage, distance: f32) -> f32 {
        (distance + c.feather) * (self.size.x * 0.65)
    }

    fn hairline_height(&self, local: Vec3, front: f32, side: f32) -> f32 {
        let phi = local.x.atan2(local.z);
        let irregular = self.noise(Vec3::new(phi.sin(), 0.2, phi.cos()), 7.) * 0.003;
        // Modern cuts sample their own frontal peak in metres. Adding the
        // older universal peak underneath it made even flat hairlines pointed.
        let legacy_peak = if self.program.scalp_cut.is_none() {
            0.05 * front * (1. - side).powi(4)
        } else {
            0.
        };
        let original = self.centre.y
            + self.size.y
                * (-0.20 + front * front * 0.55 + side * side * 0.24 + 0.075 * side * front
                    - legacy_peak)
            + irregular
            + self.hairline * (0.35 + front * 0.65)
            + if self.style == HairStyle::Pixie {
                front * 0.013 - side * 0.014
            } else {
                0.
            }
            + self.cut_contour(local)
            + self
                .program
                .scalp_cut
                .map_or(0., |cut| cut.hairline_offset(local, front, side));
        self.temples.as_ref().map_or(original, |ears| {
            ears[usize::from(local.x > 0.)].height(local.z, side, original)
        })
    }

    /// Offset in metres, signed hairline distance, and fibre-aligned metric UVs.
    pub fn sample(&self, p: Vec3) -> (f32, f32, Vec2) {
        let local = (p - self.centre) / (self.size * 0.5);
        let front = (-local.z).clamp(0.0, 1.0);
        let side = local.x.abs().clamp(0.0, 1.0);
        let field = p.y - self.hairline_height(local, front, side);
        let (height, field, uv) = self.sample_cut(p, local, front, field);
        if self.coverage.is_none() && self.clipper.is_none() {
            return (height, field, uv);
        }
        let chart = super::ScalpCoverage::project(local);
        let (density, field) = self.coverage.map_or((1., field), |c| {
            let d = c.distance(chart);
            (c.density(d), field.min(self.coverage_edge(c, d)))
        });
        let length = density * self.clipper.map_or(1., |t| t.guard(chart));
        (
            0.00055 + (height - 0.00055) * length,
            field,
            super::ScalpCoverage::uv(chart),
        )
    }

    fn sample_cut(&self, p: Vec3, local: Vec3, front: f32, field: f32) -> (f32, f32, Vec2) {
        if let Some(gather) = &self.gathered {
            let (uv, sections) = gather.sample(local, self.size.x * 0.5, self.parting);
            let crown = local.y.clamp(0., 1.);
            let cut = if self.style == HairStyle::Bun {
                1.
            } else {
                0.30
            };
            let bulk = 0.0015
                + self.length
                    * self.volume
                    * cut
                    * (0.10 + 0.23 * crown)
                    * (0.65 + 0.30 * (local.x * self.part).clamp(-1., 1.));
            let mut taper = super::cut::smooth(field / 0.014);
            if let Some(part) = self.parting {
                let bank = part.coordinates(local, self.size.x * 0.5);
                let active = 2. * bank.y / part.width;
                let roots = super::cut::smooth((bank.x.abs() - bank.y) / (0.007 + part.width));
                taper *= 1. - active * (1. - roots);
            }
            return (0.0012 + taper * (bulk + sections), field, uv);
        }
        // This chart is regular at the crown and periodic across the nape.
        let mut uv = if self.style.coiled() && self.program.coil_groups.is_some() {
            // A continuous chart with its only pole below the chin, outside
            // the worn cut. The old longitudinal chart compressed the fibres
            // into radial streaks near the front of high-volume cuts.
            let dir = local.normalize_or(Vec3::Y);
            let (up, back) = (
                Vec3::new(0., 0.92388, 0.38268),
                Vec3::new(0., -0.38268, 0.92388),
            );
            let loft = if self.style == HairStyle::Afro {
                self.program.coil_loft_m.unwrap_or(0.)
            } else {
                self.length * 0.22
            };
            Vec2::new(
                dir.x * (self.size.x + loft),
                dir.dot(back) * (self.size.z + loft),
            ) / (1. + dir.dot(up)).max(0.30)
        } else if let Some((s, c)) = self.comb {
            // U crosses the fibres, V follows them, as on the attached tresses.
            // Displace the comb line towards the part without cutting the crown.
            let across = local.x * c - local.z * s - self.part * 0.22 * local.z;
            let along = local.z * c + local.x * s;
            Vec2::new(
                across.atan2(local.y + 0.05) * self.size.x * 0.5,
                along * self.size.z * 0.5,
            )
        } else {
            Vec2::new(
                (local.z + local.x * self.program.sweep * 0.08) * self.size.z * 0.5,
                (local.x - self.part * 0.4).atan2(local.y + 0.05) * self.size.x * 0.5,
            )
        };
        if self.style.coiled() {
            return super::coils::sample(self, self.style, p, local, field, uv);
        }
        let taper = (field / 0.014).clamp(0.0, 1.0);
        let taper = taper * taper * (3.0 - 2.0 * taper);
        if self.style == HairStyle::Buzz {
            if let Some(cut) = self.program.scalp_cut {
                let crown = local.y.clamp(0., 1.);
                let grain = self.noise(local, 5.2);
                let nap = (0.36 + 0.53 * crown + 0.08 * grain) * cut.clip_length_m;
                // A clipper leaves short nap at the temples and nape. Preserve
                // the scalp silhouette and comb around the crown.
                uv[1 - self.periodic_axis()] +=
                    self.size.x * 0.12 * local.x * (0.40 + crown * self.program.crown_whorl);
                return (0.0008 + taper * nap, field, uv);
            }
        }
        // Comb from a displaced crown/part. Metric meridians supply fibre UVs
        // rather than stretching a planar stripe across the entire skull.
        let direction = (local - Vec3::new(self.part * 0.65, 0.0, 0.22)).normalize_or(Vec3::Y);
        let theta = direction.y.clamp(-1.0, 1.0).acos();
        let longitude = direction.x.atan2(direction.z);
        let flow = longitude
            + self.part * theta * 0.65
            + self.program.crown_whorl * (-theta * theta / 0.35).exp()
            + self.curl * 0.08 * (theta * 8.0 + (longitude * 3.0).sin()).sin();
        let crown = local.y.clamp(0.0, 1.0);
        let style = self.style;
        let clipped = match style {
            HairStyle::Buzz => 0.09,
            HairStyle::Pixie => 0.40,
            s if s.falls() => 0.30,
            _ => 1.,
        };
        let swept = 0.65 + 0.30 * (local.x * self.part).clamp(-1.0, 1.0);
        let side_taper = if matches!(
            style,
            HairStyle::SidePart | HairStyle::Swept | HairStyle::Pixie
        ) {
            0.25 + 0.75 * crown.powf(0.7)
        } else {
            1.
        };
        let lift = if style == HairStyle::Swept {
            front * crown * 0.018 * self.volume
        } else {
            0.
        };
        let bulk = 0.0015
            + self.length * self.volume * clipped * (0.10 + 0.23 * crown) * swept * side_taper
            + lift;
        // Smooth aggregate locks alter the silhouette without alpha noise,
        // repeating bands or seams at the poles of the cranial surface.
        let cluster = self.clusters.get([
            local.x as f64 * 5.2,
            local.y as f64 * 5.2,
            local.z as f64 * 5.2,
        ]) as f32
            * 0.5
            + 0.5;
        let curl_mass = self.length * self.volume * self.curl * clipped * 0.08;
        let clumps =
            (flow * 19.0 + theta.sin() * self.curl * 5.0 + self.noise(local, 3.7) * 1.3).cos();
        let relief =
            (0.00010 + self.curl * 0.00045) * clipped * clumps * (theta / 0.24).clamp(0.0, 1.0);
        let combed = if style == HairStyle::Locs {
            // Group the roots into rounded sections before the individual
            // locks leave the scalp. Reuse the same continuous comb field.
            self.program.loc_relief
                * (0.003 + 0.003 * cluster)
                * (0.5 + 0.5 * clumps).powi(2)
                * (theta / 0.36).min(1.)
        } else if matches!(
            style,
            HairStyle::SidePart | HairStyle::Swept | HairStyle::Pixie
        ) {
            // Scissor-cut locks rise from the part in broad sections. Keep the
            // sides close to the ear and let the longer sections carry the crest.
            let breadth = (0.5 + 0.5 * clumps).powi(2);
            self.length.min(0.085)
                * (0.035 + 0.038 * self.program.layers)
                * breadth
                * (0.24 + 0.76 * crown)
                * (0.5 + 0.5 * cluster)
                * (theta / 0.34).clamp(0., 1.)
        } else {
            0.
        };
        let part_distance =
            (local.x - self.part * 0.65 - self.program.part_curve * local.z * 0.16).abs();
        let part = if matches!(style, HairStyle::SidePart | HairStyle::Swept) {
            (-part_distance * part_distance / 0.0018).exp() * crown * bulk * 0.55
        } else {
            0.0
        };
        let mut height =
            0.0012 + taper * (bulk + curl_mass * cluster + relief + combed - part).max(0.0005);
        if let Some(cut) = self.parting {
            let bank = cut.coordinates(local, self.size.x * 0.5);
            let active = 2. * bank.y / cut.width;
            let distance = (bank.x.abs() - bank.y).max(0.);
            let root = super::cut::smooth(distance / (0.007 + cut.width));
            height = 0.0012 + (height - 0.0012) * (1. - active * (1. - root));
            // The combed fibres turn away from the part on each side. Smooth
            // the bend across its centre so finite mip footprints stay bounded.
            let span = (bank.x * bank.x + 0.000025).sqrt() - 0.005;
            uv[1 - self.periodic_axis()] += span * (0.40 + self.program.sweep * 0.21) * active;
        }
        (height, field, uv)
    }

    fn cut_contour(&self, local: Vec3) -> f32 {
        if !matches!(
            self.style,
            HairStyle::TightCurls | HairStyle::SidePart | HairStyle::Swept | HairStyle::Pixie
        ) {
            return 0.;
        }
        let lobe = |x: f32| (1. - x * x).max(0.).powi(2);
        let side = local.x.abs().min(1.).powi(2);
        // Cut back over the ear, retain a tapered sideburn just in front and a
        // longer centre at the nape. These are scalp coordinates on the fitted head.
        let ear = lobe((local.z - 0.08) / 0.40) * side;
        let sideburn = lobe((local.z + 0.34) / 0.28) * side;
        let nape = local.z.clamp(0., 1.).powi(2) * lobe(local.x / 0.92);
        (0.009 + 0.010 * self.program.layers) * ear
            - (0.005 + 0.012 * self.program.spread / 1.4) * sideburn
            - (0.011 + 0.020 * self.program.layers) * nape
    }
    pub(super) fn noise(&self, p: Vec3, frequency: f64) -> f32 {
        self.clusters.get([
            p.x as f64 * frequency,
            p.y as f64 * frequency,
            p.z as f64 * frequency,
        ]) as f32
    }
}

#[cfg(test)]
mod fibre_tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

    #[test]
    fn frontal_peak_depth_is_applied_once_at_its_sampled_size() {
        let h = sample_person(
            57,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let ext = Vec3::new(0.079, 0.116, 0.097);
        let mut groom = Groom::new(&h, -ext, ext);
        let local = Vec3::new(0., 0.45, -0.87);
        let y = |g: &Groom| g.hairline_height(local, -local.z, 0.);
        let fitted = groom.program.scalp_cut.as_mut().unwrap();
        fitted.temple_recession_m = 0.;
        fitted.peak_depth_m = 0.;
        let level = y(&groom);
        groom.program.scalp_cut.as_mut().unwrap().peak_depth_m = 0.012;
        assert!((level - y(&groom) - 0.012 * -local.z).abs() < 1e-6);
        groom.program.scalp_cut = None;
        assert!((level - y(&groom) - 0.05 * groom.size.y * -local.z).abs() < 1e-6);
    }

    #[test]
    fn the_individual_curl_hairline_survives_wearing_a_partial_cut() {
        let mut person = sample_person(
            39,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let style = HairStyle::TightCurls;
        person.hairstyle = style as u8;
        let half = Vec3::new(0.082, 0.110, 0.095);
        let cut = (0..64)
            .find_map(|s| super::super::ScalpCoverage::sample(s, style))
            .unwrap();
        for mask in [None, Some(cut)] {
            let program = &mut person.appearance.as_mut().unwrap().hair_program;
            program.fit_style(person.seed, style);
            program.coverage = mask;
            let groom = Groom::new(&person, -half, half);
            assert_eq!(groom.coverage, mask);
            let mut wavy = 0;
            for i in 0..36 {
                let t = TAU * i as f32 / 36.;
                let p = Vec3::new(t.sin(), 0.10, t.cos()).normalize() * half;
                let local = (p - groom.centre) / (groom.size * 0.5);
                let flat = p.y
                    - groom.hairline_height(local, (-local.z).clamp(0., 1.), local.x.abs().min(1.));
                let (_, individual, _) =
                    super::super::coils::sample(&groom, style, p, local, flat, Vec2::ZERO);
                let wanted =
                    mask.map_or(individual, |c| {
                        individual.min(groom.coverage_edge(
                            c,
                            c.distance(super::super::ScalpCoverage::project(local)),
                        ))
                    });
                assert_eq!(wanted, groom.sample(p).1);
                wavy += usize::from((individual - flat).abs() > 0.0001 && wanted == individual);
            }
            assert!(wavy >= 10);
        }
    }

    #[test]
    fn scalp_fibre_axis_follows_the_cut_and_legacy_and_coiled_charts_replay() {
        let mut h = sample_person(
            127,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let half = Vec3::new(0.082, 0.110, 0.095);
        h.hairstyle = HairStyle::Swept as u8;
        for angle in [-0.46_f32, 0., 0.46] {
            let a = h.appearance.as_mut().unwrap();
            a.hair_part = 0.;
            a.hair_program.scalp_cut = None;
            a.hair_program.comb_angle_rad = Some(angle);
            let g = Groom::new(&h, -half, half);
            let (sin, cos) = angle.sin_cos();
            let step = |x: f32, z: f32| {
                g.sample(Vec3::new(x, (1_f32 - x * x - z * z).sqrt(), z) * half)
                    .2
                    - g.sample(Vec3::Y * half).2
            };
            let across = step(0.08 * cos, -0.08 * sin);
            let along = step(0.08 * sin, 0.08 * cos);
            assert_eq!(g.periodic_axis(), 0);
            assert!(across.x > 0.005 && across.y.abs() < 1e-6);
            assert!(along.x.abs() < 1e-6 && along.y > 0.006);
        }
        let sampled = h.appearance.as_ref().unwrap().hair_program.clone();
        let mut value = serde_json::to_value(&sampled).unwrap();
        value.as_object_mut().unwrap().remove("comb_angle_rad");
        let old: HairProgram = serde_json::from_value(value).unwrap();
        assert_eq!(old.comb_angle_rad, None);
        for style in [HairStyle::Locs, HairStyle::Afro, HairStyle::TightCurls] {
            h.hairstyle = style as u8;
            h.appearance.as_mut().unwrap().hair_program = old.clone();
            let p = Vec3::new(0.43, 0.66, -0.61) * half;
            let control = Groom::new(&h, -half, half).sample(p);
            h.appearance.as_mut().unwrap().hair_program = sampled.clone();
            let new = Groom::new(&h, -half, half);
            assert_eq!(new.periodic_axis(), 1);
            assert_eq!(new.sample(p), control);
        }
        for style in [
            HairStyle::Swept,
            HairStyle::Pixie,
            HairStyle::Bob,
            HairStyle::Buzz,
        ] {
            let count = (0..1024)
                .filter(|&seed| {
                    let mut p = HairProgram::sample(seed);
                    p.fit_style(seed, style);
                    p.wears_fringe(style)
                })
                .count();
            match style {
                HairStyle::Swept | HairStyle::Pixie => assert!((530..675).contains(&count)),
                HairStyle::Bob => assert!((230..350).contains(&count)),
                _ => assert_eq!(count, 0),
            }
            println!("worn fringe {style:?} {count}/1024");
        }
    }
}
