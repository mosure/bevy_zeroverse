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
    crest: Option<Crest>,
    roots: Option<Roots>,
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
    forehead: Option<f32>,
    clusters: noise::OpenSimplex,
}
// A combed part is a gap between small groups of roots. Its maximum
// width belongs to the cut. Keep the part continuous and vary its exposed
// width and centreline on the scalp, independently of the viewing angle.
struct Roots {
    phase: f32,
    frequency: f32,
    pinch: f32,
}
impl Roots {
    fn sample(h: &IndoorHuman) -> Self {
        use rand::Rng;
        let mut rng = super::super::stream(h.seed, u64::from_le_bytes(*b"CombRoot"));
        Self {
            phase: rng.random_range(0.0..TAU),
            frequency: rng.random_range(21.0..36.0),
            pinch: rng.random_range(0.21..0.56),
        }
    }

    fn shape(&self, bank: &mut Vec2, z: f32, taper: f32) {
        let (across, along) = (z * self.frequency + self.phase).sin_cos();
        let inset = (0.5 + 0.5 * along) * self.pinch;
        // Keep even the finest clipped part open until the cut's own taper.
        bank.x += taper * 0.00060 * across;
        bank.y -= inset * (bank.y - 0.00045 * taper).max(0.);
    }
}

// The silhouette of a swept front comes from hair that runs back along
// the scalp. A fixed 14 mm rise gives long cuts a steep ledge and makes
// the sideburns swell like the crown. Resolve the main run once per head,
// then vary its fall slightly between adjacent combed sections.
struct Crest {
    run: f32,
    sweep: f32,
}

impl Crest {
    fn fit(h: &IndoorHuman, style: HairStyle, program: &HairProgram) -> Option<Self> {
        let base = program.root_fade_m?;
        let a = h.appearance.as_ref()?;
        program.scalp_cut?;
        // Estimate lift at the front of the crown, away from a part.
        let length = a.hair_length;
        let height = match style {
            HairStyle::Swept => length * 0.19 + 0.010,
            HairStyle::SidePart => length * 0.19,
            HairStyle::Pixie => length * 0.076,
            // Gathered styles travel from the forehead towards the tie.
            // The bun carries more loft than a tightly drawn ponytail.
            HairStyle::Bun => length * 0.19,
            s if s.tied() || s.falls() => length * 0.057,
            _ => return None,
        };
        Some(Self {
            run: (base + 2.1 * height * a.hair_volume).min(0.078),
            sweep: program.comb_heading(style).unwrap_or(0.),
        })
    }

    fn rise(&self, local: Vec3, field: f32, cluster: f32, clumps: f32) -> f32 {
        let front = (-local.z).clamp(0., 1.);
        // Keep a closer cut on the temples and nape. Comb into the lift
        // progressively, with different entry lengths on the two sides.
        let heading = 1. + 0.62 * local.x * self.sweep;
        let sections = 1. + 0.28 * (cluster - 0.5) + 0.062 * clumps;
        let run = (self.run * (0.45 + 0.75 * front) * heading * sections).max(0.012);
        super::cut::smooth(field / run)
    }
}

impl HairProgram {
    pub(in super::super) fn has_parting(&self, style: HairStyle) -> bool {
        self.parting(style, 0.).is_some()
    }

    pub(super) fn parting(&self, style: HairStyle, part: f32) -> Option<super::cut::Part> {
        self.scalp_cut.and_then(|cut| {
            if let Some(c) = self.tie.and_then(|t| t.combing).filter(|_| style.tied()) {
                let twin = style == HairStyle::TwinBraids;
                return (c.part_end > 0.).then_some(super::cut::Part {
                    width: cut.part_width_m,
                    crown: c.part_end,
                    start_x: part * if twin { 0.12 } else { 0.67 },
                    curve: self.part_curve * if twin { 0.22 } else { 0.82 },
                });
            }
            let width = cut.part_width(style);
            (width > 0.).then_some(super::cut::Part {
                width,
                crown: cut.part_end,
                start_x: part * 0.76,
                curve: self.part_curve,
            })
        })
    }
}

impl Groom {
    pub fn new(h: &IndoorHuman, lo: Vec3, hi: Vec3) -> Self {
        let style = HairStyle::from_id(h.hairstyle).expect("validated groom");
        let program = h
            .appearance
            .as_ref()
            .map_or_else(HairProgram::default, |a| a.hair_program.clone());
        let part = h.appearance.as_ref().map_or(0.2, |a| a.hair_part);
        let parting = program.parting(style, part);
        let centre = (lo + hi) * 0.5;
        let size = hi - lo;
        Self {
            seed: h.seed,
            crest: Crest::fit(h, style, &program),
            roots: parting.and(h.portrait_detail()).map(|_| Roots::sample(h)),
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
            forehead: None,
            clusters: noise::OpenSimplex::new((h.seed ^ (h.seed >> 32)) as u32),
        }
    }
    pub fn uv_period(&self) -> f32 {
        TAU * self.size.x * 0.5
    }
    pub(super) fn fit_head(&mut self, rest: &[Vec3], eye_level: Option<f32>) {
        // The head bounds also contain the jaw and nose. On some faces that
        // lowered the entire front of the scalp to the eyebrows. Fit in rest
        // space so a raised brow or a pair of glasses cannot move the roots.
        if self.program.scalp_cut.is_some() {
            let crown = self.centre.y + self.size.y * 0.5;
            self.forehead =
                eye_level.map(|eyes| eyes + 0.57 * (crown - eyes) + 0.36 * (self.hairline - 0.013));
        }
        self.temples = self.program.worn_temple_cut(self.style).and_then(|cut| {
            super::temple::TempleLine::fit(rest, self.centre, self.size, cut, self.style)
        });
    }
    pub(super) fn has_part_roots(&self) -> bool {
        self.roots.is_some()
    }
    pub(super) fn root_contact(&self) -> Option<f32> {
        // The crest already rolls down to the skin. Only submerge the fine
        // root edge here. Other styles keep the sampled attachment length.
        self.program
            .root_fade_m
            .filter(|_| self.program.scalp_cut.is_some())
            .map(|span| if self.crest.is_some() { 0.005 } else { span })
    }

    pub(super) fn gathered(&self) -> bool {
        self.gathered.is_some()
    }
    pub(super) fn periodic_axis(&self) -> usize {
        usize::from(self.comb.is_none() && self.gathered.is_none())
    }

    fn combed_part(&self) -> bool {
        self.crest.is_some()
            && self.parting.is_some()
            && matches!(self.style, HairStyle::SidePart | HairStyle::Swept)
    }

    /// Use the same curved root line to cut the scalp mesh, shape the
    /// hair on either side and turn the fibres. Small groups of roots
    /// narrow the opening without making the hair rise off the skin.
    fn bank(&self, cut: super::cut::Part, local: Vec3) -> (Vec2, f32) {
        let mut bank = cut.coordinates(local, self.size.x * 0.5);
        let active = 2. * bank.y / cut.width;
        if active > 0. && self.combed_part() {
            let phase = local.z * (13. + 5. * self.program.layers) + TAU * self.program.crown_whorl;
            let (bend, pinch) = phase.sin_cos();
            bank.x += 0.00075 * active * bend;
            bank.y *= 0.83 + 0.17 * pinch;
        }
        if let Some(roots) = self.roots.as_ref().filter(|_| active > 0.) {
            roots.shape(&mut bank, local.z, active);
        }
        (bank, active)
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
        let base = self.centre.y
            + self.size.y
                * (-0.20 + front * front * 0.55 + side * side * 0.24 + 0.075 * side * front
                    - legacy_peak);
        let rise = self.hairline * (0.35 + front * 0.65);
        // Fade before reaching the ear. Keep the sampled peak, hairline
        // detail and any lower, free-hanging fringe independent of this fit.
        let lift = self.forehead.map_or(0., |target| {
            let weight = super::cut::smooth((front - 0.42 * side - 0.13) * 2.7);
            (target - base - rise).max(0.) * 0.82 * weight
        });
        let original = base
            + irregular
            + rise
            + lift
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
        let (height, field, uv, _) = self.sample_scalp(p);
        (height, field, uv)
    }

    // Clip and displace from one evaluation of the curved part. On
    // thinning crowns reuse the density query for the vanishing banks.
    pub(super) fn sample_scalp(&self, p: Vec3) -> (f32, f32, Vec2, Vec2) {
        let local = (p - self.centre) / (self.size * 0.5);
        let front = (-local.z).clamp(0.0, 1.0);
        let side = local.x.abs().clamp(0.0, 1.0);
        let field = p.y - self.hairline_height(local, front, side);
        let (mut bank, active) = self
            .parting
            .map_or((Vec2::ZERO, 0.), |part| self.bank(part, local));
        let (height, field, uv) = self.sample_cut(p, local, front, field, bank, active);
        if self.coverage.is_none() && self.clipper.is_none() {
            return (height, field, uv, bank);
        }
        let chart = super::ScalpCoverage::project(local);
        let (density, field) = self.coverage.map_or((1., field), |c| {
            let d = c.distance(chart);
            if bank.y > 0. {
                bank.y *= super::cut::smooth(d / c.feather);
            }
            (c.density(d), field.min(self.coverage_edge(c, d)))
        });
        let length = density * self.clipper.map_or(1., |t| t.guard(chart));
        (
            0.00055 + (height - 0.00055) * length,
            field,
            super::ScalpCoverage::uv(chart),
            bank,
        )
    }

    fn sample_cut(
        &self,
        p: Vec3,
        local: Vec3,
        front: f32,
        field: f32,
        bank: Vec2,
        active: f32,
    ) -> (f32, f32, Vec2) {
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
            let mut taper = self.crest.as_ref().map_or_else(
                || super::cut::smooth(field / 0.014),
                |cut| cut.rise(local, field, 0.5, (sections * 330.).min(1.)),
            );
            if let Some(part) = self.parting {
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
            let loft = self.length.min(0.085)
                * (0.035 + 0.038 * self.program.layers)
                * breadth
                * (0.24 + 0.76 * crown)
                * (0.5 + 0.5 * cluster)
                * (theta / 0.34).clamp(0., 1.);
            if self.combed_part() {
                // Keep the undulations of the combed locks finer than the
                // actual part, including on long, strongly layered crowns.
                loft / (1. + (loft / 0.0022).powi(2)).sqrt()
            } else {
                loft
            }
        } else {
            0.
        };
        // A fitted part already rolls both banks down to the skin below.
        // A second, straight furrow diverges from that curve near the
        // crown. Retain the soft depression only on uncut or legacy hair.
        let part = if matches!(style, HairStyle::SidePart | HairStyle::Swept) && !self.combed_part()
        {
            let distance = local.x - self.part * 0.65 - self.program.part_curve * local.z * 0.16;
            (-distance * distance / 0.0018).exp() * crown * bulk * 0.55
        } else {
            0.0
        };
        let taper = self
            .crest
            .as_ref()
            .map_or(taper, |cut| cut.rise(local, field, cluster, clumps));
        let mut height =
            0.0012 + taper * (bulk + curl_mass * cluster + relief + combed - part).max(0.0005);
        if let Some(cut) = self.parting {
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

#[cfg(test)]
mod crest_tests;
