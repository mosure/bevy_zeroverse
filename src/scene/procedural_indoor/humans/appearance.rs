//! Continuous phenotype-independent surface and garment parameters.
use super::*;
mod silver;
mod wardrobe;
pub use silver::SilverHair;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Appearance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<super::form::SurfaceForm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<super::finishes::LayerFinishes>,
    pub melanin: f32,
    pub blood_tint: f32,
    pub skin_roughness: f32,
    pub top: [f32; 3],
    pub trousers: [f32; 3],
    pub hair: [f32; 3],
    /// Brow value relative to scalp hair. Absent replays the original shared pigment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brow_value: Option<f32>,
    pub garment_ease: f32,
    pub fold_amplitude: f32,
    pub fold_frequency: f32,
    pub cloth_roughness: f32,
    pub hair_length: f32,
    pub hair_part: f32,
    pub hair_curl: f32,
    #[serde(default = "default_sleeve")]
    pub sleeve_coverage: f32,
    #[serde(default = "default_hem")]
    pub hem_fraction: f32,
    #[serde(default = "default_weave_scale")]
    pub weave_scale: f32,
    #[serde(default)]
    pub weave_rotation: f32,
    #[serde(default)]
    pub garment: super::garments::GarmentProgram,
    #[serde(default)]
    pub face: FaceProgram,
    #[serde(default = "default_volume")]
    pub hair_volume: f32,
    #[serde(default)]
    pub hairline_raise: f32,
    #[serde(default)]
    pub hair_grey: f32,
    /// Pigment of the pale fibres. Absent replays the original uniform tint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silver_hair: Option<SilverHair>,
    #[serde(default)]
    pub footwear: super::footwear::FootwearProgram,
    #[serde(default)]
    pub hair_program: super::hair::HairProgram,
    /// Optional Anny male-to-female shape anchor; not a gender identity label.
    /// Absent preserves the existing deterministic reference phenotype stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_gender: Option<f64>,
    /// Explicit adult shape controls. None replays the legacy phenotype stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_program: Option<super::morphology::BodyProgram>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worn_fringe_waist_and_lip_profiles_replay_and_cover_their_ranges() {
        use super::super::{hair::HairStyle, sample_person, HumanPoseKind};
        let mut waist = [0; 3];
        let mut fringe = [0; 3];
        let mut lips = [const { Vec::new() }; 3];
        for seed in 0..2048 {
            let h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            let a = h.appearance.unwrap();
            let tuck = a.garment.tuck;
            if h.outfit.open_front() {
                assert!(tuck.is_none());
            }
            waist[match tuck {
                None => 0,
                Some(t) if t.front_offset_m.is_none() => 1,
                _ => 2,
            }] += 1;
            if a.hair_program
                .wears_fringe(HairStyle::from_id(h.hairstyle).unwrap())
            {
                let f = a.hair_program.fringe_lay.unwrap();
                fringe[if f.opening > 0. {
                    2
                } else {
                    usize::from(f.sweep.abs() > 0.1)
                }] += 1;
            }
            let f = a.form.unwrap().lips.unwrap();
            for (out, x) in lips
                .iter_mut()
                .zip([f.upper_scale, f.lower_scale, f.projection_m])
            {
                out.push(x);
            }
            if seed == 7 {
                let mut json = serde_json::to_value(&a).unwrap();
                let decoded: Appearance = serde_json::from_value(json.clone()).unwrap();
                assert_eq!(decoded, a);
                for (parent, key) in [
                    ("form", "lips"),
                    ("garment", "tuck"),
                    ("hair_program", "fringe_lay"),
                    ("hair_program", "scale_with_head"),
                ] {
                    json[parent].as_object_mut().unwrap().remove(key);
                }
                json["garment"]["hem"]
                    .as_object_mut()
                    .unwrap()
                    .remove("lap_allowance_m");
                let old: Appearance = serde_json::from_value(json).unwrap();
                assert!(
                    old.form.unwrap().lips.is_none()
                        && old.garment.tuck.is_none()
                        && old.hair_program.fringe_lay.is_none()
                        && !old.hair_program.scale_with_head
                        && old.garment.hem.unwrap().lap_allowance_m == 0.
                );
            }
        }
        assert!(
            waist[0] > 900 && waist[1] > 300 && waist[2] > 135,
            "{waist:?}"
        );
        assert!(fringe.iter().all(|&count| count > 60), "{fringe:?}");
        let quantiles = lips.map(|mut v| {
            v.sort_by(f32::total_cmp);
            [v[102], v[1024], v[1945]]
        });
        for (q, min) in quantiles.iter().zip([0.60, 0.50, 0.0044]) {
            assert!(q[2] - q[0] > min, "{q:?}");
        }
        println!("2048 sampled people: untucked/full/front {waist:?}, worn forward/swept/parted fringes {fringe:?}, lip upper/lower height scales and projection (m) P05/50/95 {quantiles:?}");
    }

    #[test]
    fn complexion_has_independent_chroma_at_each_pigmentation_level() {
        let mut old = [0.; 4];
        let mut new = [0.; 4];
        let mut counts = [0; 4];
        let read = |a: &Appearance| {
            let c = a.color(HumanSurface::Skin).unwrap().to_srgba();
            Vec3::new(c.red, c.green, c.blue)
        };
        for seed in 0..2048 {
            let mut a = Appearance::sample(seed);
            let i = (a.melanin * 4.) as usize;
            let tint = read(&a);
            let change = |x: Vec3| x.x - x.z;
            assert!(tint.min_element() > 0. && tint.max_element() < 1.);
            let detail = a.face.portrait.as_mut().unwrap().detail.unwrap();
            a.face.portrait.as_mut().unwrap().detail = None;
            let base = read(&a);
            let luma = Vec3::new(0.2126, 0.7152, 0.0722);
            assert!(luma.dot(tint - base).abs() < 1e-6);
            assert!(
                (change(tint) / change(base) - (0.62 + 0.43 * detail.skin_chroma)).abs() < 1e-5
            );
            counts[i] += 1;
            old[i] += change(base);
            new[i] += change(tint);
        }
        for i in 0..4 {
            old[i] /= counts[i] as f32;
            new[i] /= counts[i] as f32;
            assert!(new[i] > old[i] * 0.78 && new[i] < old[i] * 0.9);
        }
        println!("Mean skin sRGB chroma by melanin quartile {old:?} to {new:?}");
    }

    #[test]
    fn face_body_groom_and_clothing_vary_independently() {
        let mut ranges = [const { Vec::<f32>::new() }; 7];
        let mut shirt_hems = [0_usize; 3];
        let mut lighter_hair = 0;
        for seed in 0..1024 {
            let a = Appearance::sample_dressed(seed, HumanOutfit::Shirt);
            let b = Appearance::sample_dressed(seed, HumanOutfit::Tee);
            assert_eq!(a.form, b.form);
            assert_eq!(a.face, b.face);
            assert_eq!(a.hair_program, b.hair_program);
            let f = a.form.unwrap();
            assert!(f.valid());
            let h = a.garment.hem.unwrap();
            shirt_hems
                [usize::from(h.front_drop_m > 0.) + usize::from(h.back_drop_m > h.front_drop_m)] +=
                1;
            lighter_hair += usize::from(a.hair[0] > 0.56);
            for (series, value) in ranges.iter_mut().zip([
                f.jaw_width,
                f.nose_projection,
                f.abdomen_projection,
                f.lid_angles[0],
                a.hair_program.face_frame[0],
                a.garment_ease,
                a.brow_value.unwrap(),
            ]) {
                series.push(value);
            }
        }
        // Facial and torso shape must not be a surrogate for one another.
        let correlation = |a: &[f32], b: &[f32]| {
            let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
            let (ma, mb) = (mean(a), mean(b));
            let mut cov = Vec3::ZERO;
            for (&a, &b) in a.iter().zip(b) {
                cov += Vec3::new((a - ma) * (b - mb), (a - ma).powi(2), (b - mb).powi(2));
            }
            cov.x / (cov.y * cov.z).sqrt()
        };
        for i in 0..ranges.len() {
            for j in 0..i {
                assert!(correlation(&ranges[i], &ranges[j]).abs() < 0.13);
            }
        }
        let quantiles = ranges.map(|mut series| {
            series.sort_by(f32::total_cmp);
            [series[51], series[512], series[972]]
        });
        for (q, min_width) in quantiles
            .iter()
            .zip([0.012, 0.008, 0.030, 0.145, 0.70, 0.015, 0.34])
        {
            assert!(q[2] - q[0] > min_width, "{q:?}");
        }
        assert!(shirt_hems.iter().all(|&n| n > 80) && (160..300).contains(&lighter_hair));
        println!("1024 people, P05/50/95 for jaw, nose, abdomen (m), upper lid (rad), temple graduation, shirt ease (m), brow value: {quantiles:?}; straight/longer-front/longer-back shirts {shirt_hems:?}; lighter hair {lighter_hair}");
    }

    #[test]
    fn fitted_features_are_seeded_with_optional_independent_legacy_defaults() {
        let mut necks = 0;
        for seed in 0..64 {
            let a = Appearance::sample_dressed(seed, HumanOutfit::Tee);
            let mut json = serde_json::to_value(&a).unwrap();
            let round: Appearance = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(a, round);
            let portrait = a.face.portrait.unwrap();
            assert!(portrait.valid());
            let mut detail = portrait.detail.unwrap();
            assert_eq!(detail, PortraitDetail::sample(seed));
            detail.iris_contrast = f32::NAN;
            assert!(!PortraitFit {
                detail: Some(detail),
                ..portrait
            }
            .valid());
            let mut old = json["face"]["portrait"].clone();
            assert!(old.as_object_mut().unwrap().remove("detail").is_some());
            let archived: PortraitFit = serde_json::from_value(old.clone()).unwrap();
            assert_eq!(
                archived,
                PortraitFit {
                    detail: None,
                    ..portrait
                }
            );
            assert!(archived.valid());
            assert_eq!(serde_json::to_value(archived).unwrap(), old);
            assert!(!PortraitFit {
                upper_lid_share: 1.,
                ..portrait
            }
            .valid());
            assert!(!PortraitFit {
                lip_pressure: f32::NAN,
                ..portrait
            }
            .valid());
            assert!(json["face"]
                .as_object_mut()
                .unwrap()
                .remove("portrait")
                .is_some());
            json["hair_program"]
                .as_object_mut()
                .unwrap()
                .remove("root_fade_m");
            necks += usize::from(
                json["garment"]
                    .as_object_mut()
                    .unwrap()
                    .remove("neck_binding_width_m")
                    .is_some(),
            );
            let older: Appearance = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(older.face.portrait, None);
            assert_eq!(older.garment.neck_binding_width_m, None);
            assert_eq!(older.hair_program.root_fade_m, None);
            assert_eq!(serde_json::to_value(older).unwrap(), json);
            assert_eq!(
                Appearance::sample_dressed(seed, HumanOutfit::Knitwear)
                    .face
                    .portrait,
                Some(portrait)
            );
        }
        assert!((8..50).contains(&necks));
    }

    #[test]
    fn wardrobe_and_face_replay_independently_with_legacy_defaults() {
        let mut necks = std::collections::HashSet::new();
        let mut irises = std::collections::HashSet::new();
        for seed in 0..512 {
            let a = Appearance::sample(seed);
            assert_eq!(a, Appearance::sample(seed));
            necks.insert(a.garment.neckline_depth.to_bits());
            irises.insert(a.face.iris.map(f32::to_bits));
            assert!(a.garment.section_roundness <= 2.2);
            assert!((-0.58..=1.0).contains(&a.garment.trouser_coverage));
            let mut old = serde_json::to_value(&a).unwrap();
            for key in [
                "layers",
                "garment",
                "face",
                "hair_volume",
                "hairline_raise",
                "hair_grey",
                "silver_hair",
                "footwear",
                "hair_program",
                "body_gender",
                "body_program",
                "form",
                "brow_value",
            ] {
                old.as_object_mut().unwrap().remove(key);
            }
            let legacy: Appearance = serde_json::from_value(old).unwrap();
            assert_eq!(legacy.face.stubble, 0.0);
            assert!(legacy.face.complexion.is_none() && legacy.layers.is_none());
            assert!(legacy.body_program.is_none());
            assert!(legacy.form.is_none() && legacy.brow_value.is_none());
            assert_eq!(legacy.hair_program.face_frame, [0.; 2]);
            assert_eq!(
                legacy.color(HumanSurface::Hair),
                legacy.color(HumanSurface::Brow)
            );
            assert_eq!(
                legacy.garment,
                super::super::garments::GarmentProgram::default()
            );
        }
        assert!(necks.len() > 500 && irises.len() > 500);
    }
    #[test]
    fn actor_finishes_and_proportions_cover_independent_ranges() {
        use super::super::{morphology::LimbProportions, poses::PoseProgram, HumanPoseKind};
        let mut values = [const { Vec::<f32>::new() }; 7];
        let mut laced = 0;
        let mut crossed = 0;
        let mut aprons = 0;
        for seed in 0..1024 {
            let a = Appearance::sample(seed);
            let face = a.face.complexion.as_ref().unwrap();
            let dress = a.layers.as_ref().unwrap();
            let last = a.footwear.construction.as_ref().unwrap();
            assert!(face.valid() && dress.valid() && a.footwear.validate().is_ok());
            let limbs = LimbProportions::sample(seed);
            assert_eq!(
                PoseProgram::sample(seed, HumanPoseKind::SeatedWorking).limb_proportions,
                limbs
            );
            let [upper, _] = limbs.arm_lengths(1.);
            let [thigh, _] = limbs.leg_lengths(1.);
            for (v, x) in values.iter_mut().zip([
                face.warmth,
                face.flush,
                face.lip_moisture,
                dress.shirt[1],
                last.toe_spring,
                upper,
                thigh,
            ]) {
                v.push(x);
            }
            laced += usize::from(a.footwear.laces > 0);
            crossed += usize::from(a.footwear.laces > 0 && last.crossed);
            aprons += usize::from(a.footwear.laces == 0 && last.apron);
        }
        for series in &mut values {
            series.sort_unstable_by(f32::total_cmp);
        }
        let ranges = values.map(|s| [s[51], s[512], s[972]]);
        for (q, min_width) in ranges
            .iter()
            .zip([1.65, 1.65, 0.65, 0.64, 0.010, 0.025, 0.041])
        {
            assert!(q[2] - q[0] > min_width, "collapsed actor range {q:?}");
        }
        assert!((430..600).contains(&crossed) && (125..260).contains(&aprons));
        println!("1024 actor seeds: p05/median/p95 [warmth,flush,lip moisture,shirt green,toe spring m,upper arm m,thigh m] {ranges:?}; laced={laced}, crossed={crossed}, apron slip-ons={aprons}");
    }
}
fn default_volume() -> f32 {
    1.0
}

/// Colour and fibre controls shared by the two sides of the same face.
/// These are unitless. Individual hairs and iris fibres use finer seeded variation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortraitDetail {
    /// From upright, brushed-out roots to a flatter sweep along the arch.
    pub brow_sweep: f32,
    /// Amount of exposed pink tissue towards the edges of the sclera.
    pub sclera_flush: f32,
    /// Contrast of the collarette and radial iris fibres.
    pub iris_contrast: f32,
    /// Colour of the vermilion relative to the surrounding skin.
    pub lip_chroma: f32,
    /// Central tubercle prominence after fitting the wearer's smile and lips.
    pub lip_curve: f32,
    /// Chroma of the diffuse skin colour, independent of its value and hue.
    pub skin_chroma: f32,
}
impl PortraitDetail {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"Portrait"));
        Self {
            brow_sweep: r.random(),
            sclera_flush: r.random::<f32>().powi(2),
            iris_contrast: r.random(),
            lip_chroma: r.random(),
            lip_curve: r.random(),
            skin_chroma: r.random(),
        }
    }
    fn valid(self) -> bool {
        [
            self.brow_sweep,
            self.sclera_flush,
            self.iris_contrast,
            self.lip_chroma,
            self.lip_curve,
            self.skin_chroma,
        ]
        .into_iter()
        .all(|v| (0.0..=1.).contains(&v))
    }
}

/// Fit motion to the wearer's neutral face. Kept independent of the stream
/// for pigment, expression, hair and body shape.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortraitFit {
    /// Fraction of the closing movement supplied by the upper lid.
    pub upper_lid_share: f32,
    /// Contact of the lips at rest, from relaxed to pressed.
    pub lip_pressure: f32,
    /// Absent on saved portraits with the earlier pigment charts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<PortraitDetail>,
}
impl PortraitFit {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"FaceFit1"));
        Self {
            upper_lid_share: r.random_range(0.73..0.84),
            lip_pressure: r.random(),
            detail: Some(PortraitDetail::sample(seed)),
        }
    }
    pub(super) fn valid(self) -> bool {
        (0.70..=0.85).contains(&self.upper_lid_share)
            && (0.0..=1.0).contains(&self.lip_pressure)
            && self.detail.is_none_or(PortraitDetail::valid)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FaceProgram {
    /// Absent on saved portraits with the original lash and lip motion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub portrait: Option<PortraitFit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eyewear: Option<super::eyewear::EyewearProgram>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complexion: Option<super::finishes::Complexion>,
    /// Absent in saved faces that use Anny's original UVs and polygonal irises.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optics: Option<super::eyes::EyeOptics>,
    pub iris: [f32; 3],
    pub brow_width: f32,
    pub brow_thickness: f32,
    pub brow_arch: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brow_rise_m: Option<f32>,
    pub lip_tint: f32,
    pub stubble: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub groom: Option<super::grooming::FacialGroom>,
    pub frame_metallic: f32,
    pub frame_color: [f32; 3],
}
impl Default for FaceProgram {
    fn default() -> Self {
        Self {
            portrait: None,
            eyewear: None,
            optics: None,
            complexion: None,
            iris: [0.18, 0.12, 0.07],
            brow_width: 0.041,
            brow_thickness: 0.0045,
            brow_arch: 0.004,
            brow_rise_m: None,
            lip_tint: 0.5,
            groom: None,
            stubble: 0.0,
            frame_metallic: 0.0,
            frame_color: [0.08, 0.07, 0.06],
        }
    }
}
impl FaceProgram {
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x464143454445544c);
        let iris = super::eyes::pigment(rng.random(), rng.random(), rng.random());
        let frame = Color::hsl(
            rng.random_range(0.0..360.0),
            rng.random_range(0.0..0.45),
            rng.random_range(0.035..0.28),
        )
        .to_srgba();
        let mut face = Self {
            eyewear: None,
            portrait: Some(PortraitFit::sample(seed)),
            optics: Some(super::eyes::EyeOptics::sample(seed)),
            complexion: Some(super::finishes::Complexion::sample(seed)),
            iris,
            brow_width: rng.random_range(0.034..0.050),
            brow_thickness: rng.random_range(0.0036..0.0082),
            brow_arch: rng.random_range(0.0008..0.0065),
            brow_rise_m: Some(stream(seed, 0x42524f5752495345).random_range(0.0115..0.0215)),
            lip_tint: rng.random_range(0.1..0.85),
            groom: None,
            stubble: if rng.random_bool(0.25) {
                rng.random_range(0.25..0.9)
            } else {
                0.0
            },
            frame_metallic: if rng.random_bool(0.35) {
                rng.random_range(0.7..1.0)
            } else {
                0.0
            },
            frame_color: [frame.red, frame.green, frame.blue],
        };
        face.groom = (face.stubble > 0.).then(|| super::grooming::FacialGroom::sample(seed));
        face.eyewear = Some(super::eyewear::EyewearProgram::sample(
            seed,
            face.frame_metallic,
        ));
        if face.frame_metallic > 0.5 {
            face.frame_color = super::eyewear::metal_tint(seed, face.frame_color);
        }
        face
    }
}
fn default_sleeve() -> f32 {
    0.95
}
fn default_hem() -> f32 {
    0.14
}
fn default_weave_scale() -> f32 {
    1.0
}
impl Appearance {
    // A contrast panel can change colour without changing the knitted
    // structure or sheen. The exposed underlayer of a jacket is separate.
    fn yarn_surface(&self, surface: HumanSurface) -> HumanSurface {
        if surface == HumanSurface::Shirt && self.garment.upper_panels.is_some() {
            HumanSurface::Top
        } else {
            surface
        }
    }
    pub(super) fn yarn_lustre(&self, surface: HumanSurface) -> Option<f32> {
        let [top, inner, legwear] = self.layers.as_ref()?.yarn_lustre?;
        match self.yarn_surface(surface) {
            HumanSurface::Top | HumanSurface::Seam => Some(top),
            HumanSurface::Shirt => Some(inner),
            HumanSurface::Trousers => Some(legwear),
            _ => None,
        }
    }
    pub(crate) fn cloth_grain(&self, surface: HumanSurface) -> (f32, f32, f32) {
        self.layers
            .as_ref()
            .and_then(|f| f.cloth(self.yarn_surface(surface)))
            .unwrap_or((self.weave_scale, self.weave_rotation, self.cloth_roughness))
    }
    pub(crate) fn weave_uv_transform(&self, surface: HumanSurface) -> bevy::math::Affine2 {
        let (scale, angle, _) = self.cloth_grain(surface);
        bevy::math::Affine2::from_scale_angle_translation(Vec2::splat(scale), angle, Vec2::ZERO)
    }

    pub fn sample(seed: u64) -> Self {
        Self::sample_dressed(seed, HumanOutfit::Shirt)
    }
    pub(super) fn sample_dressed(seed: u64, outfit: HumanOutfit) -> Self {
        let mut rng = stream(seed, 46);
        let base = wardrobe::base_dyes(&mut rng);
        let mut layers = super::finishes::LayerFinishes::sample(seed);
        let ([top, trousers], same_fabric) =
            wardrobe::coordinate(seed, outfit, base, &mut layers.shirt);
        let mut pigment = stream(seed, 0x48414952544f4e45);
        let (base, brow_value) = silver::base_pigment(&mut rng, &mut pigment);
        let hair = silver::tone(base, &mut pigment);
        let ease = match outfit {
            HumanOutfit::Tee | HumanOutfit::Polo => 0.004..0.019,
            HumanOutfit::Knitwear | HumanOutfit::Shirt => 0.006..0.024,
            HumanOutfit::Blazer | HumanOutfit::Cardigan => 0.013..0.030,
        };
        let body = super::morphology::BodyProgram::sample(seed);
        let (hair_grey, silver_hair) = SilverHair::sample(seed, body.age);
        let mut appearance = Self {
            layers: Some(layers),
            form: Some(super::form::SurfaceForm::sample(seed)),
            melanin: rng.random_range(0.0..1.0),
            blood_tint: rng.random_range(0.015..0.09),
            skin_roughness: rng.random_range(0.52..0.73),
            top,
            trousers,
            hair,
            brow_value: Some(brow_value),
            garment_ease: rng.random_range(ease),
            fold_amplitude: rng.random_range(0.0008..0.004),
            fold_frequency: rng.random_range(25.0..65.0),
            cloth_roughness: rng.random_range(0.73..0.97),
            hair_length: rng.random_range(0.006_f32.ln()..0.11_f32.ln()).exp(),
            hair_part: rng.random_range(-0.6..0.6),
            hair_curl: rng.random_range(0.0..0.06),
            sleeve_coverage: rng.random_range(0.0..1.0),
            hem_fraction: rng.random_range(0.06..0.23),
            weave_scale: rng.random_range(0.55..1.85),
            weave_rotation: rng.random_range(-0.4..0.4),
            garment: super::garments::GarmentProgram::sample_for(seed, outfit),
            face: FaceProgram::sample(seed),
            hair_volume: rng.random_range(0.55..1.65),
            hairline_raise: rng.random_range(-0.015..0.042),
            hair_grey,
            silver_hair,
            footwear: super::footwear::FootwearProgram::sample(seed),
            hair_program: super::hair::HairProgram::sample(seed),
            body_gender: None,
            body_program: Some(body),
        };
        if same_fabric {
            // A two-piece suit is cut from one bolt, even when the
            // trousers have faded differently. Leave the shirt independent.
            let fabric = appearance.layers.as_mut().unwrap();
            fabric.solid_dyes = Some([true; 2]);
            fabric.roughness[0] = appearance.cloth_roughness;
            fabric.weave_scale[0] = appearance.weave_scale;
            fabric.weave_angle[0] = appearance.weave_rotation;
            if let Some(light) = &mut fabric.yarn_lustre {
                light[2] = light[0];
            }
        }
        appearance
    }
    pub(super) fn button_finish(&self) -> Option<super::garments::ButtonFinish> {
        // The older partitioned eye shares Detail with the fasteners.
        self.face.optics?;
        self.layers.as_ref()?;
        self.garment.buttons
    }

    fn skin_color(&self, surface: HumanSurface) -> [f32; 3] {
        // Continuous pigmentation, in sRGB. This is an appearance prior, not a
        // spectral skin model or a claim of subsurface transport accuracy.
        let t = self.melanin;
        let skin = [
            0.92 * (1.0 - t) + 0.29 * t,
            0.74 * (1.0 - t) + 0.145 * t,
            0.61 * (1.0 - t) + 0.09 * t,
        ];
        let mut skin = self.face.complexion.as_ref().map_or(skin, |c| c.tint(skin));
        let detail = self.face.portrait.and_then(|f| f.detail);
        // Apply the blood tint before varying chroma at the same sRGB luma.
        // Earlier lip and beard colours used the untinted skin as their base.
        if surface == HumanSurface::Skin || detail.is_some() {
            skin[1] *= 1. - self.blood_tint * 0.3;
            skin[2] *= 1. - self.blood_tint * 0.1;
        }
        if let Some(fit) = detail {
            let value = 0.2126 * skin[0] + 0.7152 * skin[1] + 0.0722 * skin[2];
            let chroma = 0.62 + 0.43 * fit.skin_chroma;
            skin.map(|c| value + chroma * (c - value))
        } else {
            skin
        }
    }

    pub fn color(&self, surface: HumanSurface) -> Option<Color> {
        let rgb = match surface {
            HumanSurface::Skin => self.skin_color(surface),
            HumanSurface::Lip => {
                let skin = self.skin_color(surface);
                [
                    skin[0] * (0.92 - self.face.lip_tint * 0.10),
                    skin[1] * (0.84 - self.face.lip_tint * 0.28),
                    skin[2] * (0.86 - self.face.lip_tint * 0.22),
                ]
            }
            HumanSurface::Top => self.top,
            HumanSurface::Detail => self.button_finish()?.color(self.top),
            HumanSurface::Seam => self.top.map(|v| v * 0.86),
            HumanSurface::Shirt => {
                let dye = self.layers.as_ref().map_or([0.87, 0.88, 0.86], |f| f.shirt);
                self.garment.upper_panels.map_or(dye, |p| {
                    std::array::from_fn(|i| self.top[i] + p.dye_contrast * (dye[i] - self.top[i]))
                })
            }
            HumanSurface::Eye if self.face.optics.is_some() => [1.; 3],
            HumanSurface::Iris => self.face.iris,
            HumanSurface::Trousers => self.trousers,
            HumanSurface::Socks => self.garment.legwear?.socks?.dye,
            HumanSurface::Hair | HumanSurface::Brow if self.silver_hair.is_some() => {
                let silver = self.silver_hair?;
                if let (HumanSurface::Brow, Some(value)) = (surface, self.brow_value) {
                    silver.mix(
                        self.hair.map(|v| v * value),
                        self.hair_grey * silver.brow_share,
                    )
                } else {
                    silver.mix(self.hair, self.hair_grey)
                }
            }
            HumanSurface::Brow if self.brow_value.is_some() => {
                let grey = self.hair_grey * 0.62;
                self.hair
                    .map(|v| v * self.brow_value.unwrap_or(1.) * (1. - grey) + 0.56 * grey)
            }
            HumanSurface::Hair | HumanSurface::Brow => self
                .hair
                .map(|v| v * (1.0 - self.hair_grey * 0.65) + 0.56 * self.hair_grey),
            HumanSurface::FacialHair if self.face.groom.is_some() => {
                let skin = self.skin_color(surface);
                let groom = self.face.groom.unwrap();
                let grey = self.hair_grey + (1. - self.hair_grey) * groom.silver;
                let density = if groom.style == super::grooming::FacialHairStyle::Stubble {
                    self.face.stubble * 0.72
                } else {
                    0.56 + self.face.stubble * 0.38
                };
                let pigment = self.silver_hair.map_or_else(
                    || self.hair.map(|v| v * (1. - grey) + 0.63 * grey),
                    |mix| mix.mix(self.hair, grey),
                );
                std::array::from_fn(|i| skin[i] + (pigment[i] - skin[i]) * density)
            }
            HumanSurface::FacialHair => {
                let skin = self.skin_color(surface);
                std::array::from_fn(|i| {
                    skin[i] * (1.0 - self.face.stubble * 0.65)
                        + self.hair[i] * self.face.stubble * 0.65
                })
            }
            HumanSurface::Eyewear => self.face.frame_color,
            HumanSurface::Shoes => self.footwear.upper_color,
            HumanSurface::Sole => self.footwear.sole_color,
            HumanSurface::ShoeDetail => self
                .footwear
                .construction
                .as_ref()
                .map_or(self.footwear.sole_color, |c| c.fastening_color),
            _ => return None,
        };
        Some(Color::srgb(rgb[0], rgb[1], rgb[2]))
    }
}
