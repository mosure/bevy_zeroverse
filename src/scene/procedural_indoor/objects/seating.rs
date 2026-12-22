//! Modular upholstery: armchairs, loveseats, sofas and left/right chaise returns.
use super::*;
pub(crate) mod foundation;
pub(crate) mod pillows;
pub(crate) mod places;
pub mod recliner;
mod structure;
pub(crate) mod tailoring;
#[cfg(test)]
mod tests;
mod upholstery;

#[derive(Debug, serde::Serialize)]
pub struct SofaProgram {
    pub modules: usize,
    pub chaise: bool,
    pub left_return: bool,
    pub arm_width: f32,
    pub seat_height: f32,
    pub cushion: f32,
    pub leg_height: f32,
    pub roundness: f32,
    pub back_tilt: f32,
    pub upholstery: Surface,
    pub exposed_frame: bool,
    pub pillows: bool,
    pub cushion_crown: f32,
    pub cushion_dish_m: f32,
    pub seam_radius_m: f32,
    pub module_asymmetry: f32,
    pub cushion_gap_m: f32,
    pub arm_rise_m: f32,
    pub arm_crown: f32,
    pub arm_roundness: f32,
    pub pillow_width_m: f32,
    pub pillow_roll: f32,
    /// Track, rolled, swept, open bentwood, flared shell, or armless.
    pub arm_style: u8,
    /// Tapered feet, hairpins, sleds, plinth, pedestal/rails, or block feet.
    pub base_style: u8,
    /// Loose cushion, lumbar split, channels, bolster crest, or exposed rails.
    pub back_style: u8,
    /// Individual cushions, continuous bench, or split front bolster.
    pub seat_style: u8,
    pub arm_sweep_m: f32,
    pub back_division: f32,
    pub recliner: bool,
    /// Static mechanism position; never creates a per-frame system.
    pub recliner_extension: f32,
    /// Independent back/seat subdivisions avoid one back pad per seat always.
    pub back_modules: usize,
    pub back_padding_m: f32,
    pub back_channel_pitch_m: f32,
    pub back_arch: f32,
    pub return_depth_m: f32,
    pub double_return: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tailoring: Option<tailoring::Tailoring>,
}
pub fn parameters(o: &IndoorObject) -> SofaProgram {
    parameters_at(o, super::super::layout::GENERATOR_VERSION)
}

pub(crate) fn parameters_at(o: &IndoorObject, version: u32) -> SofaProgram {
    let mut rng = stream(o.seed, 3031);
    let mut p = SofaProgram {
        modules: if o.kind == ObjectKind::Chair {
            1
        } else {
            (o.size.x / rng.random_range(0.62..0.93))
                .round()
                .clamp(1., 5.) as usize
        },
        chaise: o.kind == ObjectKind::Sofa && o.size.z > 1.25,
        left_return: rng.random_bool(0.5),
        arm_width: rng.random_range(0.065..0.17_f32).min(o.size.x * 0.17),
        seat_height: if o.kind == ObjectKind::Chair {
            super::chairs::seat_surface_height(o, version)
        } else {
            rng.random_range(0.41..0.48)
        },
        cushion: rng.random_range(0.075..0.145),
        leg_height: rng.random_range(0.07..0.18),
        roundness: rng.random_range(0.025..0.075),
        back_tilt: rng.random_range(-0.06..0.14),
        upholstery: [Surface::Fabric, Surface::FabricAlt, Surface::Leather][rng.random_range(0..3)],
        exposed_frame: rng.random_bool(0.35),
        pillows: rng.random_bool(0.65),
        cushion_crown: rng.random_range(2.8..4.7),
        cushion_dish_m: rng.random_range(0.003..0.014),
        seam_radius_m: rng.random_range(0.0015..0.0030),
        module_asymmetry: rng.random_range(0.03..0.24),
        cushion_gap_m: rng.random_range(0.008..0.028),
        arm_rise_m: rng.random_range(0.12..0.23),
        arm_crown: rng.random_range(2.2..4.8),
        arm_roundness: rng.random_range(2.2..6.8),
        pillow_width_m: rng.random_range(0.24..0.34),
        pillow_roll: rng.random_range(-0.26..0.26),
        arm_style: 0,
        base_style: 0,
        back_style: 0,
        seat_style: 0,
        arm_sweep_m: 0.,
        back_division: 0.,
        recliner: is_recliner(o),
        recliner_extension: 0.,
        back_modules: 1,
        back_padding_m: 0.18,
        back_channel_pitch_m: 0.18,
        back_arch: 0.,
        return_depth_m: o.size.z.min(0.94),
        double_return: false,
        tailoring: None,
    };
    let mut structure = stream(o.seed, 6434);
    p.arm_style = structure.random_range(0..6);
    p.base_style = structure.random_range(0..6);
    p.back_style = structure.random_range(0..5);
    p.seat_style = structure.random_range(0..3);
    if (p.chaise || p.modules == 1) && p.seat_style == 1 {
        // A continuous rectangular bench cannot cover a sectional's void.
        p.seat_style = 0;
    }
    p.arm_sweep_m = structure.random_range(0.035..0.09);
    p.back_division = structure.random_range(0.32..0.55);
    p.recliner_extension = structure.random_range(0.0..1.0);
    let mut shaping = stream(o.seed, 0x534f464153484150);
    p.back_modules = if o.kind == ObjectKind::Chair {
        1
    } else {
        shaping.random_range(1..=p.modules.saturating_add(1).min(6))
    };
    p.back_padding_m = shaping.random_range(0.095..0.215);
    p.back_channel_pitch_m = shaping.random_range(0.09..0.26);
    p.back_arch = shaping.random_range(0.0..0.32);
    p.return_depth_m = shaping.random_range(0.78_f32..1.08).min(o.size.z);
    p.double_return = p.chaise && p.modules >= 3 && o.size.x > 2.4 && shaping.random_bool(0.24);
    if p.arm_style == 5 && !p.recliner {
        p.arm_width = 0.025;
    }
    if p.recliner {
        // These are the realized dedicated recliner constructions.
        p.arm_style %= 3;
        p.back_style = 1;
        p.seat_style = 0;
        p.pillows = false;
    }
    if version >= super::chairs::OCCUPIED_LOUNGE && o.kind == ObjectKind::Chair && !p.recliner {
        // A short tub chair uses a slimmer fitted back. A full sofa cushion
        // on a shallow pan can use up an entire third of the seating depth.
        let compact = ((0.84 - o.size.z) / 0.21).clamp(0., 1.);
        p.back_padding_m *= 1. - compact * 0.38;
        p.back_tilt *= 1. - compact * 0.53;
    }
    if version >= tailoring::INTRODUCED {
        p.tailoring = Some(tailoring::fit(o, &mut p));
    }
    p
}

impl SofaProgram {
    fn return_on(&self, left: bool) -> bool {
        self.chaise && (self.double_return || left == self.left_return)
    }

    fn end_allowances(&self) -> [f32; 2] {
        let Some(end) = self.tailoring.as_ref().and_then(|t| t.return_end) else {
            return [self.arm_width; 2];
        };
        [true, false].map(|left| {
            if (self.return_on(left) && end == tailoring::ReturnEnd::Open)
                || (!self.return_on(left) && self.arm_style == 5)
            {
                0.025
            } else {
                self.arm_width
            }
        })
    }

    fn case_cover(&self) -> Surface {
        self.tailoring
            .as_ref()
            .map_or(self.upholstery, |t| t.case_cover)
    }
}

pub(super) fn audit_program(o: &IndoorObject) -> serde_json::Value {
    let p = parameters(o);
    let mut data = serde_json::json!(p);
    let widths = module_widths_for(o, &p);
    if p.tailoring.is_some() && !p.recliner {
        let mut bays = Vec::with_capacity(p.back_modules);
        tailoring::back_bays(o, &p, &widths, |x, w| {
            bays.push(serde_json::json!({
                "center_x_m": x, "width_m": w
            }))
        });
        data["back_bays"] = serde_json::json!(bays);
        data["end_allowances_m"] = serde_json::json!(p.end_allowances());
    }
    if o.kind == ObjectKind::Sofa {
        data["throw_cushions"] = serde_json::json!(pillows::metadata(o, &p, &widths));
    }
    data["foundation"] = foundation::Foundation::new(o, &p, &widths).metadata();
    data
}

/// A desk tub chair shares the padded arms and back of a lounge chair,
/// with a shorter cushion for an upright posture. Leave the back against
/// the same point in the aisle and take all the depth off the front.
/// The installed footprint is a subset of the space already checked.
pub(crate) fn fit_work_chair(o: &mut IndoorObject) {
    if o.variant != 8 || is_recliner(o) {
        return;
    }
    let depth = o.size.z;
    let mut rng = stream(o.seed, u64::from_le_bytes(*b"TubDepth"));
    // Vary the usable pan independently of the wider lounge frame.
    let working = rng.random_range(0.628..0.706) + (depth - 0.77).max(0.) * 0.22;
    let reduction = (depth - working).max(0.);
    o.size.z -= reduction;
    o.position += o.transform().rotation * Vec3::Z * (reduction * 0.5);
}

pub(super) fn armchair_pan(o: &IndoorObject) -> super::chairs::PanSize {
    upholstery::pan(o.size.z)
}

pub fn is_recliner(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::Chair
        && o.variant == 8
        && o.size.z >= 1.12
        && o.size.y >= 1.02
        && recliner::selected(o.seed)
}
/// Realized cushion module widths, shared with qualification metrics.
/// Normalization reserves both arm structures and keeps asymmetric cushions
/// physically contained in the same nominal sofa footprint.
pub fn module_widths(o: &IndoorObject) -> Vec<f32> {
    module_widths_for(o, &parameters(o))
}
pub(crate) fn module_widths_for(o: &IndoorObject, p: &SofaProgram) -> Vec<f32> {
    let mut rng = stream(o.seed, 3032);
    let weights: Vec<_> = (0..p.modules)
        .map(|_| rng.random_range(1. - p.module_asymmetry..1. + p.module_asymmetry))
        .collect();
    let total: f32 = weights.iter().sum();
    let [left, right] = p.end_allowances();
    let inner = o.size.x - (left + right);
    weights.into_iter().map(|w| w / total * inner).collect()
}

/// Shared by geometry and loose-cushion support queries.
fn module_depth(o: &IndoorObject, p: &SofaProgram, index: usize) -> f32 {
    if !p.chaise
        || index == if p.left_return { 0 } else { p.modules - 1 }
        || (p.double_return && (index == 0 || index + 1 == p.modules))
    {
        o.size.z
    } else {
        p.return_depth_m
    }
}

/// Metric dimensions sampled before placement, including compact loveseats and
/// deep returns. No rescaling after a clearance rejection.
pub(crate) fn dimensions(r: &mut impl rand::Rng) -> Vec3 {
    dimensions_for_bay(r, 3.45, 0.32)
}

pub(crate) fn dimensions_for_bay(
    r: &mut impl rand::Rng,
    width_limit: f32,
    chaise_chance: f64,
) -> Vec3 {
    use super::super::domain::metric_quantiles;
    // Condition the product distribution on the available wall before sampling.
    // Even in a very wide lounge, smaller products remain possible.
    let width_scale = (width_limit.min(3.45) - 1.25) / (3.45 - 1.25);
    let widths = [1.25, 1.50, 2.16, 3.05, 3.45].map(|w| 1.25 + (w - 1.25) * width_scale);
    let width = metric_quantiles(r, widths);
    Vec3::new(
        width,
        metric_quantiles(r, [0.76, 0.79, 0.88, 1.03, 1.12]),
        if width > 2.0 && r.random_bool(chaise_chance) {
            metric_quantiles(r, [1.35, 1.42, 1.64, 1.91, 2.05])
        } else {
            metric_quantiles(r, [0.78, 0.82, 0.93, 1.06, 1.15])
        },
    )
}
pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = parameters_at(o, version);
    build_program(a, o, p, version);
}

fn build_program(a: &mut Assembly, o: &IndoorObject, p: SofaProgram, version: u32) {
    if p.recliner {
        recliner::build(a, o, &p);
        return;
    }
    let s = o.size;
    let base_depth = if p.chaise { p.return_depth_m } else { s.z };
    // Unequal cushions are sampled as a normalized construction programme,
    // leaving the outer footprint and seating datum exactly unchanged.
    let widths = module_widths_for(o, &p);
    foundation::Foundation::new(o, &p, &widths).build(a, o, &p);
    upholstery::seats(o, &p, &widths, |center, size| {
        upholstery::seat(a, o, &p, center, size)
    });
    tailoring::back_bays(o, &p, &widths, |x, width| {
        upholstery::back(a, o, &p, x, width, p.seat_height - p.cushion);
    });
    structure::arms(a, o, &p, base_depth);
    pillows::build(a, o, &p, &widths, version);
}
