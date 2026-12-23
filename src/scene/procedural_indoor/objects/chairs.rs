//! Seat construction, support geometry and occupant placement use the installed pan height.
use super::*;

pub const FAMILIES: u32 = 10;
/// Freestanding armless rehearsal chair with a full-width seat and no writing tablet.
pub(crate) const ENSEMBLE_CHAIR: u32 = 12;
mod armrests;
pub use armrests::{ArmPad, ArmPadStock};
mod audience;
mod back;
mod back_mount;
mod laminate;
pub use back_mount::{BackMount, BackMountStyle};
mod base;
mod bearing;
pub(crate) use bearing::SeatBearing;
mod casters;
pub(crate) use casters::CasterStock;
mod fit;
mod floor;
pub(crate) use floor::heel_limits;
mod formed;
mod profile;
pub(crate) use profile::BackSpace;
mod runners;
mod seat;
pub mod stool;
mod swivel;
pub use swivel::{CastSpoke, DiscFoot, GasLift, Grip, ReleaseLever, SwivelPedestal};
mod tension;
pub use tension::{TensionBack, TensionInfill, WebbingDirection};
#[cfg(test)]
mod tests;
pub(crate) mod underframe;
mod upper;
pub use audience::is_folded;
pub(crate) use audience::TeachingSeat;
pub(crate) use fit::view_supports;

fn seat_material(o: &IndoorObject, detail: &mut rand_chacha::ChaCha8Rng) -> Surface {
    match o.variant % FAMILIES {
        3 => {
            if detail.random_bool(0.60) {
                Surface::Wood
            } else {
                Surface::FabricAlt
            }
        }
        4 => {
            if detail.random_bool(0.70) {
                Surface::Plastic
            } else {
                Surface::Fabric
            }
        }
        9 => {
            if detail.random_bool(0.70) {
                Surface::Leather
            } else {
                Surface::FabricAlt
            }
        }
        _ => [Surface::Fabric, Surface::FabricAlt, Surface::Leather][detail.random_range(0..3)],
    }
}

/// A loose cushion is viable under a gallery. Prefer the unpadded
/// timber or moulded seat stock when the chair is out in the weather.
pub(crate) fn bare_seat(o: &IndoorObject) -> bool {
    matches!(
        seat_material(o, &mut stream(o.seed, 6430)),
        Surface::Wood | Surface::Plastic
    )
}

/// The formed shell is centred. Upholstery sits a little forward of the
/// support frame. Derive the bearing and the lip before building the chair.
#[derive(Clone, Copy)]
pub(in crate::scene::procedural_indoor) struct PanSize {
    pub depth: f32,
    pub front: f32,
}

pub(in crate::scene::procedural_indoor) fn upright_pan(chair: &IndoorObject) -> PanSize {
    let depth = pan_depth(chair, fit::Fit::sample(chair).0.seat_depth_fraction);
    let formed = matches!(chair.variant, 3 | 4)
        && FormedSeat::applies(chair, seat_material(chair, &mut stream(chair.seed, 6430)));
    let front = depth * 0.5 + if formed { 0. } else { seat::PAD_FORWARD };
    PanSize { depth, front }
}

pub(crate) const OCCUPIED_LOUNGE: u32 = 513;

/// The same bearing is used for placement, animation and validation.
/// A foot rail, a folding tablet and a recliner have their own supports.
pub(in crate::scene::procedural_indoor) fn occupied_pan(
    chair: &IndoorObject,
    version: u32,
) -> Option<PanSize> {
    if version < super::super::humans::poses::PAN_VERSION || chair.kind != ObjectKind::Chair {
        return None;
    }
    match chair.variant {
        0..=5 | 9 => Some(upright_pan(chair)),
        ENSEMBLE_CHAIR if version >= OCCUPIED_LOUNGE => {
            let depth = TeachingSeat::fit(chair, version).seat_depth;
            Some(PanSize {
                depth,
                front: depth * 0.5,
            })
        }
        8 if version >= OCCUPIED_LOUNGE && !super::seating::is_recliner(chair) => {
            Some(super::seating::armchair_pan(chair))
        }
        _ => None,
    }
}

fn pan_depth(chair: &IndoorObject, fraction: f32) -> f32 {
    (chair.size.z * fraction).min(0.55)
}
pub use formed::{FormedSeat, SeatStock};
pub(crate) use runners::INTRODUCED as RUNNER_VERSION;
pub use runners::{RunnerSection, RunnerStock};

/// Nominal floor footprint in metres. Seats ordered for one table share
/// product proportions. An independently selected replacement can differ.
pub(crate) fn footprint(family: u32, collection: u64, instance: u64) -> Vec2 {
    let mut item = stream(instance, 0x4348_4149_5253_495a);
    let product = if item.random_bool(0.85) {
        collection
    } else {
        instance
    };
    let mut r = stream(product, 0x4348_4149_5246_4954 + u64::from(family));
    let (compact, large) = match family % FAMILIES {
        6 | 7 => (Vec2::new(0.48, 0.48), Vec2::new(0.67, 0.66)),
        2..=4 => (Vec2::new(0.54, 0.54), Vec2::new(0.71, 0.72)),
        _ => (Vec2::new(0.60, 0.58), Vec2::new(0.80, 0.80)),
    };
    let scale = r.random::<f32>();
    let proportions = Vec2::new(scale, 0.50 * scale + 0.50 * r.random::<f32>());
    compact + (large - compact) * proportions
}

const UPRIGHT_SEAT_HEIGHT: f32 = 0.47;

pub(crate) const METRIC_SEAT_VERSION: u32 = 345;
pub(crate) const LOUNGE_SEAT_VERSION: u32 = 346;

/// A rug can lift one end of a workstation slightly. A step between a
/// dining or desk chair and its work surface makes the group unusable.
pub(crate) fn working_floor_fits(chair: &IndoorObject, table: &IndoorObject, version: u32) -> bool {
    if matches!(chair.variant, 6 | 7) {
        stool::same_floor(chair, table)
    } else if table.kind == ObjectKind::CoffeeTable
        && version >= super::super::program::SOCIAL_SPACE_VERSION
    {
        (chair.position.y - table.position.y).abs() <= 0.05
    } else {
        version < METRIC_SEAT_VERSION
            || !matches!(table.kind, ObjectKind::Desk | ObjectKind::Table)
            || (chair.position.y - table.position.y).abs() <= 0.05
    }
}

/// The surface height determines whether the hands can rest there, even
/// when a café or task chair has been pulled over to a low table.
pub(crate) fn at_low_table(chair: &IndoorObject, table: &IndoorObject, version: u32) -> bool {
    table.kind == ObjectKind::CoffeeTable
        && (version >= super::super::program::SOCIAL_SPACE_VERSION
            || (version >= OCCUPIED_LOUNGE && chair.variant == 8))
}

/// The height of the occupied seat pan above its own floor. A gas-lift chair
/// can be set independently of its neighbours. Fixed school and auditorium
/// stock follows its row's product dimensions with a smaller individual spread.
pub(crate) fn installed_seat_height(o: &IndoorObject, version: u32) -> Option<f32> {
    if version < METRIC_SEAT_VERSION || o.kind != ObjectKind::Chair {
        return None;
    }
    use super::super::domain::{metric_quantile, seed_unit};
    let u = seed_unit(o.seed ^ u64::from_le_bytes(*b"SeatElev")) as f32;
    match o.variant {
        0 | 1 | 5 | 9 => Some(metric_quantile(u, [0.39, 0.412, 0.458, 0.506, 0.536])),
        2..=4 => {
            // Matching fixed frames share their stock size; a replacement
            // may carry a different frame. The lot comes from geometry, so
            // recolouring a chair cannot change its height.
            let product = if seed_unit(o.seed ^ u64::from_le_bytes(*b"SeatPair")) < 0.83 {
                o.interaction_target.map(|id| {
                    u64::from(o.size.x.to_bits()) << 32
                        ^ u64::from(o.size.z.to_bits())
                        ^ (id as u64).rotate_left(19)
                        ^ u64::from(o.variant)
                })
            } else {
                None
            };
            let v = product.map_or(u, |key| {
                seed_unit(key ^ u64::from_le_bytes(*b"SeatSize")) as f32
            });
            Some(metric_quantile(v, [0.415, 0.431, 0.455, 0.479, 0.499]))
        }
        8 if version >= LOUNGE_SEAT_VERSION => {
            // Lounge cushions sit lower on average. A reclining mechanism
            // needs a little more space below the seat for its footrest links.
            let stock = if super::seating::is_recliner(o) {
                [0.421, 0.436, 0.463, 0.488, 0.505]
            } else {
                [0.382, 0.403, 0.436, 0.477, 0.495]
            };
            Some(metric_quantile(u, stock))
        }
        10..=12 => {
            let size = ((o.size.y - 0.77) / 0.40).clamp(0., 1.);
            Some(0.443 + 0.033 * size + (u - 0.5) * 0.027)
        }
        _ => None,
    }
}

pub(crate) fn seat_surface_height(o: &IndoorObject, version: u32) -> f32 {
    if matches!(o.variant, 6 | 7) && version >= stool::FIT_VERSION {
        stool::seat(o)
    } else {
        installed_seat_height(o, version).unwrap_or(UPRIGHT_SEAT_HEIGHT)
    }
}

/// The existing human pelvis/back support contract is an upright seated pose.
/// Extended recliners need a reclined leg/torso fit and must not receive that pose.
pub(crate) fn supports_upright_occupant(o: &IndoorObject) -> bool {
    !is_folded(o) && !super::seating::is_recliner(o)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ChairProgram {
    /// Nominal central pan height above floor. Upholstery may have a shallow dish.
    pub seat_height_m: f32,
    pub back_construction: u8,
    pub armrests: bool,
    pub curvature: f32,
    pub taper: f32,
    pub shell_thickness: f32,
    pub recline: f32,
    pub arm_height: f32,
    pub spindle_pitch: f32,
    pub headrest: bool,
    pub lumbar: f32,
    pub shoulder_flare: f32,
    pub seat_roundness: f32,
    pub seat_width_fraction: f32,
    pub seat_depth_fraction: f32,
    pub back_width_fraction: f32,
    pub arm_pad_length: f32,
    pub base_radius_fraction: f32,
    pub leg_splay: f32,
    pub spoke_count: u32,
    pub seat_crown: f32,
    pub seat_dish_m: f32,
    pub frame_bend_m: f32,
    pub mesh_pitch_m: f32,
    pub arm_support: u8,
    pub arm_pad_width_m: f32,
    pub arm_pad_roundness: f32,
    pub headrest_width_fraction: f32,
    pub headrest_height_m: f32,
    pub headrest_curvature_m: f32,
    pub back_waist: f32,
    pub crest_rounding: f32,
    pub back_aperture: f32,
    pub slat_pitch_m: f32,
    pub seat_surface: Surface,
    pub back_surface: Surface,
    pub frame_surface: Surface,
    pub casters: bool,
    /// 0 straight spokes, 1 arched spokes, 2 cast blades, 3 disc,
    /// 4 tapered legs, 5 sled, 6 cantilever, 7 trestle.
    pub base_style: u8,
    /// 0 crowned cushion, 1 upholstered waterfall, 2 replaceable bolster,
    /// 3 pressed plywood, 4 carved timber, 5 moulded polymer.
    pub seat_style: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formed_seat: Option<FormedSeat>,
    /// 0 shaped shell, 1 oval pad, 2 split pad.
    pub headrest_style: u8,
    pub spoke_arch_m: f32,
    pub waterfall_drop_m: f32,
    pub front_bolster_fraction: f32,
    pub headrest_gap_m: f32,
    pub headrest_post_span: f32,
    pub back_panel_fraction: f32,
    pub back_gap_fraction: f32,
    pub mesh_roundness: f32,
}
pub fn parameters(o: &IndoorObject) -> ChairProgram {
    parameters_at(o, super::super::layout::GENERATOR_VERSION)
}

pub(crate) const DINING_FRAMES_VERSION: u32 = 564;

/// A manufacturing lot can specify a single catalogue frame or just a
/// finish. The seat pan and the clearances of its occupant stay individual.
pub(crate) fn frame_model(lot: u64) -> Option<u64> {
    use super::super::domain::seed_unit;
    let key = lot ^ u64::from_le_bytes(*b"SeatMill");
    (seed_unit(key) < 0.46).then_some(key)
}

pub(crate) fn parameters_at(o: &IndoorObject, version: u32) -> ChairProgram {
    let (fit, mut rng) = fit::Fit::sample(o);
    let seat_height_m = seat_surface_height(o, version);
    let mut detail = stream(o.seed, 6430);
    let seat_surface = seat_material(o, &mut detail);
    let model = o
        .finish_seed
        .filter(|_| {
            version >= DINING_FRAMES_VERSION
                && matches!(o.variant, 3 | 4)
                && o.interaction_target.is_some()
        })
        .and_then(frame_model);
    let initial_back = if let Some(key) = model {
        detail = stream(key, u64::from_le_bytes(*b"SeatBack"));
        detail.random_range(0..4)
    } else {
        fit.initial_back
    };
    let back_construction = match (o.variant % FAMILIES, initial_back) {
        // Keep structural/material combinations plausible. Wooden spindles are
        // a dining construction; executive backs have padded supporting shells.
        (3, _) if detail.random_bool(0.45) => 5,
        (0 | 1 | 5 | 9, _) if detail.random_bool(0.30) => 4,
        (9, choice) => 2 + choice % 2,
        (4, _) => 2,
        (3, 3) => 2,
        (family, 1) if family != 3 => 2,
        (_, choice) => choice,
    };
    let mut p = ChairProgram {
        seat_height_m,
        back_construction,
        armrests: fit.arms(o, version),
        curvature: fit.curvature,
        taper: fit.taper,
        shell_thickness: fit.shell_thickness,
        recline: fit.recline,
        arm_height: fit.arm_level(version) + (seat_height_m - UPRIGHT_SEAT_HEIGHT),
        spindle_pitch: fit.spindle_pitch,
        headrest: fit.headrest,
        lumbar: fit.lumbar,
        shoulder_flare: fit.shoulder_flare,
        seat_roundness: fit.seat_roundness,
        seat_width_fraction: fit.seat_width_fraction,
        seat_depth_fraction: fit.seat_depth_fraction,
        back_width_fraction: fit.back_width_fraction,
        arm_pad_length: fit.arm_pad_length,
        base_radius_fraction: rng.random_range(0.34..0.43),
        leg_splay: rng.random_range(0.04..0.16),
        spoke_count: if rng.random_bool(0.85) { 5 } else { 4 },
        seat_crown: rng.random_range(2.8..5.0),
        seat_dish_m: rng.random_range(0.002..0.010),
        frame_bend_m: rng.random_range(0.025..0.065),
        mesh_pitch_m: rng.random_range(0.035..0.060),
        arm_support: rng.random_range(0..3),
        arm_pad_width_m: rng.random_range(0.032..0.072),
        arm_pad_roundness: rng.random_range(2.2..7.8),
        headrest_width_fraction: rng.random_range(0.40..0.90),
        headrest_height_m: rng.random_range(0.075..0.19),
        headrest_curvature_m: rng.random_range(0.012..0.035),
        back_waist: detail.random_range(0.0..0.22),
        crest_rounding: detail.random_range(0.0..0.065),
        back_aperture: detail.random_range(0.06..0.19),
        slat_pitch_m: detail.random_range(0.055..0.12),
        seat_surface,
        back_surface: match o.variant % FAMILIES {
            3 => Surface::Wood,
            4 => Surface::Plastic,
            _ if back_construction == 0 => Surface::FabricAlt,
            _ => seat_surface,
        },
        frame_surface: match o.variant % FAMILIES {
            3 => Surface::WoodEdge,
            2 => Surface::Chrome,
            _ => {
                if detail.random_bool(0.22) {
                    Surface::Chrome
                } else {
                    Surface::Metal
                }
            }
        },
        casters: matches!(o.variant % FAMILIES, 0 | 1 | 5 | 9)
            && detail.random_bool(if o.variant % FAMILIES == 1 {
                0.25
            } else {
                0.88
            }),
        base_style: 0,
        seat_style: 0,
        formed_seat: None,
        headrest_style: 0,
        spoke_arch_m: 0.,
        waterfall_drop_m: 0.,
        front_bolster_fraction: 0.,
        headrest_gap_m: 0.,
        headrest_post_span: 0.,
        back_panel_fraction: 0.,
        back_gap_fraction: 0.,
        mesh_roundness: 4.,
    };
    // Independent construction stream: new choices do not perturb the shared
    // seating datum or reinterpret the long-standing family IDs.
    let mut structure = stream(model.unwrap_or(o.seed), 6432);
    let family = o.variant % FAMILIES;
    p.base_style = if matches!(family, 0 | 1 | 5 | 9) {
        structure.random_range(0..4)
    } else if family == 3 {
        [4, 5, 7][structure.random_range(0..3)]
    } else {
        structure.random_range(4..8)
    };
    p.casters &= p.base_style < 3;
    p.arm_support = structure.random_range(0..6);
    p.seat_style = structure.random_range(0..3);
    p.headrest_style = structure.random_range(0..3);
    p.spoke_arch_m = structure.random_range(0.018..0.065);
    p.waterfall_drop_m = structure.random_range(0.008..0.022);
    p.front_bolster_fraction = structure.random_range(0.19..0.32);
    if structure.random_bool(0.55) {
        p.back_construction = match family {
            3 => [5, 7, 9][structure.random_range(0..3)],
            4 => [2, 7, 9][structure.random_range(0..3)],
            _ => [6, 7, 8][structure.random_range(0..3)],
        };
    }
    if p.back_construction >= 6 {
        p.crest_rounding = p.crest_rounding.min(0.025);
        p.back_waist = p.back_waist.min(0.16);
    }
    let mut proportions = stream(o.seed, 0x434841495250524f);
    p.headrest_gap_m = proportions.random_range(0.020..0.065);
    p.headrest_post_span = proportions.random_range(0.28..0.72);
    p.back_panel_fraction = proportions.random_range(0.18..0.39);
    p.back_gap_fraction = proportions.random_range(0.10..0.29);
    p.mesh_roundness = proportions.random_range(2.4..6.8);
    if matches!(family, 0 | 1 | 5 | 9) && proportions.random_bool(0.60) {
        p.back_construction = if family != 9 && proportions.random_bool(0.55) {
            0
        } else {
            2
        };
        if p.back_construction == 0 {
            p.back_surface = Surface::FabricAlt;
        }
    }
    // Arms occupy the remainder of the sampled envelope, even for narrow
    // workstations.
    p.arm_pad_width_m = p
        .arm_pad_width_m
        .min((o.size.x * (1. - p.seat_width_fraction) - 0.080).max(0.024));
    if let Some(shell) = FormedSeat::sample(o, seat_surface, &mut proportions) {
        p.seat_style = shell.stock.style_id();
        p.formed_seat = Some(shell);
    }
    if version >= crate::scene::procedural_indoor::humans::poses::PAN_VERSION
        && matches!(o.variant, 0..=5 | 9)
    {
        p.fit_shell(o);
        if version >= OCCUPIED_LOUNGE {
            p.fit_rails(o);
        }
    }
    p
}

/// Both wooden and upholstered stools can be backless. Keep this decision
/// shared with placement bounds and reports instead of hiding it in mesh code.
pub fn is_backless(o: &IndoorObject) -> bool {
    if o.variant >= 10 {
        return false;
    }
    match o.variant % FAMILIES {
        6 => true,
        7 => stream(o.seed, 3041).random_bool(0.60),
        _ => false,
    }
}

/// Conservative local envelopes with free space above the front of the seat.
/// They bound the rendered shell, arms and base separately; lounge chairs retain
/// their full upholstered envelope. Mesh coverage is qualified in tests.
#[cfg(test)]
pub(crate) fn clearance_boxes(o: &IndoorObject) -> Vec<(Vec3, Vec3)> {
    clearance_boxes_at(o, super::super::layout::GENERATOR_VERSION)
}

pub(crate) fn clearance_boxes_at(o: &IndoorObject, version: u32) -> Vec<(Vec3, Vec3)> {
    let half = o.size * 0.5;
    if o.variant >= 10 {
        return audience::clearance_boxes_at(o, version);
    }
    let full = (
        Vec3::new(-half.x, 0., -half.z),
        Vec3::new(half.x, o.size.y, half.z),
    );
    if matches!(o.variant, 6 | 7) {
        return stool::clearance_boxes(o);
    }
    if o.variant % FAMILIES == 8 {
        return vec![full];
    }
    let seat = seat_surface_height(o, version);
    let lift = seat - UPRIGHT_SEAT_HEIGHT;
    let mut boxes = vec![(full.0, full.1.with_y(0.50 + lift))];
    let (p, _) = fit::Fit::sample(o);
    // A rear mounting can only move away from the worktop. Preserve
    // conservative insertion clearance, including the front of the stays.
    let depth = profile::Mount::fit(
        o,
        seat,
        p.shell_thickness,
        p.curvature,
        0.13 + p.recline.sin(),
        0.11,
    )
    .depth;
    let front = depth - p.recline.sin().abs() * o.size.y - 0.09;
    boxes.push((Vec3::new(-half.x, 0.48 + lift, front), full.1));
    if p.arms(o, version) {
        boxes.push((
            Vec3::new(-half.x, 0.42 + lift, -p.arm_pad_length * 0.5 - 0.013),
            Vec3::new(half.x, p.arm_level(version) + lift + 0.014, 0.18),
        ));
    }
    boxes
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if o.variant >= 10 {
        audience::build(a, o, version);
        return;
    }
    if matches!(o.variant % FAMILIES, 6 | 7) {
        stool::build(a, o, version);
        return;
    }
    if o.variant % FAMILIES == 8 {
        super::seating::build(a, o, version);
        return;
    }
    let program = parameters_at(o, version);
    let profile::Mount {
        padding,
        bottom: back_bottom,
        depth: back_depth,
    } = program.mounting(o, version);
    let width = program.pan_width(o);
    let depth = pan_depth(o, program.seat_depth_fraction);
    let seat = program.seat_height_m;
    let pan_bottom = seat - padding - 0.023;
    let mount = if let Some(shell) = &program.formed_seat {
        shell.build(a, &program, width, depth);
        // A bent tube running diagonally into a thin, raised seat can
        // pass through the sitter's thigh and float below the seat.
        // Pick up the side rail that carries the formed shell instead.
        (version >= OCCUPIED_LOUNGE).then(|| seat::Pan {
            half_span: formed::SIDE_STATION * width,
            bottom: formed::carrier_underside(program.base_style) + seat
                - UPRIGHT_SEAT_HEIGHT
                - 0.010,
        })
    } else {
        seat::build(
            a,
            &program,
            Vec2::new(width, depth),
            padding,
            o.seed,
            version,
        )
    };
    // Negative recline raises a curved rim above its unrotated datum.
    // Reserve that rise before constructing the frame, keeping metric thickness.
    let rise = (-program.recline.sin()).max(0.)
        * (program.curvature + program.shell_thickness + (o.size.y - back_bottom) * 0.13);
    let back_top = o.size.y
        - 0.018
        - rise
        - if program.headrest {
            program.headrest_gap_m + program.headrest_height_m + 0.012
        } else {
            0.0
        };
    let back_height = back_top - back_bottom;
    let back_width = width * program.back_width_fraction;
    let recline = program.recline;
    let back = Transform::from_xyz(0.0, back_bottom, back_depth)
        .with_rotation(Quat::from_rotation_x(recline));
    back::Backrest {
        size: Vec2::new(back_width, back_height),
        pose: back,
    }
    .install(a, o, &program, version, Vec2::new(width, depth), pan_bottom);
    use super::super::motion::{construction as motion, MotionKind};
    let family = o.variant % FAMILIES;
    let moving = matches!(family, 0 | 1 | 5 | 9) && a.motion_selected(MotionKind::Chair, o.seed);
    let pan = Vec2::new(width, depth);
    let swivel = program.swivel_pedestal(o, version);
    if let Some(fit) = &swivel {
        fit.upper(a, pan, pan_bottom);
    } else if program.base_style < 4 {
        base::tilt_control(a, width, depth, pan_bottom);
    }
    let mut upper = if moving {
        std::mem::take(&mut a.parts)
    } else {
        default()
    };
    base::build(a, o, &program, pan, pan_bottom, version, swivel.as_ref());
    let base = if moving {
        std::mem::replace(&mut a.parts, std::mem::take(&mut upper))
    } else {
        default()
    };
    upper::arms(
        a,
        &program,
        width,
        family,
        program.arm_pad(o, version),
        mount,
    );
    if moving {
        let policy = a.motion_policy.as_ref().unwrap();
        let mut r = stream(o.seed, 0x4348414952);
        let angle = r.random_range(0.35..1.0)
            * if r.random_bool(0.5) { 1. } else { -1. }
            * policy.chair_swivel_degrees.to_radians();
        let yaw = r.random_range(0.0..TAU);
        // Glides can be slid by a person, while the seat keeps its swivel joint.
        let travel =
            Vec3::new(yaw.cos(), 0., yaw.sin()) * r.random_range(0.25..1.) * policy.chair_travel_m;
        let top = Assembly {
            parts: std::mem::take(&mut a.parts),
            ..default()
        };
        a.articulated(
            top,
            motion::rigid(
                MotionKind::Chair,
                o.seed,
                Vec3::ZERO,
                Vec3::Y,
                angle,
                travel,
            ),
        );
        let bottom = Assembly {
            parts: base,
            ..default()
        };
        a.articulated(
            bottom,
            motion::rigid(MotionKind::Chair, o.seed, Vec3::ZERO, Vec3::Y, 0., travel),
        );
    }
}
