//! Supported bench constructions with ergonomic seat height independent of the back.
mod backrest;
pub(crate) mod terrace;
use super::*;
use crate::scene::procedural_indoor::objects::tables::garden::{GardenBase, GardenFurniture};
pub use backrest::{Backrest, BackrestStyle};
pub(crate) use terrace::CLUB;

#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchProgram {
    pub seat_height: f32,
    pub seat_thickness: f32,
    pub base: u8,
    pub span: Vec2,
    pub splay: f32,
    pub rail: f32,
    pub slats: bool,
    pub longitudinal: bool,
    pub divisions: usize,
    pub gap_fraction: f32,
    pub backed: bool,
    pub back_tilt: f32,
    pub arms: bool,
    pub frame: Surface,
    pub seat: Surface,
    pub roundness: f32,
}

/// Slatted timber, cast stone or coated metal for outdoor installations.
pub(crate) const OUTDOOR: u32 = 0x4245_4e43;
pub(crate) const ARM_X_FRACTION: f32 = 0.46;
pub(crate) const ARM_DEPTH_FRACTION: f32 = 0.73;
pub(crate) const ARM_WIDTH_M: f32 = 0.045;
pub(crate) const SUPPORTED_SEATS_VERSION: u32 = 329;
/// Backless changing bench with a rigid, cleanable seat and a floor-mounted frame.
pub(crate) const CHANGING: u32 = 0x4348_4e47;

pub(crate) fn fit_height(o: &mut IndoorObject) {
    let p = parameters(o);
    if !p.backed && !p.arms {
        o.size.y = p.seat_height;
    }
}

pub fn parameters(o: &IndoorObject) -> BenchProgram {
    parameters_at_version(o, super::super::super::layout::GENERATOR_VERSION)
}

fn parameters_at_version(o: &IndoorObject, version: u32) -> BenchProgram {
    if o.variant == CLUB {
        return terrace::product(o);
    }
    if let Some(g) = GardenFurniture::for_object(o) {
        return BenchProgram {
            seat_height: o.size.y,
            seat_thickness: g.thickness_m,
            base: match g.base {
                GardenBase::SteelRunner => 1,
                GardenBase::CastPier => 2,
                GardenBase::TimberTrestle => 3,
            },
            span: Vec2::new(0.5 - g.end_inset_fraction, g.foot_fraction * 0.5),
            splay: 0.,
            rail: g.section_m,
            slats: true,
            longitudinal: true,
            divisions: g.slats,
            gap_fraction: g.gap_m * g.slats as f32 / o.size.z,
            backed: false,
            back_tilt: 0.,
            arms: false,
            frame: g.frame,
            seat: g.deck,
            roundness: 0.,
        };
    }
    let mut r = stream(o.seed, 0x42454e4348505247);
    let mut f = stream(o.finish_seed.unwrap_or(o.seed), 0x4245_4e43_4649_4e49);
    let changing = o.variant == CHANGING;
    let seat_height = if changing {
        o.size.y
    } else {
        o.size.y.min(r.random_range(0.41..0.52))
    };
    let slats = r.random_bool(if changing { 0.76 } else { 0.52 });
    let longitudinal = r.random_bool(if changing { 0.84 } else { 0.58 });
    let wants_back = r.random_bool(0.72);
    let wants_arms = r.random_bool(0.38);
    let backed = o.size.y > seat_height + 0.14 && wants_back;
    let frame = if f.random_bool(if changing { 0.20 } else { 0.55 }) {
        Surface::Wood
    } else {
        Surface::Metal
    };
    let seat = if changing {
        if f.random_bool(if slats { 0.78 } else { 0.38 }) {
            Surface::Wood
        } else {
            Surface::Plastic
        }
    } else if slats {
        Surface::Wood
    } else if o.variant == OUTDOOR {
        if f.random_bool(0.55) {
            Surface::Concrete
        } else {
            Surface::Metal
        }
    } else if f.random_bool(0.28) {
        Surface::Leather
    } else {
        Surface::FabricAlt
    };
    let mut p = BenchProgram {
        seat_height,
        seat_thickness: if changing {
            if seat == Surface::Plastic {
                r.random_range(0.012..0.022)
            } else {
                r.random_range(0.021..0.036)
            }
        } else {
            (seat_height * r.random_range(0.085..0.19)).min(0.085)
        },
        base: r.random_range(0..4),
        span: Vec2::new(r.random_range(0.27..0.40), r.random_range(0.24..0.37)),
        splay: r.random_range(0.01..0.055),
        rail: r.random_range(0.025..0.050),
        slats,
        longitudinal,
        divisions: if slats {
            ((if longitudinal { o.size.z } else { o.size.x }) / r.random_range(0.045..0.095_f32))
                .round()
                .clamp(3., 22.) as usize
        } else if changing {
            1
        } else {
            r.random_range(1..=3)
        },
        gap_fraction: if changing && !slats {
            0.
        } else {
            r.random_range(0.025..0.13)
        },
        backed,
        back_tilt: r.random_range(0.035..0.16),
        arms: o.size.y > seat_height + 0.14 && wants_arms,
        frame,
        seat,
        roundness: r.random_range(2.6..7.5),
    };
    if version >= SUPPORTED_SEATS_VERSION && o.variant == OUTDOOR && !slats {
        // Rigid sections have narrow expansion joints. A single casting has none.
        p.gap_fraction = if p.divisions > 1 {
            (f.random_range(0.004..0.012) * p.divisions as f32 / o.size.x.max(0.1)).min(0.06)
        } else {
            0.
        };
        if seat == Surface::Concrete && frame == Surface::Wood {
            p.frame = Surface::Concrete;
            p.base = 2 + p.base % 2;
            p.rail = p.rail.max(0.065);
        }
    }
    p
}

pub(crate) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if let Some(garden) = GardenFurniture::for_object(o) {
        garden.build(a, o);
        return;
    }
    let p = parameters_at_version(o, version);
    let s = o.size;
    let mut cuts = TimberCuts::new(o.seed, 0);
    let label = o.kind.class_name();
    let underside = p.seat_height - p.seat_thickness;
    let supported = version >= SUPPORTED_SEATS_VERSION;
    let upholstered = matches!(p.seat, Surface::FabricAlt | Surface::Leather);
    // The rounded cushion bottoms bed into a continuous seat pan. Its underside
    // is the bearing height for the structural rails.
    let pan = (supported && upholstered).then(|| {
        let thickness = (p.rail * 0.55).clamp(0.014, 0.025);
        let top = underside + p.seat_thickness * 0.15;
        (top, thickness)
    });
    let bearing = pan.map_or(underside, |(top, thickness)| top - thickness);
    let stringers = supported
        && ((p.divisions > 1 && !(p.slats && p.longitudinal)) || (upholstered && s.x > 1.35));
    // Cast piers bear on the floor. Small rails and arm/back fittings on them
    // are steel sections that can carry bending loads.
    let hardware = if p.frame == Surface::Concrete {
        Surface::Metal
    } else {
        p.frame
    };
    let cross_top = if stringers { bearing - p.rail } else { bearing };
    let leg_top = if supported {
        cross_top - p.rail
    } else {
        underside
    };
    let span = p.span * s.xz();
    for side in [-1., 1.] {
        let x = side * span.x;
        match p.base {
            0 => {
                for z in [-1., 1.] {
                    let bottom = Vec3::new(
                        side * (span.x + p.splay).min(s.x * 0.5 - p.rail * 0.51),
                        0.,
                        z * (span.y + p.splay * 0.4).min(s.z * 0.5 - p.rail * 0.51),
                    );
                    let top = Vec3::new(x, leg_top, z * span.y);
                    // Flat foot caps at y=0; inclined members stop inside those caps.
                    a.board(
                        &mut cuts,
                        (p.frame, label),
                        bottom + Vec3::Y * 0.008,
                        Vec3::new(p.rail, 0.016, p.rail),
                        0.002,
                        GrainAxis::Y,
                    );
                    a.part(p.frame, label)
                        .rod(bottom + Vec3::Y * 0.008, top, p.rail * 0.40);
                }
            }
            1 => {
                a.board(
                    &mut cuts,
                    (p.frame, label),
                    Vec3::new(x, p.rail * 0.5, 0.),
                    Vec3::new(p.rail, p.rail, span.y * 2. + p.rail),
                    0.003,
                    GrainAxis::Z,
                );
                for z in [-1., 1.] {
                    a.board(
                        &mut cuts,
                        (p.frame, label),
                        Vec3::new(x, (leg_top + p.rail) * 0.5, z * span.y),
                        Vec3::new(p.rail, leg_top - p.rail, p.rail),
                        0.003,
                        GrainAxis::Y,
                    );
                }
            }
            2 => {
                a.board(
                    &mut cuts,
                    (p.frame, label),
                    Vec3::new(x, p.rail * 0.4, 0.),
                    Vec3::new(s.x * 0.12, p.rail * 0.8, s.z * 0.79),
                    p.rail * 0.15,
                    GrainAxis::Z,
                );
                a.board(
                    &mut cuts,
                    (p.frame, label),
                    Vec3::new(x, (leg_top + p.rail * 0.8) * 0.5, 0.),
                    Vec3::new(s.x * 0.055, leg_top - p.rail * 0.8, s.z * 0.24),
                    0.006,
                    GrainAxis::Y,
                );
            }
            _ => a.board(
                &mut cuts,
                (p.frame, label),
                Vec3::new(x, leg_top * 0.5, 0.),
                Vec3::new(p.rail * 1.3, leg_top, s.z * 0.70),
                0.004,
                GrainAxis::Y,
            ),
        }
        a.board(
            &mut cuts,
            (hardware, label),
            Vec3::new(x, cross_top - p.rail * 0.5, 0.),
            Vec3::new(p.rail, p.rail, s.z * if supported { 0.98 } else { 0.84 }),
            0.003,
            GrainAxis::Z,
        );
    }
    if stringers {
        // Each transverse slat bears on two lengthwise rails, including the
        // end slats outside the trestles. The rails land on the crossmembers.
        for z in [-span.y, span.y] {
            a.board(
                &mut cuts,
                (hardware, label),
                Vec3::new(0., bearing - p.rail * 0.5, z),
                Vec3::new(s.x * 0.98, p.rail, p.rail),
                0.003,
                GrainAxis::X,
            );
        }
    } else {
        let length = if supported {
            span.x * 2. - p.rail
        } else {
            span.x * 2.
        };
        a.board(
            &mut cuts,
            (hardware, label),
            Vec3::Y * (bearing - p.rail * 0.5),
            Vec3::new(length, p.rail, p.rail),
            0.003,
            GrainAxis::X,
        );
    }
    if let Some((top, thickness)) = pan {
        a.board(
            &mut cuts,
            (hardware, label),
            Vec3::Y * (top - thickness * 0.5),
            Vec3::new(s.x * 0.985, thickness, s.z * 0.96),
            0.003,
            GrainAxis::X,
        );
    }
    build_seat(a, o, &p, &mut cuts, supported);
    if p.backed {
        let back = if supported && p.seat == Surface::Concrete {
            let mut finish = stream(
                o.finish_seed.unwrap_or(o.seed),
                u64::from_le_bytes(*b"Backrest"),
            );
            if finish.random_bool(0.55) {
                Surface::Wood
            } else {
                Surface::Metal
            }
        } else {
            p.seat
        };
        if let Some(backrest) = Backrest::for_version(o, &p, version) {
            // Keep the subsequent arm cuts in the seat's original cutting sequence.
            let cut = cuts.origin();
            backrest.build(a, o, &p, (back, hardware), cross_top - p.rail * 0.5, cut);
        } else {
            let available = s.y - p.seat_height - 0.045;
            let thickness = (s.z * 0.08).min(0.045);
            let tilt = p.back_tilt.min((s.z * 0.13 / available).atan());
            let height = (available - thickness * tilt.sin()) / tilt.cos();
            let center = Vec3::new(0., p.seat_height + 0.025 + available * 0.5, -s.z * 0.34);
            let tf =
                Transform::from_translation(center).with_rotation(Quat::from_rotation_x(-tilt));
            for side in [-1., 1.] {
                let post_x = side * if supported { span.x } else { s.x * 0.41 };
                let post_y = if supported {
                    cross_top - p.rail * 0.5
                } else {
                    underside
                };
                a.part(hardware, label).rod(
                    Vec3::new(post_x, post_y, -s.z * 0.34),
                    tf.transform_point(Vec3::new(post_x, height * 0.46, -thickness * 0.3)),
                    if supported && o.variant == OUTDOOR {
                        p.rail * 0.48
                    } else {
                        0.012
                    },
                );
            }
            cuts.cuboid(
                a.part(back, label),
                back,
                Vec3::new(s.x * 0.92, height, thickness),
                thickness * 0.20,
                tf,
                GrainAxis::X,
            );
        }
    }
    if p.arms {
        let y = (p.seat_height + 0.15).min(s.y - 0.025);
        for side in [-1., 1.] {
            for z in [-1., 1.] {
                a.part(hardware, label).rod(
                    Vec3::new(
                        side * s.x * ARM_X_FRACTION,
                        p.seat_height - 0.01,
                        z * s.z * 0.31,
                    ),
                    Vec3::new(side * s.x * ARM_X_FRACTION, y, z * s.z * 0.31),
                    if supported && o.variant == OUTDOOR {
                        p.rail * 0.36
                    } else {
                        0.010
                    },
                );
            }
            a.board(
                &mut cuts,
                (hardware, label),
                Vec3::new(side * s.x * ARM_X_FRACTION, y, 0.),
                Vec3::new(s.x.min(1.) * ARM_WIDTH_M, 0.025, s.z * ARM_DEPTH_FRACTION),
                0.008,
                GrainAxis::Z,
            );
        }
    }
}

fn build_seat(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &BenchProgram,
    cuts: &mut TimberCuts,
    supported: bool,
) {
    let s = o.size;
    let label = o.kind.class_name();
    let across_depth = p.slats && p.longitudinal;
    let extent = if across_depth { s.z } else { s.x };
    let pitch = extent / p.divisions as f32;
    let width = pitch * (1. - p.gap_fraction);
    let (size, axis, grain) = if across_depth {
        (
            Vec3::new(s.x, p.seat_thickness, width),
            Vec3::Z,
            GrainAxis::X,
        )
    } else {
        (
            Vec3::new(width, p.seat_thickness, s.z),
            Vec3::X,
            GrainAxis::Z,
        )
    };
    let centers = (0..p.divisions).map(|i| {
        let offset = pitch * (i as f32 + 0.5) - extent * 0.5;
        Vec3::Y * (p.seat_height - p.seat_thickness * 0.5) + axis * offset
    });
    let rigid = p.slats || o.variant == CHANGING || (supported && o.variant == OUTDOOR);
    let bevel = p.seat_thickness.min(width) * 0.12;
    if supported && rigid && p.divisions >= 3 {
        cuts.repeated_boards(a.part(p.seat, label), p.seat, size, bevel, grain, centers);
        return;
    }
    for pos in centers {
        if rigid {
            a.board(cuts, (p.seat, label), pos, size, bevel, grain);
        } else {
            let fabric = terrace::fabric(o);
            a.part(p.seat, fabric.as_deref().unwrap_or(label)).cushion(
                size,
                super::super::super::geometry::CushionProfile {
                    roundness: p.roundness,
                    crown: 3.5,
                    dish: 0.002,
                },
                Transform::from_translation(pos),
            );
        }
    }
}
