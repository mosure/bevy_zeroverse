//! Distinct installed devices, rather than recolors of a single alarm box.
use super::*;
pub mod detector;
pub(crate) mod face;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;

pub const FINISH_BASE: usize = 300;
/// The reserved XY face is the manufactured casing of an installed manual station.
pub(crate) const FITTED_STATION: u32 = 1 << 4;

fn actuator_heights(style: u32) -> [f32; 5] {
    if style < 2 {
        [1.067, 1.082, 1.145, 1.202, 1.218]
    } else {
        [1.04, 1.12, 1.35, 1.415, 1.46]
    }
}

pub(crate) fn station_stock(r: &mut impl Rng) -> (u32, Vec3, f32) {
    use crate::scene::procedural_indoor::domain::metric_quantiles;
    let style = r.random_range(0..4);
    let (width, aspect) = if style < 2 {
        (
            metric_quantiles(r, [0.076, 0.084, 0.102, 0.115, 0.127]),
            r.random_range(1.22..1.52),
        )
    } else {
        (
            metric_quantiles(r, [0.078, 0.085, 0.091, 0.103, 0.116]),
            r.random_range(0.94..1.09),
        )
    };
    let size = Vec3::new(width, width * aspect, r.random_range(0.032..0.067));
    (
        FITTED_STATION | style,
        size,
        metric_quantiles(r, actuator_heights(style)),
    )
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FireProgram {
    pub style: u32,
    pub finish: usize,
    pub bevel: f32,
    pub slots: usize,
    pub grille_fraction: f32,
    pub lens_fraction: f32,
    pub body_fraction: Vec3,
    pub sensor_face_fraction: f32,
    pub skirt_height: f32,
    pub crown_fraction: f32,
    pub control_center: f32,
    pub control_width: f32,
    pub control_height: f32,
}

impl FireProgram {
    /// Center of the lever or resettable face in the reserved object's local frame.
    pub(crate) fn actuator_y(&self, envelope_height_m: f32) -> f32 {
        let body_height = envelope_height_m * self.body_fraction.y;
        (envelope_height_m - body_height) * 0.5 + body_height * self.control_center
    }

    pub(crate) fn reachable(&self, above_floor_m: f32) -> bool {
        let bounds = actuator_heights(self.style);
        (bounds[0] - 1e-4..=bounds[4] + 1e-4).contains(&above_floor_m)
    }
}

pub fn program(o: &IndoorObject) -> FireProgram {
    let mut r = stream(o.seed, 0x4649524550524f47);
    let style = o.variant % 4;
    let colors: &[usize] = match o.kind {
        ObjectKind::FireDetector => &[1, 1, 1, 2, 3],
        ObjectKind::FirePullStation => &[0, 0, 0, 1, 4],
        _ => &[0, 0, 1, 1, 2, 4],
    };
    let mut p = FireProgram {
        style,
        finish: FINISH_BASE + colors[r.random_range(0..colors.len())],
        bevel: r.random_range(0.025..0.12),
        slots: r.random_range(5..=12),
        grille_fraction: r.random_range(0.50..0.78),
        lens_fraction: r.random_range(0.38..0.64),
        body_fraction: Vec3::new(
            r.random_range(0.80..1.),
            r.random_range(0.68..1.),
            r.random_range(0.68..1.),
        ),
        sensor_face_fraction: r.random_range(0.38..0.78),
        skirt_height: r.random_range(0.72..0.90),
        crown_fraction: r.random_range(0.78..0.94),
        control_center: r.random_range(0.36..0.49),
        control_width: r.random_range(0.55..0.77),
        control_height: r.random_range(0.28..0.43),
    };
    if o.kind == ObjectKind::FirePullStation && o.variant & FITTED_STATION != 0 {
        p.body_fraction = Vec3::ONE;
    }
    p
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if o.kind == ObjectKind::FireDetector {
        detector::build(a, o);
        return;
    }
    let p = program(o);
    if version >= 456 {
        face::build(a, o, &p);
        return;
    }
    let mut fitted = o.clone();
    fitted.size *= p.body_fraction;
    // Keep the rear mounting face anchored while fitting the wall housing.
    let rear = if o.kind == ObjectKind::FireAlarm && p.style == 3 {
        0.46
    } else {
        0.5
    };
    let offset = Vec3::new(
        0.,
        (o.size.y - fitted.size.y) * 0.5,
        -rear * (o.size.z - fitted.size.z),
    );
    let mut parts = Assembly::default();
    match o.kind {
        ObjectKind::FireAlarm => alarm(&mut parts, &fitted, &p),
        ObjectKind::FirePullStation => pull(&mut parts, &fitted, &p),
        _ => unreachable!(),
    }
    super::super::super::public::append_at(a, parts, Transform::from_translation(offset));
}

fn alarm(a: &mut Assembly, o: &IndoorObject, p: &FireProgram) {
    let s = o.size;
    let l = o.kind.class_name();
    let body = format!("{l}#finish{}", p.finish);
    if p.style == 3 {
        // Steel gong bell and central fastening screw; its axis faces the room.
        let radius = s.x.min(s.y) * 0.48;
        let tf = Transform::from_xyz(0., s.y * 0.5, -s.z * 0.46)
            .with_rotation(Quat::from_rotation_x(PI * 0.5));
        a.part(Surface::Metal, &body).lathe(
            &[
                (0., 0.),
                (radius, 0.),
                (radius, s.z * 0.20),
                (radius * 0.85, s.z * 0.68),
                (radius * 0.40, s.z * 0.92),
                (0., s.z * 0.94),
            ],
            24,
            tf,
        );
        a.part(Surface::Chrome, l).ellipsoid(
            Vec3::new(radius * 0.06, radius * 0.06, s.z * 0.04),
            Transform::from_xyz(0., s.y * 0.5, s.z * 0.49),
        );
        return;
    }
    a.box_part(
        Surface::Plastic,
        &body,
        Vec3::new(0., s.y * 0.5, -s.z * 0.10),
        s * Vec3::new(1., 1., 0.80),
        s.x.min(s.y) * p.bevel,
    );
    let front = s.z * 0.30;
    if p.style != 2 {
        for i in 0..p.slots {
            let y = if p.style == 0 {
                0.20 + 0.45 * i as f32 / p.slots as f32
            } else {
                0.16 + 0.29 * i as f32 / p.slots as f32
            };
            let width = if i % 2 == 0 { 1. } else { 0.85 };
            a.box_part(
                Surface::Ink,
                l,
                Vec3::new(0., s.y * y, front + 0.0006),
                Vec3::new(s.x * p.grille_fraction * width, s.y * 0.012, 0.0008),
                0.0003,
            );
        }
    }
    if p.style != 0 {
        let h = s.y * if p.style == 2 { 0.38 } else { 0.21 };
        let center = Vec3::new(0., s.y * 0.61, front + s.z * 0.09);
        a.box_part(
            Surface::Paper,
            l,
            // Seat the lens inside the housing. Its visible front stays fixed;
            // a rear cap exactly on the housing face flickers in two-sided and
            // annotation passes even though the join looks closed head-on.
            center - Vec3::Z * 0.0005,
            Vec3::new(s.x * p.lens_fraction, h, s.z * 0.18 + 0.001),
            0.003,
        );
        // Molded optical ribs, with positive separation from the lens face.
        for i in 0..5 {
            a.box_part(
                Surface::Plastic,
                &format!("{l}#finish{}", FINISH_BASE + 1),
                center
                    + Vec3::new(
                        (i as f32 - 2.) * s.x * p.lens_fraction * 0.16,
                        0.,
                        s.z * 0.09 + 0.0005,
                    ),
                Vec3::new(s.x * 0.016, h * 0.90, 0.0008),
                0.0002,
            );
        }
    }
    lettering::build(
        a,
        l,
        "FIRE",
        Vec2::new(s.x * 0.66, s.y * 0.12),
        Vec3::new(0., s.y * 0.85, front + 0.0015),
        if p.finish == FINISH_BASE {
            Surface::Paper
        } else {
            Surface::Ink
        },
    );
    a.part(Surface::Light, l).ellipsoid(
        Vec3::splat(s.x * 0.012),
        Transform::from_xyz(s.x * 0.34, s.y * 0.11, front),
    );
}

fn pull(a: &mut Assembly, o: &IndoorObject, p: &FireProgram) {
    let s = o.size;
    let l = o.kind.class_name();
    let body = format!("{l}#finish{}", p.finish);
    a.box_part(
        Surface::Plastic,
        &body,
        Vec3::new(0., s.y * 0.5, -s.z * 0.12),
        s * Vec3::new(1., 1., 0.76),
        s.x * p.bevel * 0.6,
    );
    let front = s.z * 0.26;
    let text_surface = if p.finish == FINISH_BASE {
        Surface::Paper
    } else {
        Surface::Ink
    };
    lettering::build(
        a,
        l,
        "FIRE",
        Vec2::new(s.x * 0.70, s.y * 0.14),
        Vec3::new(0., s.y * 0.83, front + 0.0015),
        text_surface,
    );
    if p.style < 2 {
        a.box_part(
            Surface::Ink,
            l,
            Vec3::new(0., s.y * p.control_center, front + 0.0008),
            Vec3::new(s.x * p.control_width, s.y * p.control_height, 0.001),
            0.001,
        );
        let hinge = Vec3::new(0., s.y * p.control_center, front + s.z * 0.10);
        a.box_part(
            Surface::Plastic,
            &body,
            hinge,
            Vec3::new(
                s.x * (p.control_width - 0.06),
                s.y * p.control_height * 0.32,
                s.z * 0.18,
            ),
            0.002,
        );
        lettering::build(
            a,
            l,
            "PULL",
            Vec2::new(s.x * p.control_width * 0.63, s.y * p.control_height * 0.18),
            hinge + Vec3::Z * (s.z * 0.09 + 0.0012),
            text_surface,
        );
        if p.style == 1 {
            a.box_part(
                Surface::Metal,
                l,
                Vec3::new(
                    0.,
                    s.y * (p.control_center + p.control_height * 0.54),
                    front + s.z * 0.05 - 0.0005,
                ),
                // Embed the hinge's rear cap while retaining its front extent.
                Vec3::new(
                    s.x * p.control_width * 0.94,
                    s.y * 0.045,
                    s.z * 0.10 + 0.001,
                ),
                0.001,
            );
        }
    } else {
        // Resettable manual call point / break-glass panel, unactivated.
        a.box_part(
            Surface::Paper,
            l,
            Vec3::new(0., s.y * p.control_center, front + 0.001),
            Vec3::new(s.x * p.control_width, s.y * p.control_height, 0.0015),
            0.001,
        );
        a.box_part(
            Surface::Ink,
            l,
            Vec3::new(0., s.y * p.control_center, front + 0.0024),
            Vec3::new(s.x * 0.21, s.y * 0.025, 0.0006),
            0.0002,
        );
        if p.style == 3 {
            for x in [-0.40, 0.40] {
                a.part(Surface::Metal, l).rod(
                    Vec3::new(s.x * x, s.y * 0.19, s.z * 0.46),
                    Vec3::new(s.x * x, s.y * 0.72, s.z * 0.46),
                    s.x * 0.018,
                );
            }
            a.part(Surface::Metal, l).rod(
                Vec3::new(-s.x * 0.40, s.y * 0.72, s.z * 0.46),
                Vec3::new(s.x * 0.40, s.y * 0.72, s.z * 0.46),
                s.x * 0.018,
            );
        }
    }
    a.part(Surface::Chrome, l).ellipsoid(
        Vec3::new(s.x * 0.025, s.x * 0.025, 0.001),
        Transform::from_xyz(0., s.y * 0.11, front + 0.0005),
    );
}
