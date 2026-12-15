//! Portable cylinders on wall cradles. The printed portion replaces the shell
//! surface so an oblique camera never sees a coplanar sticker.
use super::*;

pub(crate) const VERSION: u32 = 361;
pub(crate) const PRINT_SLOT: usize = 2280;
const PRINT: &str = "fire_extinguisher#finish2280#uv_local";
const RED: &str = "fire_extinguisher#finish300";
const STEEL: &str = "fire_extinguisher#finish304";
const GRAPHITE: &str = "fire_extinguisher#finish303";
const DIAL: &str = "fire_extinguisher#finish301";
const SEGMENTS: u32 = 24;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Stock {
    pub has_hose: bool,
    pub has_gauge: bool,
    pub brushed_shell: bool,
    pub hose_side: f32,
    pub neck_height: f32,
    pub shoulder_height: f32,
    pub label_bottom: f32,
    pub label_top: f32,
    pub label_half_panels: u32,
    pub label_offset_panels: i32,
}

impl Stock {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"ExtStock"));
        let has_hose = r.random_bool(0.74);
        Self {
            has_hose,
            has_gauge: r.random_bool(0.83),
            brushed_shell: r.random_bool(0.085),
            hose_side: if r.random_bool(0.5) { 1. } else { -1. },
            neck_height: r.random_range(0.855..0.90),
            shoulder_height: r.random_range(0.71..0.80),
            label_bottom: r.random_range(0.20..0.34),
            label_top: r.random_range(0.56..0.69),
            label_half_panels: r.random_range(3..=5),
            label_offset_panels: r.random_range(-1..=1),
        }
    }

    pub fn of(o: &IndoorObject) -> Self {
        Self::sample(o.seed)
    }

    fn width_ratio(self) -> f32 {
        if self.has_hose {
            1.42
        } else {
            1.10
        }
    }
}

pub(crate) fn dimensions(seed: u64) -> Vec3 {
    let p = Stock::sample(seed);
    let mut r = stream(seed, u64::from_le_bytes(*b"ExtSizes"));
    let diameter = if p.has_hose {
        r.random_range(0.130..0.185)
    } else {
        r.random_range(0.098..0.143)
    };
    Vec3::new(
        diameter * p.width_ratio(),
        diameter * r.random_range(2.85..3.67),
        diameter + r.random_range(0.018..0.034),
    )
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let p = Stock::of(o);
    let s = o.size;
    let h = s.y;
    let radius = (s.x / p.width_ratio()).min(s.z * 0.92) * 0.5;
    // Leave the asymmetric hose bay on the sampled side, including in the OBB.
    let side = p.hose_side;
    let x = if p.has_hose {
        -side * radius * 0.29
    } else {
        0.
    };
    let z = s.z * 0.5 - radius;
    let point = |dx, y, dz| Vec3::new(x + side * dx * radius, y * h, z + dz * radius);
    let tf = Transform::from_xyz(x, 0., z);
    let paint = if p.brushed_shell { STEEL } else { RED };
    cylinder_shell(a, p, tf, radius, h, paint);
    // The backplate touches the wall. Two saddles bridge the actual standoff.
    let back = -s.z * 0.5;
    a.box_part(
        Surface::Metal,
        GRAPHITE,
        Vec3::new(x, h * 0.48, back + 0.0025),
        Vec3::new(radius * 0.88, h * 0.48, 0.005),
        0.001,
    );
    for y in [0.30, 0.65] {
        let saddle = [
            point(-0.87, y, -0.49),
            Vec3::new(x - side * radius * 0.48, h * y, back + 0.005),
            Vec3::new(x + side * radius * 0.48, h * y, back + 0.005),
            point(0.87, y, -0.49),
        ];
        a.part(Surface::Metal, GRAPHITE).tube(&saddle, 0.004, 6);
    }
    let top = h * p.neck_height;
    a.part(Surface::Metal, STEEL).lathe(
        &[
            (radius * 0.24, top),
            (radius * 0.24, h * 0.924),
            (radius * 0.15, h * 0.938),
            (0., h * 0.938),
        ],
        12,
        tf,
    );
    // Two stamped handles leave visible space for a grip.
    use crate::scene::procedural_indoor::objects::bags::webbing_strap;
    webbing_strap(
        a.part(Surface::Metal, STEEL),
        &[
            point(0.13, 0.923, 0.),
            point(-0.12, 0.92, 0.),
            point(-0.71, 0.875, 0.),
            point(-0.84, 0.878, 0.),
        ],
        radius * 0.12,
        radius * 0.32,
        Vec3::Z,
        true,
    );
    webbing_strap(
        a.part(Surface::Metal, paint),
        &[
            point(0.13, 0.92, 0.),
            point(0.10, 0.967, 0.),
            point(-0.22, 0.981, 0.),
            point(-0.84, 0.953, 0.),
        ],
        radius * 0.14,
        radius * 0.42,
        Vec3::Z,
        true,
    );
    if p.has_hose {
        let hose = [
            point(0.13, 0.917, 0.),
            point(0.59, 0.925, 0.),
            point(1.12, 0.898, 0.),
            point(1.38, 0.82, 0.),
            point(1.47, 0.69, 0.),
            point(1.41, 0.49, 0.),
            point(1.20, 0.30, 0.09),
        ];
        let rubber = a.part(Surface::Rubber, o.kind.class_name());
        rubber.tube(&hose, radius * 0.084, 8);
        rubber.tapered_tube(
            &[hose[6], point(1.06, 0.20, 0.13)],
            radius * 0.10,
            radius * 0.14,
            8,
        );
        a.part(Surface::Metal, GRAPHITE).rod(
            point(0.92, 0.29, 0.08),
            point(1.24, 0.29, 0.08),
            radius * 0.062,
        );
    } else {
        a.part(Surface::Rubber, o.kind.class_name()).tapered_tube(
            &[point(0.15, 0.914, 0.), point(0.81, 0.885, 0.)],
            radius * 0.09,
            radius * 0.14,
            10,
        );
    }
    if p.has_gauge {
        let gauge = Transform::from_translation(point(0., 0.905, 0.17))
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2));
        let r = radius * 0.22;
        a.part(Surface::Metal, STEEL).lathe(
            &[
                (r * 0.7, 0.),
                (r, r * 0.45),
                (r, r * 0.95),
                (r * 0.84, r * 0.95),
            ],
            16,
            gauge,
        );
        a.part(Surface::Plastic, DIAL)
            .lathe(&[(r * 0.84, r * 0.95), (0., r * 0.95)], 16, gauge);
        let face = gauge.transform_point(Vec3::Y * (r * 0.95 + 0.0005));
        a.part(Surface::Metal, GRAPHITE).rod(
            face,
            face + Vec3::new(-r * 0.42, r * 0.32, 0.),
            0.0007,
        );
    }
}

fn cylinder_shell(a: &mut Assembly, p: Stock, tf: Transform, radius: f32, h: f32, paint: &str) {
    use crate::scene::procedural_indoor::geometry::{ProfileJoints, RevolvedOutline};
    let outline = RevolvedOutline::round(SEGMENTS, 0., 0);
    let shoulder =
        |fraction| h * (p.shoulder_height + (p.neck_height - p.shoulder_height) * fraction);
    let body = a.part(Surface::Metal, paint);
    outline.sweep(
        body,
        &[
            (0., 0.),
            (radius * 0.76, 0.),
            (radius * 0.93, h * 0.029),
            (radius, h * 0.068),
            (radius, h * p.label_bottom),
        ],
        ProfileJoints::Smooth,
        tf,
    );
    outline.sweep(
        body,
        &[
            (radius, h * p.label_top),
            (radius, h * p.shoulder_height),
            (radius * 0.93, shoulder(0.36)),
            (radius * 0.67, shoulder(0.73)),
            (radius * 0.30, h * p.neck_height),
            (radius * 0.24, h * p.neck_height),
        ],
        ProfileJoints::Smooth,
        tf,
    );
    let half = p.label_half_panels as i32;
    let front = SEGMENTS as i32 / 2 + p.label_offset_panels;
    let normal = |j: i32| {
        let angle = TAU * j as f32 / SEGMENTS as f32 - PI;
        let (sn, cs) = angle.sin_cos();
        Vec3::new(sn, 0., cs)
    };
    let chart = |j| (j - (front - half)) as f32 / (2 * half) as f32;
    let ring = |n: Vec3, y| tf.translation + n * radius + Vec3::Y * (h * y);
    for (panels, material, key) in [
        (0..front - half, Surface::Metal, paint),
        (front - half..front + half, Surface::PrintedPaper, PRINT),
        (front + half..SEGMENTS as i32, Surface::Metal, paint),
    ] {
        let surface = a.part(material, key);
        let mut left = normal(panels.start);
        for i in panels {
            let right = normal(i + 1);
            surface.vertex_quad(
                [
                    ring(left, p.label_bottom),
                    ring(right, p.label_bottom),
                    ring(right, p.label_top),
                    ring(left, p.label_top),
                ],
                [left, right, right, left],
                [
                    [chart(i), 1.],
                    [chart(i + 1), 1.],
                    [chart(i + 1), 0.],
                    [chart(i), 0.],
                ],
            );
            left = right;
        }
    }
}

#[cfg(test)]
mod tests;
