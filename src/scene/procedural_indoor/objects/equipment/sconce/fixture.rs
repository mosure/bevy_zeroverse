//! Fitted wall lights. Work in the untilted product frame, then place the
//! complete fixture in its wall bay, including when it is mounted upside down.
use super::*;
use crate::scene::procedural_indoor::geometry::{ProfileJoints, RevolvedOutline};

mod housing;

#[derive(serde::Serialize)]
pub(crate) struct Fitting {
    pub plate_center_m: Vec3,
    pub bend_radius_m: f32,
    pub arm_path_m: [Vec3; 8],
    pub corner_power: f32,
    pub crown_fraction: f32,
    pub skirt_fraction: f32,
    pub guard_bars: u32,
    pub guard_radius_m: f32,
}

impl Fitting {
    pub(crate) fn new(o: &IndoorObject, p: &SconceProgram) -> Self {
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"LampWall"));
        let top = p.head_bottom + Vec3::Y * p.head_height;
        let r = p.arm_radius;
        let h = p.product_height;
        let rear = -o.size.z * 0.5;
        let half = p.plate_span * 0.5;
        // Leave stock for the bezel and a complete bend before descending
        // into the driver. The first and last ends are buried in solid stock.
        let rise = (h - top.y - r) * rng.random_range(0.30..0.90);
        let high = (top.y + rise.max(3.4 * r)).min(h - r - 0.12 * half.y);
        let root = Vec3::new(top.x, high, rear + 0.5 * p.plate_thickness);
        let drop = high - top.y;
        let span = (top.z - root.z - p.plate_thickness * 0.5).min(drop - r);
        let bend_radius_m = match p.arm_style {
            0 => 1.8 * r,
            1 => span * rng.random_range(0.46..0.73),
            _ => span * rng.random_range(0.76..0.94),
        }
        .max(1.7 * r)
        .min(span * 0.94);
        let center = Vec3::new(top.x, high - bend_radius_m, top.z - bend_radius_m);
        let arm_path_m = std::array::from_fn(|i| match i {
            0 => root,
            7 => top - Vec3::Y * (r * 0.5),
            _ => {
                let (s, c) = ((i - 1) as f32 * (FRAC_PI_2 / 5.)).sin_cos();
                center + Vec3::new(0., c, s) * bend_radius_m
            }
        });
        // Let the back plate sit lower than the projecting arm, keeping the
        // takeoff inside its oval even for short, wide or canted products.
        let plate_center_m = Vec3::new(
            top.x,
            (high - half.y * rng.random_range(-0.18..0.62)).clamp(half.y, h - half.y),
            root.z,
        );
        let corner_power = if matches!(p.shade.shape, 0 | 1) && rng.random_bool(0.56) {
            rng.random_range(2.8..8.0)
        } else {
            2.
        };
        // Seat the slanted bars halfway into each rim. Even a horizontal
        // bar end must remain inside the plate, clear of both exposed faces.
        let guard_radius_m = if p.shade.shape == 4 {
            (p.head_span.min_element() * 0.019)
                .min(0.003)
                .min(0.075 * p.head_height)
        } else {
            0.
        };
        let bearing = 2.25 * guard_radius_m / p.head_height;
        Self {
            plate_center_m,
            bend_radius_m,
            arm_path_m,
            corner_power,
            crown_fraction: bearing.max(rng.random_range(0.042..0.19)),
            skirt_fraction: bearing.max(rng.random_range(0.048..0.16)),
            guard_radius_m,
            guard_bars: if p.shade.shape == 4 {
                rng.random_range(5..=13)
            } else {
                0
            },
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, p: &SconceProgram) {
        let label = o.kind.class_name();
        let mount =
            Transform::from_translation(p.mount_translation).with_rotation(p.mount_rotation);
        let trim = a.part(p.shade.trim, label);
        let plate = mount.transform_point(self.plate_center_m);
        if p.plate_round {
            let t = p.plate_thickness * 0.5;
            let r = p.plate_span.min_element() * 0.5;
            RevolvedOutline::superellipse(32, 2., p.plate_span / (2. * r)).sweep(
                trim,
                &[
                    (0., -t),
                    (r * 0.95, -t),
                    (r, -0.53 * t),
                    (r, 0.60 * t),
                    (r * 0.94, t),
                    (0., t),
                ],
                ProfileJoints::Creased,
                Transform::from_translation(plate)
                    .with_rotation(p.mount_rotation * Quat::from_rotation_x(FRAC_PI_2)),
            );
        } else {
            trim.cuboid(
                p.plate_span.extend(p.plate_thickness),
                p.plate_thickness * 0.24,
                Transform::from_translation(plate).with_rotation(p.mount_rotation),
            );
        }
        let path = self.arm_path_m.map(|v| mount.transform_point(v));
        trim.planar_tube(&path, p.arm_radius, 12, p.mount_rotation * Vec3::X);
        let r = p.arm_radius;
        trim.lathe(
            &[
                (1.6 * r, -0.35 * r),
                (1.6 * r, 0.52 * r),
                (1.25 * r, 0.87 * r),
                (0.87 * r, 0.87 * r),
            ],
            16,
            p.head_frame()
                .mul_transform(Transform::from_xyz(0., p.head_height, 0.)),
        );
        self.housing(a, p, label);
        p.write_aperture(a.part(Surface::Light, label));
    }
}
