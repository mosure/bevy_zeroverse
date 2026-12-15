use super::*;

pub(super) fn dimensions(seed: u64, mount: u32) -> Vec3 {
    let mut r = stream(seed, u64::from_le_bytes(*b"PTZstock"));
    if mount == DISPLAY_TOP {
        Vec3::new(
            r.random_range(0.082..0.143),
            r.random_range(0.071..0.122),
            r.random_range(0.056..0.091),
        )
    } else {
        Vec3::new(
            r.random_range(0.15..0.235),
            r.random_range(0.14..0.235),
            r.random_range(0.16..0.245),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadForm {
    Fork,
    SideArm,
    Drum,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Head {
    pub form: HeadForm,
    pub pan_rad: f32,
    pub tilt_down_rad: f32,
    pub aperture_fraction: f32,
    pub arm_side: f32,
}
impl Head {
    pub fn fit(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"PTZmotor"));
        Self {
            form: match r.random_range(0..3) {
                0 => HeadForm::Fork,
                1 => HeadForm::SideArm,
                _ => HeadForm::Drum,
            },
            pan_rad: r.random_range(-0.63..0.63),
            tilt_down_rad: r.random_range(-0.09..0.39),
            aperture_fraction: r.random_range(0.43..0.70),
            arm_side: if r.random_bool(0.5) { 1. } else { -1. },
        }
    }
    fn radius(o: &IndoorObject) -> f32 {
        (o.size.x * 0.335).min(o.size.y * 0.31).min(o.size.z * 0.38)
    }
    fn pivot(o: &IndoorObject) -> Vec3 {
        Vec3::Y * (o.size.y * 0.66)
    }
    pub(crate) fn forward(self) -> Vec3 {
        Quat::from_rotation_y(self.pan_rad) * Quat::from_rotation_x(self.tilt_down_rad) * Vec3::Z
    }
    pub(crate) fn lens(self, o: &IndoorObject) -> Vec3 {
        Self::pivot(o) + self.forward() * Self::radius(o) * (0.81 + 0.21 * self.aperture_fraction)
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let head = Head::fit(o);
    let case = Housing::for_object(o);
    let s = o.size;
    let r = Head::radius(o);
    let pivot = Head::pivot(o);
    let pan = Quat::from_rotation_y(head.pan_rad);
    let forward = head.forward();
    let shell = a.part(case.surface, &case.case_label(o));
    if o.variant == DISPLAY_TOP {
        shell.cuboid(
            Vec3::new(s.x * 0.79, s.y * 0.10, s.z * 0.63),
            s.y * 0.024,
            Transform::from_xyz(0., s.y * 0.118, 0.),
        );
    } else {
        shell.cuboid(
            Vec3::new(s.x * 0.79, s.y * 0.38, s.z * 0.055),
            0.003,
            Transform::from_xyz(0., s.y * 0.19, -s.z * 0.4725),
        );
        shell.cuboid(
            Vec3::new(s.x * 0.88, s.y * 0.095, s.z * 0.91),
            0.003,
            Transform::from_xyz(0., s.y * 0.124, -s.z * 0.014),
        );
    }
    let base = (s.x.min(s.z) * 0.39).min(s.y * 0.48);
    let drum = head.form == HeadForm::Drum;
    shell.lathe(
        &[
            (0., s.y * 0.155),
            (base * 0.89, s.y * 0.155),
            (base, s.y * 0.20),
            (base * 0.96, s.y * 0.27),
            (
                if drum { r * 0.91 } else { base * 0.66 },
                s.y * if drum { 0.48 } else { 0.36 },
            ),
            (0., s.y * if drum { 0.48 } else { 0.36 }),
        ],
        24,
        Transform::IDENTITY,
    );
    if drum {
        // The neck reaches the rotating head even on the tallest narrow perch.
        shell.rod(
            Vec3::Y * (s.y * 0.46),
            pivot - Vec3::Y * (r * 0.48),
            r * 0.42,
        );
    } else {
        for side in [-1., 1.] {
            if head.form == HeadForm::SideArm && side != head.arm_side {
                continue;
            }
            let end = pivot + pan * Vec3::X * (side * r * 0.98);
            shell.rod(
                pan * Vec3::new(side * base * 0.55, s.y * 0.26, 0.),
                end,
                r * 0.17,
            );
            shell.rod(end, pivot + pan * Vec3::X * (side * r * 0.78), r * 0.19);
        }
    }
    let axis =
        Transform::from_translation(pivot).with_rotation(Quat::from_rotation_arc(Vec3::Y, forward));
    let aperture = r * head.aperture_fraction;
    shell.lathe(
        &[
            (0., -r * 0.91),
            (r * 0.57, -r * 0.82),
            (r * 0.90, -r * 0.52),
            (r, 0.),
            (r * if drum { 0.92 } else { 0.84 }, r * 0.52),
            (r * 0.74, r * 0.81),
            (aperture, r * 0.81),
        ],
        16,
        axis,
    );
    let mut glass = Geometry::default();
    let class = o.kind.class_name();
    let bezel = a.part(
        Surface::Plastic,
        &format!("{class}#finish{}", LidStock::Bonded.slot()),
    );
    if o.variant == DISPLAY_TOP {
        // Rubber shoes at z=0 land on the crest of the actual TV rim.
        for side in [-1., 1.] {
            bezel.cuboid(
                Vec3::new(s.x * 0.24, s.y * 0.073, 0.003),
                0.0006,
                Transform::from_xyz(side * s.x * 0.25, s.y * 0.0365, 0.),
            );
        }
    }
    super::super::ceiling_device::lens(
        bezel,
        &mut glass,
        head.lens(o) - forward * (aperture * 0.21),
        forward,
        aperture,
    );
    a.part(
        Surface::Plastic,
        &format!("{class}#finish{}", LidStock::Lens.slot()),
    )
    .append(glass);
}
