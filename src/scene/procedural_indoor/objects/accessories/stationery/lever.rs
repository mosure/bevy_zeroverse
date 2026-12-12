//! The clincher plate and driver share a station on the closed arm. The lever,
//! magazine and nose then rotate together about the actual cross pin.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline;

#[derive(serde::Serialize)]
pub(super) struct Press {
    driver: f32,
    plate: f32,
    pivot_radius: f32,
    crown: f32,
    heel: f32,
    grip: bool,
}

pub(super) fn fit(o: &IndoorObject) -> (StaplerProgram, Press) {
    let mut p = stock(o);
    let mut r = stream(o.seed, u64::from_le_bytes(*b"Clincher"));
    let b = p.base;
    let driver = b.z * r.random_range(0.265..0.365) - p.hinge.z;
    let plate = (b.y * 0.21).clamp(0.0006, 0.0015);
    let grip = r.random_bool(0.52);
    let press = Press {
        driver,
        plate,
        pivot_radius: (p.hinge.y - b.y) * r.random_range(0.32..0.54),
        crown: r.random_range(0.35..0.76),
        heel: r.random_range(0.10..0.24),
        grip,
    };
    p.arm.z = driver + b.z * r.random_range(0.029..0.063);
    // Leave headroom for the entire open handle, including the curved grip.
    p.arm.y = p
        .arm
        .y
        .min((o.size.y - p.hinge.y - p.arm.z * p.opening.sin()) / p.opening.cos());
    (p, press)
}

impl Press {
    fn nose(&self, p: &StaplerProgram) -> Vec3 {
        Vec3::new(0., p.base.y + self.plate - p.hinge.y, self.driver)
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, p: &StaplerProgram) {
        let l = o.kind.class_name();
        let b = p.base;
        let s = p.arm;
        let nose = self.nose(p);
        let extra = p.hinge.y - b.y;
        a.part(p.base_finish, l).housing(
            &[
                (0., b.xz() * 0.45),
                (b.y * 0.30, b.xz() * 0.50),
                (b.y, b.xz() * 0.46),
            ],
            p.roundness,
            Transform::IDENTITY,
        );
        a.box_part(
            Surface::Metal,
            l,
            Vec3::new(0., b.y + 0.5 * self.plate, p.hinge.z + nose.z),
            Vec3::new(b.x * 0.55, self.plate, b.z * 0.114),
            self.plate * 0.22,
        );

        // A pair of stamped ears straddles the narrower magazine at the pivot.
        let axle = self.pivot_radius;
        for side in [-1., 1.] {
            a.box_part(
                p.finish,
                l,
                Vec3::new(side * b.x * 0.336, b.y + extra * 0.52, p.hinge.z),
                Vec3::new(b.x * 0.084, extra * 1.08, axle * 2.05),
                0.00055,
            );
        }
        a.part(Surface::Metal, l).cylinder(
            axle,
            b.x * 0.87,
            Transform::from_translation(p.hinge).with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        );
        let hinge =
            Transform::from_translation(p.hinge).with_rotation(Quat::from_rotation_x(-p.opening));
        let channel = a.part(Surface::Metal, l);
        let half = b.z * 0.019;
        let top = s.y * 0.23;
        channel.cuboid(
            Vec3::new(b.x * 0.52, top - nose.y * 0.57, self.driver),
            0.0005,
            hinge.mul_transform(Transform::from_xyz(
                0.,
                (top + nose.y * 0.57) * 0.5,
                self.driver * 0.5 - half,
            )),
        );
        channel.cuboid(
            Vec3::new(b.x * 0.44, top - nose.y, half * 2.),
            0.00035,
            hinge.mul_transform(Transform::from_xyz(0., (top + nose.y) * 0.5, self.driver)),
        );

        let tf = hinge
            .mul_transform(Transform::from_xyz(0., s.y * 0.5, 0.))
            .with_rotation(hinge.rotation * Quat::from_rotation_x(FRAC_PI_2));
        let section = |z, width, height| (s.z * z, Vec2::new(s.x * width, s.y * height) * 0.5);
        let heel = section(self.heel, 0.89, 0.84);
        let peak = section(self.crown, 1., 1.);
        let front = section(0.88, 0.94, 0.84);
        let end = section(1., p.nose_taper, 0.64);
        let outline = housing_outline(p.roundness);
        let handle = a.part(p.finish, l);
        let start = section(0., 0.70, 0.70);
        if self.grip {
            // Replace two upper bands with a soft touch insert, sharing the
            // boundary vertices exactly. Section +Z is the underside here.
            let rings = [start, heel, peak, front, end];
            let insert = |band, side| (1..=2).contains(&band) && (18..30).contains(&side);
            handle.housing_sections(&rings, &outline, tf, true, None, |i, j| !insert(i, j));
            a.part(Surface::Rubber, l)
                .housing_sections(&rings, &outline, tf, false, None, insert);
        } else {
            handle.housing(&[start, peak, front, end], p.roundness, tf);
        }
    }
}

#[cfg(test)]
#[test]
fn the_closed_driver_lands_on_its_plate_and_lifts_clear() {
    use crate::scene::procedural_indoor::{items::sizing, objects::audit};
    let mut missed = 0;
    let mut grips = 0;
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::Stapler, seed);
        o.size = sizing::loose(o.kind, &mut stream(seed, 234)).unwrap();
        let old = stock(&o);
        // The original magazine ran to 96% of the arm. Check whether that
        // station was actually above the old plate in the closed position.
        let old_end = old.hinge.z + old.arm.z * 0.96;
        missed += usize::from((old_end - 0.32 * old.base.z).abs() > old.base.z * 0.07);
        let (p, press) = fit(&o);
        grips += usize::from(press.grip);
        let nose = press.nose(&p);
        let closed = p.hinge + nose;
        assert!((closed.y - p.base.y - press.plate).abs() < 1e-6);
        assert!((0.26..0.37).contains(&(closed.z / p.base.z)));
        let mut mesh = Assembly::default();
        press.build(&mut mesh, &o, &p);
        let metal = mesh.part(Surface::Metal, o.kind.class_name());
        // Both front and rear extents of the anvil surround the closed nose.
        for sign in [-1., 1.] {
            assert!(metal
                .positions
                .iter()
                .any(|v| (v[1] - closed.y).abs() < 1e-6
                    && (v[2] - closed.z) * sign > p.base.z * 0.04));
        }
        for t in [0.25, 0.50, 0.75, 1.] {
            let open = p.hinge + Quat::from_rotation_x(-p.opening * t) * nose;
            assert!(open.y > closed.y);
        }
    }
    eprintln!("old magazine ended outside plate {missed}/512, soft inserts {grips}/512");
    assert!((175..350).contains(&grips));
}
