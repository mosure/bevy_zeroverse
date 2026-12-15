use super::*;
use crate::scene::procedural_indoor::objects::public::supports;

impl MenuStand {
    pub(in super::super) fn build(self, a: &mut Assembly, o: &IndoorObject) {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"MenuCase"));
        if self.form == MenuForm::FoldingChalkboard {
            self.folding(a, o, &mut r);
        } else {
            self.pedestal(a, o, &mut r);
        }
    }

    fn panel(self, a: &mut Assembly, size: Vec3, finish: Surface, rim: f32, pose: Transform) {
        let inner = size.truncate() - Vec2::splat(2. * rim);
        let height = inner.y.min(inner.x / self.aspect());
        let print = Vec2::new(self.aspect(), 1.) * height;
        let mut leaf = Assembly::default();
        super::super::insert::inset_panel(
            &mut leaf,
            finish,
            "information_stand",
            size,
            Vec2::ZERO,
            print,
            self.slot(),
        );
        append_at(a, leaf, pose);
    }

    fn pedestal(self, a: &mut Assembly, o: &IndoorObject, r: &mut impl Rng) {
        let s = o.size;
        let rim = r.random_range(0.009..0.019);
        let w = s.x - 0.004;
        let h = (w - 2. * rim) / self.aspect() + 2. * rim;
        let t = r.random_range(0.014..0.024);
        let angle: f32 = r.random_range(0.075..0.31);
        let cy = s.y - 0.5 * (h * angle.cos() + t * angle.sin());
        let pose = Transform::from_xyz(0., cy, 0.).with_rotation(Quat::from_rotation_x(-angle));
        let mut base = supports::SupportProgram::sample(o.seed);
        base.foundation %= 2;
        let finish = if r.random_bool(0.73) {
            Surface::Metal
        } else {
            Surface::Plastic
        };
        let socket = pose.transform_point(Vec3::new(0., -h * 0.27, -t * 0.5));
        supports::build(a, o, &base, finish, socket - Vec3::Z * 0.015);
        a.box_part(
            finish,
            "information_stand",
            socket - Vec3::Z * 0.017,
            Vec3::new(0.064, 0.047, 0.040),
            0.003,
        );
        self.panel(a, Vec3::new(w, h, t), finish, rim, pose);
    }

    fn folding(self, a: &mut Assembly, o: &IndoorObject, r: &mut impl Rng) {
        let s = o.size;
        let label = "information_stand";
        let finish = if r.random_bool(0.85) {
            Surface::Wood
        } else {
            Surface::Metal
        };
        let t = r.random_range(0.019..0.032);
        let rim = r.random_range(0.026..0.044);
        let foot = s.z * 0.5 - t;
        let cap = t * 0.70;
        let slope = (foot - cap) / s.y;
        let z = |y: f32| foot - slope * y;
        let angle = slope.atan();
        let bottom = s.y * r.random_range(0.13..0.23);
        let top = s.y - t * 0.25;
        let mid = (top + bottom) * 0.5;
        let size = Vec3::new(s.x, (top - bottom) / angle.cos(), t);
        for side in [-1., 1.] {
            let pose = Transform::from_xyz(0., mid, side * z(mid)).with_rotation(
                Quat::from_rotation_y(if side > 0. { 0. } else { PI })
                    * Quat::from_rotation_x(-angle),
            );
            self.panel(a, size, finish, rim, pose);
            for x in [-1., 1.].map(|k| k * (s.x * 0.5 - rim * 0.65)) {
                // Horizontal end cuts let all four feet contact the same floor.
                let g = a.part(finish, label);
                let ring = |y| {
                    [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
                        .map(|(i, j)| Vec3::new(x + i * rim * 0.49, y, side * z(y) + j * t * 0.42))
                };
                let low = ring(0.);
                let high = ring(bottom + 0.003);
                g.metric_quad(low, Vec3::NEG_Y);
                g.metric_quad(high, Vec3::Y);
                for (i, out) in [Vec3::NEG_Z, Vec3::X, Vec3::Z, Vec3::NEG_X]
                    .into_iter()
                    .enumerate()
                {
                    let j = (i + 1) % 4;
                    g.metric_quad([low[i], low[j], high[j], high[i]], out);
                }
            }
        }
        // The hinge leaves join both backs at the crown. Folding stays fix
        // the spread lower down, inside the boards and clear of both faces.
        for x in [-s.x * 0.38, s.x * 0.38] {
            let y = top - 0.024;
            a.box_part(
                Surface::Metal,
                label,
                Vec3::new(x, y, 0.),
                Vec3::new(0.045, 0.013, 2. * z(y)),
                0.003,
            );
            let y = bottom + (top - bottom) * 0.25;
            a.part(Surface::Metal, label)
                .rod(Vec3::new(x, y, -z(y)), Vec3::new(x, y, z(y)), 0.004);
        }
    }
}
