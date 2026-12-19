//! Poster stands and exhibition pinups share admitted bounds, not a fixed layout.
use super::*;
mod exhibit;
pub(super) use exhibit::exhibition;
pub(crate) use exhibit::exhibition_prints;
pub mod floor_guide;
mod insert;
pub mod menu;

#[derive(Clone, Debug, serde::Serialize)]
pub struct SignageProgram {
    pub support: u32,
    pub width_fraction: f32,
    pub height_fraction: f32,
    pub tilt: f32,
    pub border_fraction: f32,
    pub foot_width: f32,
    pub finish: Surface,
    pub artwork_count: usize,
    pub margins: [f32; 4],
    pub horizontal_offset: f32,
    pub top_gap: f32,
    pub panel_bottom: f32,
    pub base: super::supports::SupportProgram,
}
pub fn parameters(o: &IndoorObject) -> SignageProgram {
    let mut r = stream(o.seed, 8260);
    SignageProgram {
        support: r.random_range(0..5),
        width_fraction: r.random_range(0.58..0.97),
        height_fraction: r.random_range(0.27..0.77),
        tilt: r.random_range(0.01..0.70),
        border_fraction: r.random_range(0.006..0.075),
        foot_width: r.random_range(0.55..0.94),
        finish: [Surface::Metal, Surface::Wood, Surface::Plastic][r.random_range(0..3)],
        artwork_count: r.random_range(1..=6),
        margins: std::array::from_fn(|_| r.random_range(0.008..0.13)),
        horizontal_offset: r.random_range(-0.40..0.40),
        top_gap: r.random_range(0.008..0.10),
        panel_bottom: r.random_range(0.08..0.32),
        base: super::supports::SupportProgram::sample(o.seed),
    }
}

pub(super) fn stand(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if let Some(stand) = menu::MenuStand::for_object(o, version) {
        stand.build(a, o);
        return;
    }
    let p = parameters(o);
    let s = o.size;
    let label = o.kind.class_name();
    let w = s.x * p.width_fraction;
    let h = s.y * p.height_fraction;
    let d = (s.z * 0.045).min(s.y * 0.018);
    let tilt = p.tilt.min((s.z * 0.34 / h).min(0.95).asin());
    let cy = s.y - h * tilt.cos() * 0.5 - d * tilt.sin() * 0.5 - s.y * p.top_gap;
    let sides: &[f32] = if p.support == 1 { &[-1., 1.] } else { &[1.] };
    let sheet = floor_guide::Sheet::for_stand(o, version, &p);
    let mut tops = Vec::new();
    for (i, &side) in sides.iter().enumerate() {
        let z = if p.support == 1 {
            // Put each complete panel on its side of the hinge. A fixed
            // centre spacing lets tall, steep A-frames intersect at the top.
            side * (h * tilt.sin() * 0.5 + d * tilt.cos() * 0.5 + s.z * 0.01)
        } else {
            0.
        };
        let tf = Transform::from_xyz((s.x - w) * p.horizontal_offset, cy, z).with_rotation(
            Quat::from_rotation_y(if side < 0. { PI } else { 0. }) * Quat::from_rotation_x(-tilt),
        );
        let mut board = Assembly::default();
        if let Some(sheet) = sheet {
            sheet.panel(&mut board, p.finish, label, Vec3::new(w, h, d));
        } else {
            board
                .part(p.finish, label)
                .cuboid(Vec3::new(w, h, d), d * 0.15, Transform::IDENTITY);
            let b = w.min(h) * p.border_fraction;
            let slot = super::super::super::materials::variants::object_slot(
                Surface::Art,
                o.seed.wrapping_add(i as u64 * 7001),
                o.finish_seed,
            );
            super::super::presentation::face(
                &mut board,
                Surface::Art,
                &format!("{label}#finish{slot}"),
                Vec3::new(
                    -w * 0.5 + b + w * p.margins[0],
                    -h * 0.5 + b + h * p.margins[2],
                    d * 0.5 + 0.0005,
                ),
                Vec3::new(
                    w * 0.5 - b - w * p.margins[1],
                    h * 0.5 - b - h * p.margins[3],
                    d * 0.5 + 0.0005,
                ),
            );
        }
        append_at(a, board, tf);
        let radius = s.x.min(s.z) * 0.018;
        if p.support == 0 || p.support == 3 {
            let top = tf.transform_point(Vec3::new(0., -h * 0.10, -d * 0.5));
            super::supports::build(a, o, &p.base, p.finish, top);
        } else {
            for sign in [-1., 1.] {
                let x = sign * w * 0.40;
                let foot = Vec3::new(
                    side * x + tf.translation.x,
                    s.y * 0.018,
                    if p.support == 1 {
                        side * s.z * 0.39
                    } else {
                        0.
                    },
                );
                a.box_part(
                    p.finish,
                    label,
                    foot,
                    Vec3::new(
                        s.x * 0.055,
                        s.y * 0.036,
                        s.z * if p.support == 1 { 0.16 } else { 0.86 },
                    ),
                    0.002,
                );
                a.part(p.finish, label).rod(
                    foot,
                    tf.transform_point(Vec3::new(x, -h * 0.45, -d * 0.5)),
                    radius,
                );
            }
        }
        tops.push(tf.transform_point(Vec3::new(0., h * 0.43, -d * 0.5)));
    }
    if tops.len() == 2 {
        a.part(p.finish, label).rod(tops[0], tops[1], s.z * 0.015);
    }
}
