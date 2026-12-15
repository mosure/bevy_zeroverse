//! The two acoustic wings and the lens bay partition one face of the shell.
//! The glass and the rubber bezel close the same aperture, including in depth captures.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use std::f32::consts::{FRAC_PI_2, TAU};

const SEGMENTS: usize = 16;
const FACE_Z: f32 = 0.27;
const REAR_Z: f32 = -0.28;

pub(super) fn lens_z(o: &IndoorObject, radius: f32) -> f32 {
    FACE_Z * o.size.z + 0.48 * radius
}

fn optical_cell(
    a: &mut Assembly,
    o: &IndoorObject,
    tf: Transform,
    x: f32,
    half: Vec2,
    radius: f32,
) {
    let z = FACE_Z * o.size.z;
    let bezel = a.part(
        Surface::Plastic,
        &format!("video_bar#finish{}", LidStock::Bonded.slot()),
    );
    let nose = tf.transform_point(Vec3::new(x, 0., z));
    let normal = tf.rotation * Vec3::Z;
    let rim = |i: usize| {
        let u = Vec2::from_angle((i % SEGMENTS) as f32 * (TAU / SEGMENTS as f32));
        let point = |offset: Vec2| nose + tf.rotation * offset.extend(0.);
        (point(half * u / u.abs().max_element()), point(u * radius))
    };
    let mut first = rim(0);
    for i in 1..=SEGMENTS {
        let next = rim(i);
        bezel.metric_quad([first.0, next.0, next.1, first.1], normal);
        first = next;
    }
    let axis = Transform::from_translation(nose)
        .with_rotation(tf.rotation * Quat::from_rotation_x(FRAC_PI_2));
    let mut glass = Geometry::default();
    bezel.split_lathe(
        &mut glass,
        &[
            (radius, 0.),
            (0.92 * radius, 0.59 * radius),
            (0.73 * radius, 0.59 * radius),
            (0.65 * radius, 0.38 * radius),
            (0.40 * radius, 0.455 * radius),
            (0., lens_z(o, radius) - z),
        ],
        3,
        SEGMENTS as u32,
        axis,
    );
    a.part(
        Surface::Plastic,
        &format!("video_bar#finish{}", LidStock::Lens.slot()),
    )
    .append(glass);
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: Program) {
    let tf = p.transform(o);
    let s = o.size;
    let h = s.y * 0.397;
    let w = s.x * 0.5;
    let end = p.end_radius_m;
    let low = p.window_center_x_m - 0.5 * p.window_width_m;
    let high = p.window_center_x_m + 0.5 * p.window_width_m;
    let case = Housing::for_object(o);
    let case_label = case.case_label(o);
    // Cross sections taper at the ends. The first face in each section is
    // a grille or the optical window. Its bevels belong to the enclosure.
    let section = |x: f32, scale: f32| {
        let y = h * scale;
        let face = s.z * FACE_Z;
        let back = s.z * REAR_Z;
        let corner = s.z
            * match p.shell {
                Shell::Wedge => 0.145,
                Shell::EndCaps => 0.045,
                _ => 0.075,
            };
        [
            (-y * 0.78, face),
            (y * 0.78, face),
            (y, face - corner),
            (y, back + corner),
            (y * 0.76, back),
            (-y * 0.76, back),
            (-y, back + corner),
            (-y, face - corner),
        ]
        .map(|(v, z)| tf.transform_point(Vec3::new(x, v, z)))
    };
    let (tip, shoulder) = match p.shell {
        Shell::Tapered => (0.48, 0.80),
        Shell::Wedge => (0.24, 0.52),
        Shell::EndCaps => (0.83, 0.96),
        Shell::Wraparound => (0.58, 0.86),
    };
    let stations = [
        (-w, tip),
        (-w + 0.23 * end, shoulder),
        (-w + end, 1.),
        (low, 1.),
        (high, 1.),
        (w - end, 1.),
        (w - 0.23 * end, shoulder),
        (w, tip),
    ];
    let mut previous = section(stations[0].0, stations[0].1);
    let cap = |g: &mut Geometry, ring: [Vec3; 8], outside| {
        // Opposing stations along each bevel form three trapezoids filling the end.
        for (l, r) in [(1, 4), (0, 5), (7, 6)] {
            let prev_l = (l + 1) % 8;
            let prev_r = r - 1;
            g.metric_quad([ring[prev_l], ring[prev_r], ring[r], ring[l]], outside);
        }
    };
    cap(a.part(case.surface, &case_label), previous, -Vec3::X);
    for (index, &(x, scale)) in stations[1..].iter().enumerate() {
        let next = section(x, scale);
        let middle = (previous[0] + previous[4] + next[0] + next[4]) * 0.25;
        for k in 0..8 {
            if k == 0 && index == 3 {
                continue;
            }
            let j = (k + 1) % 8;
            let points = [previous[k], next[k], next[j], previous[j]];
            let outward = (points[0] + points[1] + points[2] + points[3]) * 0.25 - middle;
            let acoustic = (k == 0 && !(p.shell == Shell::EndCaps && (index == 0 || index == 6)))
                || (p.shell == Shell::Wraparound && index != 3 && matches!(k, 1 | 7));
            if acoustic {
                a.part(p.facing, p.facing_label())
                    .metric_quad(points, outward);
            } else {
                a.part(case.surface, &case_label)
                    .metric_quad(points, outward);
            }
        }
        previous = next;
    }
    cap(a.part(case.surface, &case_label), previous, Vec3::X);

    let half = Vec2::new(
        p.window_width_m * if p.secondary_x_m.is_some() { 0.25 } else { 0.5 },
        h * 0.78,
    );
    optical_cell(a, o, tf, p.lens_x_m, half, p.aperture_radius_m);
    if let Some(x) = p.secondary_x_m {
        optical_cell(a, o, tf, x, half, p.aperture_radius_m * 0.72);
    }
    // A wall plate and two arms carry the pitched device. Only the backing
    // plate reaches the surveyed mounting plane.
    let wall = -s.z * 0.5;
    let plate = (s.z * 0.040).min(0.006);
    let mount = a.part(Surface::Metal, o.kind.class_name());
    mount.cuboid(
        Vec3::new(s.x * 0.41, s.y * 0.49, plate),
        plate * 0.16,
        Transform::from_xyz(0., s.y * 0.5, wall + plate * 0.5),
    );
    for side in [-1., 1.] {
        let x = side * s.x * 0.15;
        let back = tf.transform_point(Vec3::new(x, 0., (REAR_Z + 0.020) * s.z));
        mount.rod(Vec3::new(x, back.y, wall + plate * 0.70), back, s.y * 0.078);
    }
}
