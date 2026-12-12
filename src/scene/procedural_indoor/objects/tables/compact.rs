//! Short free-standing frames. All junctions below the top are fitted to the
//! actual bearings. In particular a bent runner does not touch the floor at
//! the nominal corner, and an X frame needs two separate planes.
use super::*;

pub(super) fn build<S: StructureSink>(
    a: &mut S,
    o: &IndoorObject,
    p: &TableProgram,
    anchor: Vec2,
    top: f32,
) {
    let mut rng = stream(product_seed(o), u64::from_le_bytes(*b"endframe"));
    let glide = rng.random_range(0.009..0.020);
    let frame = p.frame_surface;
    let label = o.kind.class_name();
    let pad = |part: &mut S::Part, x, z, r: f32| {
        part.lathe(
            &[(0., 0.), (0.89 * r, 0.), (r, glide), (0., glide)],
            12,
            Transform::from_xyz(x, 0., z),
        );
    };
    let radius = p.leg_radius;
    match p.support {
        0 | 1 => {
            let tie = rng.random_range(0.25..0.48);
            for sign in [-1., 1.] {
                let x = sign * anchor.x;
                let upper = anchor.y * if p.support == 1 { 0.38 } else { 1. };
                let foot = Vec3::new(x + sign * p.leg_rake, glide - 0.002, anchor.y + p.leg_rake);
                let head = Vec3::new(x, top - 0.008, upper);
                let toe = radius * p.leg_taper;
                for side in [-1., 1.] {
                    a.part(frame, label).post(
                        foot.with_z(side * foot.z),
                        head.with_z(side * upper),
                        toe,
                        radius,
                        p.leg_aspect,
                    );
                    pad(
                        a.part(Surface::Rubber, label),
                        foot.x,
                        side * foot.z,
                        toe + 0.003,
                    );
                }
                // One end bearer carries both sockets.
                a.box_part(
                    frame,
                    label,
                    Vec3::new(x, top - 0.008, 0.),
                    Vec3::new(radius * 2. + 0.009, 0.020, 2. * (upper + radius + 0.004)),
                    0.002,
                );
                if p.support == 1 {
                    let at = foot.lerp(head, tie);
                    a.part(frame, label)
                        .rod(at.with_z(-at.z), at, (radius * 0.52).min(0.014));
                }
            }
        }
        3 => {
            let tube = radius.min(anchor.y * 0.18);
            let lo = glide + tube - 0.0025;
            let hi = top - tube + 0.002;
            let r = p
                .frame_bend_m
                .max(tube * 2.35)
                .min(anchor.y * 0.51)
                .min((hi - lo) * 0.38);
            let flat = anchor.y - r;
            let at = flat * rng.random_range(0.53..0.72);
            // Include both bearing stations in the straight portion of the
            // sweep, away from the sloping normals of either corner.
            let mut path = [Vec3::ZERO; 27];
            for ((cy, cz, phase), arc) in [
                (lo + r, flat, PI),
                (hi - r, flat, FRAC_PI_2),
                (hi - r, -flat, 0.),
                (lo + r, -flat, -FRAC_PI_2),
            ]
            .into_iter()
            .zip(path.as_chunks_mut::<6>().0)
            {
                for (i, v) in arc.iter_mut().enumerate() {
                    let (sin, cos) = (phase - i as f32 * FRAC_PI_2 / 5.).sin_cos();
                    *v = Vec3::new(0., cy + r * cos, cz + r * sin);
                }
            }
            path[24] = Vec3::new(0., lo, -at);
            path[25] = Vec3::new(0., lo, at);
            path[26] = path[0];
            a.part(frame, label).end_loops(&path, tube, anchor.x);
            for x in [-anchor.x, anchor.x] {
                for z in [-at, at] {
                    pad(
                        a.part(Surface::Rubber, label),
                        x,
                        z,
                        (tube + 0.004).min(flat * 0.32),
                    );
                }
            }
        }
        4 => {
            let r = radius.min(anchor.y * 0.26);
            let lo = glide - 0.002;
            let hi = top + 0.002;
            let run = 2. * anchor.x / (hi - lo);
            let aspect = (1. + run * run).sqrt().min(0.046 / r);
            for side in [-1., 1.] {
                let outer = side * anchor.y;
                let inner = side * (anchor.y - 2.18 * r);
                for (x, z) in [(anchor.x, outer), (-anchor.x, inner)] {
                    let foot = Vec3::new(x, lo, z);
                    a.part(frame, label)
                        .post(foot, Vec3::new(-x, hi, z), r, r, aspect);
                    pad(a.part(Surface::Rubber, label), x, z, r * 1.03);
                }
                let middle = Vec3::new(0., (lo + hi) * 0.5, outer);
                a.part(frame, label)
                    .rod(middle, middle.with_z(inner), r * 0.49);
            }
        }
        5 => {
            let at = anchor.y * rng.random_range(0.61..0.81);
            for x in [-anchor.x, anchor.x] {
                a.box_part(
                    frame,
                    label,
                    Vec3::new(x, (top + glide) * 0.5, 0.),
                    Vec3::new(radius * 2., top - glide + 0.004, anchor.y * 2.),
                    0.004,
                );
                for z in [-at, at] {
                    pad(
                        a.part(Surface::Rubber, label),
                        x,
                        z,
                        (radius * 0.82).min(anchor.y - at),
                    );
                }
            }
        }
        _ => unreachable!(),
    }
    // A rail belongs between two end bearers. Pedestals, X frames,
    // trestles and hairpins already have their own load paths.
    let socket = match p.support {
        0 | 1 => radius + 0.0045,
        3 => radius.min(anchor.y * 0.18),
        _ => radius,
    };
    if p.support != 4 && anchor.x > socket + 0.01 {
        a.box_part(
            frame,
            label,
            Vec3::new(0., top - 0.016, 0.),
            Vec3::new(2. * (anchor.x - socket + 0.005), 0.036, 0.044),
            0.003,
        );
    }
}

// Keep the access cover off the working surface. Central drums and pedestals
// occupy the cable bay, and dressed dining tables have no service hardware.
pub(super) fn service(
    a: &mut impl StructureSink,
    o: &IndoorObject,
    p: &TableProgram,
    anchor: Vec2,
    top: f32,
) {
    let span = anchor.x - 0.055;
    let depth = anchor.y * 0.78;
    if matches!(p.support, 2 | 7 | 9)
        || span < 0.10
        || depth < 0.09
        || !linen::permits_power_module(o)
        || !(o.kind == ObjectKind::Desk || (o.kind == ObjectKind::Table && p.outline_exponent > 4.))
    {
        return;
    }
    let label = o.kind.class_name();
    let mut rng = stream(product_seed(o), u64::from_le_bytes(*b"cablebay"));
    let w = (o.size.x * rng.random_range(0.19..0.35)).min(1.76 * span);
    let h = rng.random_range(0.033..0.061);
    let d = f32::min(rng.random_range(0.063..0.116), depth - 0.03);
    let x = (span - w * 0.5) * rng.random_range(-0.92..0.92);
    let z = if matches!(p.support, 4 | 6 | 8) {
        0.
    } else {
        -depth + d * 0.5
    };
    let pos = Vec3::new(x, top - h * 0.5 + 0.002, z);
    a.box_part(Surface::Plastic, label, pos, Vec3::new(w, h, d), 0.004);
    a.box_part(
        Surface::Metal,
        label,
        pos + Vec3::Z * (d * 0.5 + 0.0007),
        Vec3::new(w * 0.77, h * 0.62, 0.002),
        0.,
    );
}
