use super::super::plumbing::{self, SheetUv};
use super::*;
use crate::scene::procedural_indoor::{
    geometry::housing_outline, materials::worktop_finish::BASIN_LABEL,
};

pub(in super::super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let p = Washbasin::for_object(o);
    let s = o.size;
    shell(a, &p, s, o.finish_seed.unwrap_or(o.seed));
    mounting(a, &p, s);
    for i in 0..p.taps {
        let at = p.tap_mount(s, i);
        let points = p.spout_path(s, at);
        p.tap
            .build_spout(a, Surface::Chrome, p.tube_radius_m, at, &points);
        match p.control {
            TapControl::Sensor => {
                a.box_part(
                    Surface::Ink,
                    "faucet",
                    at + Vec3::new(0., 0.020, p.tube_radius_m * 1.44),
                    Vec3::new(0.012, 0.009, 0.003),
                    0.001,
                );
            }
            TapControl::Lever | TapControl::Crossheads => {
                let single = p.control == TapControl::Lever;
                // The single lever faces the nearest free side. Crossheads flank the spout.
                let toward = p.lever_side(at.x);
                for side in [toward, -toward]
                    .into_iter()
                    .take(if single { 1 } else { 2 })
                {
                    p.tap.build_valve(
                        a,
                        Surface::Chrome,
                        at + Vec3::X * (side * 0.060),
                        side,
                        if single { 2 } else { 1 },
                    );
                }
            }
        }
    }
    if let Some(x) = p.soap_x_m {
        let at = Vec3::new(x, p.deck_m, -0.375 * s.z);
        let pump = a.part(Surface::Chrome, "soap_dispenser");
        pump.lathe(
            &[
                (0.018, 0.),
                (0.018, 0.004),
                (0.012, 0.008),
                (0.011, 0.048),
                (0.006, 0.052),
                (0.006, 0.076),
                (0., 0.076),
            ],
            16,
            Transform::from_translation(at),
        );
        pump.planar_tube(
            &[
                at + Vec3::Y * 0.071,
                at + Vec3::new(0., 0.077, 0.014),
                at + Vec3::new(0., 0.074, 0.047),
                at + Vec3::new(0., 0.068, 0.051),
            ],
            0.0045,
            10,
            Vec3::X,
        );
    }
}

pub(super) fn sections(p: &Washbasin, s: Vec3) -> [[Vec3; 32]; 12] {
    let outline = housing_outline(p.roundness);
    let circle = housing_outline(2.);
    let half = s.xz() * Vec2::new(0.5, 0.495);
    let bowl = Vec2::new(0., s.z * 0.078);
    let t = p.deck_m;
    let low = t - p.depth_m;
    let cut = p.strainer_radius_m;
    let ring = |profile: &[Vec2; 32], half: Vec2, center: Vec2, y| {
        profile.map(|v| {
            let xy = center + half * v;
            Vec3::new(xy.x, y, xy.y)
        })
    };
    let throat = ring(&circle, Vec2::splat(cut), p.waste_center_m, low - 0.018);
    let inner = half * Vec2::new(0.84, 0.65);
    [
        throat,
        ring(&outline, inner * Vec2::new(0.75, 0.69), bowl, low - 0.018),
        ring(
            &outline,
            half * Vec2::new(0.94, 0.91),
            Vec2::ZERO,
            t - 0.057,
        ),
        ring(&outline, half, Vec2::ZERO, t - 0.016),
        ring(&outline, half * 0.994, Vec2::ZERO, t - 0.004),
        ring(&outline, half * 0.973, Vec2::ZERO, t),
        ring(&outline, inner, bowl, t),
        ring(&outline, inner * 0.965, bowl, t - 0.008),
        ring(&outline, inner * 0.84, bowl, t - p.depth_m * 0.66),
        ring(&outline, inner * 0.48, bowl, low + 0.016),
        ring(&circle, Vec2::splat(cut), p.waste_center_m, low),
        throat,
    ]
}

fn shell(a: &mut Assembly, p: &Washbasin, s: Vec3, finish_seed: u64) {
    let sections = sections(p, s);
    let mut u = [0.; 33];
    let chart = if p.form == BasinForm::Trough {
        // A brushed sheet has a mill direction. Wrapping the grain around the
        // perimeter creates a chevron in the well, especially at an offset waste.
        let stock = (finish_seed.wrapping_mul(0xd6e8_feb8_6659_fd93) >> 48) as u16;
        SheetUv::BrushedBlank(2.7 + 1.8 * f32::from(stock) / f32::from(u16::MAX))
    } else {
        let outer = &sections[3];
        for i in 0..32 {
            u[i + 1] = u[i] + outer[(i + 1) % 32].distance(outer[i]);
        }
        SheetUv::Developed(&u)
    };
    // Blend the changes in slope over the formed belly and well. The horizontal
    // deck, flange and waste have their own normals on both sides of the seam.
    let curved = &[2, 3, 4, 7, 8, 9];
    plumbing::shell(a.part(p.surface(), BASIN_LABEL), &sections, chart, curved);
    let cut = p.strainer_radius_m;
    let drain = Vec3::new(p.waste_center_m.x, p.deck_m - p.depth_m, p.waste_center_m.y);
    let metal = a.part(Surface::Metal, BASIN_LABEL);
    // A flanged waste fits the bore. The grate crosses it below the draining floor.
    metal.lathe(
        &[
            (cut + 0.003, 0.001),
            (cut - 0.001, 0.001),
            (cut - 0.003, -0.003),
            (cut - 0.003, -0.024),
            (cut + 0.001, -0.024),
            (cut + 0.001, -0.001),
            (cut + 0.003, 0.001),
        ],
        20,
        Transform::from_translation(drain),
    );
    for i in [-1., 0., 1.] {
        let x = i * 0.43 * cut;
        let half_chord = ((cut - 0.002).powi(2) - x * x).sqrt();
        a.box_part(
            Surface::Metal,
            BASIN_LABEL,
            drain + Vec3::new(x, -0.005, 0.),
            Vec3::new(0.0025, 0.0025, 2. * half_chord),
            0.0005,
        );
    }
    a.part(Surface::Ink, "sink").cylinder(
        cut - 0.002,
        0.002,
        Transform::from_translation(drain - Vec3::Y * 0.022),
    );
}

fn mounting(a: &mut Assembly, p: &Washbasin, s: Vec3) {
    let back = -0.5 * s.z;
    let t = p.deck_m;
    let low = t - p.depth_m;
    // An upstand closes the wet wall; two anchor plates and diagonal arms meet
    // the underside on either side of the waste and leave the space below open.
    a.box_part(
        p.surface(),
        BASIN_LABEL,
        Vec3::new(0., t + (p.backsplash_m - 0.035) * 0.5, back + 0.012),
        Vec3::new(s.x * 0.83, p.backsplash_m + 0.035, 0.024),
        0.004,
    );
    for side in [-1., 1.] {
        let x = side * s.x * 0.252;
        a.box_part(
            Surface::Metal,
            BASIN_LABEL,
            Vec3::new(x, t * 0.475, back + 0.007),
            Vec3::new(0.043, t * 0.95, 0.014),
            0.002,
        );
        a.part(Surface::Metal, BASIN_LABEL).rod(
            Vec3::new(x, 0.027, back + 0.01),
            Vec3::new(x, low - 0.009, s.z * 0.075),
            0.011,
        );
    }
    let x = p.waste_center_m.x;
    let z = p.waste_center_m.y;
    let return_z = z - 0.123;
    let mount_y = low * 0.60;
    let pipe = a.part(Surface::Chrome, "sink");
    pipe.planar_tube(
        &[
            Vec3::new(x, low - 0.023, z),
            Vec3::new(x, 0.081, z),
            Vec3::new(x, 0.055, z - 0.006),
            Vec3::new(x, 0.040, z - 0.022),
            Vec3::new(x, 0.034, z - 0.043),
            Vec3::new(x, 0.041, z - 0.066),
            Vec3::new(x, 0.058, z - 0.082),
            Vec3::new(x, mount_y - 0.023, z - 0.088),
            Vec3::new(x, mount_y - 0.006, return_z + 0.017),
            Vec3::new(x, mount_y, return_z),
            Vec3::new(x, mount_y, back + 0.005),
        ],
        0.016,
        16,
        Vec3::X,
    );
    pipe.cylinder(
        0.033,
        0.010,
        Transform::from_xyz(x, mount_y, back + 0.005)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
}
