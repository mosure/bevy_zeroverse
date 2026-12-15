//! Locs are rooted in offset scalp sections. Their diameter sets the section
//! spacing. Below the nape each shaft takes its own path over the wearer's
//! collar, while its length still belongs to a common cut.
use super::{crown::Crown, smooth, strands, Geometry, Groom};
use crate::scene::procedural_indoor::{humans::hair::LocCut, layout::stream};
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::TAU;

fn rear_count(span: f32, width: f32, diameter: f32) -> usize {
    (span * width * 0.5 / (diameter * 0.74))
        .round()
        .clamp(16., 38.) as usize
}

pub(super) fn append(
    mesh: &mut Geometry,
    groom: &Groom,
    crown: &Crown,
    cut: LocCut,
    mut spans: [(f32, f32); 3],
    front: [usize; 2],
    profile: impl Fn(f32) -> Vec2,
) -> usize {
    // Hair tucked behind an ear joins the rear bank over that shoulder.
    spans[0].0 -= if front[0] == 0 { 0.26 } else { 0. };
    spans[0].1 += if front[1] == 0 { 0.26 } else { 0. };
    let rear = rear_count(spans[0].1 - spans[0].0, groom.size.x, cut.diameter_m);
    let mut rear_end = mesh.positions.len();
    let nape = groom.centre.y - groom.size.y * 0.5;
    let length = cut.nape_length_m(groom.program.drop_m);
    // A short lower row grows from the occiput beneath the combed crown.
    // It covers the nape when the outer locks separate during a head turn.
    let lower_span = (spans[0].0 * 0.70, spans[0].1 * 0.70);
    for (bank, (left, right), count) in [
        (0, spans[0], rear),
        (3, lower_span, (rear / 4).clamp(4, 8)),
        (1, spans[1], front[0]),
        (2, spans[2], front[1]),
    ] {
        let lower = bank == 3;
        let frontward = matches!(bank, 1 | 2);
        let mut rng = stream(groom.seed, u64::from_le_bytes(*b"LocRoots") + bank as u64);
        let offset = rng.random_range(0..3);
        for i in 0..count {
            let u = (i as f32 + rng.random_range(0.29..0.71)) / count as f32;
            let heading = left.lerp(right, u);
            let (side, back) = heading.sin_cos();
            let tier = if lower {
                0.
            } else {
                ((i + offset) % 3) as f32 * 0.5
            };
            // The higher sections sweep over the lower ones and emerge farther
            // from the scalp. Side sections start farther forward at the crown.
            let comb = if frontward {
                0.21 + 0.48 * tier
            } else {
                0.11 + 0.37 * tier
            };
            let root_angle = heading
                + side * comb
                + 0.16 * groom.program.sweep
                + rng.random_range(-0.055..0.055);
            let root_y = groom.centre.y
                + groom.size.y
                    * (if lower { 0.104 } else { 0.17 + 0.245 * tier }
                        + 0.021 * back
                        + rng.random_range(-0.034..0.034));
            // The lower row starts near the temple band used by the crown.
            // Give its roots their own run down the scalp before they emerge.
            let temple_y = groom.centre.y + groom.size.y * if lower { -0.065 } else { 0.082 };
            let root_shell = crown.meridian(root_angle, groom);
            let shell = crown.meridian(heading, groom);
            let loft = |angle: f32, y, radius| {
                let (s, c) = angle.sin_cos();
                let p = Vec3::new(groom.centre.x + s * radius, y, groom.centre.z + c * radius);
                let (h, field, _) = groom.sample(p);
                h * smooth(0., 0.012, field)
            };
            let crown_loft = loft(root_angle, root_y, root_shell.radius(root_y));
            let temple_loft = loft(heading, temple_y, shell.radius(temple_y));
            let radius = cut.diameter_m * 0.5 * rng.random_range(0.84..1.16);
            let face_frame = if frontward {
                let toward_face = if bank == 1 { 1. - u } else { u };
                groom.program.face_frame[bank - 1] * (0.16 + 0.70 * toward_face)
            } else {
                0.
            };
            let tier_lift = cut.layering
                * (length + 0.048)
                * (tier * 0.66 + side * side * 0.23 + rng.random_range(0.0..0.23));
            let worn = if lower {
                length * rng.random_range(0.34..0.72) - rng.random_range(0.0..0.017)
            } else {
                length
            };
            let tip_y = nape - worn + tier_lift + face_frame * (length + 0.045);
            let phase = rng.random_range(0.0..TAU);
            let bend =
                cut.diameter_m * rng.random_range(0.22..0.84) * (0.55 + groom.program.loc_relief);
            let wavelength = groom.program.wave_length_m * rng.random_range(1.0..1.78);
            let drift = Vec2::new(
                rng.random_range(-0.063..0.063),
                rng.random_range(-0.030..0.034),
            );
            let shoulder_y = nape + rng.random_range(0.016..0.054);
            let shoulder_depth = rng.random_range(0.094..0.15);
            let over = radius * if lower { 0.24 } else { 0.78 + 1.35 * tier };
            let outward = if frontward {
                0.012 + 0.012 * (1. - face_frame)
            } else {
                0.012 + 0.022 * side.abs()
            };
            let centre = |y| {
                let planted = smooth(0., 0.035, root_y - y);
                let along_head = smooth(root_y, temple_y, y);
                let over_collar = smooth(shoulder_y, shoulder_y - shoulder_depth, y);
                // Locks worn behind an ear turn around the nape before they
                // meet the shoulder. Dropping straight from the temple can
                // send them between the collar and the side of a turning neck.
                let behind_ear = if frontward {
                    0.
                } else {
                    0.47 * side.powi(3) * smooth(temple_y + 0.018, nape + 0.016, y)
                };
                let a = root_angle.lerp(heading, along_head) - behind_ear;
                let (s, c) = a.sin_cos();
                let r = root_shell.radius(y).lerp(shell.radius(y), along_head) - 0.0045
                    + planted * (0.0045 + crown_loft.lerp(temple_loft, along_head) + over);
                let body = profile(y);
                let x_head = s * r;
                let x_shoulder = if frontward {
                    x_head + side * outward * groom.program.spread
                } else {
                    // The rounded scalp opens into a shallow fan over the
                    // shoulder blades, inside the arc of the swinging arms.
                    side.lerp(2. * u - 1., 0.56)
                        * groom.size.x
                        * (0.44 + 0.10 * tier)
                        * (0.88 + 0.12 * groom.program.spread)
                };
                let supported_z = if frontward {
                    body.x - over - 0.008 - 0.012 * face_frame
                } else {
                    // The axial profile includes the fullest part of the
                    // torso at every height. Use it as a coarse guide only.
                    // Back::route fits each side to its actual posed garment.
                    (groom.centre.z + shell.radius(temple_y) * (0.49 + 0.43 * back.max(0.)))
                        .max(body.y - 0.024 - 0.021 * side.abs())
                        + over
                };
                let free = (temple_y - y).max(0.);
                let wave = phase + TAU * free / wavelength;
                // Neighbours share the lay on the neck. Independent bends
                // develop as they clear the collar, without parting at the root.
                let loose = smooth(nape + 0.07, nape - 0.075, y);
                Vec3::new(
                    groom.centre.x
                        + x_head.lerp(x_shoulder + 0.012 * groom.program.sweep, over_collar)
                        + loose * (bend * wave.sin() + drift.x * free),
                    y,
                    (groom.centre.z + c * r).lerp(supported_z, over_collar)
                        + loose * (bend * 0.65 * wave.cos() + drift.y * free),
                )
            };
            let section = Vec2::new(radius, radius * rng.random_range(0.83..1.0));
            let across = Vec3::new(back, 0., -side);
            shaft(
                mesh,
                [root_y, tip_y],
                centre,
                section,
                across,
                cut.tip_diameters * radius * 2.,
                phase,
            );
        }
        if !frontward {
            rear_end = mesh.positions.len();
        }
    }
    rear_end
}

const MAX_ROWS: usize = 34;

/// Extra rings sample the closed end in millimetres even on a very long loc.
/// The final normal follows the lock where it hangs at an angle.
fn shaft(
    mesh: &mut Geometry,
    [root, tip]: [f32; 2],
    centre: impl Fn(f32) -> Vec3,
    section: Vec2,
    across: Vec3,
    end_length: f32,
    phase: f32,
) {
    let length = root - tip;
    let end_length = end_length.min(length * 0.18);
    let regular = ((length - end_length) / 0.014)
        .ceil()
        .clamp(10., (MAX_ROWS - 5) as f32) as usize;
    let rows = regular + 5;
    let mut path = [Vec3::ZERO; MAX_ROWS];
    let mut widths = [1.; MAX_ROWS];
    for row in 0..=regular {
        let along = (length - end_length) * row as f32 / regular as f32;
        path[row] = centre(root - along);
        let fullness = 0.38 + 0.62 * smooth(0., 0.035, along);
        widths[row] = fullness
            * (1.
                + 0.055 * (phase + along * 81.).sin()
                + 0.035 * (0.7 * phase + along * 137.).sin());
    }
    let width = widths[regular];
    // Closer stations at the tip resolve its curvature after the final
    // garment fit recomputes area-weighted normals. Keep a finite cap.
    for (k, theta) in [0.48_f32, 0.94, 1.35, 1.538].into_iter().enumerate() {
        path[regular + 1 + k] = centre(tip + end_length * (1. - theta.sin()));
        widths[regular + 1 + k] = width * theta.cos();
    }
    strands::loose_lock(
        mesh,
        &path[..rows],
        section,
        across,
        |t| widths[(t * (rows - 1) as f32).round() as usize],
        phase * 0.01,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    const SIDES: usize = 10;

    #[test]
    fn thinner_locs_fill_the_same_scalp_with_more_sections() {
        for width in [0.135, 0.16, 0.21] {
            let counts = [0.008, 0.013, 0.019].map(|d| rear_count(2.9, width, d));
            assert!(counts[0] >= counts[1] && counts[1] >= counts[2]);
            assert!(counts[0] >= counts[2] + 7 && counts[0] <= 38 && counts[2] >= 16);
        }
    }

    #[test]
    fn loc_ends_are_closed_rounded_and_retain_metric_fibre_distance() {
        let section = Vec2::new(0.008, 0.0068);
        for length in [0.055, 0.22, 0.65] {
            let mut mesh = Geometry::default();
            let centre = |y: f32| Vec3::new(y * 0.26, y, 0.3 * y);
            shaft(
                &mut mesh,
                [length, 0.],
                centre,
                section,
                Vec3::X,
                0.017,
                0.63,
            );
            strands::recompute_normals(&mut mesh, 0, 0);
            let caps = mesh.positions.len() - 2;
            let rows = caps / (SIDES + 1);
            let ring = |i| Vec3::from(mesh.positions[i * (SIDES + 1)]);
            let widths: Vec<_> = (rows - 5..rows)
                .map(|i| {
                    let opposite = Vec3::from(mesh.positions[i * (SIDES + 1) + SIDES / 2]);
                    ring(i).distance(opposite)
                })
                .collect();
            assert!(widths.windows(2).all(|p| p[0] > p[1]));
            assert!(widths[0] > 0.012 && widths[4] < 0.001);
            let down = -centre(1.).normalize();
            assert!(Vec3::from(mesh.normals[caps + 1]).dot(down) > 0.999);
            for &n in &mesh.normals[(rows - 1) * (SIDES + 1)..caps] {
                assert!(Vec3::from(n).dot(down) > 0.92);
            }
            assert!((mesh.uvs[caps + 1][1] - centre(length).length()).abs() < 0.0001);
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(mesh.positions[i as usize]));
                assert!((b - a).cross(c - a).length_squared() > 1e-17);
            }
        }
    }
}
