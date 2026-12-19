//! Layered closed tresses. Front and rear lengths route around the torso rather
//! than expanding radially into a cape around the shoulders.
use super::{groom::Groom, strands, Geometry, HairStyle, IndoorHuman};
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::{PI, TAU};

mod contact;
pub(super) use contact::blend as blend_root_normals;
mod crown;
mod fibres;
mod locs;
mod sections;
mod surface;
pub(super) use fibres::Fibres;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn ear_edges(groom: &Groom, side: f32) -> (f32, f32, f32) {
    // Two sites of the person's seeded noise field allow both ears covered or
    // both tucked, even with the same comb direction.
    let local = groom.noise(Vec3::new(side * 3.71, 2.26, -0.83), 1.);
    let sweep = side * (0.22 * groom.program.sweep + 0.10 * groom.part);
    let tuck = smooth(-0.38, 0.38, 1.35 * local + sweep);
    let rear = 1.54 - 0.19 * tuck;
    let temple = 1.56 + 0.22 * tuck;
    let fringe = PI * 0.72 + 0.10 * groom.program.layers + 0.055 * side * groom.part;
    (rear, temple, fringe)
}

/// Fit the leading edge of a loose section to this temple. With a common
/// forward comb angle the front edge can emerge from the forehead several
/// millimetres below the roots. Sample the worn scalp once per side, then
/// bring the free length forward again beside the cheek.
fn temple_limit(crown: &crown::Crown, groom: &Groom, side: f32, temple: f32, front: f32) -> f32 {
    let y = groom.centre.y + 0.22 * groom.size.y;
    let mut lo = temple + 0.22;
    let mut hi = front;
    for _ in 0..6 {
        let mid = (lo + hi) * 0.5;
        let r = crown.meridian(side * mid, groom).radius(y);
        let (sn, cs) = (side * mid).sin_cos();
        let p = Vec3::new(groom.centre.x + sn * r, y, groom.centre.z + cs * r);
        if groom.hairline_field(p) > 0.006 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

struct Hem {
    rise: f32,
    roundness: f32,
    diagonal: f32,
}

impl Hem {
    fn sample(groom: &Groom, style: HairStyle, drop: f32) -> Self {
        let mut rng = crate::scene::procedural_indoor::layout::stream(
            groom.seed,
            u64::from_le_bytes(*b"CutEdges"),
        );
        let bow = rng.random::<f32>();
        let rise = (drop * (0.12 + 0.42 * groom.program.layers)).min(0.115) * bow * bow;
        Self {
            rise,
            roundness: rng.random(),
            diagonal: if style == HairStyle::AsymmetricBob {
                rng.random_range(0.045..0.105) * if rng.random_bool(0.5) { 1. } else { -1. }
            } else {
                0.
            },
        }
    }

    fn lift(&self, angle: f32, side: f32) -> f32 {
        self.rise * side.abs().lerp(side * side, self.roundness) + self.diagonal * angle / PI
    }
}

pub(super) fn append(
    h: &IndoorHuman,
    groom: &Groom,
    rest: &[Vec3],
    faces: &[i64],
    dominant: &[usize],
    labels: &[String],
    g: &mut Geometry,
) -> usize {
    let style = HairStyle::from_id(h.hairstyle).unwrap();
    let bob = matches!(style, HairStyle::Bob | HairStyle::AsymmetricBob);
    let drop = if bob {
        0.008 + groom.program.drop_m * 0.13
    } else {
        groom.program.drop_m
    };
    let lo = groom.centre.y - groom.size.y * 0.5;
    let crown = crown::Crown::fit(groom, rest, faces, |i| labels[dominant[i]] == "head");
    let bottom = lo - drop;
    const BANDS: usize = 18;
    let mut support = [Vec2::new(-0.025, 0.035); BANDS];
    for (i, &p) in rest.iter().enumerate() {
        let name = &labels[dominant[i]];
        if !["spine", "neck", "root", "breast", "clavicle", "pelvis"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            || !(bottom - 0.07..lo + 0.05).contains(&p.y)
        {
            continue;
        }
        for (j, band) in support.iter_mut().enumerate() {
            let y = bottom + (lo - bottom) * j as f32 / (BANDS - 1) as f32;
            if (p.y - y).abs() < 0.065 {
                band.x = band.x.min(p.z);
                band.y = band.y.max(p.z);
            }
        }
    }
    // Once a length clears a shoulder it hangs toward the floor. The lower
    // back narrowing at the waist should not pull the free ends back inward.
    let slack = 0.12 * (lo - bottom) / (BANDS - 1) as f32;
    for row in (0..BANDS - 1).rev() {
        support[row].x = support[row].x.min(support[row + 1].x + slack);
        support[row].y = support[row].y.max(support[row + 1].y - slack);
    }
    let profile = |y: f32| {
        let f = ((y - bottom) / (lo - bottom) * (BANDS - 1) as f32).clamp(0., (BANDS - 1) as f32);
        let i = (f.floor() as usize).min(BANDS - 2);
        support[i].lerp(support[i + 1], smooth(0., 1., f - i as f32))
    };
    // Keep the temple sections separate from any opening over the ear.
    let (rear_l, temple_l, fringe_l) = ear_edges(groom, -1.);
    let (rear_r, temple_r, fringe_r) = ear_edges(groom, 1.);
    let front_sections = groom
        .program
        .front_sections
        .unwrap_or([4, 4])
        .map(usize::from);
    if let Some(cut) = groom.program.loc_cut.filter(|_| style == HairStyle::Locs) {
        return locs::append(
            g,
            groom,
            &crown,
            cut,
            [
                (-rear_l, rear_r),
                (-fringe_l, -temple_l),
                (temple_r, fringe_r),
            ],
            front_sections,
            profile,
        );
    }
    let hem = Hem::sample(groom, style, drop);
    let count = ((groom.size.x * 1.8 / groom.program.clump_width_m) as usize).clamp(18, 32);
    // Combed-back sections join the rear curtain. Keep the existing ear
    // openings and scalp roots; no guide has to cross the face or shoulder.
    let count = count + front_sections.iter().filter(|&&n| n == 0).count() * 2;
    let mut rear_end = g.positions.len();
    for (region, (a_lo, a_hi, locks, front)) in [
        (-rear_l, rear_r, count, false),
        (-fringe_l, -temple_l, front_sections[0], true),
        (temple_r, fringe_r, front_sections[1], true),
    ]
    .into_iter()
    .enumerate()
    {
        if locks == 0 {
            continue;
        }
        let locs = style == HairStyle::Locs;
        let mut loc_rng = locs.then(|| {
            crate::scene::procedural_indoor::layout::stream(
                groom.seed,
                u64::from_le_bytes(*b"LocCombs") + region as u64,
            )
        });
        let rings = if style == HairStyle::CurlyLong {
            44
        } else {
            32
        };
        let sweep_back = if front && !locs && h.portrait_detail().is_some() {
            let dir = a_lo.signum();
            let temple = a_lo.abs().min(a_hi.abs());
            let fringe = a_lo.abs().max(a_hi.abs());
            let limit = temple_limit(&crown, groom, dir, temple, fringe);
            Some((dir, temple, (limit - temple) / (fringe - temple)))
        } else {
            None
        };
        let mut guides = Vec::with_capacity(if locs { 0 } else { locks + 1 });
        for i in 0..locks + usize::from(!locs) {
            let u = (i as f32 + if locs { 0.5 } else { 0. }) / locks as f32;
            let angle = a_lo.lerp(a_hi, u);
            let cluster = groom.noise(Vec3::new(angle * 3., 0.2, 0.5), 2.);
            let lock = groom.noise(Vec3::new(angle * 7.9, 1.72, -3.2), 2.);
            let (loc_turn, loc_length, loc_width) = loc_rng.as_mut().map_or((0., 0., 1.), |r| {
                (
                    r.random_range(-PI..PI),
                    r.random_range(-1.0..1.0),
                    r.random_range(0.83..1.15),
                )
            });
            let angle = angle + cluster * (a_hi - a_lo) / locks as f32 * 0.24 * (4. * u * (1. - u));
            let (side, back) = angle.sin_cos();
            let outline = crown.meridian(angle, groom);
            // Comb the upper lengths out from the crown. Their free lengths
            // keep their own azimuth once they pass the temple.
            let lead = side * (if front { 0.47 } else { 0.24 } + 0.11 * groom.program.part_curve)
                + groom.program.sweep * 0.12;
            let upper_angle = sweep_back.map_or(angle, |(dir, temple, fraction)| {
                dir * (temple + fraction * (angle.abs() - temple))
            });
            let root_angle = upper_angle
                + if sweep_back.is_some() {
                    lead * 0.42
                } else {
                    lead
                };
            let root_outline = crown.meridian(root_angle, groom);
            let top = groom.centre.y
                + groom.size.y
                    * (0.382 + 0.048 * back + 0.024 * side * groom.part + 0.026 * cluster);
            // The scalp can stand several millimetres above the skin. Follow
            // that particular cut through the crown-to-temple transition.
            let temple_y = groom.centre.y + 0.10 * groom.size.y;
            let loft = |y, r, a: f32| {
                let (s, c) = a.sin_cos();
                let p = Vec3::new(groom.centre.x + s * r, y, groom.centre.z + c * r);
                let (height, field, _) = groom.sample(p);
                height * smooth(0., 0.012, field)
            };
            let upper_loft = loft(top, root_outline.radius(top), root_angle);
            let lower_loft = loft(temple_y, outline.radius(temple_y), angle);
            let cut_layer = if style == HairStyle::LayeredLong {
                0.16
            } else {
                0.075
            };
            let tip = bottom
                + groom.program.layers * cut_layer * (0.46 + 0.30 * cluster + 0.38 * side * side)
                + lock
                    * if locs {
                        0.022 + 0.045 * groom.program.layers
                    } else {
                        0.003 + 0.010 * groom.program.layers
                    }
                + hem.lift(angle, side);
            // Graduate from the longer hair beside the ear towards the cheek.
            // Preserve the rear curtain's support and each lock's scalp root.
            let tip = tip + loc_length * (0.011 + 0.030 * groom.program.layers);
            let from_ear = if front {
                let fringe = if angle < 0. { fringe_l } else { fringe_r };
                let temple = if angle < 0. { temple_l } else { temple_r };
                smooth(temple, fringe, angle.abs())
            } else {
                0.
            };
            let tip = if front {
                let graduation = 0.30 + 0.70 * from_ear;
                let lift = (lo + groom.size.y * 0.20 - tip).max(0.);
                tip + lift * groom.program.face_frame[usize::from(angle > 0.)] * graduation
            } else {
                tip
            };
            let loc = if style == HairStyle::Locs {
                groom.program.loc_relief
            } else {
                0.
            };
            // Only a slight common sway. Each loose section takes its own
            // turns below the crown, and each loc has its own centreline.
            let phase = angle * 0.46 + groom.part * 2. + cluster * 0.32;
            let below_nape = |y| smooth(lo + 0.025, lo - 0.085, y);
            // At the collar the hair beside the ear drapes farther across the
            // shoulder than the shorter inside layers framing the cheek.
            let shoulder = if front {
                side.signum()
                    * groom.size.x
                    * (0.17 + 0.09 * groom.program.layers)
                    * (1. - from_ear)
            } else {
                0.
            };
            let curl = match style {
                HairStyle::WavyLong | HairStyle::CurlyLong => groom.program.curl_radius_m * 0.19,
                HairStyle::Locs => 0.0015 + loc * (0.006 + 0.003 * cluster),
                _ => 0.001,
            };
            let centre = |t: f32| {
                let y = top + (tip - top) * t;
                // Start beneath the skin, follow the actual upper skull and
                // let the hair fall away from the sides of the head below it.
                let comb = smooth(top, temple_y, y);
                let emerge = smooth(0., 0.069 + 0.016 * cluster, top - y);
                // Jaw-length bobs turn under the nape before reaching the
                // shoulders. Fit any actual collar contact on the posed body.
                let neck = if bob {
                    smooth(lo - 0.025, lo - 0.19, y)
                } else {
                    smooth(lo + 0.015, lo - 0.15, y)
                };
                let shell = upper_loft.lerp(lower_loft, comb) * (1. - neck);
                let tuck = if bob {
                    (0.004 + 0.009 * groom.program.layers) * smooth(0.50, 1., t)
                } else {
                    0.
                };
                let head_radius = root_outline.radius(y).lerp(outline.radius(y), comb) - 0.0045
                    + (0.0075 + shell) * emerge
                    - tuck;
                let mut direction = root_angle.lerp(upper_angle, comb);
                if sweep_back.is_some() {
                    // Reach the original guide below the zygomatic arch.
                    let height = (y - groom.centre.y) / groom.size.y;
                    direction = direction.lerp(angle, smooth(0.18, -0.11, height));
                }
                if front && !locs {
                    direction = direction.lerp(
                        (a_lo + a_hi) * 0.5,
                        smooth(0.18, 0.96, t) * (0.21 + 0.23 * groom.program.layers),
                    );
                }
                let (side, back) = direction.sin_cos();
                let body = profile(y);
                // Locs follow their planted rows down the scalp. Let their
                // independent bends develop only as they clear the nape.
                let free_turn = if locs {
                    (loc_turn + loc * lock * 3.) * below_nape(y)
                } else {
                    0.
                };
                let wave =
                    (groom.centre.y - y) / groom.program.wave_length_m * TAU + phase + free_turn;
                let fade = smooth(
                    groom.size.y * 0.15,
                    -groom.size.y * 0.36,
                    y - groom.centre.y,
                );
                let x = groom.centre.x
                    + side * head_radius * (1. + neck * (groom.program.spread - 1.) * 0.3)
                    + neck * groom.program.sweep * 0.018
                    + neck * shoulder
                    + curl * fade * wave.sin() * (0.78 + 0.18 * back);
                let z_head = groom.centre.z + back * head_radius;
                let z_body = if front {
                    body.x - 0.025 - 0.017 * from_ear - 0.010 * back * back
                } else {
                    // Preserve the rounded fall. Final clearance is fitted
                    // against the wearer's posed garment.
                    body.y + 0.012 + 0.023 * back - 0.010 * side * side
                };
                let z = z_head * (1. - neck)
                    + z_body * neck
                    + curl * fade * (1. + wave.cos()) * if front { -1. } else { 1. };
                Vec3::new(x, y, z)
            };
            // Use the actual arc spacing on the elliptical head. A world-X
            // ribbon collapses edge-on beside either ear in a side view.
            let across = Vec3::new(groom.size.x * angle.cos(), 0., -groom.size.z * angle.sin());
            let pitch = 0.5 * across.length() * (a_hi - a_lo) / locks as f32;
            let path: Vec<_> = (0..=rings)
                .map(|row| centre(row as f32 / rings as f32))
                .collect();
            if locs {
                let width =
                    (groom.program.clump_width_m * 0.48).min(pitch * 0.60) * (0.90 + 0.22 * lock);
                let section = width
                    * Vec2::new(
                        1. + loc * cluster * 0.30,
                        1. - loc * (0.16 + cluster * 0.14),
                    );
                strands::loose_lock(
                    g,
                    &path,
                    section,
                    across.normalize(),
                    |t| {
                        let end_zone = (0.022 + groom.program.layers * 0.014) / (top - tip);
                        (0.31 + 0.69 * smooth(0., 0.15, t))
                            * (1. + (loc_width - 1.) * below_nape(top.lerp(tip, t)))
                            * (1. - 0.53 * smooth(1. - end_zone, 1., t))
                    },
                    (phase + loc_turn) * 0.01,
                );
            } else {
                guides.push(surface::Guide {
                    path,
                    ridge: 0.0010 + 0.0011 * (0.5 + cluster * 0.5),
                    tip: (0.0007 + 0.0026 * groom.program.layers) * (0.74 + 0.26 * lock),
                });
            }
        }
        if let Some(fibres) = &groom.loose_fibres {
            let sections = sections::Section::sample(groom, style, region, locks, rings + 1);
            surface::append(g, &guides, &sections, fibres);
        }
        if !front {
            rear_end = g.positions.len();
        }
    }
    rear_end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

    #[test]
    fn cut_lines_include_blunt_and_graduated_lengths_and_either_longer_side() {
        let mut h = sample_person(
            49,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let mut left = 0;
        let mut blunt = 0;
        let mut graduated = 0;
        for seed in 0..256 {
            h.seed = seed;
            let groom = Groom::new(&h, Vec3::ZERO, Vec3::new(0.16, 0.25, 0.21));
            let bob = Hem::sample(&groom, HairStyle::AsymmetricBob, 0.046);
            let side = std::f32::consts::FRAC_PI_2;
            let difference = bob.lift(side, 1.) - bob.lift(-side, -1.);
            assert!((0.044..0.106).contains(&difference.abs()));
            left += usize::from(difference > 0.);
            let long = Hem::sample(&groom, HairStyle::WavyLong, 0.45);
            assert_eq!(long.lift(0., 0.), 0.);
            assert_eq!(long.lift(-side, -1.), long.lift(side, 1.));
            let rise = long.lift(side, 1.);
            assert!((0.0..=0.115).contains(&rise));
            blunt += usize::from(rise < 0.006);
            graduated += usize::from(rise > 0.045);
        }
        assert!((90..166).contains(&left) && blunt > 30 && graduated > 30);
        println!("cut lines on 256 seeds: {left} one-sided bobs longer on the left, {blunt} near-blunt and {graduated} graduated long hems");
    }

    #[test]
    fn loose_cuts_can_wear_either_both_or_neither_section_forward() {
        use super::super::HairProgram;
        let mut combinations = [0; 4];
        let mut counts = [0; 7];
        for seed in 0..1024 {
            let hair = HairProgram::sample(seed);
            assert!(hair.validate().is_ok());
            let [l, r] = hair.front_sections.unwrap();
            combinations[usize::from(l > 0) + 2 * usize::from(r > 0)] += 1;
            counts[l as usize] += 1;
            counts[r as usize] += 1;
        }
        assert!(combinations.iter().all(|&n| n > 110), "{combinations:?}");
        assert!(counts[3..].iter().all(|&n| n > 195), "{counts:?}");
        println!("loose-hair front sections, neither/left/right/both {combinations:?} per 1024");
    }

    #[test]
    fn loose_cuts_cover_or_reveal_both_either_or_neither_ear() {
        let mut counts = [0; 4];
        let mut person = sample_person(
            21,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        person.hairstyle = HairStyle::Bob as u8;
        for seed in 0..512 {
            person.seed = seed;
            // Hold the head, cut and comb direction fixed to isolate local styling.
            let groom = Groom::new(&person, Vec3::ZERO, Vec3::new(0.16, 0.25, 0.21));
            let [left, right] = [-1., 1.].map(|side| {
                let (rear, temple, front) = ear_edges(&groom, side);
                assert!(rear < temple && temple < front && front < PI);
                temple - rear
            });
            counts[usize::from(left > 0.22) + 2 * usize::from(right > 0.22)] += 1;
        }
        assert!(counts.iter().all(|&n| n > 25), "{counts:?}");
    }
}
