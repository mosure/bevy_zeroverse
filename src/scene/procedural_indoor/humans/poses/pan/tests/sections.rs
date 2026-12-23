use super::*;
use crate::scene::procedural_indoor::humans::poses::contact_tests::upper_contact;
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    layout::{IndoorLayout, IndoorManifest},
    objects,
};
const W: usize = 79;

#[derive(Clone, Copy)]
enum Section {
    Top,
    Front,
    Back,
}
fn inspect(view: Section, g: &Geometry, pan: f32, ranges: &mut [[f32; 2]], chair: bool) {
    let (width, half) = match view {
        Section::Back => (BACK_W, 0.24),
        _ => (W, 0.234),
    };
    let p = &g.positions;
    for &tri in g.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| {
            let [x, y, z] = p[i as usize];
            match view {
                Section::Top => Vec3::new(x, y, z),
                Section::Front | Section::Back => Vec3::new(x, z, y - pan),
            }
        });
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let (axis_min, axis_max, start, end, offset) = match view {
            Section::Top => (pan - 0.14, pan + 0.16, -0.33, -0.125, pan),
            Section::Front => (-0.65, -0.125, -0.096, -0.012, 0.),
            Section::Back => (-0.10, 0.55, 0.054, 0.984, 0.),
        };
        if lo.y > axis_max || hi.y < axis_min || lo.z > end || hi.z < start {
            continue;
        }
        let ab = b.xz() - a.xz();
        let ac = c.xz() - a.xz();
        let det = ab.perp_dot(ac);
        if det.abs() < 1e-9 {
            continue;
        }
        let x_start = ((lo.x + half) / 0.006).floor() as usize;
        let x_end = (((hi.x + half) / 0.006).ceil() as usize).min(width - 1);
        let y_start = ((lo.z - start) / 0.006).floor() as usize;
        let y_end = (((hi.z - start) / 0.006).ceil() as usize).min(ranges.len() / width - 1);
        for j in y_start..=y_end {
            for i in x_start..=x_end {
                let delta = Vec2::new(i as f32 * 0.006 - half, j as f32 * 0.006 + start) - a.xz();
                if j as f32 * 0.006 + start > end + 1e-6 {
                    break;
                }
                let u = delta.perp_dot(ac) / det;
                let v = ab.perp_dot(delta) / det;
                if u < -1e-5 || v < -1e-5 || u + v > 1.00001 {
                    continue;
                }
                let height = a.y + (b.y - a.y) * u + (c.y - a.y) * v - offset;
                let keep = match view {
                    Section::Top => (-0.14..0.25).contains(&height) && (!chair || height <= 0.012),
                    Section::Front => (-0.65..-0.125).contains(&height),
                    Section::Back => !chair || height >= 0.030,
                };
                if !keep {
                    continue;
                }
                let r = &mut ranges[j * width + i];
                r[0] = r[0].min(height);
                r[1] = r[1].max(height);
            }
        }
    }
}
// Project the actual upholstered surface and dressed thighs onto independent
// 6 mm columns. Measure both vertical overlap at the thigh and horizontal
// overlap below the lip. An almost vertical fold can look deep in plan view
// while barely touching the corner, or clear the top but slice into the front.
// The lower shins, rear seat contact and armrests are outside this window.
#[test]
#[ignore = "260 furnished rooms, fitted chair and human meshes"]
fn dressed_thighs_clear_the_front_of_installed_seats() {
    const H: usize = 35;
    let mut seated = 0;
    let mut overlaps = 0;
    let mut slices = 0;
    let mut checked = 0;
    let mut inverted = 0;
    let mut front_count = 0;
    let mut worst_front = (0.0_f32, 0, 0);
    let mut worst = (0.0_f32, 0, 0);
    let mut flat = 0;
    let mut pitched = 0;
    let mut prior_overlaps = 0;
    let mut worse = 0;
    let mut furthest = 0.0_f32;
    let mut clothing = vec![[1., -1.]; H * W];
    let mut cushion = clothing.clone();
    let mut rim = clothing.clone();
    for seed in 0..260 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 0, 0.7).unwrap();
        for h in &scene.humans {
            let Some(fit) = h.pose_program.as_ref().and_then(|p| p.pan_posture) else {
                continue;
            };
            let c = &scene.objects[h.chair.unwrap()];
            if c.neighbor || c.interaction_target.is_none() {
                continue;
            }
            let seat = chairs::seat_surface_height(c, scene.generator_version);
            let body = build_human(h);
            for (surface, mesh) in &body.parts {
                if !matches!(surface, HumanSurface::Trousers | HumanSurface::Skin) {
                    continue;
                }
                for &tri in mesh.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(mesh.positions[i as usize]));
                    let p = (a + b + c) / 3.;
                    if !(-0.31..=-0.12).contains(&p.z)
                        || p.x.abs() > 0.233
                        || (p.y - seat).abs() > 0.078
                    {
                        continue;
                    }
                    let norm = tri
                        .map(|i| Vec3::from_array(mesh.normals[i as usize]))
                        .into_iter()
                        .sum::<Vec3>()
                        .normalize_or_zero();
                    let alignment = (b - a).cross(c - a).normalize_or_zero().dot(norm);
                    checked += 1;
                    inverted += usize::from(alignment < -0.05);
                }
            }
            assert!(c.position.distance(h.position) < 1e-4 && (c.yaw - h.yaw).abs() < 1e-4);
            cushion.fill([1., -1.]);
            rim.fill([1., -1.]);
            for g in objects::build_object(c).parts.values() {
                inspect(Section::Top, g, seat, &mut cushion, true);
                inspect(Section::Front, g, seat, &mut rim, true);
            }
            let mut overlap =
                |view: Section, body: &crate::scene::procedural_indoor::humans::HumanAssembly| {
                    clothing.fill([1., -1.]);
                    for (material, g) in &body.parts {
                        if matches!(
                            material,
                            HumanSurface::Trousers | HumanSurface::Socks | HumanSurface::Skin
                        ) {
                            inspect(view, g, seat, &mut clothing, false);
                        }
                    }
                    let support = match view {
                        Section::Top => &cushion,
                        Section::Front => &rim,
                        Section::Back => unreachable!(),
                    };
                    let mut peak = 0_f32;
                    let mut tested = 0;
                    let mut hits = 0;
                    for (leg, chair) in clothing.iter().zip(support) {
                        if leg[0] >= leg[1] || chair[0] >= chair[1] {
                            continue;
                        }
                        match view {
                            Section::Top if chair[1] < -0.034 || leg[1] < -0.010 => continue,
                            Section::Front if leg[0] > -0.245 => continue,
                            _ => {}
                        }
                        let thickness = leg[1].min(chair[1]) - leg[0].max(chair[0]);
                        peak = peak.max(thickness);
                        tested += 1;
                        hits += usize::from(thickness > 0.010);
                    }
                    (peak, tested, hits)
                };
            let (depth, area, hits) = overlap(Section::Top, &body);
            assert!(area > 0, "measure the contact region on each sitter");
            let (front, lines, _) = overlap(Section::Front, &body);
            slices += lines;
            front_count += usize::from(front > 0.010);
            if front > worst_front.0 {
                worst_front = (front, seed, h.id);
            }
            if depth > 0.010 || front > 0.010 {
                eprintln!("SEAT_WINDOW seed={seed} id={} thigh={depth} cells={hits} calf={front} rays={lines} fit={fit:?}",h.id);
            }
            // Replay the identical wearer, desk, pan, outfit and limb lengths
            // against the old flat-foot goal before comparing their surfaces.
            let mut prior = h.clone();
            let pose = prior.pose_program.as_mut().unwrap();
            pose.pan_posture = None;
            let old = pose.solve(h.stature, h.build, h.shoulder_width, true);
            let delta = old[0] - h.joints[0];
            for p in &mut prior.joints[..13] {
                *p += delta;
            }
            prior.joints[13..].copy_from_slice(&old[13..]);
            let earlier = overlap(Section::Top, &build_human(&prior)).0;
            prior_overlaps += usize::from(earlier > 0.010);
            worse += usize::from(depth > earlier.max(0.) + 0.003);
            if depth > worst.0 {
                worst = (depth, seed, h.id);
            }
            overlaps += usize::from(depth > 0.01);
            flat += usize::from(fit.heel_pitch_rad == 0.);
            pitched += usize::from(fit.heel_pitch_rad > 0.1);
            seated += 1;
            for (foot, opposite) in [(15, 19), (19, 15)] {
                let ankle = body.local_joints[foot];
                let gap = body.parts[&HumanSurface::Sole]
                    .positions
                    .iter()
                    .map(|&p| Vec3::from_array(p))
                    .filter(|p| {
                        p.distance_squared(ankle) < p.distance_squared(body.local_joints[opposite])
                    })
                    .map(|p| p.y)
                    .fold(f32::INFINITY, f32::min);
                furthest = furthest.max(gap.abs());
            }
        }
    }
    eprintln!("FRONT_CONTACT sitters={seated} before={prior_overlaps} worse_by_3mm={worse} overlap_above_1cm={overlaps} maximum={worst:?} flat={flat} pitched={pitched} sole_gap={furthest}");
    eprintln!("LIP_CONTACT rays={slices} cases={front_count} maximum={worst_front:?} checked={checked} inverted={inverted}");
    assert!(slices > 40_000 && checked > 120_000);
    assert_eq!(inverted, 0);
    assert_eq!(front_count, 0, "deep calf contact {worst_front:?}");
    assert!(seated >= 600 && flat >= 150 && pitched >= 150);
    assert!(overlaps * 100 < seated && worst.0 < 0.030);
    assert!(overlaps * 10 < prior_overlaps && worse * 100 < seated);
    assert!(furthest < 0.003);
}
// Looking forward from behind the chair, compare the farthest extent
// of each dressed surface with both sides of the installed back. A
// positive overhang is conservative. It can include a free arm around
// the corner, space between slats and chair hardware under an elbow.
#[derive(Default, Debug)]
struct Contact {
    sampled: usize,
    rays: usize,
    beyond: usize,
    through: usize,
    through_rays: usize,
    deepest: (f32, u64, usize),
}
const BACK_W: usize = 81;
const LEN: usize = BACK_W * 156;
fn upper_profile(seat: f32, c: &objects::Assembly) -> Vec<[f32; 2]> {
    let mut out = vec![[1., -1.]; LEN];
    for g in c.parts.values() {
        inspect(Section::Back, g, seat, &mut out, true);
    }
    out
}

fn dressed_overlap(
    counts: &mut [Contact; 2],
    body: &crate::scene::procedural_indoor::humans::HumanAssembly,
    back: &[[f32; 2]],
    seat: f32,
    seed: u64,
    id: usize,
) -> [f32; 2] {
    let mut surface = vec![[1., -1.]; LEN];
    std::array::from_fn(|hair| {
        let target = &mut counts[hair];
        surface.fill([1., -1.]);
        for (&label, g) in &body.parts {
            let wanted = if hair == 1 {
                label == HumanSurface::Hair
            } else {
                label.is_cloth() || label == HumanSurface::Skin
            };
            if wanted {
                inspect(Section::Back, g, seat, &mut surface, false);
            }
        }
        let mut worst = f32::NEG_INFINITY;
        let mut outside = 0;
        for (&[front, rear], &[lo, z]) in back.iter().zip(&surface) {
            if lo > z || front > rear {
                continue;
            }
            target.rays += 1;
            worst = worst.max(z - front);
            outside += usize::from(z > rear + 0.001);
        }
        target.sampled += usize::from(worst.is_finite());
        target.beyond += usize::from(worst > 0.005);
        target.through += usize::from(outside > 0);
        target.through_rays += outside;
        if worst > target.deepest.0 {
            target.deepest = (worst, seed, id);
        }
        worst
    })
}

#[test]
#[ignore = "installed backrests against dressed occupants and fitted grooms"]
fn backrest_contact_population() {
    let mut counts: [Contact; 2] = Default::default();
    let mut hits = 0;
    let mut active: [Contact; 2] = Default::default();
    let mut total = 0;
    for seed in (93000..93011).chain([93026]).chain(0..260) {
        let (layout, density, people) = if seed >= 93000 {
            (IndoorLayout::Conference, 0.65, 0.85)
        } else {
            (IndoorLayout::Mixed, 0.7, 0.7)
        };
        let scene = IndoorManifest::generate_with_humans(seed, layout, density, 0, people).unwrap();
        for h in &scene.humans {
            let Some(seat) = h
                .pose_program
                .as_ref()
                .filter(|p| p.pan_posture.is_some())
                .and_then(|p| p.chair_seat_height_m)
            else {
                continue;
            };
            let chair = &scene.objects[h.chair.unwrap()];
            let assembled = objects::build_object(chair);
            let grid = upper_profile(seat, &assembled);
            let body = build_human(h);
            if upper_contact(seat, &assembled, &body) {
                hits += 1;
                println!("CHAIR_CONTACT {seed} {}", h.id);
            }
            let fit = dressed_overlap(&mut counts, &body, &grid, seat, seed, h.id);
            // Compare the two real fittings. In the animated bind pose the
            // neck reserves extra volume so it can turn above the jacket.
            if !(50..93000).contains(&seed) {
                dressed_overlap(
                    &mut active,
                    &crate::scene::procedural_indoor::humans::body::build_expressive(h),
                    &grid,
                    seat,
                    seed,
                    h.id,
                );
            }
            if fit[1] > 0.001 || fit[0] > 0.020 {
                println!(
                    "BACKREST {seed} {} {} {} {:.4} {:.4}",
                    h.id, chair.variant, h.hairstyle, fit[0], fit[1]
                );
            }
            total += 1;
        }
    }
    println!(
        "BACKREST sampled {total}, body {:?}, hair {:?}",
        counts[0], counts[1]
    );
    println!("CHAIR_CONTACT count={hits}/{total}");
    assert!(hits * 40 < total);
    assert!(total >= 800 && counts[1].sampled > 350);
    println!(
        "BACKREST animated body {:?}, hair {:?}",
        active[0], active[1]
    );
    assert!(active[0].sampled >= 180 && active[1].sampled >= 80);
    // A coarse ray envelope can report an arm reaching around the
    // side of a slat. Pin the repeat population as well as individual
    // fitted surfaces below, without requiring contact-free chairs.
    for contact in [&counts, &active] {
        let [body, hair] = contact;
        assert!(body.through * 50 < body.sampled);
        assert!(hair.through * 50 < hair.sampled);
        assert!(body.beyond * 25 < body.sampled);
        assert!(hair.beyond * 20 < hair.sampled);
    }
}

#[test]
fn close_seats_clear_the_sleeves_on_both_sides_and_keep_planted_hands() {
    for (seed, wearer) in [
        (153, 11_172_775_684_639_183_351),
        (213, 12_298_303_784_890_747_707),
        (252, 4_066_251_092_634_600_400),
        (256, 1_761_462_252_667_334_924),
        (555, 197_195_908_247_869_938),
    ] {
        let scene = if seed == 555 {
            IndoorManifest::furnished_557(seed, IndoorLayout::Coworking, 0.65, 0.75)
        } else {
            IndoorManifest::furnished_557(seed, IndoorLayout::Mixed, 0.7, 0.7)
        };
        assert_clear(&scene, wearer);
    }
    for (seed, wearer) in [
        (232, 4_679_782_233_801_520_163),
        (232, 17_497_921_366_350_329_650),
        (93026, 4_250_382_505_007_064_828),
    ] {
        let scene = crate::scene::procedural_indoor::humans::fixtures::fitted_seat(seed, wearer);
        assert_clear(&scene, wearer);
    }
}

fn assert_clear(scene: &IndoorManifest, wearer: u64) {
    let seed = scene.seed;
    let h = scene.wearer(wearer);
    let chair = &scene.objects[h.chair.unwrap()];
    let seat = chairs::seat_surface_height(chair, scene.generator_version);
    let contact = upper_contact(seat, &objects::build_object(chair), &build_human(h));
    assert!(!contact, "room {seed}, wearer {wearer}");
    if matches!(seed, 256 | 555) {
        // With the other wrist clearing the thigh, the close edge
        // can take both palms in 256. Keep a one-palm regression too.
        let desk = h.worktop_contact.as_ref().unwrap();
        assert_eq!(desk.palms, [true, seed == 256]);
        assert_eq!(Some(desk.table), chair.interaction_target);
        for (arm, &planted) in desk.palms.iter().enumerate() {
            if planted {
                let [wrist, palm] = [7, 8].map(|k| h.joints[k + 4 * arm]);
                for point in [wrist, palm * 2. - wrist] {
                    assert!(desk.contains(point, 0.044 * h.stature / 1.75));
                }
            }
        }
    }
}

#[test]
fn folded_arms_and_loose_hair_fit_the_same_mounted_chairs() {
    for (_, seed, wearer, style) in crate::scene::procedural_indoor::humans::fixtures::BACKRESTS {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.85)
                .unwrap();
        assert_backrest(&scene, wearer, style);
    }
    for (seed, wearer, style) in [
        (93026, 6_407_001_125_913_429_829, 10),
        (93010, 12_275_675_294_411_049_701, 9),
    ] {
        let scene = IndoorManifest::furnished_557(seed, IndoorLayout::Conference, 0.65, 0.85);
        assert_backrest(&scene, wearer, style);
    }
    // Also exercise the original loose-hair fits independently of
    // which guests have laptops and which seats the group picks.
    for (seed, wearer, style) in [
        (93001, 7_030_048_364_488_217_094, 12),
        (93009, 9_543_644_152_988_348_292, 10),
    ] {
        let scene = crate::scene::procedural_indoor::humans::fixtures::fitted_seat(seed, wearer);
        assert_backrest(&scene, wearer, style);
    }
}

fn assert_backrest(scene: &IndoorManifest, wearer: u64, style: u8) {
    let seed = scene.seed;
    let h = scene.wearer(wearer);
    assert_eq!(h.hairstyle, style);
    let chair = &scene.objects[h.chair.unwrap()];
    let seat = chairs::seat_surface_height(chair, scene.generator_version);
    let grid = upper_profile(seat, &objects::build_object(chair));
    let mut counts = Default::default();
    for (fit, body) in [
        ("still", build_human(h)),
        (
            "animated",
            crate::scene::procedural_indoor::humans::body::build_expressive(h),
        ),
    ] {
        let errors = dressed_overlap(&mut counts, &body, &grid, seat, seed, h.id);
        println!("BACKREST {fit} {seed} {} {errors:?}", h.id);
        assert!(errors[0] < 0.01 && errors[1] < 0.01);
    }
}

#[test]
fn lounge_occupants_keep_their_shins_and_heels_outside_the_closed_case() {
    use crate::scene::procedural_indoor::humans::{body, poses::contact_tests::lower_contact};
    // Listening with a drawn heel, speaking, and two seated worktops.
    // The old hip fit missed the whole lower part of the upholstery.
    for (seed, chair) in [
        (5_020_356, 11),
        (5_020_434, 25),
        (5_020_945, 15),
        (5_023_549, 3),
    ] {
        let scene = IndoorManifest::furnished_557(seed, IndoorLayout::Mixed, 0.65, 0.45);
        let h = scene
            .humans
            .iter()
            .find(|h| h.chair == Some(chair))
            .unwrap();
        let o = &scene.objects[chair];
        assert_eq!(o.variant, 8);
        let seat = chairs::seat_surface_height(o, scene.generator_version);
        let case = objects::build_object(o);
        for b in [build_human(h), body::build_gesturing(h)] {
            assert!(!lower_contact(seat, &case, &b, None), "legs in room {seed}");
            assert!(!upper_contact(seat, &case, &b), "arms in room {seed}");
        }
    }
}

#[test]
fn turning_on_a_stool_clears_the_corner_and_bears_on_the_step() {
    use crate::scene::procedural_indoor::humans::{body, poses::contact_tests::lower_contact};
    let room = IndoorManifest::generate_with_humans(5_023_800, IndoorLayout::Mixed, 0.65, 0, 0.45)
        .unwrap();
    let h = room.wearer(3_968_916_593_586_408_902);
    let stool = &room.objects[h.chair.unwrap()];
    let pose = h.pose_program.as_ref().unwrap();
    assert!(!chairs::is_backless(stool));
    assert!(pose.torso_twist.abs() > 0.35);
    let seat = pose.stool_support.unwrap();
    assert!(seat.uses_rail(h.stature));
    let assembly = objects::build_object(stool);
    for b in [build_human(h), body::build_gesturing(h)] {
        assert!(!upper_contact(seat.seat_height_m, &assembly, &b));
        assert!(!lower_contact(seat.seat_height_m, &assembly, &b, None));
    }
}

#[test]
fn caster_legs_and_glides_clear_both_shoes_in_the_installed_pose() {
    use crate::scene::procedural_indoor::humans::{body, poses::contact_tests::lower_contact};
    // Spoke and wheel contacts, two legged chairs and two rehearsal
    // chairs with flared glides. Check both mesh paths.
    for (seed, chair) in [
        (5_022_001, 5),
        (5_020_403, 1),
        (5_022_384, 60),
        (5_021_956, 18),
        (5_022_351, 18),
        (5_024_350, 26),
    ] {
        let scene = IndoorManifest::furnished_557(seed, IndoorLayout::Mixed, 0.65, 0.45);
        let h = scene
            .humans
            .iter()
            .find(|h| h.chair == Some(chair))
            .unwrap_or_else(|| panic!("missing sitter {seed}"));
        let o = &scene.objects[chair];
        let seat = chairs::seat_surface_height(o, scene.generator_version);
        let base = objects::build_object(o);
        for mesh in [build_human(h), body::build_gesturing(h)] {
            assert!(
                !lower_contact(seat, &base, &mesh, None),
                "room {seed} chair {chair}"
            );
        }
    }
}
