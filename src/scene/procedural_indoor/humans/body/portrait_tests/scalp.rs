use super::*;
use crate::scene::procedural_indoor::humans::hair::{HairStyle, ScalpCoverage};

#[test]
fn scalp_openings_are_present_on_the_fitted_mesh_and_follow_the_head() {
    let mut samples = [0; 3];
    let mut triangles = [0usize; 2];
    let mut least_margin = 0.0_f32;
    for person in (0..1024).map(actor) {
        let Some(c) = person.worn_scalp_coverage() else {
            continue;
        };
        let slot = if c.crown_radius == 0. {
            0
        } else if c.front_depth == 0. {
            1
        } else {
            2
        };
        if samples[slot] == 3 {
            continue;
        }
        samples[slot] += 1;
        let mut control = person.clone();
        control.appearance.as_mut().unwrap().hair_program.coverage = None;
        let old = build_impl(&control, reference(), true, Some(ActivityRig::Body)).0;
        let current = build_impl(&person, reference(), true, Some(ActivityRig::Body)).0;
        // A full cut can tint both forehead and parted crown. An exposed
        // scalp must keep *all* the neutral skin coordinates. Use the
        // unpainted skin as the UV/normal reference and the matching
        // full cut above as the geometry reference.
        assert!(!person.has_root_chart() && !person.has_parted_crown());
        let neutral_skin = control.has_root_chart().then(|| {
            let program = &mut control.appearance.as_mut().unwrap().hair_program;
            program.root_fade_m = None;
            program.scalp_cut = None;
            assert!(!control.has_root_chart() && !control.has_parted_crown());
            let mut neutral = build_impl(&control, reference(), true, Some(ActivityRig::Body)).0;
            neutral.parts.remove(&HumanSurface::Skin).unwrap()
        });
        assert_eq!(old.local_joints, current.local_joints);
        assert_eq!(old.local_head_rotation, current.local_head_rotation);
        assert_eq!(
            old.parts.keys().collect::<Vec<_>>(),
            current.parts.keys().collect::<Vec<_>>()
        );
        for (&surface, g) in &current.parts {
            if surface != HumanSurface::Hair {
                let reference = &old.parts[&surface];
                // The pore and crease normals follow the same fitted UVs as the
                // forehead pigment. Compare both to the chart with no root tint.
                let chart = if surface == HumanSurface::Skin {
                    neutral_skin.as_ref().unwrap_or(reference)
                } else {
                    reference
                };
                assert!(
                    reference.positions == g.positions
                        && reference.indices == g.indices
                        && chart.normals == g.normals
                        && chart.uvs == g.uvs,
                    "{surface:?}"
                );
                continue;
            }
            let skin = current.activity_skin.as_ref().unwrap();
            assert!(skin.parts[&surface]
                .iter()
                .all(|&i| skin.palette[i as usize].bones[0] == 4));
            triangles[0] += old.parts[&surface].indices.len() / 3;
            triangles[1] += g.indices.len() / 3;
            for tri in g.indices.as_chunks::<3>().0 {
                let coords = tri.map(|i| Vec2::from_array(g.uvs[i as usize]));
                assert!(coords.iter().all(|uv| uv.is_finite()
                    && uv.cmpgt(Vec2::ZERO).all()
                    && uv.cmplt(Vec2::ONE).all()));
                let p = ScalpCoverage::point((coords[0] + coords[1] + coords[2]) / 3.);
                least_margin = least_margin.min(c.distance(p) + c.feather);
                // The open area can't be bridged by a triangle or by its sealed rim.
                assert!(
                    least_margin > -0.025,
                    "seed {} opens region {:?}, margin {least_margin}",
                    person.seed,
                    c
                );
            }
        }
        if samples == [3; 3] {
            break;
        }
    }
    assert_eq!(samples, [3; 3]);
    assert!(triangles[1] < triangles[0]);
    println!("9 matched motion bind meshes; hair triangles before/after {triangles:?}, smallest opening margin in chart units {least_margin:.4}");
}

#[test]
#[ignore = "paired uncached CPU timing on the affected short cuts"]
fn benchmark_partial_scalp_coverage() {
    let people: Vec<_> = (0..512)
        .map(actor)
        .filter(|p| p.worn_scalp_coverage().is_some())
        .take(8)
        .collect();
    assert_eq!(people.len(), 8);
    let mut controls = people.clone();
    for p in &mut controls {
        p.appearance.as_mut().unwrap().hair_program.coverage = None;
    }
    benchmark_cuts(&controls, &people);
}

#[test]
#[ignore = "paired uncached CPU timing on actors wearing a fringe"]
fn benchmark_forehead_fitted_fringe() {
    let people: Vec<_> = (0..512)
        .map(actor)
        .filter(|h| {
            h.appearance
                .as_ref()
                .unwrap()
                .hair_program
                .fringe_hem
                .is_some()
        })
        .take(8)
        .collect();
    assert_eq!(people.len(), 8);
    let mut controls = people.clone();
    for h in &mut controls {
        h.appearance.as_mut().unwrap().hair_program.fringe_hem = None;
    }
    benchmark_cuts(&controls, &people);
}

#[test]
#[ignore = "paired uncached CPU timing on adults with a worn bun"]
fn benchmark_dressed_buns() {
    let people: Vec<_> = (0..1024)
        .map(actor)
        .filter(|h| h.hairstyle == HairStyle::Bun as u8)
        .take(8)
        .collect();
    assert_eq!(people.len(), 8);
    let mut controls = people.clone();
    for h in &mut controls {
        h.appearance
            .as_mut()
            .unwrap()
            .hair_program
            .tie
            .as_mut()
            .unwrap()
            .bun = None;
    }
    benchmark_cuts(&controls, &people);
}

#[test]
#[ignore = "paired uncached CPU timing on adults with locs"]
fn benchmark_sectioned_locs() {
    let people: Vec<_> = (0..1024)
        .map(actor)
        .filter(|h| h.hairstyle == HairStyle::Locs as u8)
        .take(8)
        .collect();
    assert_eq!(people.len(), 8);
    let mut controls = people.clone();
    for h in &mut controls {
        h.appearance.as_mut().unwrap().hair_program.loc_cut = None;
    }
    benchmark_cuts(&controls, &people);
}

fn benchmark_cuts(controls: &[IndoorHuman], people: &[IndoorHuman]) {
    let mut times: [Vec<f64>; 2] = Default::default();
    let mut triangles = [0; 2];
    for rep in 0..8 {
        for j in 0..2 {
            let arm = (rep + j) % 2;
            let cohort = [controls, people][arm];
            let start = std::time::Instant::now();
            triangles[arm] = cohort
                .iter()
                .map(|h| {
                    build_uncached(h, reference())
                        .parts
                        .values()
                        .map(|g| g.indices.len() / 3)
                        .sum::<usize>()
                })
                .sum::<usize>();
            if rep > 0 {
                times[arm].push(start.elapsed().as_secs_f64() * 1000. / cohort.len() as f64);
            }
        }
    }
    let median = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    });
    println!("8 affected adults, 7 alternating warm batches; uncached mesh ms/person before/after {median:.2?}, total dressed triangles {triangles:?}");
}

#[test]
#[ignore = "paired uncached CPU timing on the same full cuts, with and without tapered roots"]
fn benchmark_root_fade() {
    let people: Vec<_> = (0..512)
        .map(actor)
        .filter(|h| {
            h.worn_scalp_coverage().is_none()
                && matches!(
                    HairStyle::from_id(h.hairstyle),
                    Some(
                        HairStyle::WavyLong
                            | HairStyle::Bob
                            | HairStyle::SidePart
                            | HairStyle::Pixie
                    )
                )
        })
        .take(8)
        .collect();
    assert_eq!(people.len(), 8);
    let mut controls = people.clone();
    for h in &mut controls {
        h.appearance.as_mut().unwrap().hair_program.root_fade_m = None;
    }
    benchmark_cuts(&controls, &people);
}

#[test]
#[ignore = "uncached CPU comparison of current and archived portrait fitting, interleaved"]
fn benchmark_worn_portraits() {
    let people: Vec<_> = (0..8).map(actor).collect();
    let mut controls = people.clone();
    for h in &mut controls {
        let a = h.appearance.as_mut().unwrap();
        a.face.portrait = None;
        a.hair_program.root_fade_m = None;
        a.garment.neck_binding_width_m = None;
        a.garment.stitch_width_m = None;
        a.garment.buttons = None;
        a.garment.waist_slack_m = None;
        a.garment.facing_depth_m = None;
        a.garment.panel_tension = None;
        h.pose_program.as_mut().unwrap().palm_pose = None;
    }
    benchmark_cuts(&controls, &people);
}

#[test]
fn forehead_growth_follows_the_head_without_affecting_the_body_or_brows() {
    let mut checked = 0;
    for h in (0..128)
        .map(actor)
        .filter(|h| h.has_forehead_roots())
        .take(6)
    {
        let mut previous = h.clone();
        previous
            .appearance
            .as_mut()
            .unwrap()
            .hair_program
            .root_fade_m = None;
        let body = build(&h);
        let control = build(&previous);
        let new = &body.parts[&HumanSurface::Skin];
        let old = &control.parts[&HumanSurface::Skin];
        assert_eq!(new.positions, old.positions);
        assert_eq!(new.indices, old.indices);
        let mut moved = 0;
        for (a, b) in new.uvs.iter().zip(&old.uvs) {
            if a == b {
                continue;
            }
            assert_eq!(a[0], b[0]);
            assert!((0.06..0.94).contains(&b[0]) && (0.0..0.22).contains(&b[1]));
            assert!((0.0..0.22).contains(&a[1]));
            moved += 1;
        }
        assert!(moved > 5, "wearer {}, moved {moved}", h.seed);
        checked += 1;
    }
    assert_eq!(checked, 6);
}

#[test]
fn front_roots_follow_the_skull_and_leave_room_for_a_fringe() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let room =
        IndoorManifest::generate_with_humans(547, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    let wearer = room.wearer(9_117_946_858_677_661_086).clone();
    let mut gaps = Vec::new();
    let mut lower = 0;
    for person in std::iter::once(wearer).chain(
        (0..256)
            .map(actor)
            .filter(IndoorHuman::has_forehead_roots)
            .take(32),
    ) {
        let head = build(&person);
        let eyes = &head.parts[&HumanSurface::Eye].positions;
        let origin = eyes.iter().map(|&p| Vec3::from(p)).sum::<Vec3>() / eyes.len() as f32;
        let into = head.local_head_rotation.inverse();
        let local = |p: [f32; 3]| into * (Vec3::from(p) - origin);
        let brow = head.parts[&HumanSurface::Brow]
            .positions
            .iter()
            .map(|&p| local(p).y)
            .fold(0., f32::max);
        let hair = &head.parts[&HumanSurface::Hair];
        // Measure the front of the cap separately from free locks. A long
        // fringe can cover the brow, while a hair root should never do so.
        let edge = |indices: &[u32]| {
            indices
                .iter()
                .map(|&i| local(hair.positions[i as usize]))
                .filter(|p| p.x.abs() < 0.034 && p.z < 0.040)
                .map(|p| p.y)
                .fold(f32::INFINITY, f32::min)
        };
        let fall = &head.groom_binding.fall_indices;
        let gap = edge(&hair.indices[..fall.start]) - brow;
        let locks = &hair.indices[fall.end..];
        assert!(
            gap.is_finite(),
            "missing front roots, actor {}",
            person.seed
        );
        lower += usize::from(edge(locks) < brow + gap - 0.005);
        gaps.push(gap);
    }
    gaps.sort_by(f32::total_cmp);
    assert_eq!(gaps.len(), 33);
    assert!(lower > 0);
    assert!(gaps[0] > 0.009 && gaps[26] - gaps[5] > 0.009, "{gaps:?}");
}
