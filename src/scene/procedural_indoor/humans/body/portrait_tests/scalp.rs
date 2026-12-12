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
        assert_eq!(old.local_joints, current.local_joints);
        assert_eq!(old.local_head_rotation, current.local_head_rotation);
        assert_eq!(
            old.parts.keys().collect::<Vec<_>>(),
            current.parts.keys().collect::<Vec<_>>()
        );
        for (&surface, g) in &current.parts {
            if surface != HumanSurface::Hair {
                let reference = &old.parts[&surface];
                assert!(
                    reference.positions == g.positions
                        && reference.indices == g.indices
                        && reference.normals == g.normals
                        && reference.uvs == g.uvs,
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
