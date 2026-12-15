use super::*;
use crate::scene::procedural_indoor::humans::hair::HairProgram;

#[test]
fn exposed_ear_cuts_vary_independently_and_replay_old_programs() {
    let mut drops = Vec::new();
    let mut widths = Vec::new();
    for seed in 0..512 {
        let cut = TempleCut::sample(seed, HairStyle::Swept).unwrap();
        assert!(cut.valid());
        drops.push(cut.sideburn_drop);
        widths.push(cut.sideburn_width_m);
        for style in HairStyle::ALL {
            let mut p = HairProgram::sample(seed);
            p.fit_style(seed, style);
            let expected = matches!(
                style,
                HairStyle::Buzz
                    | HairStyle::SidePart
                    | HairStyle::Swept
                    | HairStyle::Pixie
                    | HairStyle::TightCurls
            );
            assert_eq!(p.worn_temple_cut(style), expected.then_some(cut));
            assert!(p.validate().is_ok());
        }
    }
    drops.sort_by(f32::total_cmp);
    widths.sort_by(f32::total_cmp);
    assert!(drops[25] < 0.25 && drops[486] > 0.71);
    assert!(widths[25] < 0.012 && widths[486] > 0.022);
    let mut p = HairProgram::sample(61);
    p.fit_style(61, HairStyle::SidePart);
    let mut record = serde_json::to_value(&p).unwrap();
    assert_eq!(
        serde_json::from_value::<HairProgram>(record.clone())
            .unwrap()
            .temple_cut,
        p.temple_cut
    );
    record.as_object_mut().unwrap().remove("temple_cut");
    let old: HairProgram = serde_json::from_value(record.clone()).unwrap();
    assert!(old.temple_cut.is_none() && old.validate().is_ok());
    assert_eq!(serde_json::to_value(old).unwrap(), record);
    p.temple_cut.as_mut().unwrap().sideburn_width_m = f32::NAN;
    assert!(p.validate().is_err());
}

#[cfg(feature = "human_motion")]
#[test]
fn worn_short_meshes_clear_the_ear_and_reach_the_sampled_sideburn() {
    use crate::scene::procedural_indoor::{
        envelope::ray_triangle,
        geometry::Geometry,
        humans::{body::build_rest, sample_person, HumanPoseKind, HumanSurface},
    };
    // Intersect the actual triangles with a lateral plane through the landmark.
    // The other side of the head and the front fringe do not enter the measurement.
    fn underside(mesh: &Geometry, z: f32, side: f32, min_x: f32) -> f32 {
        let mut low = f32::INFINITY;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v = tri.map(|i| Vec3::from_array(mesh.positions[i as usize]));
            for (a, b) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                if (a.z < z) != (b.z < z) {
                    let p = a.lerp(b, (z - a.z) / (b.z - a.z));
                    if p.x * side > min_x {
                        low = low.min(p.y);
                    }
                }
            }
        }
        low
    }

    // These are fitted rest meshes consumed by model-driven motion, including
    // each person's head shape, ear fit and stature. Measure both outer rims.
    let mut tip_errors = Vec::new();
    let mut margins = Vec::new();
    for seed in [38, 75, 119, 231, 383, 607] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        for style in [
            HairStyle::Buzz,
            HairStyle::SidePart,
            HairStyle::Swept,
            HairStyle::Pixie,
            HairStyle::TightCurls,
        ] {
            h.set_hairstyle(style);
            // Isolate the ear cut. Scalp thinning can legitimately remove hair.
            h.appearance.as_mut().unwrap().hair_program.coverage = None;
            let cut = h
                .appearance
                .as_ref()
                .unwrap()
                .hair_program
                .temple_cut
                .unwrap();
            let (mesh, rest) = build_rest(&h);
            let hair = &mesh.parts[&HumanSurface::Hair];
            for (i, ids) in EAR.iter().enumerate() {
                let [front, crest, _, _, lobe] = ids.map(|id| rest.positions[id]);
                let sign = if i == 0 { -1. } else { 1. };
                let height = crest.y - lobe.y;
                let scale = (height / rest.scale / 0.055).clamp(0.65, 1.45) * rest.scale;
                let min_x = front.x * sign - 0.025 * scale;
                let tip_z = front.z - cut.sideburn_width_m * scale * 0.67;
                let tip_y = crest.y - height * (cut.sideburn_drop + sign * cut.asymmetry);
                let edge = underside(hair, tip_z, sign, min_x);
                tip_errors.push((edge - tip_y).abs());
                // Check the fitted outer rim and six independent points across
                // the upper helix, the rear of the ear and the lobule.
                let independent = if i == 0 {
                    [12004, 12290, 12289, 11989, 11986, 11987]
                } else {
                    [5421, 5709, 5708, 5406, 5403, 5404]
                };
                for at in OUTER_HELIX[i].into_iter().chain(independent) {
                    let p = rest.positions[at];
                    let y = underside(hair, p.z, sign, min_x);
                    assert!(y.is_finite(), "{seed} {style:?} ear {i} missing at {at}");
                    // Hair behind a free rim can sit lower than its outer edge.
                    // Trace outwards from the skin to reject hair on the pinna.
                    if y <= p.y {
                        let covered = hair.indices.as_chunks::<3>().0.iter().any(|tri| {
                            let v = tri.map(|j| Vec3::from_array(hair.positions[j as usize]));
                            ray_triangle(p, Vec3::X * sign, v).is_some()
                        });
                        assert!(
                            !covered,
                            "{seed} {style:?} covers ear {i} at {at}, margin {}",
                            (y - p.y) / scale
                        );
                    }
                    margins.push(y - p.y);
                }
            }
        }
    }
    tip_errors.sort_by(f32::total_cmp);
    margins.sort_by(f32::total_cmp);
    println!("{} fitted sideburns: median/max tip error {:.2}/{:.2} scene mm; {} outer-ear probes: least vertical clearance {:.2} scene mm",
        tip_errors.len(), 1000.*tip_errors[tip_errors.len()/2], 1000.*tip_errors.last().unwrap(), margins.len(), 1000.*margins[0]);
    assert!(tip_errors[tip_errors.len() / 2] < 0.005 && *tip_errors.last().unwrap() < 0.013);
}
