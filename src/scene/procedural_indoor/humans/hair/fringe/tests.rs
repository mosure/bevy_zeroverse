use super::*;
use crate::scene::procedural_indoor::humans::hair::{HairProgram, HairStyle};

#[test]
fn hem_only_enters_worn_programs_and_old_records_round_trip() {
    let mut worn = 0;
    let mut fullness = [1_f32, 0.];
    let mut widths = [1_f32, 0.];
    for seed in 0..512 {
        for style in HairStyle::ALL {
            let mut p = HairProgram::sample(seed);
            let lay = p.fringe_lay;
            p.fit_style(seed, style);
            assert_eq!(p.fringe_lay, lay);
            assert_eq!(p.fringe_hem.is_some(), p.wears_fringe(style));
            if let Some(hem) = p.fringe_hem {
                assert_eq!(hem, FringeHem::sample(seed));
                assert!(p.validate().is_ok());
                fullness = [fullness[0].min(hem.fullness), fullness[1].max(hem.fullness)];
                widths = [widths[0].min(hem.end_width), widths[1].max(hem.end_width)];
                worn += 1;
            }
        }
    }
    assert!(worn > 1000 && fullness[1] - fullness[0] > 0.20 && widths[1] - widths[0] > 0.58);
    let mut p = HairProgram::sample(11);
    p.bangs = 0.72;
    p.fit_style(11, HairStyle::Bob);
    let mut json = serde_json::to_value(&p).unwrap();
    assert_eq!(
        serde_json::from_value::<HairProgram>(json.clone()).unwrap(),
        p
    );
    json.as_object_mut().unwrap().remove("fringe_hem");
    let old: HairProgram = serde_json::from_value(json.clone()).unwrap();
    assert!(old.fringe_hem.is_none() && old.validate().is_ok());
    assert_eq!(serde_json::to_value(old).unwrap(), json);
    p.fringe_hem.as_mut().unwrap().end_width = f32::NAN;
    assert!(p.validate().is_err());
}

#[cfg(feature = "human_motion")]
#[test]
fn length_and_part_change_visible_forehead_coverage_and_clear_brows_and_frames() {
    use crate::scene::procedural_indoor::humans::{body::build_rest, sample_person, HumanPoseKind};

    fn projected(mesh: &Geometry, indices: &[u32], bounds: Rect) -> Patch {
        let mut patch = Patch::new(bounds);
        for t in indices.as_chunks::<3>().0 {
            patch.insert(t.map(|i| Vec3::from_array(mesh.positions[i as usize])));
        }
        patch
    }

    for (seed, style, glasses) in [
        (38, HairStyle::Bob, false),
        (119, HairStyle::Pixie, true),
        (303, HairStyle::Ponytail, false),
        (423, HairStyle::WavyLong, true),
    ] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        h.set_hairstyle(style);
        h.glasses = glasses;
        h.appearance.as_mut().unwrap().hair_part = 0.;
        let mut shape = Vec::new();
        for (reach, opening) in [(0.24, 0.), (0.9, 0.), (0.9, 0.20)] {
            let p = &mut h.appearance.as_mut().unwrap().hair_program;
            p.bangs = reach;
            p.fit_style(h.seed, style);
            p.fringe_lay = Some(FringeLay { sweep: 0., opening });
            let groups = usize::from(p.fringe_groups.unwrap());
            let (body, rest) = build_rest(&h);
            let hair = &body.parts[&HumanSurface::Hair];
            let fall = &body.groom_binding.fall_indices;
            let indices = &hair.indices[fall.end..];
            assert_eq!(
                body.groom_binding.fringe_vertices.len(),
                groups * 2 * SHEET,
                "{seed} missing or incomplete sections"
            );
            let base = body.groom_binding.fringe_vertices.start;
            let mut openings = 0;
            for section in 1..groups {
                let left = base + (section - 1) * (2 * SHEET) + 4 * COLS + COLS - 1;
                let right = base + section * (2 * SHEET) + 4 * COLS;
                if Vec3::from(hair.positions[left]).distance(Vec3::from(hair.positions[right]))
                    > 0.00002
                {
                    openings += 1;
                }
            }
            assert_eq!(
                openings,
                usize::from(opening > 0.),
                "separated upper fringe on {seed}"
            );
            let forehead_floor = [
                HumanSurface::Brow,
                HumanSurface::Eyewear,
                HumanSurface::Lens,
            ]
            .iter()
            .filter_map(|part| body.parts.get(part))
            .flat_map(|g| &g.positions)
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for &v in indices {
                let xyz = Vec3::from_array(hair.positions[v as usize]);
                lo = lo.min(xyz);
                hi = hi.max(xyz);
            }
            assert!(
                lo.y >= forehead_floor + 0.0016 * rest.scale,
                "{seed} {lo} brow {forehead_floor}"
            );
            let bounds = Rect::from_corners(lo.truncate(), hi.truncate());
            let cap = projected(hair, &hair.indices[..fall.start], bounds);
            let fringe = projected(hair, indices, bounds);
            let skin = &body.parts[&HumanSurface::Skin];
            let skin = projected(skin, &skin.indices, bounds);
            // Fixed 1 mm spacing in the posed mesh. Count only fringe in front
            // of exposed skin; hair already hidden in the crown cannot help.
            let mut visible = 0;
            let mut middle = 0;
            let nx = (bounds.width() / 0.001) as usize;
            let ny = (bounds.height() / 0.001) as usize;
            for ix in 0..nx {
                for iy in 0..ny {
                    let xy = bounds.min + Vec2::new(ix as f32 + 0.5, iy as f32 + 0.5) * 0.001;
                    let Some((s, _)) = skin.front(xy) else {
                        continue;
                    };
                    if cap.front(xy).is_some_and(|(z, _)| z < s - 0.0001) {
                        continue;
                    }
                    if fringe.front(xy).is_some_and(|(z, _)| z < s - 0.00025) {
                        visible += 1;
                        if xy.x.abs() < 0.010 {
                            middle += 1;
                        }
                    }
                }
            }
            println!("seed {seed} {style:?} bangs {reach} opening {opening}: {visible} visible forehead probes, {middle} central, {:.1} mm over brows/frame", 1000. * (lo.y - forehead_floor));
            assert!(visible > 150, "{seed} fringe hidden under crown");
            shape.push((visible, middle, lo.y - forehead_floor));
        }
        let [short, long, parted] = shape[..] else {
            unreachable!()
        };
        assert!(
            long.0 > short.0 * 13 / 10 && long.2 <= short.2 + 0.0002,
            "{seed} short {short:?}, long {long:?}"
        );
        assert!(
            parted.1 < long.1 * 4 / 5,
            "{seed} unparted {long:?}, parted {parted:?}"
        );
    }
}

#[test]
fn all_sampled_sections_reach_the_posed_face_across_natural_cuts() {
    natural_fringes(8);
}

#[test]
#[ignore = "builds 192 naturally sampled dressed actors on CPU"]
fn population_of_worn_fringes_has_complete_supported_sections() {
    natural_fringes(64);
}

fn natural_fringes(per_layout: usize) {
    use crate::scene::procedural_indoor::humans::{build_human, sample_person, HumanPoseKind};
    let mut layouts = [0usize; 3];
    for seed in 0..per_layout * 150 {
        let h = sample_person(
            seed as u64,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let p = &h.appearance.as_ref().unwrap().hair_program;
        if p.fringe_hem.is_none() {
            continue;
        }
        let lay = p.fringe_lay.unwrap();
        let family = if lay.opening > 0. {
            2
        } else {
            usize::from(lay.sweep.abs() > 0.10)
        };
        if layouts[family] == per_layout {
            continue;
        }
        let body = build_human(&h);
        let mesh = &body.parts[&HumanSurface::Hair];
        let drawn = &mesh.indices[body.groom_binding.fall_indices.end..];
        assert_eq!(
            body.groom_binding.fringe_vertices.len(),
            usize::from(p.fringe_groups.unwrap()) * 2 * SHEET,
            "wearer {seed} {:?}, {}, {}",
            HairStyle::from_id(h.hairstyle),
            lay.sweep,
            lay.opening
        );
        assert!(drawn
            .iter()
            .all(|&v| Vec3::from(mesh.positions[v as usize]).is_finite()));
        layouts[family] += 1;
        if layouts == [per_layout; 3] {
            break;
        }
    }
    assert_eq!(layouts, [per_layout; 3]);
}
