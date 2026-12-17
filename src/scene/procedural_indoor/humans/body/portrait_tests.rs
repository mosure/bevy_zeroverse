use super::super::{grooming::FacialHairStyle, sample_person, HumanPoseKind};
use super::*;

fn actor(seed: u64) -> IndoorHuman {
    sample_person(
        seed,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    )
}
mod facial_hair;
mod hands;
mod legwear;
mod orbits;
mod profile;
mod scalp;
mod temples;

fn prior_profiles(people: &[IndoorHuman]) -> Vec<IndoorHuman> {
    let mut old = people.to_vec();
    for h in &mut old {
        h.appearance
            .as_mut()
            .unwrap()
            .form
            .as_mut()
            .unwrap()
            .profile = None;
    }
    old
}

fn prior_legwear(people: &[IndoorHuman]) -> Vec<IndoorHuman> {
    let mut old = people.to_vec();
    for h in &mut old {
        // These benchmark fixtures are ordinary clothed actors, without an exercise kit.
        assert!(h.exercise_support().is_none());
        h.appearance.as_mut().unwrap().garment =
            super::super::garments::GarmentProgram::sewn_base(h.seed, h.outfit);
    }
    old
}

#[test]
fn repeated_actor_seeds_keep_their_own_pigment_charts() {
    let mut a = actor(11);
    let mut b = a.clone();
    b.id += 1;
    for surface in [
        HumanSurface::Eye,
        HumanSurface::FacialHair,
        HumanSurface::Skin,
        HumanSurface::Brow,
        HumanSurface::Hair,
        HumanSurface::Lip,
    ] {
        assert_ne!(a.material_key(surface), b.material_key(surface));
    }
    assert_eq!(
        a.material_key(HumanSurface::Top),
        b.material_key(HumanSurface::Top)
    );
    b.appearance.as_mut().unwrap().top = [0.87, 0.85, 0.86];
    for surface in [HumanSurface::Top, HumanSurface::Seam] {
        assert_ne!(a.material_key(surface), b.material_key(surface));
    }
    for p in [&mut a, &mut b] {
        p.appearance
            .as_mut()
            .unwrap()
            .face
            .complexion
            .as_mut()
            .unwrap()
            .pigment = None;
    }
    assert_eq!(
        a.material_key(HumanSurface::Skin),
        b.material_key(HumanSurface::Skin)
    );
    assert_eq!(
        a.material_key(HumanSurface::Brow),
        b.material_key(HumanSurface::Brow)
    );
}
#[test]
fn changing_yarn_on_a_copy_keeps_matching_materials_shared() {
    use HumanSurface::*;
    let mut h = actor(202);
    let mut copy = h.clone();
    copy.id += 1;
    let key = |p: &IndoorHuman| p.material_key(Top);
    assert_eq!(key(&h), key(&copy));
    let layers = copy.appearance.as_mut().unwrap().layers.as_mut().unwrap();
    layers.yarn_lustre.as_mut().unwrap()[0] = 1.;
    assert_ne!(key(&h), key(&copy));
    assert_ne!(h.material_key(Seam), copy.material_key(Seam));
    let a = h.appearance.as_mut().unwrap();
    a.layers.as_mut().unwrap().yarn_lustre = copy
        .appearance
        .as_ref()
        .unwrap()
        .layers
        .as_ref()
        .unwrap()
        .yarn_lustre;
    assert_eq!(key(&h), key(&copy));
    copy.appearance.as_mut().unwrap().weave_scale *= 0.97;
    assert_ne!(key(&h), key(&copy));
}

#[test]
fn solid_dyes_reuse_existing_yarn_and_legacy_wardrobes_keep_their_print() {
    use super::super::{cloth_finish, HumanOutfit};
    let mut h = actor(155);
    h.outfit = HumanOutfit::Shirt;
    let mut counters = [0; 4];
    for seed in 0..1024 {
        let layer = super::super::finishes::LayerFinishes::sample(seed);
        let [top, lower] = layer.solid_dyes.unwrap();
        counters[usize::from(top) + 2 * usize::from(lower)] += 1;
    }
    assert!(counters.iter().all(|&n| n > 100));
    println!("1024 wardrobes, solid dye on neither/top/trousers/both {counters:?}");
    let mut other = h.clone();
    let layers = h.appearance.as_mut().unwrap().layers.as_mut().unwrap();
    layers.solid_dyes = Some([true, true]);
    let mut encoded = serde_json::to_value(layers).unwrap();
    encoded.as_object_mut().unwrap().remove("solid_dyes");
    encoded.as_object_mut().unwrap().remove("yarn_lustre");
    other.appearance.as_mut().unwrap().layers =
        Some(serde_json::from_value(encoded.clone()).unwrap());
    assert_eq!(
        serde_json::to_value(other.appearance.as_ref().unwrap().layers.as_ref().unwrap()).unwrap(),
        encoded
    );
    for part in [
        HumanSurface::Top,
        HumanSurface::Seam,
        HumanSurface::Trousers,
    ] {
        assert_eq!(h.material_color(part), other.material_color(part));
        assert!(h.solid_cloth(part));
        assert!(!other.solid_cloth(part));
        assert!(cloth_finish(&h, part).is_none());
        assert!(cloth_finish(&other, part).is_some());
    }
    assert_ne!(
        h.material_key(HumanSurface::Top),
        other.material_key(HumanSurface::Top)
    );
}

#[test]
fn fitted_grooms_keep_anatomy_and_pose_on_actual_anny_bodies() {
    let mut total = [0; 5];
    for seed in [17, 77] {
        let mut person = actor(seed);
        let a = person.appearance.as_mut().unwrap();
        a.face.stubble = 0.72;
        a.face.groom = None;
        let control = build_uncached(&person, reference());
        for (i, style) in [
            FacialHairStyle::Stubble,
            FacialHairStyle::Boxed,
            FacialHairStyle::Goatee,
            FacialHairStyle::Moustache,
            FacialHairStyle::Chinstrap,
        ]
        .into_iter()
        .enumerate()
        {
            person.appearance.as_mut().unwrap().face.groom =
                Some(super::super::grooming::FacialGroom {
                    style,
                    ..super::super::grooming::FacialGroom::sample(seed)
                });
            let mesh = build_uncached(&person, reference());
            assert_eq!(control.local_joints, mesh.local_joints);
            assert_eq!(control.local_head_rotation, mesh.local_head_rotation);
            for surface in [
                HumanSurface::Eye,
                HumanSurface::Lip,
                HumanSurface::Top,
                HumanSurface::Shoes,
            ] {
                assert_eq!(
                    control.parts[&surface].positions,
                    mesh.parts[&surface].positions
                );
            }
            let hair = &mesh.parts[&HumanSurface::FacialHair];
            let area: f32 = hair
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(hair.positions[i as usize]));
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum();
            assert!((0.00005..0.044).contains(&area), "{style:?} area {area}");
            total[i] += (area * 1e6) as u32;
            assert!(hair.uvs.iter().flatten().all(|v| v.is_finite()));
        }
    }
    assert!(
        total[3] < total[1] / 2 && total[2] < total[0] && total[4] < total[0],
        "{total:?}"
    );
    println!(
        "summed beard surface mm², 2 people, stubble/boxed/goatee/moustache/chinstrap = {total:?}"
    );
}

#[test]
#[ignore = "matched uncached human mesh timing"]
fn benchmark_fitted_people() {
    use super::super::hair::HairStyle;
    let mut fitted = Vec::new();
    for (style, count) in [
        (Some(HairStyle::Afro), 2),
        (Some(HairStyle::TightCurls), 2),
        (None, 4),
    ] {
        fitted.extend(
            (0..1500)
                .map(actor)
                .filter(|h| {
                    let actual = HairStyle::from_id(h.hairstyle);
                    style.map_or_else(
                        || !matches!(actual, Some(HairStyle::Afro | HairStyle::TightCurls)),
                        |s| actual == Some(s),
                    )
                })
                .take(count),
        );
    }
    assert_eq!(fitted.len(), 8);
    let mut before_orbits = fitted.clone();
    for person in &mut before_orbits {
        let a = person.appearance.as_mut().unwrap();
        a.form.as_mut().unwrap().orbits = None;
        a.face
            .complexion
            .as_mut()
            .unwrap()
            .pigment
            .as_mut()
            .unwrap()
            .lid_margins = None;
    }
    let mut before_coverage = before_orbits.clone();
    for person in &mut before_coverage {
        person.appearance.as_mut().unwrap().hair_program.coverage = None;
    }
    let before_profiles = prior_profiles(&before_coverage);
    let before_legwear = prior_legwear(&before_profiles);
    let mut before_hands_and_gathers = before_legwear.clone();
    for p in &mut before_hands_and_gathers {
        p.pose_program.as_mut().unwrap().free_hands = None;
        if let Some(tie) = &mut p.appearance.as_mut().unwrap().hair_program.tie {
            tie.combing = None;
        }
    }
    let mut before_mouth_and_collars = before_hands_and_gathers.clone();
    for p in &mut before_mouth_and_collars {
        use super::super::garments::{CollarStyle, ShirtCollar};
        let a = p.appearance.as_mut().unwrap();
        a.face
            .complexion
            .as_mut()
            .unwrap()
            .pigment
            .as_mut()
            .unwrap()
            .lips = None;
        // Recover the pre-collar opening in rest metres for the matched cost control.
        match a.garment.collar.take() {
            Some(ShirtCollar::Band { .. }) => a.garment.neckline_depth /= 0.40,
            Some(ShirtCollar::TurnDown {
                style: CollarStyle::Camp,
                ..
            }) => a.garment.neckline_depth = (a.garment.neckline_depth - 0.065) / 0.45,
            _ => {}
        }
    }
    let mut previous = before_mouth_and_collars.clone();
    for p in &mut previous {
        let a = p.appearance.as_mut().unwrap();
        a.garment.front_fall = None;
        a.hair_program.fringe_graduation = None;
        a.hair_program.fringe_hem = None;
        a.face
            .complexion
            .as_mut()
            .unwrap()
            .pigment
            .as_mut()
            .unwrap()
            .finish = None;
    }
    let mut legacy = previous.clone();
    for p in &mut legacy {
        let a = p.appearance.as_mut().unwrap();
        // Replay generator 388 on the same eight actors in the same binary.
        a.hair_program.coil_groups = None;
        p.pose_program
            .as_mut()
            .unwrap()
            .expression
            .as_mut()
            .unwrap()
            .eyes = None;
    }
    let build_batch = |actors: &[IndoorHuman]| {
        let now = std::time::Instant::now();
        let triangles: usize = actors
            .iter()
            .map(|p| {
                let mesh = build_uncached(p, reference());
                mesh.parts
                    .values()
                    .map(|g| g.indices.len() / 3)
                    .sum::<usize>()
            })
            .sum();
        (now.elapsed().as_secs_f64(), triangles)
    };
    let panels = [
        &legacy,
        &previous,
        &before_mouth_and_collars,
        &before_hands_and_gathers,
        &before_legwear,
        &before_profiles,
        &before_coverage,
        &before_orbits,
        &fitted,
    ];
    let mut times: [Vec<f64>; 9] = Default::default();
    let mut triangles = [0; 9];
    for rep in 0..10 {
        for k in (0..panels.len()).map(|i| (rep + i) % panels.len()) {
            let (sec, count) = build_batch(panels[k]);
            triangles[k] = count;
            if rep > 0 {
                times[k].push(sec * 1000. / fitted.len() as f64);
            }
        }
    }
    for batch in &mut times {
        batch.sort_by(f64::total_cmp);
    }
    for (k, values) in times.iter().enumerate() {
        println!("generator {}: 8 uncached actors, 9 timed batches, median {:.2} ms/person, {} triangles",388+k,values[4],triangles[k]);
    }
}

mod form;
#[cfg(not(target_arch = "wasm32"))]
mod optical;

// Measure downward-facing front cloth. Use the person's actual shoulder
// frame, excluding sleeves, neckline, waist seam and the chair.
fn folded_area(mesh: &HumanAssembly) -> [f32; 5] {
    let pelvis = mesh.local_joints[0];
    let shoulders = (mesh.local_joints[5] + mesh.local_joints[9]) * 0.5;
    let lateral = mesh.local_joints[5] - shoulders;
    let half_width = lateral.length();
    let right = lateral / half_width;
    let up = (shoulders - pelvis).normalize();
    let mut front = right.cross(up).normalize();
    if front.z > 0. {
        front = -front;
    }
    let torso = pelvis.distance(shoulders);
    let mut folded = [0.; 5];
    let mut area = 0.;
    for part in [HumanSurface::Top, HumanSurface::Shirt]
        .into_iter()
        .filter_map(|surface| mesh.parts.get(&surface))
    {
        for tri in part.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| Vec3::from_array(part.positions[i as usize]));
            let p = (a + b + c) / 3. - pelvis;
            if !(0.24..0.87).contains(&(p.dot(up) / torso))
                || p.dot(right).abs() > 0.76 * half_width
                || p.dot(front) < 0.035
            {
                continue;
            }
            let n = (b - a).cross(c - a);
            let normal = n.normalize_or_zero();
            if normal.dot(front) > 0.05 {
                let weight = n.length() * 0.5;
                area += weight;
                let row = (((p.dot(up) / torso - 0.24) / 0.63 * 5.) as usize).min(4);
                folded[row] += weight * (-normal.dot(up) - 0.35).max(0.);
            }
        }
    }
    assert!(area > 0.01, "measured cloth area {area}");
    folded
}

#[test]
fn front_fall_relaxes_returning_fabric_on_real_dressed_torsos() {
    // The four seated actors from the original room-543 drape qualification.
    // Select their shapes and pose families directly: room occupancy evolves
    // independently of the cloth solver and changes which bodies are measured.
    let seated = [
        (17_741_938_013_245_792_927, HumanPoseKind::SeatedWorking),
        (8_375_525_988_178_040_988, HumanPoseKind::SeatedListening),
        (15_607_410_248_569_736_040, HumanPoseKind::SeatedTalking),
        (10_208_896_358_588_315_558, HumanPoseKind::SeatedListening),
    ]
    .map(|(seed, pose)| sample_person(seed, 0, Vec3::ZERO, 0., pose, Some(0), false));
    let mut combined = [0.; 2];
    let mut bands = [[0.; 5]; 2];
    for mut person in seated.into_iter().chain((13..19).map(actor)) {
        let next = build_uncached(&person, reference());
        person.appearance.as_mut().unwrap().garment.front_fall = None;
        let old = build_uncached(&person, reference());
        assert_eq!(old.local_joints, next.local_joints);
        assert!(
            old.parts[&HumanSurface::Eye].positions == next.parts[&HumanSurface::Eye].positions
        );
        for surface in [HumanSurface::Top, HumanSurface::Shirt] {
            assert_eq!(
                old.parts.get(&surface).map(|p| p.indices.len()),
                next.parts.get(&surface).map(|p| p.indices.len())
            );
        }
        let pair = [&old, &next].map(folded_area);
        for i in 0..2 {
            for j in 0..5 {
                bands[i][j] += pair[i][j] * 1e4;
            }
            combined[i] += pair[i].iter().sum::<f32>();
        }
    }
    println!("downward areas by ascending front fifth, cm2 {bands:?}");
    println!(
        "weighted downward-facing cloth area across ten fitted actors, cm²: {:.2} to {:.2}",
        combined[0] * 1e4,
        combined[1] * 1e4
    );
    assert!(combined[1] < 0.85 * combined[0], "folded area {combined:?}");
}

#[test]
fn both_fabrics_on_a_seam_have_identical_animation_weights() {
    use super::super::{
        garments::{PanelCut, UpperPanels},
        HumanOutfit,
    };
    let mut h = sample_person(
        163,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::SeatedWorking,
        Some(1),
        false,
    );
    h.outfit = HumanOutfit::Tee;
    let a = h.appearance.as_mut().unwrap();
    a.garment.fit_top(h.seed, h.outfit);
    a.garment.binding_width_m = None;
    for cut in [
        PanelCut::Raglan {
            underarm_fraction: 0.65,
            neck_fraction: 0.88,
        },
        PanelCut::Yoke {
            height_fraction: 0.78,
            pitch: 0.13,
        },
        PanelCut::ChestBand {
            height_fraction: 0.6,
            width_m: 0.039,
            pitch: 0.033,
        },
    ] {
        h.appearance.as_mut().unwrap().garment.upper_panels = Some(UpperPanels {
            cut,
            dye_contrast: 0.7,
        });
        let mesh = build_impl(&h, reference(), false, Some(ActivityRig::Body)).0;
        let skin = mesh.activity_skin.as_ref().unwrap();
        let vertices = |s| mesh.parts[&s].positions.iter().zip(&skin.parts[&s]);
        let body: std::collections::HashMap<_, _> = vertices(HumanSurface::Top)
            .map(|(p, w)| (p.map(f32::to_bits), w))
            .collect();
        let mut shared = 0;
        for (p, w) in vertices(HumanSurface::Shirt) {
            if let Some(&other) = body.get(&p.map(f32::to_bits)) {
                assert_eq!(w, other);
                shared += 1;
            }
        }
        assert!(shared >= 24, "{cut:?} {shared}");
    }
}

#[test]
fn vermilion_chart_preserves_the_shaped_static_and_motion_rest_surface() {
    for (seed, pose) in [
        (11, HumanPoseKind::SeatedListening),
        (117, HumanPoseKind::StandingReading),
    ] {
        let h = sample_person(seed, 0, Vec3::ZERO, 0., pose, None, false);
        let mut archived = h.clone();
        archived
            .appearance
            .as_mut()
            .unwrap()
            .face
            .complexion
            .as_mut()
            .unwrap()
            .pigment
            .as_mut()
            .unwrap()
            .lips = None;
        for rest in [false, true] {
            let build = |p| build_impl(p, reference(), rest, None).0;
            let (old, new) = (build(&archived), build(&h));
            assert_eq!(old.local_joints, new.local_joints);
            let base = &old.parts[&HumanSurface::Lip];
            let mapped = &new.parts[&HumanSurface::Lip];
            let external: Vec<_> = mapped
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|q| {
                    let uv = Vec2::from(mapped.uvs[q[0] as usize]);
                    uv.x > 0.12 && super::super::oral::Tissue::chart(uv).is_none()
                })
                .flat_map(|q| q.iter().copied())
                .collect();
            assert_eq!(external.len(), base.indices.len());
            assert_eq!(external.len(), 196 * 6);
            assert!(mapped.indices.len() - external.len() >= 448 * 6);
            for (&i, j) in base.indices.iter().zip(external) {
                assert_eq!(mapped.positions[j as usize], base.positions[i as usize]);
                assert_eq!(mapped.normals[j as usize], base.normals[i as usize]);
            }
            assert_eq!(
                old.parts[&HumanSurface::Eye].positions,
                new.parts[&HumanSurface::Eye].positions
            );
        }
    }
}
mod ribbing;

fn compare_panel_tension(seeds: u64) {
    let mut old = Vec::new();
    let mut new = Vec::new();
    let mut active = 0;
    for seed in 0..seeds {
        let pose = [
            HumanPoseKind::StandingRelaxed,
            HumanPoseKind::SeatedWorking,
            HumanPoseKind::SeatedTalking,
            HumanPoseKind::SeatedListening,
        ][seed as usize % 4];
        let mut person = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            pose,
            pose.seated().then_some(0),
            false,
        );
        let mesh = build_uncached(&person, reference());
        let program = &mut person.appearance.as_mut().unwrap().garment;
        assert!(program.panel_tension.take().is_some());
        let control = build_uncached(&person, reference());
        assert_eq!(control.local_joints, mesh.local_joints);
        for surface in [HumanSurface::Eye, HumanSurface::Shoes, HumanSurface::Lip] {
            assert!(control.parts[&surface].positions == mesh.parts[&surface].positions);
        }
        let pair = [&control, &mesh].map(|m| folded_area(m).iter().sum::<f32>() * 1e4);
        active += usize::from(pair[1] < pair[0]);
        old.push(pair[0]);
        new.push(pair[1]);
    }
    let stats = [&mut old, &mut new].map(|v| {
        v.sort_by(f32::total_cmp);
        [
            v.iter().sum::<f32>() / v.len() as f32,
            v[v.len() * 95 / 100],
            *v.last().unwrap(),
        ]
    });
    println!("SHIRT {seeds} actors, {active} reduced, weighted downward front area in cm2 before/after (mean,p95,worst) {stats:?}");
    assert!(stats[1][0] < 0.89 * stats[0][0]);
    assert!(stats[1][1] < stats[0][1]);
}
#[test]
fn local_tension_keeps_a_sewn_front_across_body_shapes() {
    compare_panel_tension(16);
}

#[test]
fn thick_blazer_spans_the_chest_in_the_cycling_studio() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let room =
        IndoorManifest::generate_with_humans(93010, IndoorLayout::CyclingStudio, 0.65, 0, 1.)
            .unwrap();
    let mut person = room
        .humans
        .into_iter()
        .find(|h| h.seed == 11_234_857_918_153_659_624)
        .expect("standing adult in the second equipment view");
    assert_eq!(person.outfit, super::super::HumanOutfit::Blazer);
    let jacket = build_uncached(&person, reference());
    person.appearance.as_mut().unwrap().garment.panel_tension = None;
    let control = build_uncached(&person, reference());
    let areas = [&control, &jacket].map(|m| folded_area(m).iter().sum::<f32>() * 1e4);
    println!("Standing blazer, weighted returning area in cm² {areas:?}");
    assert!(areas[0] > 5. && areas[1] < 0.4 * areas[0]);
    assert_eq!(control.local_joints, jacket.local_joints);
    for surface in [HumanSurface::Eye, HumanSurface::Hair, HumanSurface::Shoes] {
        assert!(control.parts[&surface].positions == jacket.parts[&surface].positions);
    }
}

#[test]
#[ignore = "paired fitted-surface measurements on 128 actual dressed people"]
fn qualify_overhanging_cloth_on_seated_and_standing_people() {
    compare_panel_tension(128);
}
