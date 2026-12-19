//! Native lossless furnished-room portrait through the ordinary capture pipeline.
use super::*;
mod audience;
mod collars;
mod orbits;
mod raster;
mod scalp;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            cameras::CameraSettings,
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, SAMPLER},
            validation::validate_layout,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn room_portrait_keeps_calibration_person_labels_and_pose() {
    capture_person(false);
}

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn tied_hair_portrait_keeps_calibration_person_labels_and_pose() {
    capture_person(true);
}

#[test]
#[ignore = "native four-person optical portrait and semantic coverage"]
fn four_sampled_coworkers_render_their_own_faces_and_clothing() {
    capture_coworkers(CoworkerPortrait::Face);
}

#[test]
#[ignore = "native two-person, four-view orbital depth and visibility"]
fn fitted_eyes_and_visible_lid_margins_match_the_optical_depth() {
    capture_coworkers(CoworkerPortrait::Orbits);
}

#[test]
#[ignore = "native multi-angle portraits with calibrated person depth"]
fn facial_profiles_render_from_the_front_and_side() {
    capture_coworkers(CoworkerPortrait::Profile);
}

#[test]
#[ignore = "native close-up RGB and geometry replay under matched lighting"]
fn nasal_occlusion_changes_the_visible_lining_in_calibrated_portraits() {
    capture_coworkers(CoworkerPortrait::Nasal);
}

#[test]
#[ignore = "native four-person wardrobe, body proportions and semantic coverage"]
fn four_sampled_coworkers_render_at_conversation_distance() {
    capture_coworkers(CoworkerPortrait::Wardrobe);
}

#[test]
#[ignore = "native four-person sampler of closed tops and semantic coverage"]
fn naturally_sampled_top_panels_render_in_an_occupied_room() {
    capture_coworkers(CoworkerPortrait::Panels);
}

#[test]
#[ignore = "native four-view fitted collar and upper-body coverage"]
fn naturally_sampled_collars_render_in_an_occupied_room() {
    capture_coworkers(CoworkerPortrait::Collars);
}

#[test]
#[ignore = "native furnished-room free and supported hand portraits"]
fn seated_hands_render_at_gesture_distance() {
    capture_coworkers(CoworkerPortrait::Hands);
}

#[test]
#[ignore = "native crown and rear optics on two naturally gathered styles"]
fn gathered_crowns_render_from_above_and_behind() {
    capture_coworkers(CoworkerPortrait::Gathered);
}

#[test]
#[ignore = "native braid surfaces and person depth in a furnished room"]
fn single_and_twin_plaits_match_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::Plaits);
}

#[test]
#[ignore = "native four-view RGB, person semantics and depth on a naturally tied bun"]
fn dressed_bun_matches_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::Bun);
}

#[test]
#[ignore = "native calibrated RGB, person semantics and depth of individually rooted locs"]
fn sectioned_locs_match_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::Locs);
}

#[test]
#[ignore = "native calibrated front and oblique views of the worn forehead fringe"]
fn combed_and_parted_fringes_match_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::Fringe);
}

#[test]
#[ignore = "native fitted loose and tied hair in a furnished room"]
fn loose_and_gathered_hair_surfaces_match_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::Fall);
}

#[test]
#[ignore = "native RGB, person semantics and depth of the separated curl and bob surfaces"]
fn parted_curls_and_bob_ends_match_the_captured_person_depth() {
    capture_coworkers(CoworkerPortrait::CurlAndBob);
}

#[test]
#[ignore = "native four-view fitted groom and person depth"]
fn coiled_groom_renders_from_multiple_directions() {
    capture_coworkers(CoworkerPortrait::Groom);
}

#[test]
#[ignore = "native RGB, person semantics and metric depth on naturally thinning scalps"]
fn receding_hair_and_exposed_crowns_render_from_multiple_directions() {
    capture_coworkers(CoworkerPortrait::Coverage);
}

#[test]
#[ignore = "native calibrated RGB, depth and person labels in a furnished room"]
fn clipper_tapers_match_the_captured_head_from_the_side_and_rear() {
    capture_coworkers(CoworkerPortrait::Clipper);
}

#[test]
#[ignore = "native calibrated portraits of a short cut with silver temples"]
fn silver_tapers_render_on_a_naturally_sampled_wearer() {
    // The naturally silver head and its comparison subject can be on
    // opposite sides of a partition. Give each angle a reproducible key.
    capture_matching_coworkers(CoworkerPortrait::Clipper, true, |people| {
        people.iter().any(|p| {
            p.worn_clipper().is_some()
                && p.appearance.as_ref().is_some_and(|a| {
                    (0.30..0.93).contains(&a.hair_grey)
                        && a.silver_hair.is_some_and(|s| s.temples > 0.38)
                })
        })
    });
}

#[test]
#[ignore = "native frontal and oblique lower-face captures with a fitted groom"]
fn trimmed_cheeks_and_lip_edges_match_captured_people() {
    capture_matching_coworkers(CoworkerPortrait::Jaw, true, |_| true);
}

#[test]
#[ignore = "native skin relief under oblique light with registered depth"]
fn fine_facial_folds_follow_the_wearer_from_two_views() {
    capture_matching_coworkers(CoworkerPortrait::Relief, true, |_| true);
}

#[test]
#[ignore = "native calibrated views of two naturally parted crowns"]
fn combed_parts_render_from_above_and_in_profile() {
    capture_matching_coworkers(CoworkerPortrait::PartLine, true, |_| true);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoworkerPortrait {
    PartLine,
    Relief,
    Face,
    Orbits,
    Profile,
    Jaw,
    Nasal,
    Wardrobe,
    Panels,
    Collars,
    Hands,
    Gathered,
    Plaits,
    Bun,
    Locs,
    Fringe,
    Fall,
    CurlAndBob,
    Groom,
    Coverage,
    Clipper,
}

fn coverage_subjects(people: &[IndoorHuman]) -> Option<[&IndoorHuman; 4]> {
    let crown = people.iter().find(|p| {
        p.worn_scalp_coverage()
            .is_some_and(|c| c.crown_radius > 0.25)
    })?;
    let front = people.iter().find(|p| {
        p.id != crown.id
            && p.worn_scalp_coverage()
                .is_some_and(|c| c.front_depth > 0.67)
    })?;
    Some([front, front, crown, crown])
}

fn hair_subjects(kind: CoworkerPortrait, people: &[IndoorHuman]) -> Option<[&IndoorHuman; 4]> {
    use crate::scene::procedural_indoor::humans::hair::HairStyle;
    let find = |style: HairStyle| people.iter().find(|h| h.hairstyle == style as u8);
    match kind {
        CoworkerPortrait::PartLine => {
            let combed = |style: HairStyle| {
                people.iter().find(|h| {
                    h.hairstyle == style as u8
                        && h.appearance.as_ref().is_some_and(|a| {
                            let p = &a.hair_program;
                            p.scalp_cut.is_some_and(|c| c.part_width(style) > 0.001)
                                && p.part_curve.abs() > 0.35
                        })
                })
            };
            let swept = combed(HairStyle::Swept)?;
            let side = combed(HairStyle::SidePart)?;
            Some([swept, side, swept, side])
        }
        CoworkerPortrait::Fringe => {
            let find_lay = |parted| {
                people.iter().find(|h| {
                    h.appearance.as_ref().is_some_and(|a| {
                        let p = &a.hair_program;
                        p.fringe_hem.is_some()
                            && p.bangs > 0.45
                            && p.fringe_lay.is_some_and(|l| (l.opening > 0.) == parted)
                    })
                })
            };
            let combed = find_lay(false)?;
            let parted = find_lay(true)?;
            Some([combed, parted, combed, parted])
        }
        CoworkerPortrait::Coverage => coverage_subjects(people),
        CoworkerPortrait::Bun => Some([find(HairStyle::Bun)?; 4]),
        CoworkerPortrait::Locs => Some([find(HairStyle::Locs)?; 4]),
        CoworkerPortrait::Clipper => {
            let buzz = find(HairStyle::Buzz)?;
            let combed = people
                .iter()
                .find(|h| h.hairstyle != HairStyle::Buzz as u8 && h.worn_clipper().is_some())?;
            Some([buzz, combed, buzz, combed])
        }
        CoworkerPortrait::Groom => Some([find(HairStyle::Afro)?; 4]),
        CoworkerPortrait::CurlAndBob => {
            let curly = find(HairStyle::CurlyLong)?;
            let bob = find(HairStyle::Bob).or_else(|| find(HairStyle::AsymmetricBob))?;
            Some([curly, bob, curly, bob])
        }
        CoworkerPortrait::Fall => {
            let loose = people.iter().find(|h| {
                matches!(
                    HairStyle::from_id(h.hairstyle),
                    Some(HairStyle::WavyLong | HairStyle::LayeredLong | HairStyle::StraightLong)
                )
            })?;
            let tied = find(HairStyle::Ponytail).or_else(|| find(HairStyle::HighPonytail))?;
            Some([loose, tied, loose, tied])
        }
        CoworkerPortrait::Gathered | CoworkerPortrait::Plaits => {
            let twin = find(HairStyle::TwinBraids)?;
            let braid = find(HairStyle::Braid)?;
            Some([twin, braid, twin, braid])
        }
        _ => None,
    }
}

fn collar_subjects(people: &[IndoorHuman]) -> Option<[&IndoorHuman; 4]> {
    let mut slots = [None; 4];
    for h in people {
        if let Some(c) = h.appearance.as_ref().and_then(|a| a.garment.collar) {
            let i = ["point", "spread", "camp", "band"]
                .iter()
                .position(|&s| s == c.name())?;
            slots[i].get_or_insert(h);
        }
    }
    let [Some(a), Some(b), Some(c), Some(d)] = slots else {
        return None;
    };
    Some([a, b, c, d])
}

fn panel_subjects(people: &[IndoorHuman]) -> Option<[&IndoorHuman; 4]> {
    use crate::scene::procedural_indoor::humans::garments::PanelCut;
    let mut slots = [None; 4];
    for h in people {
        let garment = &h.appearance.as_ref()?.garment;
        if h.outfit.open_front() {
            continue;
        }
        let idx = match garment.upper_panels.map(|p| p.cut) {
            None => 0,
            Some(PanelCut::Raglan { .. }) => 1,
            Some(PanelCut::Yoke { .. }) => 2,
            Some(PanelCut::ChestBand { .. }) => 3,
        };
        slots[idx].get_or_insert(h);
    }
    let [Some(a), Some(b), Some(c), Some(d)] = slots else {
        return None;
    };
    Some([a, b, c, d])
}

fn selected_subjects(kind: CoworkerPortrait, people: &[IndoorHuman]) -> Option<[&IndoorHuman; 4]> {
    match kind {
        CoworkerPortrait::Relief => {
            use crate::scene::procedural_indoor::humans::complexion::lines::Lines;
            let mut fits = people.iter().filter(|p| Lines::exemplar(p));
            let a = fits.next()?;
            let b = fits.next()?;
            Some([a, a, b, b])
        }
        CoworkerPortrait::Jaw => {
            let with = |style| {
                people.iter().find(|p| {
                    p.appearance
                        .as_ref()
                        .and_then(|a| a.face.groom)
                        .is_some_and(|g| g.style == style)
                })
            };
            let boxed = with(FacialHairStyle::Boxed)?;
            let short = with(FacialHairStyle::Stubble)?;
            Some([boxed, boxed, short, short])
        }
        CoworkerPortrait::Panels => panel_subjects(people),
        CoworkerPortrait::Collars => collar_subjects(people),
        _ => hair_subjects(kind, people),
    }
}

fn capture_coworkers(kind: CoworkerPortrait) {
    capture_matching_coworkers(kind, false, |_| true);
}

fn capture_matching_coworkers(
    kind: CoworkerPortrait,
    fill_each_view: bool,
    eligible: impl Fn([&IndoorHuman; 4]) -> bool,
) {
    let detail =
        kind == CoworkerPortrait::Collars && std::env::var_os("ZEROVERSE_COLLAR_DETAIL").is_some();
    let wardrobe = matches!(
        kind,
        CoworkerPortrait::Wardrobe | CoworkerPortrait::Panels | CoworkerPortrait::Collars
    );
    let _guard = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::Coworking;
    let fall = matches!(kind, CoworkerPortrait::Fall | CoworkerPortrait::CurlAndBob);
    // Find the worn cut in a bounded, deterministic cohort. A room number
    // alone does not guarantee a particular occupant after a generator change.
    let hair = fall
        || matches!(
            kind,
            CoworkerPortrait::Gathered
                | CoworkerPortrait::Fringe
                | CoworkerPortrait::PartLine
                | CoworkerPortrait::Plaits
                | CoworkerPortrait::Bun
                | CoworkerPortrait::Locs
                | CoworkerPortrait::Groom
                | CoworkerPortrait::Coverage
                | CoworkerPortrait::Clipper
        );
    const PORTRAIT_RIG: &str =
        r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;
    let select = hair
        || matches!(
            kind,
            CoworkerPortrait::Panels
                | CoworkerPortrait::Collars
                | CoworkerPortrait::Jaw
                | CoworkerPortrait::Relief
        );
    let seed = if select {
        let rig = CameraSettings::parse(PORTRAIT_RIG).unwrap();
        (543..799)
            .find(|&seed| {
                super::super::super::IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.)
                    .is_ok_and(|mut room| {
                        selected_subjects(kind, &room.humans).is_some_and(|subjects| {
                            // A headrest can leave just a horizontal slit
                            // onto the braid. Keep those chairs in the rear
                            // contact tests and photograph the free length
                            // where there is a sightline below the nape.
                            eligible(subjects)
                                && (kind != CoworkerPortrait::Plaits
                                    || subjects[..2].iter().all(|h| {
                                        h.chair.is_none_or(|id| {
                                            room.objects[id].size.y < h.joints[3].y - 0.105
                                        })
                                    }))
                        }) && room.resample_cameras(4, rig.clone(), 1.).is_ok()
                            && validate_layout(&room).is_ok()
                    })
            })
            .expect("furnished portrait cohort contains the requested cuts and an admitted rig")
    } else {
        543
    };
    println!("capturing furnished portrait fixture in room {seed}");
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, mut scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_human_density: 1.,
        indoor_density: 0.52,
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 4,
        playback_steps: 1,
        width: 320.,
        height: 320.,
        indoor_camera: Some(PORTRAIT_RIG.into()),
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    // These are targeted portraits. Occupants of a furnished subroom may be
    // outside the region the ordinary reconstruction rig is allowed to use.
    scene.camera_settings.primary_room = false;
    let people = if select {
        selected_subjects(kind, &scene.humans).expect("regenerated room has the same subjects")
    } else if kind == CoworkerPortrait::Orbits {
        // Two unobstructed pairs of eyes, each viewed frontally and obliquely.
        [0, 0, 3, 3].map(|i| &scene.humans[i])
    } else if matches!(kind, CoworkerPortrait::Profile | CoworkerPortrait::Nasal) {
        // Unobstructed hairlines on these two actual coworkers expose the pinna.
        [0, 0, 2, 2].map(|i| &scene.humans[i])
    } else {
        std::array::from_fn(|i| &scene.humans[i])
    };
    assert!(eligible(people));
    if hair {
        println!(
            "room {seed}, (person, grey fraction) {:?}",
            people.map(|p| (p.id, p.appearance.as_ref().map(|a| a.hair_grey)))
        );
    }
    let shots: Vec<_> = people
        .into_iter()
        .enumerate()
        .map(|(i, h)| {
            let mesh = super::super::build(h);
            let eyes = &mesh.parts[&HumanSurface::Eye].positions;
            let eye = h.transform().transform_point(
                eyes.iter().map(|p| Vec3::from_array(*p)).sum::<Vec3>() / eyes.len() as f32,
            );
            let head = h.transform().rotation * mesh.local_head_rotation;
            let palm = [8, 12, 8, 12][i];
            let hand = |j| h.transform().transform_point(mesh.local_joints[j]);
            let target = if kind == CoworkerPortrait::Hands {
                // Stay inside the metacarpals. Past the knuckles, a valid
                // open hand can leave our centre ray in between two fingers.
                hand(palm - 1).lerp(hand(palm), 0.68)
            } else if kind == CoworkerPortrait::Fringe {
                eye + head * Vec3::new(0., 0.047, 0.010)
            } else if matches!(
                kind,
                CoworkerPortrait::Coverage | CoworkerPortrait::PartLine
            ) {
                eye + head * Vec3::new(0., 0.062, 0.055)
            } else if matches!(
                kind,
                CoworkerPortrait::Plaits | CoworkerPortrait::Bun | CoworkerPortrait::Locs
            ) {
                let hair = &mesh.parts[&HumanSurface::Hair];
                let drawn = &hair.indices[mesh.groom_binding.fall_indices.clone()];
                assert!(
                    !drawn.is_empty(),
                    "actor {} has no hair length triangles",
                    h.id
                );
                let (lo, hi) = drawn
                    .iter()
                    .map(|&j| Vec3::from_array(hair.positions[j as usize]))
                    .fold(
                        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), p| (lo.min(p), hi.max(p)),
                    );
                assert!(
                    lo.is_finite() && hi.is_finite(),
                    "invalid hair length bounds"
                );
                let mut centre = (lo + hi) * 0.5;
                if kind == CoworkerPortrait::Plaits {
                    // Sight over the headrest, keeping both the weave at
                    // the roots and the free end in the review.
                    centre.y = lo.y.lerp(hi.y, [0.55, 0.69, 0.76, 0.82][i]);
                }
                if kind == CoworkerPortrait::Locs {
                    centre.y = lo.y.lerp(hi.y, [0.50, 0.64, 0.72, 0.85][i]);
                }
                h.transform().transform_point(centre)
            } else if fall {
                eye + head * Vec3::new(0., -0.070, 0.074)
            } else if matches!(
                kind,
                CoworkerPortrait::Gathered | CoworkerPortrait::Groom | CoworkerPortrait::Clipper
            ) {
                eye + head * Vec3::new(0., 0.035, 0.02)
            } else if kind == CoworkerPortrait::Orbits {
                eye
            } else if kind == CoworkerPortrait::Nasal {
                eye + head * Vec3::new(0., -0.035, -0.025)
            } else if kind == CoworkerPortrait::Jaw {
                eye + head * Vec3::new(0., -0.064, -0.010)
            } else if kind == CoworkerPortrait::Relief {
                eye + head * Vec3::new(0., -0.019, 0.)
            } else if kind == CoworkerPortrait::Profile {
                eye + head * Vec3::new(0., -0.018, 0.018)
            } else if kind == CoworkerPortrait::Collars {
                if detail {
                    collars::centre(&mesh, h).unwrap_or(eye - Vec3::Y * 0.195)
                } else {
                    eye - Vec3::Y * 0.24
                }
            } else {
                eye - Vec3::Y * if wardrobe { 0.28 } else { 0.052 }
            };
            println!(
                "portrait {i}: room {seed}, actor {}, {:?}, {:?}, hair {}, panel {:?}",
                h.id,
                h.outfit,
                h.pose,
                h.hairstyle,
                h.appearance.as_ref().unwrap().garment.upper_panels
            );
            let near = Vec3::new(if i % 2 == 0 { 0.090 } else { -0.082 }, 0.010, -0.49);
            let position = if kind == CoworkerPortrait::Hands {
                let side = if palm == 8 { -1. } else { 1. };
                let angle = if i == 1 {
                    Vec3::new(side * 0.08, 0.29, -0.15)
                } else if i == 3 {
                    // This listener sits under a table edge. Sight along the
                    // underside toward the hand resting on the thigh.
                    Vec3::new(0.17, 0.035, -0.22)
                } else {
                    Vec3::new(side * 0.13, 0.19, -0.24)
                };
                target + h.transform().rotation * angle
            } else if kind == CoworkerPortrait::PartLine {
                let angle = if i < 2 {
                    Vec3::new(0., 0.32, -0.105)
                } else {
                    Vec3::new(0.18, 0.16, -0.23)
                };
                target + head * angle
            } else if kind == CoworkerPortrait::Coverage {
                target
                    + head
                        * [
                            Vec3::new(0.06, 0.16, -0.47),
                            Vec3::new(-0.27, 0.36, -0.26),
                            Vec3::new(0.20, 0.42, 0.16),
                            Vec3::new(0.29, 0.17, -0.29),
                        ][i]
            } else if kind == CoworkerPortrait::Fringe {
                target
                    + head
                        * (Quat::from_rotation_y([0.02, -0.04, -0.64, 0.68][i])
                            * Vec3::new(0., 0.022, -0.30))
            } else if fall || kind == CoworkerPortrait::Clipper {
                let view = [
                    Vec3::new(0.40, 0.07, -0.28),
                    Vec3::new(-0.43, 0.07, 0.16),
                    Vec3::new(-0.18, 0.08, 0.46),
                    Vec3::new(0.15, 0.13, 0.48),
                ][i];
                target + head * view
            } else if kind == CoworkerPortrait::Orbits {
                let yaw = [0.04, -0.48, -0.05, 0.50][i];
                target + head * (Quat::from_rotation_y(yaw) * Vec3::new(0., 0.008, -0.245))
            } else if kind == CoworkerPortrait::Gathered {
                target
                    + head
                        * if i < 2 {
                            Vec3::new(0.12, 0.30, -0.38)
                        } else {
                            Vec3::new(-0.11, 0.26, 0.39)
                        }
            } else if kind == CoworkerPortrait::Bun {
                let view = [
                    Vec3::new(0.00, 0.04, 0.34),
                    Vec3::new(-0.25, 0.05, 0.25),
                    Vec3::new(0.31, 0.04, 0.10),
                    Vec3::new(0.10, 0.24, 0.26),
                ][i];
                target + head * view
            } else if kind == CoworkerPortrait::Locs {
                let orbit = Quat::from_rotation_y([0., -0.82, 1.28, 0.50][i]);
                target + head * (orbit * Vec3::new(0., [0.06, 0.08, 0.07, 0.25][i], 0.51))
            } else if kind == CoworkerPortrait::Plaits {
                let view = match i {
                    1 => Vec3::new(0.17, 0.19, 0.47),
                    2 => Vec3::new(-0.17, 0.15, 0.34),
                    3 => Vec3::new(-0.24, 0.14, 0.28),
                    _ => Vec3::new(0.12, 0.09, 0.57),
                };
                target + head * view
            } else if kind == CoworkerPortrait::Jaw {
                let orbit = Quat::from_rotation_y([0.10, 1.16, -0.10, -1.16][i]);
                target + head * (orbit * Vec3::new(0., -0.012, -0.32))
            } else if kind == CoworkerPortrait::Groom {
                let orbit = Quat::from_rotation_y([0., 0.9, -1.35, 2.80][i]);
                target + head * (orbit * Vec3::new(0., 0.045, -0.57))
            } else if kind == CoworkerPortrait::Relief {
                let orbit = Quat::from_rotation_y([0.10, -0.79, -0.10, 0.79][i]);
                target + head * (orbit * Vec3::new(0., 0.004, -0.31))
            } else if kind == CoworkerPortrait::Profile {
                let orbit = Quat::from_rotation_y([0.42, 1.42, -0.42, -1.42][i]);
                target + head * (orbit * Vec3::new(0., -0.020, -0.34))
            } else if kind == CoworkerPortrait::Nasal {
                target + head * Vec3::new([0.035, -0.058, 0.035, -0.058][i], -0.11, -0.21)
            } else if wardrobe {
                let horizontal = (head * Vec3::NEG_Z).with_y(0.).normalize_or(Vec3::NEG_Z);
                // The band-collar sitter gestures across the placket. Look
                // past the raised hand to check the buttons on the shirt.
                let front = if kind == CoworkerPortrait::Collars && i == 3 {
                    -0.62
                } else {
                    0.12
                };
                let mut clear = None;
                let mut clear_position = None;
                'angles: for angle in [
                    front,
                    -0.28,
                    0.50,
                    -0.70,
                    0.94,
                    -1.22,
                    1.55,
                    -1.55,
                    1.98,
                    -1.98,
                    2.5,
                    -2.5,
                    std::f32::consts::PI,
                ] {
                    let direction = Quat::from_rotation_y(angle) * horizontal;
                    let distances = if kind == CoworkerPortrait::Collars {
                        [0.79, 0.68, 0.90, 1.07, 1.22]
                    } else {
                        [1.50, 1.22, 1.75, 1.0, 2.05]
                    };
                    for distance in distances {
                        let rises = if kind == CoworkerPortrait::Collars {
                            [0.19, 0.08, 0.28, 0.40]
                        } else {
                            [0.44, 0.65, 0.26, 0.84]
                        };
                        for rise in rises {
                            let p = target + distance * direction + rise * Vec3::Y;
                            if scene.camera_clear(p) {
                                clear_position.get_or_insert(p);
                                if scene.camera_view_clear(p, p + (target - p).normalize() * 2.) {
                                    clear = Some(p);
                                    break 'angles;
                                }
                            }
                        }
                    }
                }
                // Adjacent furnished rooms can extend outside the capture
                // rig's admissible footprint. For an occupant there, use a
                // seated eye-level portrait and check the actual depth below.
                clear
                    .or(clear_position)
                    .unwrap_or(eye + horizontal * 1.10 + Vec3::Y * 0.08)
            } else {
                target + head * near
            };
            (position, target)
        })
        .collect();
    aim(&mut app, &shots, if detail { 19. } else { 43. });
    if detail || fill_each_view || kind == CoworkerPortrait::Orbits {
        // The paired pigment test compares tiny albedo changes at a fixed
        // exposure. Keep a soft key on both subjects, including a sitter
        // turned away from the room light. Geometry and controls share it.
        for &(camera, target) in shots
            .iter()
            .step_by(if detail || fill_each_view { 1 } else { 2 })
        {
            let forward = (camera - target).normalize();
            let at = target + forward * 0.44 + forward.cross(Vec3::Y) * 0.19 + Vec3::Y * 0.13;
            app.world_mut().spawn((
                PointLight {
                    intensity: 360.,
                    radius: 0.065,
                    range: 1.5,
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::from_translation(Quat::from_rotation_y(scene.world_yaw) * at),
            ));
        }
    }
    let sample = capture(&mut app, vec![], modes.clone());
    assert_eq!(sample.views.len(), 4);
    if kind == CoworkerPortrait::Coverage {
        scalp::verify(&sample, people);
    } else if fall
        || matches!(
            kind,
            CoworkerPortrait::Clipper
                | CoworkerPortrait::Groom
                | CoworkerPortrait::Plaits
                | CoworkerPortrait::Bun
                | CoworkerPortrait::Locs
                | CoworkerPortrait::Fringe
                | CoworkerPortrait::PartLine
        )
    {
        scalp::verify_visible_hair(&sample, people, kind);
        if kind == CoworkerPortrait::Clipper {
            scalp::verify_clipper_pigment(&mut app, &sample, modes.clone());
        }
    } else if kind == CoworkerPortrait::Orbits {
        orbits::verify(&sample, people);
        orbits::verify_pigment(&mut app, &sample, modes.clone());
    }
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let depths = if wardrobe { 0.65..2.55 } else { 0.20..0.85 };
    let mut sheet = image::RgbImage::new(640, 640);
    let mut coverage = [0; 4];
    for (i, view) in sample.views.iter().enumerate() {
        let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
        let mut visible = 0;
        let colors = rgba(&view.color);
        for (k, (&p, (&sem, &depth))) in colors
            .iter()
            .zip(rgba(&view.semantic).iter().zip(rgba(&view.depth)))
            .enumerate()
        {
            visible += usize::from(sem == label && depths.contains(&depth[0]));
            assert!(p.iter().all(|x| x.is_finite()));
            let rgb = std::array::from_fn(|j| {
                (crate::render::color::linear_to_srgb(p[j]).clamp(0., 1.) * 255.).round() as u8
            });
            sheet.put_pixel(
                (i as u32 % 2) * 320 + k as u32 % 320,
                (i as u32 / 2) * 320 + k as u32 / 320,
                image::Rgb(rgb),
            );
        }
        coverage[i] = visible;
        if kind == CoworkerPortrait::Relief {
            let actor = people[i];
            let mesh = super::super::build(actor);
            let z = raster::surface_depth(&mesh.parts[&HumanSurface::Skin], actor, view, 1);
            let hits = z
                .iter()
                .zip(rgba(&view.depth))
                .zip(rgba(&view.semantic))
                .filter(|((z, d), s)| (**z - d[0]).abs() < 0.001 && **s == label)
                .count();
            println!(
                "skin view {i}, person {}, {hits} matching samples",
                actor.id
            );
            assert!(hits > 8000);
        }
        if kind == CoworkerPortrait::Jaw {
            let actor = people[i];
            let mesh = super::super::build(actor);
            let depth =
                raster::surface_depth(&mesh.parts[&HumanSurface::FacialHair], actor, view, 1);
            let hits = depth
                .iter()
                .zip(rgba(&view.depth))
                .zip(rgba(&view.semantic))
                .filter(|((z, d), s)| (**z - d[0]).abs() < 0.001 && **s == label)
                .count();
            println!(
                "jaw angle {i} person {} visible facial hair samples {hits}",
                actor.id
            );
            assert!(hits > 500, "groom occluded in view {i}");
        }
        if matches!(kind, CoworkerPortrait::Profile | CoworkerPortrait::Nasal) {
            let centre = 160 * 320 + 160;
            let range = shots[i].0.distance(shots[i].1);
            assert_eq!(rgba(&view.semantic)[centre], label);
            assert!((rgba(&view.depth)[centre][0] - range).abs() < 0.12);
        }
        if kind == CoworkerPortrait::Hands {
            let centre = 160 * 320 + 160;
            let depth = rgba(&view.depth)[centre][0];
            let range = shots[i].0.distance(shots[i].1);
            let person = people[i];
            let posed = super::super::build(person);
            let surface =
                raster::surface_depth(&posed.parts[&HumanSurface::Skin], person, view, 1)[centre];
            println!("hand view {i} centre depth {depth:.4} m, fitted skin {surface:.4} m, joint range {range:.4} m");
            assert!(
                (surface - depth).abs() < 0.003,
                "hand {i}: skin {surface}, captured {depth}"
            );
            assert!(
                (depth - range).abs() < 0.065 && rgba(&view.semantic)[centre] == label,
                "hand view {i} occluded: centre {depth}, expected {range}"
            );
        }
    }
    let output = match kind {
        CoworkerPortrait::Wardrobe => "ZEROVERSE_WARDROBE_PNG",
        CoworkerPortrait::Face => "ZEROVERSE_POPULATION_PNG",
        CoworkerPortrait::Orbits => "ZEROVERSE_ORBITS_PNG",
        CoworkerPortrait::Profile => "ZEROVERSE_PROFILE_PNG",
        CoworkerPortrait::Relief => "ZEROVERSE_RELIEF_PNG",
        CoworkerPortrait::Jaw => "ZEROVERSE_JAW_PNG",
        CoworkerPortrait::Nasal => "ZEROVERSE_NASAL_PNG",
        CoworkerPortrait::Panels => "ZEROVERSE_PANELS_PNG",
        CoworkerPortrait::Collars => "ZEROVERSE_COLLARS_PNG",
        CoworkerPortrait::Hands => "ZEROVERSE_HANDS_PNG",
        CoworkerPortrait::Gathered => "ZEROVERSE_GATHERED_PNG",
        CoworkerPortrait::Plaits => "ZEROVERSE_PLAITS_PNG",
        CoworkerPortrait::Bun => "ZEROVERSE_BUN_PNG",
        CoworkerPortrait::Locs => "ZEROVERSE_LOCS_PNG",
        CoworkerPortrait::Fringe => "ZEROVERSE_FRINGE_PNG",
        CoworkerPortrait::PartLine => "ZEROVERSE_PART_LINE_PNG",
        CoworkerPortrait::Fall => "ZEROVERSE_FALL_PNG",
        CoworkerPortrait::CurlAndBob => "ZEROVERSE_CURL_BOB_PNG",
        CoworkerPortrait::Groom => "ZEROVERSE_GROOM_PNG",
        CoworkerPortrait::Coverage => "ZEROVERSE_SCALP_PNG",
        CoworkerPortrait::Clipper => "ZEROVERSE_CLIPPER_PNG",
    };
    if let Some(path) = std::env::var_os(output) {
        sheet.save(path).unwrap();
    }
    if kind == CoworkerPortrait::Collars {
        collars::verify(&sample, people);
    }
    if kind == CoworkerPortrait::Nasal {
        let mut images = app.world_mut().resource_mut::<Assets<Image>>();
        let ids: Vec<_> = images
            .iter()
            .filter(|(_, im)| {
                im.texture_descriptor.label == Some("Indoor nasal lining ambient occlusion")
            })
            .map(|(id, _)| id)
            .collect();
        assert!(!ids.is_empty());
        for id in ids {
            images.get_mut(id).unwrap().data.as_mut().unwrap().fill(255);
        }
        let control = capture(&mut app, vec![], modes);
        let mut changed = [0; 4];
        for (i, (actual, flat)) in sample.views.iter().zip(&control.views).enumerate() {
            assert_eq!(actual.world_from_view, flat.world_from_view);
            assert_eq!(actual.calibration, flat.calibration);
            assert!(
                actual.semantic == flat.semantic && actual.depth == flat.depth,
                "view {i} geometry"
            );
            let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
            for ((a, b), s) in rgba(&actual.color)
                .iter()
                .zip(rgba(&flat.color))
                .zip(rgba(&actual.semantic))
            {
                if *s == label && b[0] - a[0] > 1e-4 {
                    changed[i] += 1;
                }
            }
        }
        assert!(
            changed.iter().all(|&n| n >= 3),
            "darkened person pixels {changed:?}"
        );
        println!("matched ambient visibility on/off, darkened person pixels {changed:?}");
    }
    println!(
        "room {seed} target-camera ranges {:?} m, near person pixels {coverage:?}",
        shots
            .iter()
            .map(|(p, t)| p.distance(*t))
            .collect::<Vec<_>>()
    );
    assert!(
        coverage.iter().all(|&count| count > 7000),
        "room {seed} near person coverage {coverage:?}"
    );
}

fn capture_person(show_tie: bool) {
    let _guard = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::Coworking;
    let has_details = |p: &IndoorHuman| {
        let Some(a) = p.appearance.as_ref() else {
            return false;
        };
        if show_tie {
            use crate::scene::procedural_indoor::humans::hair::HairStyle;
            a.hair_program.tie.is_some()
                && matches!(
                    HairStyle::from_id(p.hairstyle),
                    Some(HairStyle::Braid | HairStyle::TwinBraids | HairStyle::HighPonytail)
                )
        } else {
            a.face.groom.is_some()
                && a.garment.pocket_cut.is_some()
                && p.outfit != super::super::super::HumanOutfit::Blazer
        }
    };
    // Choose an actual specimen for this portrait. Population changes can move
    // a style to another room while preserving the underlying appearance.
    let seed = (90100..90228)
        .find(|&seed| {
            super::super::super::IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.)
                .is_ok_and(|room| room.humans.iter().any(has_details))
        })
        .expect("portrait cohort contains the requested wardrobe and groom");
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Normal,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_human_density: 1.,
        indoor_density: 0.52,
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        playback_steps: 1,
        width: 320.,
        height: 320.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let h = scene.humans.iter().find(|h| has_details(h)).unwrap();
    let mesh = super::super::build(h);
    if !show_tie {
        let mut without_pocket = h.clone();
        without_pocket.appearance.as_mut().unwrap().garment.pocket = false;
        let no_pocket = super::super::build(&without_pocket);
        assert!(
            mesh.parts[&HumanSurface::Top].indices.len()
                > no_pocket.parts[&HumanSurface::Top].indices.len(),
            "sampled pocket did not fit actor {}",
            h.id
        );
    }
    let tf = h.transform();
    let eyes = &mesh.parts[&HumanSurface::Eye].positions;
    let eye = tf.transform_point(
        eyes.iter().map(|p| Vec3::from_array(*p)).sum::<Vec3>() / eyes.len() as f32,
    );
    let face = tf.rotation * mesh.local_head_rotation;
    let front = face * Vec3::NEG_Z;
    let side = face * Vec3::X;
    let close = eye - Vec3::Y * 0.032;
    let upper = eye - Vec3::Y * 0.17;
    let shots = if show_tie {
        let gather = eye - front * 0.12 - Vec3::Y * 0.07;
        [
            (gather - front * 0.40 + side * 0.32, gather),
            (gather - front * 0.69 - side * 0.16, gather - Vec3::Y * 0.05),
        ]
    } else {
        // These hand-aimed close-ups sit inside the usual body clearance.
        // A seated actor looking down can put the second lens behind a
        // monitor or a desk divider. Orbit the pair together, keeping both
        // ranges and the actual subject while clearing the other occupants.
        use crate::scene::procedural_indoor::layout::{segment_hits_box, IndoorObject};
        let mut blockers = scene.camera_obstacles();
        blockers.extend(scene.objects.iter().flat_map(IndoorObject::obstacle_bounds));
        blockers.extend(
            scene
                .humans
                .iter()
                .filter(|p| p.id != h.id)
                .map(IndoorHuman::bounds),
        );
        let base = [
            (close + front * 0.42 + side * 0.045, close),
            (upper + front * 0.92 - side * 0.17, upper),
        ];
        [0., 0.24, 0.48, 0.72]
            .into_iter()
            .flat_map(|rise| [0., -0.38, 0.38, -0.72, 0.72].map(move |yaw| (rise, yaw)))
            .map(|(rise, yaw)| {
                let turn = Quat::from_rotation_y(yaw) * Quat::from_axis_angle(side, rise);
                base.map(|(p, target)| (target + turn * (p - target), target))
            })
            .find(|shots| {
                shots.iter().all(|&(p, target)| {
                    blockers.iter().all(|&(lo, hi)| {
                        [target, eye]
                            .iter()
                            .all(|&at| !segment_hits_box(p, at, lo - 0.02, hi + 0.02))
                    })
                })
            })
            .expect("a clear pair of portrait sightlines")
    };
    aim(&mut app, &shots, 43.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    assert!(sample
        .human_poses
        .iter()
        .all(|p| p.bone_positions.len() == sample.human_bone_names.len()));
    assert!(
        sample.human_instance_ids.contains(&(h.id as i64)) && !sample.human_bone_names.is_empty()
    );
    let pose_index = sample
        .human_instance_ids
        .iter()
        .position(|&id| id == h.id as i64)
        .unwrap();
    for (actual, local) in sample.human_poses[pose_index]
        .bone_positions
        .iter()
        .zip(&mesh.local_joints)
    {
        assert!(Vec3::from(*actual).distance(tf.transform_point(*local)) < 0.001);
    }
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let mut gallery = image::RgbImage::new(640, 320);
    for (camera, v) in sample.views.iter().enumerate() {
        let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
        let (colors, sem, depth, pos, normal, vis) = (
            rgba(&v.color),
            rgba(&v.semantic),
            rgba(&v.depth),
            rgba(&v.position),
            rgba(&v.normal),
            rgba(&v.co_visibility),
        );
        let calibration = v.calibration.as_ref().unwrap();
        assert_eq!(calibration.image_size, [320; 2]);
        let view_from_world = Mat4::from_cols_array_2d(&v.world_from_view).inverse();
        let (mut hits, mut shared, mut aligned) = (0, 0, 0);
        for (i, p) in colors.iter().enumerate() {
            assert!(p.iter().all(|v| v.is_finite()));
            let rgb = std::array::from_fn(|k| {
                (crate::render::color::linear_to_srgb(p[k]).clamp(0., 1.) * 255.).round() as u8
            });
            gallery.put_pixel(
                camera as u32 * 320 + i as u32 % 320,
                i as u32 / 320,
                image::Rgb(rgb),
            );
            if sem[i] != person {
                continue;
            }
            hits += 1;
            assert!(normal[i].iter().all(|x| x.is_finite()) && pos[i][3] > 0.);
            let w = lo + (hi - lo) * Vec3::new(pos[i][0], pos[i][1], pos[i][2]);
            let cam = view_from_world.transform_point3(w);
            let pix = Vec2::from(calibration.project(cam.to_array()).unwrap());
            let observed = Vec2::new((i % 320) as f32 + 0.5, (i / 320) as f32 + 0.5);
            if (cam.z + depth[i][0]).abs() < 0.003 && pix.distance(observed) < 1.2 {
                aligned += 1;
            }
            shared += usize::from(vis[i][0] as u32 & (1 << (1 - camera)) != 0);
        }
        let a = h.appearance.as_ref().unwrap();
        println!("room {seed} actor {} hair {:?}, groom {:?}, pocket {:?}, camera {camera}: {hits} person pixels, {aligned} calibrated depth/position, {shared} shared",
            h.id,crate::scene::procedural_indoor::humans::hair::HairStyle::from_id(h.hairstyle),a.face.groom.map(|g|g.style),a.garment.pocket_cut.map(|p|p.shape));
        assert!(hits > 3000 && shared > 500 && aligned * 100 > hits * 98);
    }
    if let Some(path) = std::env::var_os(if show_tie {
        "ZEROVERSE_HAIR_PNG"
    } else {
        "ZEROVERSE_PORTRAIT_PNG"
    }) {
        gallery.save(path).unwrap();
    }
}
