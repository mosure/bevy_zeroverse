//! Native lossless furnished-room portrait through the ordinary capture pipeline.
use super::*;
mod orbits;
mod raster;
mod scalp;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, SAMPLER},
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
#[ignore = "native four-view fitted groom and person depth"]
fn coiled_groom_renders_from_multiple_directions() {
    capture_coworkers(CoworkerPortrait::Groom);
}

#[test]
#[ignore = "native RGB, person semantics and metric depth on naturally thinning scalps"]
fn receding_hair_and_exposed_crowns_render_from_multiple_directions() {
    capture_coworkers(CoworkerPortrait::Coverage);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoworkerPortrait {
    Face,
    Orbits,
    Profile,
    Nasal,
    Wardrobe,
    Panels,
    Collars,
    Hands,
    Gathered,
    Groom,
    Coverage,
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

fn capture_coworkers(kind: CoworkerPortrait) {
    let wardrobe = matches!(
        kind,
        CoworkerPortrait::Wardrobe | CoworkerPortrait::Panels | CoworkerPortrait::Collars
    );
    let _guard = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::Coworking;
    // These two furnished rooms contain the subjects and accept the four-view
    // rig. Keep the actual rendered identities stable across comparisons.
    let seed = if matches!(
        kind,
        CoworkerPortrait::Coverage | CoworkerPortrait::Panels | CoworkerPortrait::Collars
    ) {
        550
    } else {
        543
    };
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
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    // These are targeted portraits. Occupants of a furnished subroom may be
    // outside the region the ordinary reconstruction rig is allowed to use.
    scene.camera_settings.primary_room = false;
    let people = if kind == CoworkerPortrait::Coverage {
        coverage_subjects(&scene.humans).unwrap()
    } else if kind == CoworkerPortrait::Panels {
        panel_subjects(&scene.humans).expect("regenerated room has the same panel samples")
    } else if kind == CoworkerPortrait::Collars {
        collar_subjects(&scene.humans).expect("regenerated room has all four collar cuts")
    } else if kind == CoworkerPortrait::Gathered {
        use crate::scene::procedural_indoor::humans::hair::HairStyle;
        [
            HairStyle::TwinBraids,
            HairStyle::Braid,
            HairStyle::TwinBraids,
            HairStyle::Braid,
        ]
        .map(|style| {
            scene
                .humans
                .iter()
                .find(|h| h.hairstyle == style as u8)
                .unwrap()
        })
    } else if kind == CoworkerPortrait::Groom {
        let h = scene
            .humans
            .iter()
            .find(|h| {
                h.hairstyle == crate::scene::procedural_indoor::humans::hair::HairStyle::Afro as u8
            })
            .expect("reference room includes a naturally sampled coiled cut");
        [h; 4]
    } else if kind == CoworkerPortrait::Orbits {
        // Two unobstructed pairs of eyes, each viewed frontally and obliquely.
        [0, 0, 3, 3].map(|i| &scene.humans[i])
    } else if matches!(kind, CoworkerPortrait::Profile | CoworkerPortrait::Nasal) {
        // Unobstructed hairlines on these two actual coworkers expose the pinna.
        [0, 0, 2, 2].map(|i| &scene.humans[i])
    } else {
        std::array::from_fn(|i| &scene.humans[i])
    };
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
                hand(palm) + (hand(palm) - hand(palm - 1)).normalize_or_zero() * 0.022
            } else if kind == CoworkerPortrait::Coverage {
                eye + head * Vec3::new(0., 0.062, 0.055)
            } else if matches!(kind, CoworkerPortrait::Gathered | CoworkerPortrait::Groom) {
                eye + head * Vec3::new(0., 0.035, 0.02)
            } else if kind == CoworkerPortrait::Orbits {
                eye
            } else if kind == CoworkerPortrait::Nasal {
                eye + head * Vec3::new(0., -0.035, -0.025)
            } else if kind == CoworkerPortrait::Profile {
                eye + head * Vec3::new(0., -0.018, 0.018)
            } else if kind == CoworkerPortrait::Collars {
                eye - Vec3::Y * 0.24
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
            } else if kind == CoworkerPortrait::Coverage {
                target
                    + head
                        * [
                            Vec3::new(0.06, 0.16, -0.47),
                            Vec3::new(-0.27, 0.36, -0.26),
                            Vec3::new(0.20, 0.42, 0.16),
                            Vec3::new(0.29, 0.17, -0.29),
                        ][i]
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
            } else if kind == CoworkerPortrait::Groom {
                let orbit = Quat::from_rotation_y([0., 0.9, -1.35, 2.80][i]);
                target + head * (orbit * Vec3::new(0., 0.045, -0.57))
            } else if kind == CoworkerPortrait::Profile {
                let orbit = Quat::from_rotation_y([0.42, 1.42, -0.42, -1.42][i]);
                target + head * (orbit * Vec3::new(0., -0.020, -0.34))
            } else if kind == CoworkerPortrait::Nasal {
                target + head * Vec3::new([0.035, -0.058, 0.035, -0.058][i], -0.11, -0.21)
            } else if wardrobe {
                let horizontal = (head * Vec3::NEG_Z).with_y(0.).normalize_or(Vec3::NEG_Z);
                let mut clear = None;
                let mut clear_position = None;
                'angles: for angle in [
                    0.12,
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
    aim(&mut app, &shots, 43.);
    let sample = capture(&mut app, vec![], modes.clone());
    assert_eq!(sample.views.len(), 4);
    if kind == CoworkerPortrait::Coverage {
        scalp::verify(&sample, people);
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
            println!("hand view {i} centre depth {depth:.4} m, joint range {range:.4} m");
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
        CoworkerPortrait::Nasal => "ZEROVERSE_NASAL_PNG",
        CoworkerPortrait::Panels => "ZEROVERSE_PANELS_PNG",
        CoworkerPortrait::Collars => "ZEROVERSE_COLLARS_PNG",
        CoworkerPortrait::Hands => "ZEROVERSE_HANDS_PNG",
        CoworkerPortrait::Gathered => "ZEROVERSE_GATHERED_PNG",
        CoworkerPortrait::Groom => "ZEROVERSE_GROOM_PNG",
        CoworkerPortrait::Coverage => "ZEROVERSE_SCALP_PNG",
    };
    if let Some(path) = std::env::var_os(output) {
        sheet.save(path).unwrap();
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
        [
            (close + front * 0.42 + side * 0.045, close),
            (upper + front * 0.92 - side * 0.17, upper),
        ]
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
