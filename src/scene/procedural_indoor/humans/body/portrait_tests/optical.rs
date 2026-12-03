//! Native lossless furnished-room portrait through the ordinary capture pipeline.
use super::*;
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
#[ignore = "native four-person wardrobe, body proportions and semantic coverage"]
fn four_sampled_coworkers_render_at_conversation_distance() {
    capture_coworkers(CoworkerPortrait::Wardrobe);
}

#[test]
#[ignore = "native four-person sampler of closed tops and semantic coverage"]
fn naturally_sampled_top_panels_render_in_an_occupied_room() {
    capture_coworkers(CoworkerPortrait::Panels);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoworkerPortrait {
    Face,
    Wardrobe,
    Panels,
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
    let wardrobe = kind != CoworkerPortrait::Face;
    let _guard = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::Coworking;
    // These two furnished rooms contain the subjects and accept the four-view
    // rig. Keep the actual rendered identities stable across comparisons.
    let seed = if kind == CoworkerPortrait::Panels {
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
    let people = if kind == CoworkerPortrait::Panels {
        panel_subjects(&scene.humans).expect("regenerated room has the same panel samples")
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
            let target = eye - Vec3::Y * if wardrobe { 0.28 } else { 0.052 };
            println!(
                "portrait {i}: room {seed}, actor {}, {:?}, {:?}, hair {}, panel {:?}",
                h.id,
                h.outfit,
                h.pose,
                h.hairstyle,
                h.appearance.as_ref().unwrap().garment.upper_panels
            );
            let near = Vec3::new(if i % 2 == 0 { 0.090 } else { -0.082 }, 0.010, -0.49);
            let position = if wardrobe {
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
                    for distance in [1.50, 1.22, 1.75, 1.0, 2.05] {
                        for rise in [0.44, 0.65, 0.26, 0.84] {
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
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 4);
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
    }
    let output = match kind {
        CoworkerPortrait::Wardrobe => "ZEROVERSE_WARDROBE_PNG",
        CoworkerPortrait::Face => "ZEROVERSE_POPULATION_PNG",
        CoworkerPortrait::Panels => "ZEROVERSE_PANELS_PNG",
    };
    if let Some(path) = std::env::var_os(output) {
        sheet.save(path).unwrap();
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
