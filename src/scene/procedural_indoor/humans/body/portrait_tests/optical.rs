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
