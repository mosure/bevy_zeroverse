//! A furnished frontage through the public camera and lossless capture paths.
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    sample::Sample,
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, SAMPLER},
            program::hallway::front_normal,
        },
        ZeroverseSceneType,
    },
};
use bevy::prelude::*;

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn overlight_capture_sees_the_pane_or_the_room_beyond_its_fixed_frame() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        indoor_seed: Some(94080),
        indoor_density: 0.60,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        playback_steps: 1,
        width: 256.,
        height: 256.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        depth_format: DepthFormat::Linear,
        annotation_glass: AnnotationGlass::Surface,
        render_modes: modes.clone(),
        ..default()
    });
    let program = room.program.as_ref().unwrap();
    let hall = &program.zones[0];
    let (w, light, sign) = program
        .partitions
        .iter()
        .find_map(|w| Some((w, w.door_overlight?, front_normal(hall, w)?)))
        .expect("fitted corridor frontage");
    let (axis, along) = if w.axis == 0 {
        (Vec3::X, Vec3::Z)
    } else {
        (Vec3::Z, Vec3::X)
    };
    let extent = (hall.max[w.axis] - hall.min[w.axis]) * 0.74;
    let eye = w.position(w.door_center, 1.63) + axis * sign * extent.min(2.55);
    let target = w.position(w.door_center, w.door_height - 0.13);
    aim(
        &mut app,
        &[(eye - along * 0.46, target), (eye + along * 0.39, target)],
        62.,
    );
    let surface = capture(&mut app, vec![], modes.clone());
    app.world_mut()
        .resource_mut::<BevyZeroverseConfig>()
        .annotation_glass = AnnotationGlass::Through;
    let through = capture(&mut app, vec![], modes);
    assert_eq!(surface.annotation_glass, AnnotationGlass::Surface);
    assert_eq!(through.annotation_glass, AnnotationGlass::Through);
    assert_eq!(surface.aabb, through.aabb);
    assert_eq!((surface.views.len(), through.views.len()), (2, 2));
    save_gallery(&surface, &through);

    // Select only pixels whose exported first hit lies on the camera-facing
    // surface, away from silhouettes and coplanar butt edges.
    let mut faces = Vec::new();
    light.optical_parts(w, room.room_size.y, |a, b, label| {
        if label != "wall" {
            let sem = SemanticLabel::from_label(label)
                .unwrap()
                .color()
                .to_linear()
                .to_f32_array();
            let face = axis.dot(if sign > 0. { b } else { a });
            faces.push((
                along.dot(a),
                along.dot(b),
                a.y,
                b.y,
                face,
                sem,
                label == "window",
            ));
        }
    });
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let [lo, hi] = surface.aabb.map(Vec3::from_array);
    let point = |p: &[f32; 4]| lo + (hi - lo) * Vec3::new(p[0], p[1], p[2]);
    for (camera, (s, t)) in surface.views.iter().zip(&through.views).enumerate() {
        assert_eq!(s.world_from_view, t.world_from_view);
        assert_eq!(s.calibration, t.calibration);
        assert!(
            s.color == t.color,
            "RGB changed with geometric glass policy in camera {camera}"
        );
        let eye = Mat4::from_cols_array_2d(&s.world_from_view)
            .w_axis
            .truncate();
        let (sp, tp) = (rgba(&s.position), rgba(&t.position));
        let (sd, td) = (rgba(&s.depth), rgba(&t.depth));
        let (sn, tn) = (rgba(&s.normal), rgba(&t.normal));
        let (ss, ts) = (rgba(&s.semantic), rgba(&t.semantic));
        let (sv, tv) = (rgba(&s.co_visibility), rgba(&t.co_visibility));
        let (mut glass, mut fixed, mut shared_pane, mut shared_frame, mut shared_room) =
            (0, 0, 0, 0, 0);
        let sees_other =
            |v: &[f32; 4]| v[0] as u32 == 1 << (1 - camera) && v[1] == 1. && v[2] == 1.;
        for i in 0..sp.len() {
            if sp[i][3] == 0. {
                continue;
            }
            let p = point(&sp[i]);
            let Some(&(left, right, bottom, top, _, _, pane)) =
                faces.iter().find(|&&(l, r, b, t, at, sem, _)| {
                    (p.dot(axis) - at).abs() < 0.0008
                        && p.dot(along) > l + 0.004
                        && p.dot(along) < r - 0.004
                        && p.y > b + 0.004
                        && p.y < t - 0.004
                        && ss[i] == sem
                })
            else {
                continue;
            };
            if pane {
                let behind = point(&tp[i]);
                assert_eq!(tp[i][3], 1., "room beyond the pane must have a surface");
                // An oblique ray through the glass can still meet the back of a
                // solid rail. Require a room hit for rays that clear the entire
                // reveal, and a deeper hit even where a rail is grazed.
                let ray = p - eye;
                let back = w.coordinate - sign * w.thickness * 0.5;
                let exit = p + ray * ((back - p.dot(axis)) / ray.dot(axis));
                let clear = exit.dot(along) > left + 0.001
                    && exit.dot(along) < right - 0.001
                    && exit.y > bottom + 0.001
                    && exit.y < top - 0.001;
                let travel = sign * (p - behind).dot(axis);
                assert!(travel>0. && td[i][0]>sd[i][0],
                    "camera {camera} pixel {i}: glass at {p:?}, next surface {behind:?}, depth {} to {}, travel {travel}",sd[i][0],td[i][0]);
                if !clear {
                    continue;
                }
                assert!(sign*(back-behind.dot(axis)) >= -0.001,
                    "camera {camera} pixel {i}: unobstructed ray from {p:?} exits at {exit:?} but hits {behind:?}");
                glass += 1;
                shared_pane += usize::from(sees_other(&sv[i]));
                shared_room += usize::from(sees_other(&tv[i]));
            } else {
                assert_eq!(sp[i], tp[i]);
                assert_eq!(sd[i], td[i]);
                assert_eq!(sn[i], tn[i]);
                assert_eq!(ss[i], ts[i]);
                fixed += 1;
                shared_frame += usize::from(sees_other(&sv[i]) && sees_other(&tv[i]));
            }
        }
        eprintln!("camera {camera}: {glass} pane pixels see beyond, {fixed} opaque joinery pixels unchanged; co-visible pane {shared_pane}, frame {shared_frame}, room behind {shared_room}");
        assert!(
            glass > 70 && fixed > 35 && shared_pane > 40 && shared_frame > 20 && shared_room > 25
        );
    }
}

fn save_gallery(surface: &Sample, through: &Sample) {
    let Some(path) = std::env::var_os("ZEROVERSE_OVERLIGHT_REPLAY_PNG") else {
        return;
    };
    let [w, h] = surface.views[0].calibration.as_ref().unwrap().image_size;
    let mut gallery = image::RgbImage::new(3 * w, 2 * h);
    for (row, (s, t)) in surface.views.iter().zip(&through.views).enumerate() {
        for (col, attachment) in [&s.color, &s.semantic, &t.semantic].into_iter().enumerate() {
            for (i, p) in bytemuck::cast_slice::<u8, [f32; 4]>(attachment)
                .iter()
                .enumerate()
            {
                let rgb = std::array::from_fn(|k| {
                    (crate::render::color::linear_to_srgb(p[k]).clamp(0., 1.) * 255.).round() as u8
                });
                gallery.put_pixel(
                    col as u32 * w + i as u32 % w,
                    row as u32 * h + i as u32 / w,
                    image::Rgb(rgb),
                );
            }
        }
    }
    gallery.save(path).unwrap();
}
