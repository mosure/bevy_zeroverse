use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished-room RGB, depth and semantic captures"]
fn calibrated_calls_render_the_installed_head_and_pickup_surfaces() {
    let _guard = SAMPLER.lock().unwrap();
    for (layout, mic, preferred_mount, output) in [
        (
            IndoorLayout::Conference,
            ObjectKind::TableMicrophoneArray,
            DISPLAY_TOP,
            "ZEROVERSE_TABLE_AV_GALLERY",
        ),
        (
            IndoorLayout::LectureHall,
            ObjectKind::CeilingMicrophoneArray,
            WALL,
            "ZEROVERSE_CEILING_AV_GALLERY",
        ),
    ] {
        let seed = (7200..7520)
            .find(|&seed| {
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).is_ok_and(|room| {
                    room.objects.iter().any(|o| o.kind == mic)
                        && room.objects.iter().any(|o| {
                            o.kind == ObjectKind::ConferenceCamera
                                && o.variant == preferred_mount
                                && (preferred_mount != WALL || Head::fit(o).form == HeadForm::Fork)
                        })
                })
            })
            .unwrap();
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app,room)=load(BevyZeroverseConfig{
            scene_type:ZeroverseSceneType::ProceduralIndoor,indoor_layout:layout,indoor_seed:Some(seed),indoor_density:0.65,indoor_human_density:0.,
            indoor_camera:Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance:Some(r#"{"sensor":{"probability":0}}"#.into()),num_cameras:2,width:448.,height:288.,
            playback_steps:1, render_modes:modes.clone(),z_depth:true,depth_format:DepthFormat::Linear,
            initialize_scene:false,rotation_augmentation:false,headless:true,editor:false,gizmos:false,keybinds:false,image_copiers:true,..default()
        });
        let hardware = [ObjectKind::ConferenceCamera, mic]
            .map(|kind| room.objects.iter().find(|o| o.kind == kind).unwrap());
        let shots = hardware.map(|o| {
            let tf = o.transform();
            let (center, direction) = match o.kind {
                ObjectKind::ConferenceCamera => (
                    Vec3::Y * (o.size.y * 0.44),
                    Head::fit(o).forward() + Vec3::new(0.45, 0.23, 0.),
                ),
                ObjectKind::CeilingMicrophoneArray => {
                    (Vec3::Y * (o.size.y * 0.35), Vec3::new(0.29, -0.88, 0.52))
                }
                _ => (Vec3::Y * (o.size.y * 0.49), Vec3::new(0.27, 0.69, 0.86)),
            };
            let target = tf.transform_point(center);
            (
                target + tf.rotation * direction.normalize() * o.size.max_element() * 2.15,
                target,
            )
        });
        aim(&mut app, &shots, 55.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], output);
        for (o, view) in hardware.into_iter().zip(&sample.views) {
            let tf = o.transform();
            let geometry = build_object(o);
            let triangles = geometry
                .parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(|t| {
                        t.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
                    })
                })
                .collect::<Vec<_>>();
            let label = SemanticLabel::from_label(o.kind.class_name())
                .unwrap()
                .color()
                .to_linear()
                .to_f32_array();
            let errors = labeled_depth_errors(view, &triangles, label);
            assert!(
                errors.len() > 32,
                "seed {seed} {:?} only {} matching rays",
                o.kind,
                errors.len()
            );
            let p99 = errors[errors.len() * 99 / 100];
            assert!(p99 < 0.004, "seed {seed} {:?}, p99 {p99}", o.kind);
            eprintln!(
                "seed {seed} {layout:?} {:?} calibrated rays {} p99 depth error {:.3} mm",
                o.kind,
                errors.len(),
                p99 * 1000.
            );
        }
    }
}
