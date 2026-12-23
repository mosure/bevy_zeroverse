//! Matched window and unglazed exterior control. Classify ground by calibrated
//! metric depth so bright sky, trim and window reflections do not set the metric.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

fn opening(room: &IndoorManifest) -> Option<WindowView> {
    window_openings(room)
        .into_iter()
        .filter(|w| w.width > 0.85 && w.head - w.sill > 0.7 && w.sill < 2.2)
        .max_by(|a, b| (a.width * (a.head - a.sill)).total_cmp(&(b.width * (b.head - b.sill))))
}

#[test]
#[ignore = "furnished native RGB, semantic and metric depth through a window and outdoors"]
fn ground_in_daylight_through_windows() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    for (first, gallery) in [
        (491, "ZEROVERSE_GROUND_FIRST"),
        (618, "ZEROVERSE_GROUND_SECOND"),
        (803, "ZEROVERSE_GROUND_THIRD"),
    ] {
        let seed = (first..first + 30)
            .find(|&s| {
                IndoorManifest::generate_with_humans(s, IndoorLayout::Lounge, 0.65, 0, 0.)
                    .is_ok_and(|room| opening(&room).is_some())
            })
            .unwrap();
        let config = BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: IndoorLayout::Lounge,
            indoor_seed: Some(seed),
            indoor_density: 0.65,
            indoor_human_density: 0.,
            indoor_camera: Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2,
            width: 384.,
            height: 256.,
            playback_steps: 1,
            render_modes: modes.clone(),
            annotation_glass: AnnotationGlass::Through,
            z_depth: true,
            depth_format: DepthFormat::Linear,
            initialize_scene: false,
            rotation_augmentation: false,
            headless: true,
            editor: false,
            gizmos: false,
            keybinds: false,
            image_copiers: true,
            ..default()
        };
        let (mut app, room) = load(config);
        let district = District::sample(&room);
        let rise = district.elevation.rise;
        let w = opening(&room).unwrap();
        let phot = &room.domain().unwrap().photometry;
        eprintln!(
            "window photometry seed={seed} ev={} sun={} diffuse={} gamma={} cover={:?}",
            room.ev100(),
            phot.sun_lux,
            phot.diffuse_sky_lux(),
            room.daylight_highlight_gamma(Default::default()),
            Cover::site(seed, district.building_fraction)
        );
        let at = Vec3::new(w.center.x, w.sill + (w.head - w.sill) * 0.52, w.center.y);
        let normal = Vec3::new(w.normal.x, 0., w.normal.y);
        // Aim through the same clear point even if the room is upstairs.
        // The unglazed control stays at eye height over the street.
        let distance = 5.;
        let target = at + distance * normal - (1.45 + rise) * Vec3::Y;
        let inside = at + (0.86 / distance) * (at - target);
        let direct = at + 1.1 * normal - rise * Vec3::Y;
        aim(
            &mut app,
            &[
                (inside, target),
                (direct, direct + 5. * normal - 1.85 * Vec3::Y),
            ],
            63.,
        );
        let sample = capture(&mut app, vec![], modes.clone());
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let manual = (seed == 803).then(|| {
            app.world_mut()
                .resource_mut::<BevyZeroverseConfig>()
                .tonemapping = crate::render::color::RgbTonemapping::TonyMcMapface;
            capture(&mut app, vec![], modes.clone())
        });
        let floor = SemanticLabel::Floor.color().to_linear().to_f32_array();
        for (index, view) in sample.views.iter().enumerate() {
            let k = view.calibration.as_ref().unwrap();
            let width = k.image_size[0] as usize;
            let world = Mat4::from_cols_array_2d(&view.world_from_view);
            let depths = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
            let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
            let colors = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
            let control = manual.as_ref().map(|s| {
                let other = &s.views[index];
                assert_eq!(other.calibration, view.calibration);
                assert_eq!(other.world_from_view, view.world_from_view);
                assert!(other.depth == view.depth, "metric depth changed");
                assert!(other.semantic == view.semantic, "semantic IDs changed");
                bytemuck::cast_slice::<u8, [f32; 4]>(&other.color)
            });
            let mut low_errors = Vec::new();
            let mut manual_values = Vec::new();
            let mut values = Vec::new();
            for (i, d) in depths.iter().enumerate() {
                if d[0] <= 0. || labels[i] != floor {
                    continue;
                }
                let px = [(i % width) as f32 + 0.5, (i / width) as f32 + 0.5];
                let hit = world.transform_point3(Vec3::from_array(k.unproject(px, d[0]).unwrap()));
                if (-0.11..0.09).contains(&(hit.y + rise)) && (hit - at).dot(normal) > 0.65 {
                    let [r, g, b, _] = colors[i];
                    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    assert!(y.is_finite() && y >= 0.);
                    if let Some(control) = control {
                        let [r, g, b, _] = control[i];
                        manual_values.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
                        if r.max(g).max(b) < 0.12 && index == 1 {
                            low_errors.push((y - manual_values.last().unwrap()).abs());
                        }
                    }
                    values.push(y);
                }
            }
            values.sort_unstable_by(f32::total_cmp);
            if control.is_some() {
                assert!(values.len() > 500);
                manual_values.sort_unstable_by(f32::total_cmp);
                let i = values.len() * 9 / 10;
                assert!(
                    values[i] + 0.08 < manual_values[i],
                    "highlight control {} vs {}",
                    values[i],
                    manual_values[i]
                );
                if index == 1 {
                    low_errors.sort_unstable_by(f32::total_cmp);
                    assert!(low_errors.len() > 80);
                    let p90 = low_errors[low_errors.len() * 9 / 10];
                    eprintln!("shadow pixel errors n={} p90={p90:.6}", low_errors.len());
                    assert!(p90 < 0.006);
                }
            }
            eprintln!(
                "window ground seed={seed} camera={index} pixels={}",
                values.len()
            );
            if index == 1 {
                assert!(
                    values.len() > 500,
                    "expected visible unglazed exterior floor"
                );
            }
            if !values.is_empty() {
                eprintln!("window ground quantiles seed={seed} camera={index} p50={:.5} p90={:.5} bright={:.5}", values[values.len()/2],values[values.len()*9/10], values.iter().filter(|&&y|y>0.75).count() as f32/values.len() as f32);
            }
        }
    }
}
