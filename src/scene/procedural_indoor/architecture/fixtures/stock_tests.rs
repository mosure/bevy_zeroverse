use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn fixture_families_can_cross_a_door_without_predicting_mount_size() {
    let mut shared = 0;
    let mut different = 0;
    let mut run_ratios = Vec::new();
    let mut families = [false; 6];
    for seed in 0..48 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.).unwrap();
        let zones = &room.program.as_ref().unwrap().zones;
        let base = parameters(&room).shape;
        for (i, z) in zones.iter().enumerate() {
            let batch = stock::Stock::for_zone(&room, Some(i));
            families[batch.program.shape as usize] = true;
            if zones.iter().any(|other| {
                (other.max - other.min).element_product() > (z.max - z.min).element_product()
            }) {
                if batch.program.shape == base {
                    shared += 1;
                } else {
                    different += 1;
                }
            }
            let mut low = f32::INFINITY;
            let mut high = 0_f32;
            for j in 0..32 {
                let v = z.min.lerp(z.max, (j as f32 + 0.5) / 32.);
                let at = Vec3::new(v.x, 0., v.y);
                let p = parameters_at(&room, at);
                let s = batch.fitted_size(&room, at);
                assert_eq!(p.shape, batch.program.shape);
                assert_eq!(p.trim, batch.program.trim);
                assert_eq!(s, batch.fitted_size(&room, at.with_y(2.8)));
                let scale = s.x / batch.nominal.x;
                assert!((0.32..2.08).contains(&scale));
                let length = s.x.max(s.z);
                low = low.min(length);
                high = high.max(length);
                if matches!(
                    p.shape,
                    FixtureShape::Ring | FixtureShape::Drum | FixtureShape::Downlight
                ) {
                    assert_eq!(s.x, s.z);
                }
            }
            run_ratios.push(high / low);
        }
    }
    assert!(families.into_iter().all(|seen| seen));
    assert!(shared > 10 && different > 10, "{shared} {different}");
    run_ratios.sort_by(f32::total_cmp);
    assert!(
        run_ratios[run_ratios.len() / 2] > 2.3,
        "same-product median {run_ratios:?}"
    );
    assert!(run_ratios.iter().any(|&r| r < 1.22) && run_ratios.iter().any(|&r| r > 3.2));
}

#[test]
fn aimed_downlights_cover_every_azimuth_while_passive_housings_stay_level() {
    let room =
        IndoorManifest::generate_with_humans(408, IndoorLayout::Conference, 0.65, 0, 0.).unwrap();
    let z = &room.program.as_ref().unwrap().zones[0];
    let mut aimed = [0; 4];
    let mut level = 0;
    for i in 0..256 {
        let xz = z.min.lerp(z.max, (i as f32 + 0.5) / 256.);
        let p = Vec3::new(xz.x, 2.5, xz.y);
        let aim = |s| super::super::fixture_layout::rotation_for(&room, p, s) * Vec3::NEG_Y;
        let axis = aim(FixtureShape::Downlight);
        if axis.y < -0.09_f32.cos() {
            level += 1;
        } else {
            aimed[(usize::from(axis.x > 0.) << 1) | usize::from(axis.z > 0.)] += 1;
        }
        for s in [
            FixtureShape::Tube,
            FixtureShape::Ring,
            FixtureShape::Louver,
            FixtureShape::Drum,
            FixtureShape::Panel,
        ] {
            assert!(aim(s).y <= -0.033_f32.cos());
        }
    }
    assert!(
        level > 48 && aimed.iter().all(|n| *n > 12),
        "{level} {aimed:?}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn installed_families_and_two_sizes_match_captured_depth_and_semantics() {
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
        scene::{
            procedural_indoor::motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            ZeroverseSceneType,
        },
    };
    let _session = SAMPLER.lock().unwrap();
    let pair = |room: &IndoorManifest| {
        let positions = super::super::fixture_positions(room);
        let lit: Vec<_> = super::super::powered_ceiling_fixtures(room, &positions)
            .map(|(id, p, _, _)| (id, p, parameters_at(room, p).shape))
            .collect();
        let width = |p| {
            let s = size(room, p);
            s.x.max(s.z)
        };
        for &first in &lit {
            let Some(&other) = lit.iter().find(|v| v.2 != first.2) else {
                continue;
            };
            let zone = stock::zone_at(room, first.1.xz());
            let first_width = width(first.1);
            for &second in &lit {
                let ratio = width(second.1) / first_width;
                if first.2 == second.2
                    && zone.is_some()
                    && zone == stock::zone_at(room, second.1.xz())
                    && (1.65..2.35).contains(&ratio)
                {
                    return Some([first, second, other]);
                }
            }
        }
        None
    };
    let seed = (4380000..4380032)
        .find(|seed| {
            IndoorManifest::generate_with_humans(*seed, IndoorLayout::Hallway, 0.65, 0, 0.)
                .is_ok_and(|s| pair(&s).is_some())
        })
        .expect("mixed installation in the hallway cohort");
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        rotation_augmentation: false,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        num_cameras: 3,
        playback_steps: 1,
        width: 320.,
        height: 320.,
        render_modes: modes.clone(),
        ..default()
    });
    let pair = pair(&room).unwrap();
    let widths = pair.map(|(_, p, _)| {
        let s = size(&room, p);
        s.x.max(s.z)
    });
    eprintln!("installed widths in metres: {widths:?}");
    let larger = size(&room, pair[1].1);
    let shots = pair.map(|(_, p, shape)| {
        let s = if shape == pair[0].2 {
            larger
        } else {
            size(&room, p)
        };
        let dist = (1.25 * s.x.max(s.z)).clamp(0.47, 2.4);
        (
            p + (direction(&room, p) + Vec3::new(0.30, 0., 0.24)).normalize() * dist,
            p,
        )
    });
    aim(&mut app, &shots, 62.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    save_color_gallery(&sample, 3, &[0], "ZV_FIXTURE_GALLERY");
    let label = SemanticLabel::Lamp.color().to_linear().to_f32_array();
    for ((id, p, shape), view) in pair.into_iter().zip(&sample.views) {
        let mut triangles = Vec::new();
        for part in geometry(&room, id, p).parts.values() {
            triangles.extend(
                part.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|i| Vec3::from_array(part.positions[i as usize]))),
            );
        }
        let errors = labeled_depth_errors(view, &triangles, label);
        assert!(
            errors.len() >= 20,
            "{seed} {id} {shape:?}: {} interior lamp pixels",
            errors.len()
        );
        let p95 = errors[errors.len() * 19 / 20];
        assert!(p95 < 0.015, "{seed} {id} {shape:?}: p95={p95} m");
        eprintln!(
            "fixture optical seed={seed} id={id} family={shape:?} matched={} p95_depth_m={p95}",
            errors.len()
        );
    }
}
