use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            plants::tests::optical::{installed, verify},
        },
        ZeroverseSceneType,
    },
};

const SEED: u64 = 450166;

fn supported_plants(scene: &IndoorManifest) -> [&IndoorObject; 2] {
    [
        installed(scene, 10, Some(ObjectKind::CoffeeTable)),
        installed(scene, 2, Some(ObjectKind::Cabinet)),
    ]
}

#[test]
fn upright_closeups_cover_table_and_cabinet_plantings() {
    let scene =
        IndoorManifest::generate_with_humans(SEED, IndoorLayout::Mixed, 0.65, 0, 0.2).unwrap();
    let [bamboo, sword] = supported_plants(&scene);
    assert_ne!(bamboo.support, sword.support);
}

#[test]
#[ignore = "native RGB, semantics and depth for two supported plants"]
fn tabletop_bamboo_and_swords_match_the_captured_plant_surfaces() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(SEED),
        indoor_density: 0.65,
        indoor_human_density: 0.2,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 4,
        width: 440.,
        height: 448.,
        ssaa_factor: 1,
        render_modes: modes.clone(),
        playback_steps: 1,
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
    });
    let plants = supported_plants(&scene);
    let shots: [_; 4] = std::array::from_fn(|i| {
        let o = plants[i / 2];
        let target = o.position + Vec3::Y * o.size.y * 0.54;
        let (x, y) = if i % 2 == 0 {
            (-0.56, 0.27)
        } else {
            (0.29, 0.54)
        };
        let offset = Vec3::new(x, y, -1.).normalize();
        (target + offset * o.size.y * 1.42, target)
    });
    aim(&mut app, &shots, 46.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, shots.len(), &[0], "ZV_UPRIGHT");
    for (i, o) in plants.into_iter().enumerate() {
        verify(&scene, o, &sample.views[2 * i..2 * i + 2], 0.001);
    }
}
