use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB, semantics and depth for two supported plants"]
fn tabletop_bamboo_and_swords_match_the_captured_plant_surfaces() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(450130),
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
    let plants = [10, 2].map(|variant| {
        scene
            .objects
            .iter()
            .find(|o| {
                !o.neighbor
                    && o.kind == ObjectKind::Plant
                    && o.support.is_some()
                    && o.variant % SPECIES == variant
            })
            .unwrap()
    });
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
        let mesh = build_manifest_object(&scene, o);
        let tf = o.transform();
        let mut triangles = Vec::new();
        let mut leaves = Vec::new();
        for ((surface, _), g) in &mesh.parts {
            for ids in g.indices.as_chunks::<3>().0 {
                let tri =
                    ids.map(|j| tf.transform_point(Vec3::from_array(g.positions[j as usize])));
                triangles.push(tri);
                if foliage(*surface) {
                    leaves.push(tri);
                }
            }
        }
        let label = SemanticLabel::Plant.color().to_linear().to_f32_array();
        for view in &sample.views[2 * i..2 * i + 2] {
            // Stems can hide leaves and share their class. Test the nearest
            // surface of the whole plant and require visible foliage separately.
            let errors = labeled_depth_errors(view, &triangles, label);
            let visible = labeled_depth_errors(view, &leaves, label)
                .into_iter()
                .filter(|e| *e < 0.001)
                .count();
            assert!(
                errors.len() > 100 && visible > 50,
                "plant {} has {} interior samples and {visible} visible leaf hits",
                o.id,
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "plant {} samples {} visible {visible} p95 {p95:.8} m",
                o.id,
                errors.len()
            );
            assert!(p95 < 0.001);
        }
    }
}
