use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "headless RGB, semantic, normal and metric depth at a furnished entrance"]
fn entrance_mat_and_surrounding_floor_agree_with_calibrated_captures() {
    let _guard = SAMPLER.lock().unwrap();
    let choice = std::env::var("ENTRY_MAT_FACING")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let stock = Stock::ALL[choice];
    let layout = [
        IndoorLayout::Reception,
        IndoorLayout::ClothingStore,
        IndoorLayout::GroceryStore,
    ][choice];
    let seed = (0..64)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, layout, 0.65, 0, 0.)
                .unwrap()
                .objects
                .iter()
                .any(|o| Stock::of(o) == Some(stock))
        })
        .unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Normal,
        RenderMode::Depth,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        rotation_augmentation: false,
        width: 432.,
        height: 320.,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let mat = scene
        .objects
        .iter()
        .find(|o| Stock::of(o) == Some(stock))
        .unwrap();
    let top = mat.position + Vec3::Y * mat.size.y;
    // The near camera stays over the admitted mat, independent of nearby furniture.
    let near = top
        + Vec3::new(
            0.12 * mat.size.x,
            1.08 * mat.size.x.max(mat.size.z),
            -0.18 * mat.size.z,
        );
    let far = if layout == IndoorLayout::ClothingStore {
        top + Vec3::new(0.28, 1.58, -0.50 - mat.size.z * 0.32)
    } else {
        top + Vec3::new(-0.40, 1.45, -1.60 - mat.size.z * 0.4)
    };
    let entry = scene.entry_door.as_ref().unwrap().center;
    aim(
        &mut app,
        &[(far, top.lerp(entry, 0.35) + Vec3::Y * 0.28), (near, top)],
        63.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ENTRY_MAT_VIEWS");
    let view = &sample.views[1];
    let camera = view.calibration.as_ref().unwrap();
    let [w, h] = camera.image_size;
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let viewing = world.inverse();
    let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
    let normal = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
    let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let mat_class = SemanticLabel::Floormat.color().to_linear().to_f32_array();
    let floor = SemanticLabel::Floor.color().to_linear().to_f32_array();
    let up = viewing.transform_vector3(Vec3::Y).normalize();
    let mut hits = 0;
    eprintln!(
        "entry fixture seed={seed} kind={layout:?} top={top:?} size={:?} entry={entry:?}",
        mat.size
    );
    let mut floor_hits = 0;
    let mut worst = 0f32;
    for (x, z) in [
        (0_f32, 0_f32),
        (-0.25, 0.25),
        (0.25, -0.25),
        (-0.56, 0.),
        (0.56, 0.),
        (0., -0.58),
    ] {
        let inside = x.abs() < 0.5 && z.abs() < 0.5;
        let target = mat.transform().transform_point(Vec3::new(
            x * mat.size.x,
            if inside { mat.size.y } else { 0. },
            z * mat.size.z,
        ));
        let Some(pixel) = camera.project(viewing.transform_point3(target).to_array()) else {
            continue;
        };
        if !camera.in_image(pixel) {
            continue;
        }
        let [x, y] = pixel.map(|q| q.floor() as usize);
        let i = y * w as usize + x;
        if inside {
            assert_eq!(sem[i], mat_class);
            hits += 1;
        } else {
            if sem[i] != floor {
                continue;
            }
            floor_hits += 1;
        }
        let reconstructed = world.transform_point3(Vec3::from_array(
            camera
                .unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                .unwrap(),
        ));
        worst = worst.max((reconstructed.y - target.y).abs());
        let n = Vec3::from_slice(&normal[i]) * 2. - Vec3::ONE;
        assert!(n.dot(up) > 0.998 && rgb[i][..3].iter().all(|v| v.is_finite()));
    }
    let count = sem.iter().filter(|&&p| p == mat_class).count();
    eprintln!("{layout:?} seed {seed} {stock:?} size={} mat pixels={count}/{} floor probes={floor_hits} worst height error={worst:.7}m", mat.size,w*h);
    assert_eq!(hits, 3);
    assert!(floor_hits >= 1 && worst < 0.00075 && count > 2000);
}
