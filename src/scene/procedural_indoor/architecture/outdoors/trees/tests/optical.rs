use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{aim, capture, load, save_color_gallery_to, SAMPLER},
            plants::landscape::optical::{background_in_gaps, check_depth, triangles},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished RGB, plant labels and metric depth from four windows and garden plots"]
fn real_window_plant_pixels_follow_the_same_three_dimensional_crown() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let out = std::env::var_os("ZEROVERSE_TREE_AUDIT_DIR").map(std::path::PathBuf::from);
    let mut window_hits = 0;
    let mut upstairs = 0;
    for &(seed, form) in WINDOW_SITES {
        let (mut app, room) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor, indoor_layout: IndoorLayout::Mixed,
            indoor_seed: Some(seed), indoor_density: 0.65, indoor_human_density: 0.,
            indoor_camera: Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2, width: 384., height: 288., playback_steps: 1,
            render_modes: modes.clone(), annotation_glass: AnnotationGlass::Through,
            z_depth: true, depth_format: DepthFormat::Linear, initialize_scene: false,
            rotation_augmentation: false, headless: true, editor: false, gizmos: false,
            keybinds: false, image_copiers: true, ..default()
        });
        let district = District::sample(&room);
        let plan = ExteriorPlan::new(&room, &district);
        let (mut tree, w) = sites(&room, &plan.sites)
            .into_iter()
            .map(|index| &plan.sites[index])
            .filter(|p| p.kind == 1)
            .filter_map(|p| garden_stock(&room, p, true).1.map(|t| t.canopy))
            .filter(|t| t.habit == form)
            .find_map(|t| facing_window(&plan.windows, t.root.xz()).map(|w| (t, w)))
            .unwrap_or_else(|| panic!("no facing window for {form:?} at seed {seed}"));
        // The planting plan is in street coordinates. The through-window
        // camera and reconstructed plant depths use the occupied room datum.
        tree.root.y -= district.elevation.rise;
        upstairs += usize::from(district.elevation.storeys > 0);
        let n = w.normal.extend(0.).xzy();
        let t = w.normal.perp().extend(0.).xzy();
        let at = w.center.extend(w.sill + (w.head - w.sill) * 0.47).xzy();
        let target = tree.root + Vec3::Y * (tree.height * 0.53);
        // The real window can be screened by blinds or another building.
        // A control beside the same planting bed exercises the crown itself.
        let garden_side = (at - tree.root).xz().normalize().extend(0.).xzy();
        let garden_eye = tree.root
            + garden_side * (1.35 * tree.radius + 0.55)
            + Vec3::Y * (tree.height * 0.32).min(1.8);
        aim(
            &mut app,
            &[(at - n * 0.78 - t * 0.14, target), (garden_eye, target)],
            54.,
        );
        let sample = capture(&mut app, vec![], modes.clone());
        assert_eq!(sample.views.len(), 2);
        let triangles = triangles(tree);
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            save_color_gallery_to(&sample, 2, &[0], &dir.join(format!("room-{seed}.png")));
        }
        for (index, view) in sample.views.iter().enumerate() {
            let (pixels, checked, matched) = check_depth(view, tree, &triangles);
            let gaps = background_in_gaps(view, tree, &triangles);
            eprintln!("window tree {seed} {:?} h={:.2} camera {index}: crown pixels {pixels}, within 12 mm {matched}/{checked}, rays through gaps to background {gaps}",tree.habit,tree.height);
            if index == 0 {
                window_hits += usize::from(pixels >= 80);
            } else {
                assert!(pixels >= 80, "missing exterior tree at seed {seed}");
                assert!(
                    gaps >= 2,
                    "missing background behind crown gaps at seed {seed}"
                );
            }
            if checked >= 16 {
                assert!(
                    matched * 10 >= checked * 9,
                    "seed {seed}: {matched}/{checked}"
                );
            }
        }
    }
    assert!((1..WINDOW_SITES.len()).contains(&upstairs));
    assert!(
        window_hits >= 2,
        "only {window_hits} visible crowns through actual glazing"
    );
}
