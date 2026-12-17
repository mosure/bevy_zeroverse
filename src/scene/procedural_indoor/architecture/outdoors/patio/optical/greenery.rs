use super::*;
use crate::scene::procedural_indoor::plants::{
    bed::wall,
    landscape::optical::{wall_depth, wall_mesh},
};
#[test]
#[ignore = "PBR, depth and Plant ID for mounted plants in two calibrated views"]
fn living_gardens_have_matching_metric_depth_across_viewpoints() {
    let _guard = SAMPLER.lock().unwrap();
    let mut installations = std::collections::BTreeSet::new();
    for seed in [20, 114, 236, 308, 276] {
        let mut cfg = camera_config(seed, IndoorLayout::Courtyard);
        cfg.indoor_human_density = 0.45;
        let modes = cfg.render_modes.clone();
        let (mut app, room) = load(cfg);
        let (o, stock) = room
            .objects
            .iter()
            .find_map(|o| wall::stock(o).map(|c| (o, c)))
            .unwrap();
        let system = wall::Style::choose(o.seed, stock);
        installations.insert(system);
        let tf = o.transform();
        let center = o.position + Vec3::Y * (o.size.y * 0.47);
        let run = 0.71 * o.size.x.max(o.size.y * 1.18) + 0.19;
        let mesh = wall_mesh(o, room.generator_version);
        let eyes = [(0.19, 1.12, 1.45), (-0.72, 0.8, 1.73)].map(|(x, z, h)| {
            let eye = center + tf.rotation * Vec3::new(x * run, 0., z * run);
            (eye.with_y(h), center)
        });
        aim(&mut app, &eyes, 64.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        for (view, v) in sample.views.iter().enumerate() {
            let (pixels, n, hits) = wall_depth(v, o, &mesh);
            eprintln!("{seed} {system:?}, view {view}: {pixels} foliage pixels, {hits}/{n} match");
            assert!(pixels > 350 && n >= 32 && hits * 10 >= n * 9);
        }
    }
    assert_eq!(installations.len(), 5);
}
