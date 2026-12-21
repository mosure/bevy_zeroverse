use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::procedural_indoor::{
        layout::IndoorLayout,
        motion::capture_tests::{
            aim, camera_config, capture, load, save_color_gallery, visible_labeled_depth_errors,
            SAMPLER,
        },
    },
};

#[test]
#[ignore = "native calibrated RGB, depth and semantic capture of closed overlay doors"]
fn closed_sliders_show_the_leading_cup_and_the_panel_depth() {
    let _session = SAMPLER.lock().unwrap();
    for (seed, mechanism, gallery) in [
        (7200140, DoorMechanism::Sliding, "ZV_SLIDE_PNG"),
        (7200053, DoorMechanism::Telescoping, "ZV_TELESCOPE_PNG"),
    ] {
        let mut cfg = camera_config(seed, IndoorLayout::Mixed);
        cfg.ssaa_factor = 1;
        let modes = cfg.render_modes.clone();
        let (mut app, scene) = load(cfg);
        let door = scene.entry_door.as_ref().unwrap();
        assert_eq!(door.program.mechanism, mechanism);
        assert_eq!(door.program.opening, 0.);
        assert_eq!(door.program.panel, DoorPanel::Recessed);
        let leaves = door.leaves();
        let hand = door.program.handedness;
        let i = if hand < 0. { leaves.len() - 1 } else { 0 };
        let leaf = leaves[i];
        let fit = Fit::new(door, leaf, i, &Joinery::sample(&door.program));
        let cup = leaf
            .transform
            .transform_point(fit.mount.extend(-leaf.size.z * 0.5));
        let shots = [
            (
                door.center + Vec3::new(0.26 * hand, 1.25, -1.82),
                door.center + Vec3::Y * 1.08,
            ),
            (cup + Vec3::new(0.029 * hand, 0.016, -0.57), cup),
        ];
        aim(&mut app, &shots, 49.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let mut mesh = Assembly::default();
        door.build(&mut mesh, true);
        for (index, label, prefix, stride, minimum) in [
            (0, SemanticLabel::Door, "door#", 5, 500),
            (1, SemanticLabel::DoorHardware, "door_hardware#", 2, 100),
        ] {
            let triangles: Vec<_> = mesh
                .parts
                .iter()
                .filter(|((_, name), _)| name.starts_with(prefix))
                .flat_map(|(_, g)| {
                    g.indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|tri| tri.map(|k| Vec3::from_array(g.positions[k as usize])))
                })
                .collect();
            let errors = visible_labeled_depth_errors(
                &sample.views[index],
                &triangles,
                label.color().to_linear().to_f32_array(),
                &[],
                stride,
            );
            assert!(
                errors.len() >= minimum,
                "{seed} {label:?}: {} samples",
                errors.len()
            );
            let p99 = errors[errors.len() * 99 / 100];
            eprintln!("room {seed} {label:?}: n={} p99={p99} m", errors.len());
            assert!(p99 < 0.001);
        }
    }
}
