//! Native render check for the two parts of a parasol table. There is one
//! table instance below a fixed, independently labelled overhead structure.
use super::*;
use crate::scene::procedural_indoor::{
    motion::capture_tests::{labeled_depth_errors, object_depth_errors},
    objects::{tables::bistro, Assembly},
};

#[test]
#[ignore = "bistro table, occupied seats and canopy on the calibrated RGB and metric depth paths"]
fn courtyard_dining_under_a_parasol_in_both_views() {
    let _guard = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(2, IndoorLayout::Courtyard);
    cfg.indoor_human_density = 0.45;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let (table, shade) = bistro::installations(&room)
        .find(|(table, _)| {
            room.humans.iter().any(|h| {
                h.chair
                    .is_some_and(|seat| room.objects[seat].interaction_target == Some(table.id))
            })
        })
        .expect("occupied shaded cafe");
    let mut geometry = Assembly::default();
    shade.install(&mut geometry, table);
    let triangles = geometry
        .parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|k| Vec3::from_array(g.positions[k as usize])))
        })
        .collect::<Vec<_>>();
    let focus = table.position + Vec3::Y * 1.46;
    let eyes = [Vec3::new(-1.30, 1.69, 2.68), Vec3::new(1.18, 1.95, -2.58)];
    let places = eyes.map(|eye| (table.position + eye, focus));
    aim(&mut app, &places, 62.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    for (i, view) in sample.views.iter().enumerate() {
        let label = |l: SemanticLabel| l.color().to_linear().to_f32_array();
        let people = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic)
            .iter()
            .filter(|&&s| s == label(SemanticLabel::Person))
            .count();
        let canvas = labeled_depth_errors(view, &triangles, label(SemanticLabel::OtherStructure));
        let worktop = object_depth_errors(&room, table, view, &SemanticLabel::Table);
        eprintln!(
            "terrace view {i} person pixels {people}, {} on canopy, {} on table",
            canvas.len(),
            worktop.len()
        );
        assert!(people > 500);
        for (errors, min) in [(canvas, 100), (worktop, 24)] {
            assert!(errors.len() >= min);
            assert!(errors[errors.len() * 9 / 10] < 0.004);
        }
    }
    if let Some(file) = std::env::var_os("ZEROVERSE_CANVAS_GALLERY") {
        save_color_gallery_to(&sample, 2, &[0], std::path::Path::new(&file));
    }
}
