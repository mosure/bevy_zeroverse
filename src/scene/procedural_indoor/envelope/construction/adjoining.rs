//! Exterior wall faces, jamb returns and base mouldings beyond the shared partition.
use super::*;
use crate::scene::procedural_indoor::layout::AdjoiningPanels;
use architecture::{facade, trim::TrimProgram};

pub(super) fn perimeter(
    a: &mut Assembly,
    scene: &IndoorManifest,
    e: &EnvelopeProgram,
    outline: &[Vec2],
    mural: Option<Mural>,
) {
    let panels = AdjoiningPanels::sample(scene, outline);
    let elevation = scene.adjoining_elevation.as_ref();
    let windows = elevation.and_then(|p| p.windows.as_ref());
    let thickness = elevation.map_or(0.18, |_| e.wall_thickness());
    for (edge, (p, q)) in polygon::edges(outline).enumerate().skip(1) {
        let window = windows.filter(|w| w.edge == edge);
        let section = wall_section::WallSection::new(
            outline,
            edge,
            |v| e.ceiling_height(scene.room_size, v),
            |i| {
                if i == 0 {
                    SHARED_WALL_THICKNESS_M
                } else {
                    thickness
                }
            },
        );
        let label = if window.is_some() {
            "wall#exterior"
        } else {
            "wall"
        };
        let frame = polygon::wall_frame(p, q);
        let holes = window.map_or(&[][..], |w| w.facade.openings.as_slice());
        let mut joinery = Assembly::default();
        let mut finish_line = 0.;
        if let Some(board) = panels.and_then(|run| run.at(edge, outline)) {
            finish_line = board.installed_height(scene.ceiling_height(p), scene.ceiling_height(q));
            // Keep the cut stock in the same exterior batch as the window
            // it surrounds. All other stock can join the main room batches.
            let stock = if window.is_some() {
                &mut joinery
            } else {
                &mut *a
            };
            lining_mesh::build(stock, frame, &board, p.distance(q), finish_line, holes);
        }
        if let Some(m) = mural.filter(|m| m.edge == edge) {
            debug_assert!(window.is_none());
            let ink = format!("wall#finish{}", m.slot);
            section.build(holes, finish_line, |points, n, front| {
                if front {
                    paint_mural(a.part(Surface::Art, &ink), frame, &m, points, n);
                } else {
                    wall_face(a.part(Surface::Paint, label), points, n);
                }
            });
        } else {
            let plaster = a.part(Surface::Paint, label);
            section.build(holes, finish_line, |points, n, _| {
                wall_face(plaster, points, n)
            });
        }
        if let Some(w) = window {
            facade::glazing_at_version(&mut joinery, frame, &w.facade, scene.generator_version);
            for ((surface, label), g) in joinery.parts {
                a.append_part(surface, format!("{label}#exterior"), g);
            }
        }
    }
    if let Some(trim) = elevation
        .filter(|p| p.continue_skirting)
        .and_then(|_| TrimProgram::for_scene(scene))
    {
        if let Some(section) = &trim.base {
            skirting::build(a, outline, trim.joint_m, section, windows, scene.seed);
        }
    }
}

mod skirting;
#[cfg(test)]
mod tests;
