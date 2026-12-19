//! Projecting sills occupy room space even when the attachment itself
//! is wholly below the opening. Use the same board for glazing and props.
use super::*;
use crate::scene::procedural_indoor::{footprint::Footprint, layout::IndoorObject};

pub(super) struct Sill {
    pub surface: Surface,
    pub center: Vec3,
    pub size: Vec3,
}

impl Facade {
    pub(super) fn sill(&self, o: &WindowOpening) -> Option<Sill> {
        if o.min.y <= 0.25 || self.sill_projection <= 0. {
            return None;
        }
        let (surface, thickness, extension, y) =
            self.joinery
                .as_ref()
                .map_or((Surface::WoodEdge, 0.028, 0.015, o.min.y - 0.010), |j| {
                    (
                        j.sill_surface,
                        j.sill_thickness_m,
                        j.sill_extension_m,
                        o.min.y - 0.002 - j.sill_thickness_m * 0.5,
                    )
                });
        let inset = self.wall_thickness_m() - 0.006;
        Some(Sill {
            surface,
            center: Vec3::new(
                (o.min.x + o.max.x) * 0.5,
                y,
                (self.sill_projection - inset) * 0.5,
            ),
            size: Vec3::new(
                o.max.x - o.min.x + 2. * extension,
                thickness,
                inset + self.sill_projection,
            ),
        })
    }
}

/// Keep the clear part of a shelf usable, including the front of a deep
/// board below a shallow sill. Most items never reach the vertical band.
pub(crate) fn overlaps_sill(scene: &IndoorManifest, obj: &IndoorObject, margin: f32) -> bool {
    sill_limit(
        scene,
        obj,
        obj.position.y,
        obj.position.y + obj.size.y,
        margin,
    )
    .is_some()
}

pub(crate) fn sill_limit(
    scene: &IndoorManifest,
    obj: &IndoorObject,
    bottom: f32,
    top: f32,
    margin: f32,
) -> Option<f32> {
    let mut result: Option<f32> = None;
    let mut footprint = None;
    let mut visit = |f: &Facade, edge: Option<usize>| {
        if f.sill_projection <= 0. {
            return;
        }
        let mut frame = None;
        for o in &f.openings {
            let Some(board) = f.sill(o) else { continue };
            let underside = board.center.y - board.size.y * 0.5;
            if top + margin <= underside || bottom - margin >= board.center.y + board.size.y * 0.5 {
                continue;
            }
            let (wall, yaw) = *frame.get_or_insert_with(|| {
                let wall = match (&scene.envelope, edge) {
                    (Some(e), Some(edge)) => e.wall_transform(edge),
                    _ => f.side.transform(scene.room_size),
                };
                let normal = wall.rotation * Vec3::Z;
                (wall, normal.x.atan2(normal.z))
            });
            let sill = Footprint::oriented(
                wall.transform_point(board.center).xz(),
                board.size.xz(),
                yaw,
            );
            if sill.overlaps(
                *footprint.get_or_insert_with(|| Footprint::object(obj)),
                margin,
            ) {
                result = Some(result.map_or(underside, |height| height.min(underside)));
            }
        }
    };
    if let Some(e) = &scene.envelope {
        for wall in &e.walls {
            if let Some(f) = &wall.facade {
                visit(f, Some(wall.edge));
            }
        }
    } else if let Some(e) = &scene.exterior {
        for f in &e.facades {
            visit(f, None);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, ObjectKind},
        objects::audit,
    };

    #[test]
    fn board_checks_follow_the_wall_and_leave_useful_depth_in_front() {
        let mut room =
            IndoorManifest::generate_with_humans(5_020_345, IndoorLayout::Mixed, 0.65, 0, 0.45)
                .unwrap();
        let mut prop = audit::fixture(ObjectKind::Vase, 4);
        prop.size = Vec3::splat(0.10);
        let mut oblique = 0;
        let mut inspected = 0;
        let envelope = room.envelope.as_ref().unwrap();
        for wall in &envelope.walls {
            let Some(f) = &wall.facade else { continue };
            let tf = envelope.wall_transform(wall.edge);
            let normal = tf.rotation * Vec3::Z;
            prop.yaw = normal.x.atan2(normal.z);
            for o in &f.openings {
                let Some(board) = f.sill(o) else { continue };
                let under = board.center.y - 0.5 * board.size.y;
                let test = |z, y| tf.transform_point(Vec3::new(board.center.x, y, z));
                prop.position = test(f.sill_projection + 0.042, under - 0.07);
                assert!(overlaps_sill(&room, &prop, 0.));
                prop.position = test(f.sill_projection + 0.055, under - 0.07);
                assert!(!overlaps_sill(&room, &prop, 0.));
                assert!(overlaps_sill(&room, &prop, 0.01));
                prop.position = test(f.sill_projection, under - 0.12);
                assert!(!overlaps_sill(&room, &prop, 0.01));
                oblique += usize::from(normal.x.abs().min(normal.z.abs()) > 0.005);
                inspected += 1;
            }
        }
        assert!(inspected > 2 && oblique > 0);
        room.envelope = None;
        room.exterior = None;
        assert!(!overlaps_sill(&room, &prop, 0.));
    }
}
