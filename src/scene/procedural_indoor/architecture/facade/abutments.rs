//! Fit perimeter windows against the actual ends of interior walls.
use super::Facade;
use crate::scene::procedural_indoor::layout::IndoorManifest;
use bevy::prelude::Vec2;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;

impl Facade {
    // Wall-local X runs from a to b. At an oblique junction, the divider's
    // thickness projects onto a longer section of the facade. The projecting
    // sill must clear that divider on the room side of the glass as well.
    fn junctions(&self, a: Vec2, b: Vec2, scene: &IndoorManifest) -> Vec<Vec2> {
        // Shared facades are reconstructed from the archived recipe. Their
        // wall cuts must still match historical captures.
        let Some(program) = scene
            .program
            .as_ref()
            .filter(|_| scene.generator_version >= 407)
        else {
            return Vec::new();
        };
        if program.partitions.is_empty() || self.openings.is_empty() {
            return Vec::new();
        }
        let span = a.distance(b);
        let tangent = (b - a) / span;
        let mid = (a + b) * 0.5;
        let shoulder = 0.065
            + self.joinery.as_ref().map_or(self.frame_width, |j| {
                j.sill_extension_m.max(self.frame_width)
            });
        let mut joints = Vec::new();
        for p in &program.partitions {
            if p.axis > 1 {
                continue; // The manifest validator reports the invalid divider.
            }
            let angle = tangent[p.axis].abs();
            if angle < 1e-5 {
                continue;
            }
            let center = (p.coordinate - mid[p.axis]) / tangent[p.axis];
            let along = 1 - p.axis;
            let at = mid[along] + center * tangent[along];
            if at < p.start - 0.005 || at > p.end + 0.005 {
                continue;
            }
            let half = (0.5 * p.thickness + self.sill_projection * tangent[along].abs()) / angle
                + shoulder;
            let lo = (center - half).max(-0.5 * span);
            let hi = (center + half).min(0.5 * span);
            if lo < hi {
                joints.push(Vec2::new(lo, hi));
            }
        }
        joints.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        joints
    }

    pub(crate) fn fit_wall_junctions(&mut self, a: Vec2, b: Vec2, scene: &IndoorManifest) {
        let joints = self.junctions(a, b, scene);
        if joints.is_empty() {
            return;
        }
        // Each manufactured unit keeps its glazing, shade, and sash identity.
        // Fit the widest surviving bay, then divide it at the original mullion pitch.
        self.openings.retain_mut(|o| {
            let extent = Vec2::new(o.min.x, o.max.x);
            let bay = widest_clear_span(extent, &joints);
            if bay == extent {
                return true;
            }
            let width = bay.y - bay.x;
            if width < 0.40 {
                return false;
            }
            let columns = (o.columns as f32 * width / (extent.y - extent.x)).round();
            o.columns = columns.clamp(1.0, o.columns as f32) as u32;
            o.min.x = bay.x;
            o.max.x = bay.y;
            true
        });
    }

    pub(crate) fn validate_wall_junctions(
        &self,
        a: Vec2,
        b: Vec2,
        scene: &IndoorManifest,
    ) -> Result<(), String> {
        if self.junctions(a, b, scene).iter().any(|j| {
            self.openings
                .iter()
                .any(|o| o.min.x < j.y - 1e-4 && o.max.x > j.x + 1e-4)
        }) {
            return Err("perimeter window crosses an interior wall junction".into());
        }
        Ok(())
    }
}

fn widest_clear_span(extent: Vec2, sorted_joints: &[Vec2]) -> Vec2 {
    let mut start = extent.x;
    let mut best = Vec2::splat(start);
    for &joint in sorted_joints {
        if joint.x >= extent.y {
            break;
        }
        if joint.y <= start {
            continue;
        }
        if joint.x - start > best.y - best.x {
            best = Vec2::new(start, joint.x);
        }
        start = start.max(joint.y);
    }
    if extent.y - start > best.y - best.x {
        Vec2::new(start, extent.y)
    } else {
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::{
            facade::WindowOpening,
            interior_glazing::{partition_height, shared_facade},
        },
        layout::IndoorLayout,
    };
    use bevy::prelude::Vec3Swizzles;

    #[test]
    fn generated_dividers_terminate_on_solid_exterior_and_corridor_wall() {
        let mut inspected = [0; 2];
        for (layout, seed) in [
            (IndoorLayout::Reception, 23),
            (IndoorLayout::Hallway, 26),
            (IndoorLayout::PublicSuite, 26),
        ] {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            let envelope = room.envelope.as_ref().unwrap();
            let entry = shared_facade(&room, partition_height(&room));
            for (edge, &a) in envelope.footprint.iter().enumerate() {
                let b = envelope.footprint[(edge + 1) % envelope.footprint.len()];
                let shared = envelope.shared_edge(edge, room.room_size);
                let facade = if shared {
                    &entry
                } else if let Some(f) = envelope
                    .walls
                    .iter()
                    .find(|w| w.edge == edge)
                    .and_then(|w| w.facade.as_ref())
                {
                    f
                } else {
                    continue;
                };
                let direction = (b - a).normalize();
                for p in &room.program.as_ref().unwrap().partitions {
                    let incidence = direction[p.axis].abs();
                    if incidence < 0.001 {
                        continue;
                    }
                    for end in [p.start, p.end] {
                        let offset = p.position(end, 0.).xz() - (a + b) * 0.5;
                        let x = offset.dot(direction);
                        if offset.perp_dot(direction).abs() > 0.003 || x.abs() > a.distance(b) * 0.5
                        {
                            continue;
                        }
                        inspected[usize::from(shared)] += 1;
                        let half = p.thickness * 0.5 / incidence;
                        assert!(
                            facade
                                .openings
                                .iter()
                                .all(|o| o.max.x <= x - half || o.min.x >= x + half),
                            "{layout:?} seed {seed}, edge {edge}, divider ending at {x} m"
                        );
                    }
                }
            }
        }
        assert!(
            inspected.into_iter().all(|count| count >= 3),
            "{inspected:?}"
        );
    }

    #[test]
    fn overlapping_piers_leave_the_widest_contiguous_bay() {
        let extent = Vec2::new(-2., 2.);
        assert_eq!(widest_clear_span(extent, &[]), extent);
        assert_eq!(
            widest_clear_span(extent, &[Vec2::new(-3., 3.)]),
            Vec2::splat(-2.)
        );
        assert_eq!(
            widest_clear_span(
                extent,
                &[
                    Vec2::new(-3., -1.9),
                    Vec2::new(-1.1, 0.3),
                    Vec2::new(0., 0.7)
                ]
            ),
            Vec2::new(0.7, 2.)
        );
        assert_eq!(
            widest_clear_span(extent, &[Vec2::new(-8., -5.), Vec2::new(4., 9.)]),
            extent
        );
    }

    #[test]
    fn square_and_oblique_junctions_fit_real_thickness_and_preserve_unaffected_stock() {
        let mut scene =
            IndoorManifest::generate_with_humans(26, IndoorLayout::PublicSuite, 0.65, 0, 0.)
                .unwrap();
        let mut source = scene.exterior.as_ref().unwrap().facades[0].clone();
        let mut opening: WindowOpening = source.openings[0].clone();
        opening.min = Vec2::new(-3.2, 0.9);
        opening.max = Vec2::new(1., 2.3);
        opening.columns = 5;
        let mut other = opening.clone();
        other.min.x = 2.2;
        other.max.x = 3.8;
        other.columns = 2;
        let mut narrow = opening.clone();
        narrow.min.x = -0.25;
        narrow.max.x = 0.25;
        source.openings = vec![opening.clone(), other.clone(), narrow];
        let dividers = &mut scene.program.as_mut().unwrap().partitions;
        dividers.truncate(1);
        let p = &mut dividers[0];
        p.axis = 0;
        p.coordinate = 0.;
        p.start = -4.;
        p.end = 0.;
        p.thickness = 0.20;
        for tangent in [Vec2::X, Vec2::new(0.8, 0.6), Vec2::new(-0.6, 0.8)] {
            let (a, b) = (-5. * tangent, 5. * tangent);
            let mut fitted = source.clone();
            assert!(fitted.validate_wall_junctions(a, b, &scene).is_err());
            fitted.fit_wall_junctions(a, b, &scene);
            fitted.validate_wall_junctions(a, b, &scene).unwrap();
            assert_eq!(fitted.openings.len(), 2);
            let o = &fitted.openings[0];
            assert!(o.max.x < -0.10 / tangent.x.abs() && o.columns < 5);
            assert_eq!(
                (o.min, o.max.y, &o.glazing),
                (opening.min, opening.max.y, &opening.glazing)
            );
            assert_eq!(fitted.openings[1], other);
        }
        scene.generator_version = 406;
        let mut historical = source.clone();
        historical.fit_wall_junctions(-5. * Vec2::X, 5. * Vec2::X, &scene);
        assert_eq!(historical, source);
        scene.generator_version = crate::scene::procedural_indoor::layout::GENERATOR_VERSION;
        scene.program.as_mut().unwrap().partitions[0].end = -1.0;
        historical.fit_wall_junctions(-5. * Vec2::X, 5. * Vec2::X, &scene);
        assert_eq!(historical, source);
    }
}
