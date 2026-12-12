//! First-surface proxies for interior glazed or corridor frontages. Navigation keeps
//! its conservative installation volumes. An oblique view of an open leaf sees
//! the actual opening, and a glazed band contributes the window class.
use super::{Collider, ColliderShape, IndoorManifest};
use bevy::prelude::*;

pub(super) fn append(scene: &IndoorManifest, colliders: &mut Vec<Collider>) {
    let program = scene.program.as_ref().unwrap();
    let h = scene.room_size.y;
    for w in &program.partitions {
        let normal = if w.axis == 0 { Vec3::X } else { Vec3::Z };
        let mut slab = |lo: f32, hi: f32, low: f32, high: f32, depth: f32, label| {
            if high <= low || hi <= lo {
                return;
            }
            let a = w.position(lo, low) - normal * (depth * 0.5);
            let b = w.position(hi, high) + normal * (depth * 0.5);
            colliders.push(Collider {
                shape: ColliderShape::Box,
                center: (a + b) * 0.5,
                half: (b - a) * 0.5,
                inverse: Quat::IDENTITY,
                label,
            });
        };
        let glass = w.glazing_height(h);
        let spans = if w.door_overlight.is_some() {
            w.spans_beside_jambs()
        } else {
            w.spans()
        };
        for (lo, hi) in spans {
            if glass > 0.01 {
                slab(lo, hi, 0., w.sill, w.thickness, "wall");
                slab(lo, hi, w.sill, w.sill + glass, 0.010, "window");
                slab(lo, hi, w.sill + glass, h, w.thickness, "wall");
            } else {
                slab(lo, hi, 0., h, w.thickness, "wall");
            }
        }
        let mut bounds = |a: Vec3, b: Vec3, label| {
            colliders.push(Collider {
                shape: ColliderShape::Box,
                center: (a + b) * 0.5,
                half: (b - a) * 0.5,
                inverse: Quat::IDENTITY,
                label,
            });
        };
        if let Some(light) = w.door_overlight {
            light.optical_parts(w, h, bounds);
        } else {
            for (a, b) in w.portal_obstacles(h) {
                bounds(a, b, "wall");
            }
        }
    }
    for door in scene.door_installations() {
        if (scene.generator_version >= 433 && program.has_public_side_room())
            || door
                .id
                .checked_sub(1)
                .and_then(|i| program.partitions.get(i))
                .is_some_and(|w| w.door_overlight.is_some())
        {
            let tf = door.transform();
            for (center, size, _) in door.frame_members() {
                colliders.push(Collider {
                    shape: ColliderShape::Box,
                    center: tf.transform_point(center),
                    half: size * 0.5,
                    inverse: tf.rotation.inverse(),
                    label: "door_frame",
                });
            }
        }
        door.optical_leaves(|leaf, bank, label| {
            colliders.push(Collider {
                shape: bank.map_or(ColliderShape::Box, ColliderShape::Louver),
                center: leaf.transform.translation,
                half: leaf.size * 0.5,
                inverse: leaf.transform.rotation.inverse(),
                label,
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{layout::IndoorLayout, program::hallway::front_normal};

    #[test]
    fn fitted_vent_passes_sight_rays_while_the_same_leaf_blocks_travel() {
        use super::super::Coverage;
        use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::Assembly};

        let scene =
            IndoorManifest::generate_with_humans(441035, IndoorLayout::Hallway, 0.65, 0, 0.)
                .unwrap();
        let id = 5;
        let door = scene
            .door_installations()
            .into_iter()
            .find(|d| d.id == id)
            .unwrap();
        assert_eq!(door.program.opening, 0.);
        let leaf = door.leaves()[0];
        let mut assembly = Assembly::default();
        door.build(&mut assembly, false);
        let triangles: Vec<_> = assembly
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|tri| tri.map(|i| Vec3::from(g.positions[i as usize])))
            })
            .collect();
        let mut old_scene = scene.clone();
        old_scene.program.as_mut().unwrap().partitions[id - 1]
            .door
            .as_mut()
            .unwrap()
            .louver_stock = None;
        let current = Coverage::new(&scene);
        let historic = Coverage::new(&old_scene);
        let obstacles = door.obstacles();
        let mut gaps = 0;
        let mut solids = 0;
        for side in [-1., 1.] {
            let direction = leaf.transform.rotation * Vec3::new(0.02, 0.13, side).normalize();
            for i in 1..300 {
                let at = leaf.transform.transform_point(Vec3::new(
                    0.021,
                    (i as f32 / 300. - 0.5) * leaf.size.y,
                    0.,
                ));
                let from = at - direction * 0.12;
                let limit = 0.22;
                let mesh = triangles
                    .iter()
                    .filter_map(|&tri| ray_triangle(from, direction, tri))
                    .filter(|&t| t < limit)
                    .min_by(f32::total_cmp);
                let first = current.closest_collider(from, direction, limit, false);
                if let Some(t) = mesh {
                    let (index, hit) = first.unwrap();
                    assert_eq!(current.colliders[index].label, "door");
                    assert!((hit - t).abs() < 0.00015);
                    solids += 1;
                } else {
                    assert!(first.is_none(), "unexpected blocker at {at:?}");
                    assert!(historic
                        .closest_collider(from, direction, limit, false)
                        .is_some());
                    assert!(obstacles
                        .iter()
                        .any(|(lo, hi)| at.cmpge(*lo).all() && at.cmple(*hi).all()));
                    gaps += 1;
                }
            }
        }
        assert!(gaps > 15 && solids > 350);
        eprintln!("installed door 441035 camera BVH: {solids} blockers, {gaps} open slit rays previously blocked");
    }

    #[test]
    fn suite_walls_and_shared_passages_agree_in_mesh_optics_navigation_and_topology() {
        use super::super::Coverage;
        use crate::scene::procedural_indoor::{
            envelope::ray_triangle,
            objects::Assembly,
            program::{Partition, PartitionAccess},
        };
        for (layout, access) in [
            (IndoorLayout::Hallway, PartitionAccess::Solid),
            (IndoorLayout::OpenOffice, PartitionAccess::OpenPassage),
        ] {
            let mut axes = [false; 2];
            for seed in 0..128 {
                let scene =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
                let program = scene.program.as_ref().unwrap();
                let Some((id, w)) = program
                    .partitions
                    .iter()
                    .enumerate()
                    .find(|(_, w)| w.access == access && !axes[w.axis])
                else {
                    continue;
                };
                let solid = access == PartitionAccess::Solid;
                let topology = scene.room_topology();
                assert_eq!(topology.solid_partitions.contains(&id), solid);
                assert_eq!(
                    topology.portals.iter().any(|p| p.partition == id
                        && p.access == access
                        && p.width_m == w.door_width),
                    !solid
                );
                assert!(scene.door_installations().iter().all(|d| d.id != id + 1));
                let saved = serde_json::to_value(w).unwrap();
                assert_eq!(
                    serde_json::from_value::<Partition>(saved).unwrap().access,
                    access
                );
                let mut mesh = Assembly::default();
                w.build(scene.room_size.y, &mut mesh);
                let coverage = Coverage::new(&scene);
                let obstacles = w.obstacles(scene.room_size.y);
                assert_eq!(obstacles.len(), if solid { 1 } else { 2 });
                let normal = if w.axis == 0 { Vec3::X } else { Vec3::Z };
                for t in [0.19, 0.51, 0.83] {
                    let span = if solid { w.end - w.start } else { w.door_width };
                    let center = w.position(w.door_center + (t - 0.5) * span, 1.45);
                    assert_eq!(
                        obstacles
                            .iter()
                            .any(|&(lo, hi)| center.cmpgt(lo).all() && center.cmplt(hi).all()),
                        solid
                    );
                    for side in [-1., 1.] {
                        let eye = center + normal * (0.30 * side);
                        let ray = -normal * side;
                        let drawn = mesh
                            .parts
                            .values()
                            .flat_map(|g| {
                                g.indices.as_chunks::<3>().0.iter().filter_map(|idx| {
                                    ray_triangle(
                                        eye,
                                        ray,
                                        idx.map(|i| Vec3::from_array(g.positions[i as usize])),
                                    )
                                })
                            })
                            .filter(|d| *d < 0.60)
                            .min_by(f32::total_cmp);
                        let indexed = coverage.closest_collider(eye, ray, 0.60, false);
                        assert_eq!(drawn.is_some(), solid, "{layout:?} seed {seed}");
                        assert_eq!(indexed.is_some(), solid, "{layout:?} seed {seed}");
                        if let (Some(d), Some((i, hit))) = (drawn, indexed) {
                            assert_eq!(coverage.colliders[i].label, "wall");
                            assert!((d - hit).abs() < 0.001);
                        }
                    }
                }
                axes[w.axis] = true;
                if axes == [true; 2] {
                    break;
                }
            }
            assert_eq!(axes, [true; 2], "{access:?} on both wall axes");
        }
    }

    #[test]
    fn indexed_overlights_hit_the_glass_and_the_recessed_frame_from_both_rooms() {
        use super::super::Coverage;
        for layout in [IndoorLayout::Hallway, IndoorLayout::Coworking] {
            let mut tested = 0;
            for seed in 94080..94208 {
                let scene =
                    IndoorManifest::generate_with_humans(seed, layout, 0.60, 0, 0.).unwrap();
                let Some(w) = scene
                    .program
                    .as_ref()
                    .unwrap()
                    .partitions
                    .iter()
                    .find(|w| w.door_overlight.is_some())
                else {
                    continue;
                };
                let cov = Coverage::new(&scene);
                let n = if w.axis == 0 { Vec3::X } else { Vec3::Z };
                w.door_overlight
                    .unwrap()
                    .optical_parts(w, scene.room_size.y, |lo, hi, label| {
                        if label == "wall" {
                            return;
                        }
                        let c = (lo + hi) * 0.5;
                        for sign in [-1., 1.] {
                            let eye = c + sign * n * 0.18;
                            let (idx, d) =
                                cov.closest_collider(eye, -sign * n, 0.22, false).unwrap();
                            assert_eq!(cov.colliders[idx].label, label, "{layout:?} {seed} {c:?}");
                            assert!((d - (0.18 - (hi - lo).dot(n) * 0.5)).abs() < 2e-5);
                        }
                    });
                tested += 1;
                if tested == 2 {
                    break;
                }
            }
            assert_eq!(tested, 2, "no fitted {layout:?} windows");
        }
    }

    #[test]
    fn hallway_optical_coverage_distinguishes_the_glass_band_from_its_opaque_sill() {
        let mut checks = 0;
        for seed in 0..12 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.4, 0, 0.)
                    .unwrap();
            let program = scene.program.as_ref().unwrap();
            let mut colliders = vec![];
            append(&scene, &mut colliders);
            for wall in &program.partitions {
                let Some(n) = front_normal(&program.zones[0], wall) else {
                    continue;
                };
                let height = wall.glazing_height(scene.room_size.y);
                if height < 0.25 {
                    continue;
                }
                let along = wall
                    .spans()
                    .into_iter()
                    .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
                    .unwrap();
                let direction = if wall.axis == 0 { Vec3::X } else { Vec3::Z };
                for (y, label, depth) in [
                    (wall.sill * 0.5, "wall", wall.thickness),
                    (wall.sill + height * 0.5, "window", 0.010),
                ] {
                    let o = wall.position((along.0 + along.1) * 0.5, y) + direction * n * 0.65;
                    let (dist, c) = colliders
                        .iter()
                        .filter_map(|c| c.hit(o, -n * direction).map(|t| (t, c)))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap();
                    assert_eq!(c.label, label, "seed {seed}");
                    assert!((dist - (0.65 - depth * 0.5)).abs() < 0.001);
                }
                checks += 1;
            }
        }
        assert!(checks >= 10);
    }
}
