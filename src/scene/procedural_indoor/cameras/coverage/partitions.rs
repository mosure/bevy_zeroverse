//! First-surface proxies for interior glazed or corridor frontages. Navigation keeps
//! its conservative installation volumes. An oblique view of an open leaf sees
//! the actual opening, and a glazed band contributes the window class.
use super::{Collider, ColliderShape, IndoorManifest};
use bevy::prelude::*;

pub(super) fn append(scene: &IndoorManifest, colliders: &mut Vec<Collider>) {
    let program = scene.program.as_ref().unwrap();
    let h = scene.room_size.y;
    let fitted = scene.generator_version >= 528;
    for w in &program.partitions {
        if fitted {
            w.optical_frontage(scene, |center, size, label, cut| {
                colliders.push(Collider {
                    shape: cut.map_or(ColliderShape::Box, ColliderShape::Partition),
                    center,
                    half: size * 0.5,
                    inverse: Quat::IDENTITY,
                    label,
                })
            });
            continue;
        }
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
        if (fitted && door.id != 0)
            || (scene.generator_version >= 433 && program.has_public_side_room())
            || door
                .id
                .checked_sub(1)
                .and_then(|i| program.partitions.get(i))
                .is_some_and(|w| w.door_overlight.is_some())
        {
            let tf = door.transform();
            for (center, size, section) in door.optical_lining(scene.generator_version) {
                colliders.push(Collider {
                    shape: section.map_or(ColliderShape::Box, ColliderShape::Section),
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
        // Suite sampling changed the hardware and swing of the old fixture.
        // Keep it for replay and exercise a tall slotted door from a new room.
        let historical =
            IndoorManifest::furnished_fixture(520, 441035, IndoorLayout::Hallway, 0.65, 0.)
                .unwrap();
        let current =
            IndoorManifest::generate_with_humans(441019, IndoorLayout::Hallway, 0.65, 0, 0.)
                .unwrap();
        check_closed_vent(historical, 5);
        check_closed_vent(current, 1);

        // Between the two furnished bays, a closed sliding leaf still
        // exposes the actual slots. Never treat the whole aperture as air.
        let bays =
            IndoorManifest::generate_with_humans(912306, IndoorLayout::Hallway, 0.65, 0, 0.25)
                .unwrap();
        check_closed_vent(bays, 3);
    }

    fn check_closed_vent(scene: IndoorManifest, id: usize) {
        use super::super::Coverage;
        use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::Assembly};

        let door = scene
            .door_installations()
            .into_iter()
            .find(|d| d.id == id)
            .unwrap();
        assert_eq!(door.program.opening, 0.);
        let leaf = door.leaves()[0];
        let mut assembly = Assembly::default();
        let fitted = scene.generator_version >= 528;
        door.build_for(&mut assembly, fitted, scene.generator_version);
        let triangles: Vec<_> = assembly
            .parts
            .iter()
            .flat_map(|((_, tag), g)| {
                let label = tag.split('#').next().unwrap();
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(move |tri| (label, tri.map(|i| Vec3::from(g.positions[i as usize]))))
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
                // See the top of an overlay leaf from behind its lining. Start outside
                // both the track and the frame even on the last rays.
                let from = at - direction * if fitted { 0.23 } else { 0.12 };
                let limit = if fitted { 0.33 } else { 0.22 };
                let mesh = triangles
                    .iter()
                    .filter_map(|&(label, tri)| {
                        ray_triangle(from, direction, tri).map(|d| (d, label))
                    })
                    .filter(|(t, _)| *t < limit)
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let first = current.closest_collider(from, direction, limit, false);
                if let Some((t, label)) = mesh {
                    let (index, hit) = first.unwrap();
                    let blocker = &current.colliders[index];
                    assert_eq!(
                        blocker.label, label,
                        "seed {} door {id} ray {i} side {side} hit {hit:?} vs {t:?} at {at:?}",
                        scene.seed
                    );
                    assert!(
                        (hit - t).abs() < 0.00015,
                        "seed {} door {id} {label} ray {i} side {side} hit {hit:?} vs {t:?} at {at:?}",
                        scene.seed
                    );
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
        eprintln!("seed {} door {id} camera BVH has {solids} blockers and {gaps} open slit rays previously blocked", scene.seed);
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
    fn installed_posts_rails_beads_and_panes_match_both_faces_of_the_mesh() {
        use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::Assembly};
        let mut walls = 0;
        let mut panes = 0;
        let mut bars = 0;
        for seed in 0..12 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.4, 0, 0.)
                    .unwrap();
            let program = scene.program.as_ref().unwrap();
            let h = scene.room_size.y;
            for w in &program.partitions {
                if w.glazing_height(h) < 0.25 {
                    continue;
                }
                let (wall, joints) =
                    w.fitted_to_junctions(&program.partitions, scene.generator_version);
                let mut a = Assembly::default();
                wall.build_with_finishes(h, &mut a, program.finishes.as_ref(), &joints, None);
                let n = if w.axis == 0 { Vec3::X } else { Vec3::Z };
                let mut shapes = Vec::new();
                w.optical_frontage(&scene, |center, size, label, cut| {
                    if label == "window" {
                        shapes.push(Collider {
                            center,
                            half: size * 0.5,
                            label,
                            shape: cut.map_or(ColliderShape::Box, ColliderShape::Partition),
                            inverse: Quat::IDENTITY,
                        });
                    }
                });
                for part in &shapes {
                    let thickness = 2. * part.half.dot(n);
                    if thickness > 0.02 {
                        bars += 1;
                    } else if (thickness - 0.010).abs() < 1e-6 {
                        panes += 1;
                    }
                    for ray in [n, -n] {
                        let eye = part.center - ray * 0.21;
                        let indexed = shapes
                            .iter()
                            .filter_map(|s| s.hit(eye, ray))
                            .min_by(f32::total_cmp)
                            .unwrap();
                        let mesh = a
                            .parts
                            .iter()
                            .filter(|((_, tag), _)| tag.split('#').next() == Some("window"))
                            .flat_map(|(_, g)| {
                                g.indices.as_chunks::<3>().0.iter().filter_map(move |tri| {
                                    ray_triangle(
                                        eye,
                                        ray,
                                        tri.map(|j| g.positions[j as usize].into()),
                                    )
                                })
                            })
                            .min_by(f32::total_cmp)
                            .unwrap();
                        assert!(
                            (indexed - mesh).abs() < 0.00002,
                            "seed {seed} {:?} {indexed} {mesh}",
                            part.center
                        );
                    }
                }
                walls += 1;
            }
        }
        assert!(walls >= 10 && bars >= 30 && panes >= 20);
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
                // The nominal midpoint can now be an installed post or crossbar.
                let pane = wall
                    .fitted_panes(&scene)
                    .into_iter()
                    .max_by(|a, b| a.width().total_cmp(&b.width()))
                    .unwrap()
                    .center();
                let direction = if wall.axis == 0 { Vec3::X } else { Vec3::Z };
                for (y, label, depth) in [
                    (wall.sill * 0.5, "wall", wall.thickness),
                    (pane.y, "window", 0.010),
                ] {
                    let o = wall.position(pane.x, y) + direction * n * 0.65;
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
