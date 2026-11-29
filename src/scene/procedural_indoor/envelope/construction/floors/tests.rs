use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::IndoorLayout};

#[test]
fn recessed_stair_and_solid_returns_agree_with_floor_rays_and_materials() {
    // Exercise an actual narrow flight, including the partial junction where
    // one side of a wide landing meets both a tread and the upper floor.
    let mut room = (30020..30090)
        .map(|seed| {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap()
        })
        .find(|room| {
            let e = room.envelope.as_ref().unwrap();
            let Some(s) = &e.step_installation else {
                return false;
            };
            let bay = &e.floor_patches[0];
            let edge = s.walk_edges.last().unwrap();
            let across = 1 - s.run_axis.index();
            bay.height < 0.
                && bay.max[across] - bay.min[across] > edge.span_m.y - edge.span_m.x + 0.40
        })
        .expect("recess with a narrow stair");
    let e = room.envelope.as_mut().unwrap();
    let s = e.step_installation.as_mut().unwrap();
    s.riser_surface = Surface::Wood;
    s.retaining_surface = Some(Surface::Concrete);
    s.nosing = StepNosing::MetalWithInsert;
    let k = s.run_axis.index();
    let edge = *s.walk_edges.last().unwrap();
    let e = room.envelope.as_ref().unwrap();
    let bay = &e.floor_patches[0];
    let mut assembly = Assembly::default();
    build(&mut assembly, e, &room);
    let faces: Vec<_> = assembly
        .parts
        .iter()
        .flat_map(|((surface, label), part)| {
            part.indices.as_chunks::<3>().0.iter().map(|v| {
                (
                    v.map(|i| Vec3::from_array(part.positions[i as usize])),
                    *surface,
                    label.as_str(),
                )
            })
        })
        .collect();
    let hit = |origin, ray| {
        let (distance, material, mesh_class) = faces
            .iter()
            .filter_map(|(v, m, label)| Some((ray_triangle(origin, ray, *v)?, *m, *label)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let (oracle, class) = e
            .ray_hit(room.room_size, room.door_x, 1., 2., origin, ray)
            .unwrap();
        assert_eq!(class, "floor");
        assert_eq!(mesh_class, class);
        assert!((distance - oracle).abs() < 5e-5);
        (distance, material)
    };
    let mut uphill = Vec2::ZERO;
    uphill[k] = (edge.coordinate_m - (bay.min[k] + bay.max[k]) * 0.5).signum();
    let shoulder = if edge.span_m.x - bay.min[1 - k] > 0.30 {
        (edge.span_m.x + bay.min[1 - k]) * 0.5
    } else {
        (edge.span_m.y + bay.max[1 - k]) * 0.5
    };
    let middle = edge.span_m.x.lerp(edge.span_m.y, 0.43);
    for (across, face) in [(shoulder, Surface::Concrete), (middle, Surface::Wood)] {
        let mut at = Vec2::ZERO;
        at[1 - k] = across;
        at[k] = edge.coordinate_m;
        // Lower side looks at the actual vertical face below the edge trim.
        let origin = (at - uphill * 0.13).extend(bay.height + 0.035).xzy();
        assert_eq!(hit(origin, uphill.extend(0.).xzy()).1, face);
        for point in [-0.12, 0.018, 0.13, 0.46, 0.83].map(|run| at + uphill * run) {
            let origin = point.extend(1.8).xzy();
            let (d, _) = hit(origin, Vec3::NEG_Y);
            assert!((origin.y - d - e.floor_height(point)).abs() < 5e-5);
        }
        let above = at + uphill * 0.13;
        assert_eq!(e.floor_height(above) == 0., across == shoulder);
        // A low optical path can pass above the tread, but cannot enter the
        // solid return at the same elevation. Furniture cannot bridge either lip.
        let eye = (at - uphill * 0.21).extend(-0.05).xzy();
        assert_eq!(
            e.segment_clear(room.room_size, eye, above.extend(eye.y).xzy(), 0.03),
            across == middle
        );
        let pad = Vec2::splat(0.08);
        assert!(!e.support_clear(
            (at - pad).extend(bay.height).xzy(),
            (at + pad).extend(0.7).xzy()
        ));
    }
}

#[test]
fn exterior_apron_leaves_the_sunken_landing_and_flight_open() {
    // Measured outline from workshop 75153. The former apron extruded a
    // diagonal between the far-right wall and the notch through this flight.
    let footprint = [
        [-3.4389687, -2.8461258],
        [3.3975334, -2.8461258],
        [3.5502717, 2.8461258],
        [-3.5502717, 2.8461258],
        [-3.5315988, 1.8911521],
        [-2.8979707, 1.6437134],
        [-2.851679, -0.72373456],
        [-3.4751499, -0.995754],
    ]
    .map(Vec2::from_array);
    let half = Vec2::new(3.5502717, 2.8461258) + Vec2::splat(0.25);
    let mut g = Geometry::default();
    exterior_apron(&mut g, &footprint, half);

    let mut areas = [0.; 3]; // top, underside, vertical returns
    for ids in g.indices.as_chunks::<3>().0 {
        let v = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
        // Clip the projected triangle, including edge-on faces. An area-only
        // check misses a vertical sheet several metres long.
        assert!(
            polygon::clip_box(
                &v.map(|p| p.xz()),
                Vec2::new(-1.32, -1.87),
                Vec2::new(2.47, 0.24),
            )
            .is_empty(),
            "exterior face inside the floor cutout: {v:?}"
        );
        let cross = (v[1] - v[0]).cross(v[2] - v[0]);
        let side = if cross.y > 0. {
            0
        } else if cross.y < 0. {
            1
        } else {
            2
        };
        areas[side] += f64::from(cross.length()) * 0.5;
    }
    let cap = f64::from(4. * half.x * half.y - polygon::area(&footprint));
    let perimeter = polygon::edges(&footprint)
        .map(|(a, b)| a.distance(b))
        .sum::<f32>();
    let sides = 0.16 * f64::from(perimeter + 4. * half.element_sum());
    for (built, expected) in areas.into_iter().zip([cap, cap, sides]) {
        assert!((built - expected).abs() < 1e-5, "{built} != {expected}");
    }
}
