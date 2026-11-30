use super::*;
use crate::scene::procedural_indoor::{
    layout::{
        functional::{Reservation, ReservationRole},
        IndoorLayout, IndoorManifest,
    },
    objects::{audit, build_object},
    validation,
};
use std::collections::BTreeSet;

#[test]
fn menu_stock_fits_the_floor_and_renders_one_insert_per_readable_face() {
    let mut documents = BTreeSet::new();
    for seed in 0..24 {
        let mut rng = stream(seed, 40);
        for i in 0..9 {
            let menu = MenuStand::from_slot(FIRST_SLOT + i).unwrap();
            let mut o = audit::fixture(ObjectKind::InformationStand, seed);
            o.size = menu.dimensions(&mut rng);
            menu.identify(&mut o);
            assert_eq!(MenuStand::for_object(&o, VERSION), Some(menu));
            assert!(MenuStand::for_object(&o, VERSION - 1).is_none());
            assert!(super::super::floor_guide::FloorGuide::for_object(&o, VERSION).is_none());
            assert_eq!(menu.slot(), FIRST_SLOT + i);
            let mesh = build_object(&o);
            let label = format!("information_stand#finish{}#uv_local", menu.slot());
            let print = &mesh.parts[&(Surface::PrintedPaper, label)];
            let folding = menu.form == MenuForm::FoldingChalkboard;
            assert_eq!(print.positions.len(), if folding { 8 } else { 4 });
            assert!(mesh.parts.len() <= 3);
            for face in print.positions.as_chunks::<4>().0 {
                let [a, b, c, d] = face.map(Vec3::from_array);
                assert!(((b - a).length() / (d - a).length() - menu.aspect()).abs() < 0.0001);
                let n = (b - a).cross(c - a).normalize();
                assert!(n.y > 0. && n.z.abs() > 0.85);
            }
            if folding {
                assert!(print.normals[0][2] * print.normals[4][2] < -0.6);
            }
            let mut floor = f32::INFINITY;
            for g in mesh.parts.values() {
                for &[x, y, z] in &g.positions {
                    assert!(
                        x.abs() <= o.size.x * 0.5 + 0.001
                            && z.abs() <= o.size.z * 0.5 + 0.001
                            && y >= -0.0001
                            && y <= o.size.y + 0.0001,
                        "seed {seed} {menu:?} ({x},{y},{z}) outside {:?}",
                        o.size
                    );
                    floor = floor.min(y);
                }
            }
            assert!(floor.abs() < 0.0001);
            let d = menu.document(seed);
            assert!(d
                .sections
                .iter()
                .all(|(_, items)| (2..=3).contains(&items.len())
                    && items
                        .iter()
                        .all(|v| v.price_cents > 0 && v.price_cents % 25 == 0)));
            documents.insert(serde_json::to_string(&d).unwrap());
        }
    }
    assert_eq!(documents.len(), 24 * 3);
}

#[test]
fn menus_belong_to_their_service_and_are_readable_from_an_unobstructed_customer_aisle() {
    let mut total = [0; 3];
    let mut forms = [0; 3];
    let mut positions = BTreeSet::new();
    let mut verified = 0;
    for (i, layout) in [
        IndoorLayout::Cafe,
        IndoorLayout::Cafeteria,
        IndoorLayout::Restaurant,
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 0..48 {
            let people = if seed % 3 == 0 { 0.5 } else { 0. };
            let density = [0.35, 0.65, 0.95][seed as usize % 3];
            let room =
                IndoorManifest::generate_with_humans(seed, layout, density, 3, people).unwrap();
            validation::validate_layout(&room).unwrap();
            assert!(room.accepts_camera_visibility());
            let menus: Vec<_> = room
                .objects
                .iter()
                .filter(|o| MenuStand::tagged(o))
                .collect();
            assert!(menus.len() <= 1);
            let Some(&o) = menus.first() else { continue };
            let menu = MenuStand::for_object(o, room.generator_version).unwrap();
            assert_eq!(Some(menu.service), MenuService::for_activity(layout));
            assert!(room.valid_service_menu(o));
            assert!(room.placement_clear(o, 0.));
            assert!((o.position.y - room.floor_height(o.position.xz())).abs() < 0.003);
            let (lo, hi) = o.bounds();
            assert!(room
                .functional_programs()
                .iter()
                .flat_map(|p| &p.reservations)
                .all(|r| !r.overlaps(lo, hi)));
            forms[menu.form as usize] += 1;
            total[i] += 1;
            positions.insert((o.yaw * 100.).round() as i32);
            if total[i] <= 3 {
                validation::validate_geometry(&room).unwrap();
                let archived: IndoorObject =
                    serde_json::from_slice(&serde_json::to_vec(o).unwrap()).unwrap();
                assert!(room.valid_service_menu(&archived));
                let replay =
                    IndoorManifest::generate_with_humans(seed, layout, density, 3, people).unwrap();
                assert_eq!(replay.objects, room.objects);
                let mut broken = room.clone();
                broken.objects[o.id].interaction_target = None;
                assert!(validation::validate_layout(&broken).is_err());
                let reader = o
                    .transform()
                    .transform_point(Vec3::Z * (0.5 * o.size.z + 0.64))
                    .xz();
                broken.assembly_diagnostics.programs[0]
                    .reservations
                    .push(Reservation {
                        role: ReservationRole::StaffAccess,
                        min: reader - Vec2::splat(0.12),
                        max: reader + Vec2::splat(0.12),
                    });
                assert!(!broken.valid_service_menu(o));
                let mut wrong = o.clone();
                wrong.yaw += PI;
                assert!(!room.valid_service_menu(&wrong));
                verified += 1;
            }
        }
    }
    eprintln!("144 three-camera dining rooms; menus by cafe/cafeteria/restaurant {total:?}; folding/portrait/landscape {forms:?}; distinct headings {}; detailed geometry and replays {verified}",positions.len());
    assert!(
        total.iter().all(|&n| (4..43).contains(&n))
            && forms.iter().all(|&n| n > 3)
            && positions.len() > 15
            && verified == 9
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
