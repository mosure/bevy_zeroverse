use super::*;
use std::collections::BTreeSet;

fn plate_fixture(seed: u64, standard: u32, slots: usize) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::WallOutlet, seed);
    let stock = plate::stock(standard, (seed % 5) as f32 * 0.25);
    o.variant = plate::record(installed_variant(standard), slots);
    o.size = Vec3::new(
        plate::case_width(standard, o.kind, stock.x, slots),
        stock.y,
        if seed.is_multiple_of(2) { 0.015 } else { 0.027 },
    );
    o
}

#[test]
fn installed_modules_form_one_skin_with_varied_profiles_and_fitted_controls() {
    let mut profiles = BTreeSet::new();
    let mut tilts = BTreeSet::new();
    let mut cases = BTreeSet::new();
    for standard in 0..3 {
        for slots in 1..=3 {
            for seed in 0..48 {
                let o = plate_fixture(seed, standard, slots);
                let b = parameters(&o).bank.unwrap();
                let a = build_object(&o);
                audit::check(&o, &a).unwrap();
                let triangles = audit::check_shell(&a);
                assert!(
                    triangles <= 160 + 444 * b.gangs,
                    "{standard}/{slots}/{seed}: {triangles}"
                );
                let (lo, hi) = a.bounds();
                assert!(lo.z >= -0.5 * o.size.z && hi.z <= 0.5 * o.size.z);
                let corners = a
                    .parts
                    .values()
                    .flat_map(|g| &g.positions)
                    .filter(|v| v[2] == -0.35 * o.size.z)
                    .map(|v| v.map(f32::to_bits))
                    .collect::<BTreeSet<_>>();
                profiles.insert((standard, corners.len()));
                cases.insert((standard, b.usb, b.screws));
                for gang in 0..b.gangs {
                    let c = b.gang_center(gang);
                    let y = if b.rows == 2 {
                        c.y
                    } else {
                        c.y + b.module_size.y * 0.37
                    };
                    if b.usb {
                        let x = c.x
                            - if b.switched {
                                0.18 * b.module_size.x
                            } else {
                                0.
                            };
                        assert!((front(&a, Vec2::new(x, y)) - b.face_z_m + 0.0017).abs() < 1e-6);
                    }
                    if b.switched {
                        let x = c.x + if b.usb { 0.21 * b.module_size.x } else { 0. };
                        let [u, v] = [-0.003, 0.003].map(|dy| front(&a, Vec2::new(x, y + dy)));
                        assert!(u.min(v) > b.face_z_m + 0.0009);
                        assert!((0.00032..0.00067).contains(&(v - u).abs()));
                        tilts.insert((b.usb, u < v));
                    }
                }
            }
        }
    }
    assert_eq!(profiles.len(), 9);
    assert_eq!(tilts.len(), 4);
    assert_eq!(cases.len(), 12);
}

#[test]
fn archived_and_unrecorded_plates_reuse_the_original_contact_mesh() {
    for standard in 0..3 {
        for recorded in [false, true] {
            let mut o = plate_fixture(11, standard, 2);
            if !recorded {
                o.variant = installed_variant(standard);
            }
            let b = parameters(&o).bank.unwrap();
            let mut legacy = Assembly::default();
            mesh::build(&b, &mut legacy, o.kind.class_name());
            // Compare before per-object finish slots decorate the material keys.
            let mut actual = Assembly::default();
            super::super::super::fixture(
                &mut actual,
                &o,
                if recorded {
                    molded::VERSION - 1
                } else {
                    molded::VERSION
                },
            );
            assert_eq!(actual.parts.len(), legacy.parts.len());
            for (key, g) in &legacy.parts {
                let got = &actual.parts[key];
                assert_eq!(got.positions, g.positions);
                assert_eq!(got.normals, g.normals);
                assert_eq!(got.uvs, g.uvs);
                assert_eq!(got.indices, g.indices);
            }
        }
    }
}
