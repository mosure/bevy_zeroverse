use super::*;

fn slope(vertices: &[[f32; 3]]) -> f32 {
    let at = |i: usize| Vec3::from_array(vertices[i]);
    let delta = if vertices.len() == 4 {
        at(1) + at(2) - at(0) - at(3)
    } else {
        at(3) + at(4) - at(0) - at(7)
    };
    delta.y / delta.xz().length()
}

#[test]
fn molded_rows_and_thumb_crests_have_their_intended_metric_shape() {
    let mut families = [0; 3];
    let mut spaces = [[0; 2]; 2];
    for (device, kind) in [ObjectKind::Keyboard, ObjectKind::Laptop]
        .into_iter()
        .enumerate()
    {
        for seed in 0..80 {
            let o = audit::fixture(kind, seed);
            let input = desktop::parameters(&o);
            let profile = Profile::sample(&o, o.size.y - o.size.y * input.deck_fraction);
            assert_eq!(
                audit::program(&o)["keycap_profile"],
                serde_json::json!(profile)
            );
            match profile.family {
                profile::Family::LowProfile => families[0] += 1,
                profile::Family::Uniform => families[1] += 1,
                profile::Family::Sculpted => families[2] += 1,
            }
            if kind == ObjectKind::Laptop {
                assert_eq!(profile.family, profile::Family::LowProfile);
            }
            let a = build_object(&o);
            let mesh = &a.parts[&(Surface::Plastic, keycaps::label(&o).to_string())];
            let mut slopes = [None, None];
            let mut heights = [None, None];
            for (v, uv) in mesh
                .positions
                .as_chunks::<{ cap::VERTICES }>()
                .0
                .iter()
                .zip(mesh.uvs.as_chunks::<{ cap::VERTICES }>().0)
            {
                let [u, w] = uv[20];
                let glyph = (16. * u).floor() as u8 + 16 * (16. * w).floor() as u8;
                let lip = &v[12..20];
                let foot = &v[cap::CROWN.end..];
                if matches!(glyph, b'1' | b'A') {
                    let height = lip.iter().map(|p| p[1]).sum::<f32>() / 8.
                        - foot.iter().map(|p| p[1]).sum::<f32>() / 4.;
                    heights[usize::from(glyph == b'A')].get_or_insert(height);
                }
                match glyph {
                    b'1' => slopes[0].get_or_insert(slope(lip) - slope(foot)),
                    b'Z' => slopes[1].get_or_insert(slope(lip) - slope(foot)),
                    b' ' => {
                        let mid = (v[20][1] + v[21][1]) * 0.5;
                        let delta = mid - lip.iter().map(|p| p[1]).sum::<f32>() / 8.;
                        assert!((-2e-7..=0.0015).contains(&delta));
                        spaces[device][usize::from(delta > 2e-7)] += 1;
                        continue;
                    }
                    _ => continue,
                };
            }
            let [back, front] = slopes.map(Option::unwrap);
            let [number, home] = heights.map(Option::unwrap);
            if profile.family == profile::Family::Sculpted {
                assert!(number - home > 0.0001, "{seed}: {number} {home}");
                assert!(back < -0.025 && front > 0.02, "{seed}: {back} {front}");
            } else {
                assert!((number - home).abs() < 0.000001);
                assert!(back.abs() < 1e-5 && front.abs() < 1e-5);
            }
        }
    }
    assert!(families.iter().all(|&n| n >= 8));
    assert!(spaces.iter().flatten().all(|&n| n >= 8));
}

#[test]
fn stamped_and_individually_built_keys_agree_on_sloping_splayed_decks() {
    let caps = Caps {
        gap: 0.0017,
        taper: 0.0012,
        dish: 0.0006,
        height: 0.008,
    };
    let field = Field {
        frame: Transform::from_xyz(-0.07, 0., 0.023).with_rotation(Quat::from_rotation_y(0.143)),
        pitch: Vec2::new(0.0192, 0.0171),
        first: Vec2::new(-0.12, -0.050),
        half: None,
        deck_y: 0.016,
        slope: 0.098,
    };
    for seed in 0..12 {
        let o = audit::fixture(ObjectKind::Keyboard, seed);
        let mut bank = mold::Bank::new(&o, &caps, true, profile::INTRODUCED);
        let profile = Profile::sample(&o, caps.height);
        let (mut direct, mut stamped) = (Geometry::default(), Geometry::default());
        layout::visit(22, true, 0.071, |k| {
            let m = k.at + k.size * 0.5;
            let row = if profile.family == profile::Family::Sculpted {
                (m.y - (layout::rows(true) - 2.5)) / 2.5
            } else {
                0.
            };
            cap::build(
                &mut direct,
                &caps,
                &field,
                k.legend,
                field.first + field.pitch * m,
                field.pitch * k.size - caps.gap,
                (profile, row),
            );
            bank.draw(&mut stamped, &caps, &field, k);
        });
        assert_eq!(stamped.indices, direct.indices);
        assert_eq!(stamped.normals, direct.normals);
        assert_eq!(stamped.positions.len(), direct.positions.len());
        for (a, b) in stamped.positions.into_iter().zip(direct.positions) {
            assert!((Vec3::from(a) - Vec3::from(b)).abs().max_element() < 1.0e-7);
        }
        for (a, b) in stamped.uvs.into_iter().zip(direct.uvs) {
            assert!((Vec2::from(a) - Vec2::from(b)).abs().max_element() < 1.2e-7);
        }
    }
}

#[test]
fn archived_keysets_retain_their_original_caps_and_glyph_assignments() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    for kind in [ObjectKind::Keyboard, ObjectKind::Laptop] {
        for seed in 0..8 {
            let o = audit::fixture(kind, seed);
            let current = build_object_at_version(&o, None, profile::INTRODUCED);
            let old = build_object_at_version(&o, None, profile::INTRODUCED - 1);
            assert!(current.parts.keys().eq(old.parts.keys()));
            let label = keycaps::label(&o);
            for (key, g) in &old.parts {
                let other = &current.parts[key];
                if key.1 == label {
                    let (a, old_tail) = g.uvs.as_chunks::<33>();
                    let (b, new_tail) = other.uvs.as_chunks::<{ cap::VERTICES }>();
                    assert!(old_tail.is_empty() && new_tail.is_empty());
                    assert_eq!(a.len(), b.len());
                    assert_eq!(g.indices.len(), 90 * a.len());
                    assert_eq!(other.indices.len(), cap::INDICES * b.len());
                    let cell = |p: [f32; 2]| p.map(|x| (x * 16.).floor() as u8);
                    for (a, b) in a.iter().zip(b) {
                        assert_eq!(cell(a[24]), cell(b[20]));
                    }
                } else {
                    assert_eq!(g.positions, other.positions);
                    assert_eq!(g.normals, other.normals);
                    assert_eq!(g.uvs, other.uvs);
                    assert_eq!(g.indices, other.indices);
                }
            }
        }
    }
}

#[test]
fn every_mold_closes_across_the_skirt_crown_and_bottom_seams() {
    use std::collections::BTreeMap;
    for kind in [ObjectKind::Keyboard, ObjectKind::Laptop] {
        let o = audit::fixture(kind, 7);
        let a = build_object(&o);
        let g = &a.parts[&(Surface::Plastic, keycaps::label(&o).to_string())];
        for patch in g.indices.as_chunks::<{ cap::INDICES }>().0 {
            let mut edges = BTreeMap::new();
            for t in patch.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| g.positions[i as usize].map(f32::to_bits));
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    let (count, winding) = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
                    *count += 1;
                    *winding += if a < b { 1 } else { -1 };
                }
            }
            assert_eq!(edges.len(), 36);
            assert!(edges.values().all(|&edge| edge == (2, 0)));
        }
    }
}
