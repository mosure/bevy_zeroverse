use super::*;
use ObjectKind::{CeilingMicrophoneArray, PcTower, TableMicrophoneArray, WirelessAccessPoint};

#[test]
fn electronics_change_visible_profiles_with_size_and_finish_held_constant() {
    for (kind, size) in [
        (PcTower, [0.17, 0.37, 0.31]),
        (PcTower, [0.22, 0.075, 0.24]),
        (WirelessAccessPoint, [0.20, 0.046, 0.20]),
        (TableMicrophoneArray, [0.185, 0.04, 0.16]),
        (CeilingMicrophoneArray, [0.36, 0.12, 0.31]),
    ] {
        let mut previous = Vec::new();
        let mut current = Vec::new();
        for seed in 0..48 {
            let mut o = audit::fixture(kind, seed);
            o.size = Vec3::from_array(size);
            o.finish_seed = Some(17);
            let old = build_object_at_version(&o, None, 465);
            let mesh = build_object_at_version(&o, None, 466);
            let report = audit::check(&o, &mesh).unwrap();
            assert!(report.min_y_m.abs() < 1e-5 && report.max_envelope_overrun_m < 1e-5);
            assert!((mesh.bounds().1.y - o.size.y).abs() < 1e-5);
            assert!(report.triangles < 1600 && report.batches <= old.parts.len());
            previous.push(audit::descriptor(&o, &old));
            current.push(audit::descriptor(&o, &mesh));
            if seed < 4 {
                let replay = build_object_at_version(&o, None, 466);
                assert_eq!(mesh.parts.len(), replay.parts.len());
                for (key, g) in mesh.parts {
                    let other = &replay.parts[&key];
                    assert_eq!(g.positions, other.positions);
                    assert_eq!(g.normals, other.normals);
                    assert_eq!(g.uvs, other.uvs);
                    assert_eq!(g.indices, other.indices);
                }
            }
        }
        let count = |rows: &[Vec<f32>]| {
            audit::DISTANCE_THRESHOLDS
                .map(|threshold| audit::representatives(rows, threshold).len())
        };
        let a = count(&previous);
        let b = count(&current);
        eprintln!("{kind:?} {size:?}: {a:?} -> {b:?} of 48");
        assert!(
            b[1] >= if kind == PcTower { a[1] + 3 } else { 36 },
            "{kind:?} {size:?} {a:?} -> {b:?}"
        );
    }
}
