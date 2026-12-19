use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object_at_version};
use std::collections::{BTreeMap, BTreeSet};

type Edge = ([u32; 2], [u32; 2]);
fn boundary(a: &Assembly, o: &IndoorObject) -> BTreeMap<Edge, i32> {
    let mut edges = BTreeMap::new();
    for ((_, label), g) in &a.parts {
        if !label.ends_with("#uv_local") {
            continue;
        }
        for (index, &p) in g.positions.iter().enumerate() {
            assert_eq!(g.uvs[index], [p[0], p[2]]);
            assert_eq!(p[1], o.size.y);
            assert_eq!(g.normals[index], [0., 1., 0.]);
        }
        for tri in g.indices.as_chunks::<3>().0 {
            let v = tri.map(|i| Vec3::from(g.positions[i as usize]));
            let normal = (v[1] - v[0]).cross(v[2] - v[0]);
            assert!(
                normal.y > 0.,
                "{:?} {v:?} {:?}",
                o.seed,
                Print::for_mat(o, Print::VERSION)
            );
            let p = v.map(|u| u.xz().to_array().map(f32::to_bits));
            for k in 0..3 {
                let (u, v) = (p[k], p[(k + 1) % 3]);
                *edges.entry((u.min(v), u.max(v))).or_default() += if u < v { 1 } else { -1 };
            }
        }
    }
    edges.retain(|_, n| *n != 0);
    edges
}

#[test]
fn printing_partitions_the_original_top_with_matching_edges_and_uvs() {
    let mut panels = BTreeSet::new();
    let mut colors = BTreeSet::new();
    let mut examples = [0; 5];
    for seed in 0..768 {
        let mut o = audit::fixture(ObjectKind::ExerciseMat, seed);
        o.finish_seed = Some(seed / 5);
        let bare = build_object_at_version(&o, None, Print::VERSION - 1);
        let now = build_object_at_version(&o, None, Print::VERSION);
        assert_eq!(Print::for_mat(&o, Print::VERSION - 1), None);
        let plan = Print::for_mat(&o, Print::VERSION);
        let base = boundary(&bare, &o);
        let n = PracticeMat::for_object(&o).panels;
        assert_eq!(base.len(), 16 * n);
        assert_eq!(boundary(&now, &o), base, "mat {seed}");
        assert_eq!(
            now.parts.len(),
            bare.parts.len() + usize::from(plan.is_some())
        );
        let Some(p) = plan else {
            examples[4] += 1;
            continue;
        };
        panels.insert(n);
        colors.insert(p.ink as usize);
        examples[match p.motif {
            Motif::Axis { .. } => 0,
            Motif::Current { .. } => 1,
            Motif::Ends { .. } => 2,
            Motif::Tracks { .. } => 3,
        }] += 1;
        let check = audit::check(&o, &now).unwrap();
        assert!(
            check.batches <= 3 && check.triangles < 1250,
            "{seed} {n} {check:?}"
        );
        if seed < 24 {
            let repeat = build_object_at_version(&o, None, Print::VERSION);
            for (key, g) in now.parts {
                let next = &repeat.parts[&key];
                assert_eq!(g.positions, next.positions);
                assert_eq!(g.indices, next.indices);
            }
        }
    }
    assert!(examples.iter().all(|v| *v > 35), "{examples:?}");
    assert_eq!((panels.len(), colors.len()), (5, 3));
}

#[test]
fn tracks_continue_at_the_same_lateral_position_across_the_hinge() {
    let mut count = 0;
    for seed in 0..800 {
        let o = audit::fixture(ObjectKind::ExerciseMat, seed);
        let Some(p) = Print::for_mat(&o, Print::VERSION) else {
            continue;
        };
        let mat = PracticeMat::for_object(&o);
        if mat.panels < 2 || !matches!(p.motif, Motif::Tracks { .. } | Motif::Current { .. }) {
            continue;
        }
        let model = build_object_at_version(&o, None, Print::VERSION);
        let slot = p.ink.slot(mat.facing);
        let key = (
            mat.facing.key().0,
            format!("floormat#finish{slot}#uv_local"),
        );
        let g = &model.parts[&key];
        let mut prev = None;
        for i in 0..mat.panels {
            let period = mat.panel_depth(o.size) + mat.hinge_gap_m;
            let z = -o.size.z * 0.5 + mat.panel_depth(o.size) * 0.5 + i as f32 * period;
            let row = |side: f32| {
                let rel = |p: &[f32; 3]| (p[2] - z) * side;
                let end = g
                    .positions
                    .iter()
                    .map(rel)
                    .filter(|&d| d < period * 0.5)
                    .fold(0., f32::max);
                let mut xs = g
                    .positions
                    .iter()
                    .filter(|v| rel(v) == end)
                    .map(|v| v[0].to_bits())
                    .collect::<Vec<_>>();
                xs.sort_unstable();
                assert!(xs.len() >= 2);
                xs
            };
            if let Some(before) = prev {
                assert_eq!(row(-1.), before);
            }
            prev = Some(row(1.));
        }
        count += 1;
    }
    assert!(count > 20);
}
