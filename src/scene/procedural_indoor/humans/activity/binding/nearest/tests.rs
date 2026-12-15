use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;
use std::{cell::Cell, time::Instant};

/// Independent oracle for the original garment transfer, including tie order
/// and the bare-surface fallback when an accessory is outside all nearby cells.
fn reference(posed: &[Vec3], dressed: &[Vec3], queries: &[Vec3]) -> Vec<usize> {
    let mut exact = HashMap::new();
    let mut grid: HashMap<_, Vec<_>> = HashMap::new();
    for (i, (&p, &q)) in posed.iter().zip(dressed).enumerate() {
        for q in [p, q] {
            exact.insert(key(q), i);
            grid.entry(cell(q)).or_default().push((q, i));
        }
    }
    queries
        .iter()
        .map(|&p| {
            *exact.entry(key(p)).or_insert_with(|| {
                let mut best = (f32::INFINITY, 0);
                let center = cell(p);
                for x in -1..=1 {
                    for y in -1..=1 {
                        for z in -1..=1 {
                            if let Some(points) = grid.get(&(center + IVec3::new(x, y, z))) {
                                for &(q, i) in points {
                                    let d = p.distance_squared(q);
                                    if d < best.0 {
                                        best = (d, i);
                                    }
                                }
                            }
                        }
                    }
                }
                if best.0.is_finite() {
                    best.1
                } else {
                    posed
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            p.distance_squared(**a).total_cmp(&p.distance_squared(**b))
                        })
                        .unwrap()
                        .0
                }
            })
        })
        .collect()
}

fn indexed(posed: &[Vec3], dressed: &[Vec3], queries: &[Vec3]) -> Vec<usize> {
    let mut vertices = Vertices::new(posed, dressed);
    queries.iter().map(|&p| vertices.index(p)).collect()
}

#[test]
fn nearest_preserves_coincident_seams_ties_and_remote_accessories() {
    let p = [
        Vec3::X * -0.016,
        Vec3::X * 0.016,
        Vec3::Y * 0.05,
        Vec3::Y * 0.50,
    ];
    let q = [p[0], p[0], Vec3::Y * 0.12, Vec3::Y * 0.65];
    let queries = [
        Vec3::ZERO,
        p[0],
        q[2] + Vec3::Z * 0.001,
        Vec3::Y * 0.42,
        Vec3::Y,
        p[0] + Vec3::Z * 0.000001,
    ];
    let expected = reference(&p, &q, &queries);
    assert_eq!(expected, [0, 1, 2, 3, 3, 1]);
    assert_eq!(indexed(&p, &q, &queries), expected);
}

thread_local! { static CHECKED: Cell<Option<usize>> = const { Cell::new(None) }; }

pub(in crate::scene::procedural_indoor::humans::activity::binding) fn check_fixture_if_requested(
    mesh: &HumanAssembly,
    posed: &[Vec3],
    dressed: &[Vec3],
) {
    let Some(count) = CHECKED.get() else { return };
    let queries: Vec<_> = mesh
        .parts
        .iter()
        .filter(|(surface, _)| {
            matches!(
                surface,
                HumanSurface::Skin
                    | HumanSurface::Top
                    | HumanSurface::Trousers
                    | HumanSurface::Socks
                    | HumanSurface::Shirt
                    | HumanSurface::Detail
                    | HumanSurface::Seam
            )
        })
        .flat_map(|(_, g)| g.positions.iter().map(|&p| Vec3::from_array(p)))
        .collect();
    let compare = |old| {
        let start = Instant::now();
        let ids = if old {
            reference(posed, dressed, &queries)
        } else {
            indexed(posed, dressed, &queries)
        };
        (ids, start.elapsed().as_secs_f64() * 1000.)
    };
    let (first, a) = compare(count % 2 == 0);
    let (second, b) = compare(count % 2 != 0);
    assert_eq!(first, second);
    let (old, new) = if count % 2 == 0 { (a, b) } else { (b, a) };
    eprintln!(
        "BIND_LOOKUP {}",
        serde_json::json!({"vertices":queries.len(),"sources":posed.len(),"reference_ms":old,"indexed_ms":new})
    );
    CHECKED.set(Some(count + 1));
}

#[test]
fn fitted_garment_vertices_keep_the_same_source_weights() {
    CHECKED.set(Some(0));
    for layout in [
        IndoorLayout::CyclingStudio,
        IndoorLayout::YogaStudio,
        IndoorLayout::Coworking,
        IndoorLayout::FitnessRoom,
    ] {
        let mut room = IndoorManifest::generate_with_humans(93000, layout, 0.65, 0, 1.).unwrap();
        let (h, a) = room
            .humans
            .iter()
            .find_map(|h| Some((h, SupportedActivity::sample(h, 1.)?)))
            .unwrap();
        room.supported_activities.push(a);
        assert!(body::build_for_scene(&room, h).activity_skin.is_some());
    }
    assert_eq!(CHECKED.replace(None), Some(4));
}
