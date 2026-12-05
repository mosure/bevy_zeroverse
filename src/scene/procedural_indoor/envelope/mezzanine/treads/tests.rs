use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::Assembly};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn flight(seed: u64, version: u32) -> Mezzanine {
    stair_hall::Section::sample(seed).flight(seed, version)
}

#[test]
fn tread_stock_is_shared_by_each_run_and_keeps_the_survey_and_archived_flight() {
    let mut stock = BTreeMap::new();
    let mut forms = BTreeSet::new();
    let mut marked = 0;
    let mut split_marked = 0;
    for seed in 0..384 {
        let m = flight(seed, VERSION);
        let old = flight(seed, VERSION - 1);
        let c = m.construction.as_ref().unwrap();
        let edge = c.tread_edge.unwrap();
        let prev = old.construction.as_ref().unwrap();
        assert!(prev.tread_edge.is_none());
        assert!(c.validate(&m).is_ok());
        assert_eq!(&m, &flight(seed, VERSION));
        assert_eq!(m.stair_boxes(), old.stair_boxes());
        let mut before = m.clone();
        let spec = before.construction.as_mut().unwrap();
        spec.tread_edge = None;
        spec.nosing_depth = prev.nosing_depth;
        let archived = serde_json::to_value(&before).unwrap();
        assert!(archived["construction"].get("tread_edge").is_none());
        assert_eq!(serde_json::from_value::<Mezzanine>(archived).unwrap(), old);
        assert_eq!(
            serde_json::from_slice::<Mezzanine>(&serde_json::to_vec(&m).unwrap()).unwrap(),
            m
        );
        *stock.entry(format!("{:?}", edge.kind)).or_insert(0) += 1;
        forms.insert((
            format!("{:?}", edge.kind),
            edge.setback_m > 0.,
            edge.flight_ends_only,
        ));
        let fitted = (0..m.steps).filter(|&i| edge.on_tread(i, &m)).count();
        assert!(!edge.on_tread(m.steps, &m));
        if edge.flight_ends_only {
            marked += 1;
            split_marked += usize::from(c.landing.is_some());
            assert_eq!(fitted, if c.landing.is_some() { 4 } else { 2 });
            assert!(edge.on_tread(0, &m) && edge.on_tread(m.steps - 1, &m));
        } else {
            assert_eq!(
                fitted,
                if edge.kind == StepNosing::Integral {
                    0
                } else {
                    m.steps as usize
                }
            );
        }
        let mut malformed = c.clone();
        malformed.tread_edge.as_mut().unwrap().setback_m = f32::NAN;
        assert!(malformed.validate(&m).is_err());
        malformed = c.clone();
        malformed.tread_edge.as_mut().unwrap().end_clearance_m = m.stair_width();
        assert!(malformed.validate(&m).is_err());
    }
    eprintln!("384 stair halls: {stock:?}, {marked} end-marked flights including {split_marked} with an intermediate landing");
    assert_eq!(forms.len(), 6);
    assert!(stock.values().all(|n| *n >= 8) && marked >= 5 && split_marked > 0);
}

fn nearest(a: &Assembly, eye: Vec3, dir: Vec3) -> Option<(f32, Surface)> {
    a.parts
        .iter()
        .flat_map(|(&(s, _), g)| {
            g.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                ray_triangle(
                    eye,
                    dir,
                    t.map(|i| Vec3::from_array(g.positions[i as usize])),
                )
                .map(|d| (d, s))
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn tread_tops_riser_returns_and_insets_meet_the_measured_planes() {
    let mut combinations = BTreeSet::new();
    for seed in 0..192 {
        let m = flight(seed, VERSION);
        let c = m.construction.as_ref().unwrap();
        let edge = c.tread_edge.unwrap();
        let axis = 2 * m.stair_axis;
        let cross = 2 - axis;
        let up = Vec3::AXES[axis] * if m.ascending_positive() { 1. } else { -1. };
        for (i, (lo, hi)) in m.treads().enumerate() {
            let applied = edge.on_tread(i as u32, &m);
            let finish = if applied { edge } else { TreadEdge::BARE };
            let mut a = Assembly::default();
            mesh::build(&mut a, &m, c, i as u32, (lo, hi), finish);
            assert!(a.parts.keys().all(|(_, label)| label == "floor"));
            let mut nose = lo.with_y(hi.y);
            if !m.ascending_positive() {
                nose[axis] = hi[axis];
            }
            let point = |run: f32, side: f32| nose + up * run + Vec3::AXES[cross] * side;
            let mid = m.stair_width() * 0.411;
            let check = |p, dir: Vec3, material| {
                let (d, surface) = nearest(&a, p - dir * 0.017, dir).unwrap();
                assert_eq!(surface, material, "seed {seed} step {i} at {p:?}");
                assert!((d - 0.017).abs() < 1e-5, "seed {seed} step {i}: {d}");
            };
            check(point(0.17, mid), Vec3::NEG_Y, c.tread_surface);
            if applied {
                let stock = edge.kind.surface().unwrap();
                let band = edge.setback_m + c.nosing_depth * 0.43;
                check(
                    point(band, mid),
                    Vec3::NEG_Y,
                    if edge.kind == StepNosing::MetalWithInsert {
                        Surface::Rubber
                    } else {
                        stock
                    },
                );
                check(
                    point(band, edge.end_clearance_m * 0.45),
                    Vec3::NEG_Y,
                    c.tread_surface,
                );
                if edge.insert_margin_m > 0. {
                    check(
                        point(edge.insert_margin_m * 0.44, mid),
                        Vec3::NEG_Y,
                        Surface::Metal,
                    );
                }
                if edge.setback_m > 0. {
                    check(
                        point(edge.setback_m * 0.47, mid),
                        Vec3::NEG_Y,
                        c.tread_surface,
                    );
                }
                if edge.face_return_m > 0. {
                    check(
                        point(0., mid) - Vec3::Y * edge.face_return_m * 0.46,
                        up,
                        stock,
                    );
                    check(
                        point(0., mid) - Vec3::Y * (0.5 * (edge.face_return_m + c.tread_thickness)),
                        up,
                        c.tread_surface,
                    );
                }
            } else {
                check(point(0.02, mid), Vec3::NEG_Y, c.tread_surface);
            }
            combinations.insert((axis, m.ascending_positive(), format!("{:?}", finish.kind)));
        }
    }
    assert_eq!(combinations.len(), 16);
}
