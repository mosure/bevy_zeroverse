use super::*;
use crate::scene::procedural_indoor::{
    humans::vertices::{tests::assert_same_triangles, VertexReuse},
    layout::IndoorLayout,
};
use std::time::Instant;

struct Comparison {
    indices: Vec<u16>,
    partial: (SurfaceRest, Mesh),
    full: (SurfaceRest, Mesh),
}

fn fixture(layout: IndoorLayout) -> (HumanAssembly, Clip) {
    let mut room = IndoorManifest::generate_with_humans(93000, layout, 0.65, 0, 1.).unwrap();
    let h = room
        .humans
        .iter()
        .find(|h| match layout {
            IndoorLayout::YogaStudio => h.pose == HumanPoseKind::StandingStretching,
            _ => h.pose.seated() && h.chair.is_some(),
        })
        .unwrap();
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    if layout == IndoorLayout::YogaStudio {
        a.mat_flow = Some(MatFlow::ChairPose);
    } else {
        a.action = SupportedAction::Seated {
            hands: [SeatedHandMotion::Still, SeatedHandMotion::Wrist],
        };
        a.seated_gesture = Some(SeatedGesture::Explain);
    }
    room.supported_activities.push(a.clone());
    let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, h);
    let clip = Clip::new(&a, h, &body);
    (body, clip)
}

fn compare(layout: IndoorLayout, measure: bool) {
    let (body, clip) = fixture(layout);
    let skin = body.activity_skin.as_ref().unwrap();
    let bones = clip.moving_bones();
    let moving: Vec<_> = skin
        .palette
        .iter()
        .map(|b| b.first_moving_bone(&bones).is_some())
        .collect();
    let all = vec![true; moving.len()];
    let mut parts = Vec::new();
    let mut eligible = 0;
    let mut updated = 0;
    for (id, (part, ids)) in skin.parts.iter().enumerate() {
        if !ids.iter().any(|&i| moving[i as usize]) {
            continue;
        }
        let geom = body.parts[part].clone();
        let mut mesh = if id % 3 == 0 && !measure {
            geom.into_mesh_base()
        } else {
            geom.into_mesh()
        };
        let partial = SurfaceRest::new(&mesh, ids, &moving);
        let full = SurfaceRest::new(&mesh, ids, &all);
        if !measure && id % 6 == 0 {
            // A client may add optional tangents after binding. The original
            // tangent basis is unavailable for both playback implementations.
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1., 0., 0., -1.]; ids.len()]);
        }
        eligible += full.positions.len();
        updated += partial.positions.len();
        parts.push(Comparison {
            indices: ids.clone(),
            partial: (partial, mesh.clone()),
            full: (full, mesh),
        });
    }
    assert!(updated > 0 && updated <= eligible);
    if layout == IndoorLayout::Conference {
        assert!(updated < eligible * 4 / 5);
    }
    let mut timings: [Vec<f64>; 2] = Default::default();
    for step in 0..if measure { 64 } else { 9 } {
        // Random-access order repeatedly returns to the fitted pose and exact keys.
        let phase = [0.37, 0.713, 0., 1., 0.5, 0.125, 0.125, 0.94, 0.][step % 9];
        let frame = clip.normalized(phase);
        let matrices: Vec<_> = skin
            .palette
            .iter()
            .map(|b| SkinTransform::from_matrix(b.matrix(&frame)))
            .collect();
        let mut bounds = [Vec::new(), Vec::new()];
        for i in [step % 2, 1 - step % 2] {
            let start = Instant::now();
            for p in &mut parts {
                let (rest, mesh) = if i == 0 { &mut p.full } else { &mut p.partial };
                let bb = rest.deform(mesh, &p.indices, &matrices);
                bounds[i].push((bb.center.to_array(), bb.half_extents.to_array()));
            }
            timings[i].push(start.elapsed().as_secs_f64() * 1000.);
        }
        assert_eq!(bounds[0], bounds[1]);
        for p in &parts {
            for attr in [
                Mesh::ATTRIBUTE_POSITION,
                Mesh::ATTRIBUTE_NORMAL,
                Mesh::ATTRIBUTE_TANGENT,
            ] {
                assert!(
                    p.full
                        .1
                        .attribute(attr)
                        .map(VertexAttributeValues::get_bytes)
                        == p.partial
                            .1
                            .attribute(attr)
                            .map(VertexAttributeValues::get_bytes),
                    "mesh mismatch at {phase}"
                );
            }
        }
    }
    if measure {
        let medians = timings.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        eprintln!(
            "SKIN {}",
            serde_json::json!({"layout":format!("{layout:?}"),"all_vertices":eligible,"updated_vertices":updated,"dense_ms":medians[0],"partial_ms":medians[1],"frames":64})
        );
    }
}

#[test]
fn partial_surface_matches_dense_attributes_and_bounds_on_seek() {
    for layout in [IndoorLayout::Conference, IndoorLayout::YogaStudio] {
        compare(layout, false);
    }
}

#[test]
#[ignore = "interleaved CPU timing on fitted garments and skin"]
fn fitted_skin_playback_cost() {
    for layout in [IndoorLayout::Conference, IndoorLayout::YogaStudio] {
        compare(layout, true);
    }
}

#[test]
fn shared_vertices_preserve_deformed_corners_and_bounds_on_seek() {
    for layout in [IndoorLayout::Conference, IndoorLayout::YogaStudio] {
        let (body, clip) = fixture(layout);
        let skin = body.activity_skin.as_ref().unwrap();
        let bones = clip.moving_bones();
        let moving: Vec<_> = skin
            .palette
            .iter()
            .map(|b| b.first_moving_bone(&bones).is_some())
            .collect();
        let frames = [0.37, 0.713, 1., 0., 0.37].map(|phase| {
            let frame = clip.normalized(phase);
            skin.palette
                .iter()
                .map(|b| SkinTransform::from_matrix(b.matrix(&frame)))
                .collect::<Vec<_>>()
        });
        let mut reuse = VertexReuse::default();
        let (mut before, mut after) = (0, 0);
        for (&part, ids) in &skin.parts {
            if !ids.iter().any(|&i| moving[i as usize]) {
                continue;
            }
            let mut mesh = body.parts[&part].clone().into_mesh();
            let mut packed = mesh.clone();
            let mut bindings = ids.clone();
            reuse.compact(part, &mut packed, Some(&mut bindings));
            let a = SurfaceRest::new(&mesh, ids, &moving);
            let b = SurfaceRest::new(&packed, &bindings, &moving);
            before += a.positions.len();
            after += b.positions.len();
            for matrices in &frames {
                let old = a.deform(&mut mesh, ids, matrices);
                let new = b.deform(&mut packed, &bindings, matrices);
                assert_eq!(old.center, new.center);
                assert_eq!(old.half_extents, new.half_extents);
                assert_same_triangles(&mesh, &packed);
            }
        }
        eprintln!("DEFORM {layout:?} updated_vertices={before}->{after}");
        assert!(after > 0 && after < before);
    }
}
