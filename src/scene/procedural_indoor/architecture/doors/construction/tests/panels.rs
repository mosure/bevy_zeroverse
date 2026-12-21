use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use fields::Member;

#[test]
fn panel_layout_replays_without_changing_the_leaf_or_hardware() {
    let mut profiles = [0; 4];
    let mut fields = [0; 6];
    for mechanism in DoorMechanism::ALL {
        for seed in 0..384 {
            let mut d = door(seed, mechanism);
            let old = DoorProgram::sample_at(seed, mechanism, 522);
            let mut p = DoorProgram::sample_at(seed, mechanism, 523);
            let stock = p.panel_stock.take();
            assert_eq!(p, old);
            assert_eq!(stock.is_some(), old.panel == DoorPanel::Recessed);
            let Some(stock) = stock else { continue };
            d.program = p;
            let json = serde_json::to_string(&d.program).unwrap();
            assert!(!json.contains("panel_stock"));
            assert_eq!(serde_json::from_str::<DoorProgram>(&json).unwrap(), old);
            let bounds = d.obstacles();
            d.program.panel_stock = Some(stock);
            assert_eq!(bounds, d.obstacles());
            assert!(d.program.validate());
            let saved = serde_json::to_vec(&d.program).unwrap();
            assert_eq!(
                serde_json::from_slice::<DoorProgram>(&saved).unwrap(),
                d.program
            );
            profiles[stock.profile as usize] += 1;
            let counts = d.panel_field_counts();
            assert_eq!(counts.len(), d.leaves().len());
            for (i, leaf) in d.leaves().into_iter().enumerate() {
                let fit = Fit::new(&d, leaf, i, &Joinery::sample(&d.program));
                let hole = fit.opening.unwrap();
                let mut parts = Vec::<Rect>::new();
                let mut n = 0;
                stock.members(hole, |kind, rect| {
                    if kind == Member::Field {
                        assert!(rect.width() >= 0.189 && rect.height() >= 0.12);
                        n += 1;
                    }
                    assert!(hole.contains(rect.min) && hole.contains(rect.max));
                    assert!(parts.iter().all(|p| p.intersect(rect).is_empty()));
                    parts.push(rect);
                });
                let area = parts.iter().map(|r| r.width() * r.height()).sum::<f32>();
                assert!((area - hole.width() * hole.height()).abs() < 1e-6);
                assert_eq!(counts[i], n);
                fields[n - 1] += 1;
            }
            let bad = d.program.panel_stock.as_mut().unwrap();
            bad.rows = 0;
            assert!(!d.program.validate());
            d.program.panel_stock = Some(PanelStock {
                balance: f32::NAN,
                ..stock
            });
            assert!(!d.program.validate());
            d.program.panel_stock = Some(stock);
            d.program.panel = DoorPanel::Flush;
            assert!(!d.program.validate());
        }
    }
    assert!(profiles.into_iter().all(|n| n > 24), "{profiles:?}");
    assert!(fields.into_iter().all(|n| n > 0), "{fields:?}");
    eprintln!("profiles={profiles:?} fields per leaf={fields:?}");
}

fn relief(d: &DoorInstallation, index: usize, local: bool) -> (Geometry, Leaf, Rect) {
    let j = Joinery::sample(&d.program);
    let mut leaf = d.leaves()[index];
    if local {
        leaf.transform = Transform::IDENTITY;
    }
    let fit = Fit::new(d, leaf, index, &j);
    let hole = fit.opening.unwrap();
    let mut a = Assembly::default();
    let labels = labels(&j);
    panel::build(&mut a, &d.program, leaf, &fit, &j, index, &labels);
    // A push plate is a separate hardware batch on some swing leaves.
    assert_eq!(a.parts.len(), 1 + usize::from(fit.push_plate.is_some()));
    (
        a.parts.remove(&(d.program.finish, labels.leaf)).unwrap(),
        leaf,
        hole,
    )
}

#[test]
fn panel_skins_cover_the_opening_once_and_keep_rigid_metric_charts() {
    let mut count = 0;
    for mechanism in [
        DoorMechanism::Hinged,
        DoorMechanism::Paired,
        DoorMechanism::Sliding,
        DoorMechanism::Telescoping,
    ] {
        for seed in 0..128 {
            let mut d = door(seed, mechanism);
            let Some(stock) = d.program.panel_stock else {
                continue;
            };
            d.width = if mechanism == DoorMechanism::Paired {
                1.58
            } else {
                0.9
            };
            d.height = 2.;
            let j = Joinery::sample(&d.program);
            for i in 0..d.leaves().len() {
                let (g, leaf, hole) = relief(&d, i, true);
                let mut areas = [0.; 2];
                let mut full_depth = false;
                let mut crossgrain = false;
                let mut triangles = 0;
                for tri in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|k| k as usize);
                    let [u, v, w] = [a, b, c].map(|i| Vec3::from_array(g.positions[i]));
                    let centroid = (u + v + w) / 3.;
                    if !hole.contains(centroid.truncate()) {
                        continue;
                    }
                    let n = Vec3::from_array(g.normals[a]);
                    let area = (v - u).cross(w - u);
                    assert!(area.dot(n) > 0. && n.is_normalized() && n.z * centroid.z > 0.);
                    let [s, t, x] = [a, b, c].map(|i| Vec2::from_array(g.uvs[i]));
                    assert!((t - s).perp_dot(x - s).abs() > 1e-9);
                    if (u - v).x.abs() > 0.1 && (s - t).x.abs() < 1e-6 {
                        crossgrain = true;
                    }
                    areas[usize::from(centroid.z > 0.)] += area.z.abs() * 0.5;
                    for p in [u, v, w] {
                        let depth = leaf.size.z * 0.5 - p.z.abs();
                        assert!((-1e-6..=j.recess + 1e-6).contains(&depth));
                        full_depth |= (depth - j.recess).abs() < 1e-6;
                    }
                    triangles += 1;
                }
                for area in areas {
                    assert!((area - hole.width() * hole.height()).abs() < 3e-6);
                }
                assert!(triangles <= 332 && full_depth);
                assert_eq!(
                    crossgrain,
                    d.program.finish.is_cut_timber() && stock.rows > 1
                );
                d.yaw = 0.86;
                d.program.opening = 0.72;
                let (moved, pose, _) = relief(&d, i, false);
                assert_eq!(g.indices, moved.indices);
                assert_eq!(g.uvs, moved.uvs);
                for (local, world) in g.positions.iter().zip(&moved.positions) {
                    assert!(
                        pose.transform
                            .transform_point(Vec3::from_array(*local))
                            .distance(Vec3::from_array(*world))
                            < 1e-5
                    );
                }
                count += 1;
            }
        }
    }
    assert!(count > 100);
}
