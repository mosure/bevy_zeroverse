use super::*;
use crate::scene::procedural_indoor::{
    architecture::facade::{
        glazing_at_version,
        pane::{SashOperation, OPERATING_VERSION},
    },
    layout::{IndoorLayout, IndoorManifest},
    motion::{self, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    preparation::SceneGeometry,
};

fn policy(fraction: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        window_sash_fraction: fraction,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
        appliance_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        covering_fraction: 0.,
        ..default()
    }
}

// Compare the optical primitives across a change in mesh batching, including winding,
// vertex normals and texture coordinates. Ignore only the planner's ownership tags.
fn triangles(a: &Assembly) -> Vec<(Surface, String, [[u32; 8]; 3])> {
    let mut result = Vec::new();
    for ((surface, label), g) in &a.parts {
        let optical = label
            .split('#')
            .filter(|p| !p.starts_with("joint") && !p.starts_with("contact_"))
            .collect::<Vec<_>>()
            .join("#");
        for &tri in g.indices.as_chunks::<3>().0 {
            let corners = tri.map(|i| {
                let k = i as usize;
                let [x, y, z] = g.positions[k];
                let [nx, ny, nz] = g.normals[k];
                let [u, v] = g.uvs[k];
                [x, y, z, nx, ny, nz, u, v].map(f32::to_bits)
            });
            result.push((*surface, optical.clone(), corners));
        }
    }
    result.sort_unstable();
    result
}

fn fitted(f: &Facade, wall: Transform, fraction: f32, version: u32) -> Assembly {
    let mut a = Assembly {
        motion_policy: Some(policy(fraction)),
        ..default()
    };
    glazing_at_version(&mut a, wall, f, version);
    a
}

#[test]
fn window_sash_selection_respects_installed_hardware_treatments_and_archived_geometry() {
    let wall = Transform::from_xyz(-2.7, 0.18, 1.03).with_rotation(Quat::from_rotation_y(0.72));
    let mut eligible = 0;
    let mut selected = 0;
    for seed in 0..32 {
        let mut f = facade(seed);
        let panes = f.pane_installations(&f.openings[0]);
        let archived = fitted(&f, wall, 1., OPERATING_VERSION - 1);
        let disabled = fitted(&f, wall, 0., OPERATING_VERSION);
        assert!(archived.joints.is_empty() && disabled.joints.is_empty());
        assert_eq!(archived.parts.len(), disabled.parts.len());
        for (k, g) in &archived.parts {
            let p = &disabled.parts[k];
            assert_eq!(g.positions, p.positions);
            assert_eq!(g.normals, p.normals);
            assert_eq!(g.uvs, p.uvs);
            assert_eq!(g.indices, p.indices);
        }
        let mut full = fitted(&f, wall, 1., OPERATING_VERSION);
        let half = fitted(&f, wall, 0.5, OPERATING_VERSION);
        if seed < 4 {
            assert!(triangles(&full) == triangles(&archived));
        }
        if seed == 0 {
            let second_wall = Transform::from_translation(Vec3::X).mul_transform(wall);
            let second = fitted(&f, second_wall, 1., OPERATING_VERSION);
            assert!(full
                .joints
                .iter()
                .all(|j| second.joints.iter().all(|k| k.attachment != j.attachment)));
        }
        assert_eq!(
            full.joints.len(),
            panes.iter().filter(|p| p.handle.is_some()).count()
        );
        for a in [&full, &half] {
            let n = |a: &Assembly| a.parts.values().map(|g| g.indices.len()).sum::<usize>();
            assert_eq!(n(a), n(&disabled));
            for j in &a.joints {
                assert_eq!(j.kind, MotionKind::WindowSash);
                assert!(full
                    .joints
                    .iter()
                    .any(|other| other.attachment == j.attachment
                        && other.interval == j.interval
                        && other.angle == j.angle));
                for suffix in [
                    "#hardware",
                    "#hinge",
                    &format!(
                        "#glazing{}",
                        f.openings[0].glazing.as_ref().unwrap().identity
                    ),
                ] {
                    assert!(j.parts.iter().any(|(_, l)| l.ends_with(suffix)));
                }
                assert!(j.parts.iter().all(|(_, l)| !l.contains("contact_")));
                let contact = j.attachment.as_deref().unwrap();
                for s in [Surface::Rubber, Surface::Metal] {
                    assert!(a
                        .parts
                        .keys()
                        .any(|(surface, l)| *surface == s && l.ends_with(contact)));
                }
            }
        }
        eligible += full.joints.len();
        selected += half.joints.len();
        // A fully parked window produces the same number of render batches as the
        // original fixed geometry. Mixed admission retains each driven leaf separately.
        if seed < 4 {
            let mut mixed = fitted(&f, wall, 1., OPERATING_VERSION);
            mixed.joints[0].accepted = true;
            let moving_keys = mixed.joints[0].parts.clone();
            let batches = mixed.parts.len();
            mixed.batch_stationary_sash_parts();
            assert!(
                mixed.parts.len() < batches
                    && moving_keys.iter().all(|k| mixed.parts.contains_key(k))
            );
            assert!(mixed
                .parts
                .keys()
                .all(|(_, k)| !k.contains("contact_sash_")));
            assert!(triangles(&mixed) == triangles(&archived));
            full.batch_stationary_sash_parts();
            assert!(
                full.parts.keys().eq(archived.parts.keys())
                    && triangles(&full) == triangles(&archived)
            );
        }
        f.shade = Shade::Roller;
        f.shade_coverage = 0.8;
        assert!(fitted(&f, wall, 1., OPERATING_VERSION).joints.is_empty());
        f.shade = Shade::None;
        f.openings[0].operable = false;
        assert!(fitted(&f, wall, 1., OPERATING_VERSION).joints.is_empty());
        f.openings[0].operable = true;
        f.joinery.as_mut().unwrap().sash_stock = None;
        assert!(fitted(&f, wall, 1., OPERATING_VERSION).joints.is_empty());
    }
    assert!((0.35..0.65).contains(&(selected as f32 / eligible as f32)));
    eprintln!("32 fitted facade banks: {eligible} eligible lights, {selected} selected at 0.5");
}

#[test]
fn window_sash_travel_stays_on_the_installed_pin_and_obeys_nearby_obstacles() {
    let mut scene =
        IndoorManifest::generate_with_humans(11, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    scene.objects.clear();
    scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
    let wall = Transform::from_xyz(2., 0., 0.4).with_rotation(Quat::from_rotation_y(-0.68));
    let mut tested = [false; 4];
    for seed in 0..64 {
        let mut f = facade(seed);
        f.openings[0].glazing.as_mut().unwrap().opening = 0.;
        let opening = &f.openings[0];
        for (i, pane) in f.pane_installations(opening).into_iter().enumerate() {
            let ix = match pane.hinge {
                SashHinge::Fixed => continue,
                SashHinge::LeftCasement => 0,
                SashHinge::RightCasement => 1,
                SashHinge::TopAwning => 2,
                SashHinge::BottomHopper => 3,
            };
            if tested[ix] {
                continue;
            }
            let mut a = Assembly {
                motion_policy: Some(policy(1.)),
                ..default()
            };
            let op = SashOperation::sample(&a, wall, &f, opening, pane, i).unwrap();
            super::super::super::pane::build(
                &mut a,
                wall,
                &f,
                opening,
                pane,
                Some(op),
                &mut super::super::super::section::Joint::for_version(
                    crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
                    &f,
                ),
            );
            let mut geo = SceneGeometry {
                architecture: a,
                objects: vec![],
                humans: vec![],
            };
            motion::prepare(&mut scene, &mut geo);
            let r = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
            assert_eq!(r.rejection, None, "{r:?}");
            assert_eq!(r.window_sash.unwrap().pane_index, i);
            assert_eq!(r.window_sash.unwrap().hinge, pane.hinge);
            assert_eq!(r.angle_radians, r.requested_angle_radians);
            let cycle = r.operation_cycle.unwrap();
            let stock = f.joinery.as_ref().unwrap();
            let face = 0.006 + stock.sash_depth_m * 0.5;
            let back = (0.006 - stock.sash_depth_m * 0.5)
                .min(-opening.glazing.as_ref().unwrap().thickness_m);
            let rest = pane.pose(&f, face, back);
            let mut stop = pane;
            stop.set_opening(1., stock.sash_stock.as_ref().unwrap().swing_limit_m);
            assert!(r.angle_radians > 0. && r.angle_radians <= stop.swing_radians);
            let j = &geo.architecture.joints[0];
            let inv = (wall * rest).compute_affine().inverse();
            for n in 0..=48 {
                let t = n as f32 / 48.;
                let mut p = pane;
                p.swing_radians = r.window_sash_angle_at(t).unwrap();
                let pose = wall * p.pose(&f, face, back);
                let motion = r.rigid_transform_at(t).unwrap();
                for k in &j.parts {
                    for &v in &geo.architecture.parts[k].positions {
                        let v = Vec3::from(v);
                        let world = pose.transform_point(inv.transform_point3(v));
                        assert!(world.abs_diff_eq(motion.transform_point(v), 4e-6));
                        assert!(r
                            .swept_bounds
                            .iter()
                            .any(|&(lo, hi)| world.cmpge(lo).all() && world.cmple(hi).all()));
                    }
                }
            }
            assert_eq!(
                r.window_sash_angle_at(cycle.reaches_stop_at),
                r.window_sash_angle_at(cycle.leaves_stop_at)
            );
            let (lo, hi) = pane.bounds(true);
            let tip = match pane.hinge {
                SashHinge::LeftCasement => Vec2::new(hi.x - 0.012, (hi.y + lo.y) * 0.5),
                SashHinge::RightCasement => Vec2::new(lo.x + 0.012, (hi.y + lo.y) * 0.5),
                SashHinge::TopAwning => Vec2::new((hi.x + lo.x) * 0.5, lo.y + 0.012),
                _ => Vec2::new((hi.x + lo.x) * 0.5, hi.y - 0.012),
            };
            // Intercept the far rail with a neighboring fitting, then place a
            // second obstacle on the starting rail. The sash's own rebate is exempt.
            let requested = r.requested_angle_radians;
            for (fraction, blocked) in [(0.88, false), (0., true)] {
                let mut p = pane;
                p.swing_radians = requested * fraction;
                let z = if ix == 2 { back } else { face };
                let hit = (wall * p.pose(&f, face, back)).transform_point(tip.extend(z));
                geo.architecture.box_part(
                    Surface::Metal,
                    "window#contact_unrelated",
                    hit,
                    Vec3::splat(0.005),
                    0.,
                );
                motion::prepare(&mut scene, &mut geo);
                let r = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
                if blocked {
                    assert_eq!(r.rejection.as_deref(), Some("static_geometry"), "{r:?}");
                    assert_eq!(r.window_sash_angle_at(0.5), Some(0.));
                } else {
                    assert!(
                        r.rejection.is_none() && r.adaptation.as_deref() == Some("shortened"),
                        "{r:?}"
                    );
                }
            }
            tested[ix] = true;
        }
        if tested.iter().all(|v| *v) {
            break;
        }
    }
    assert_eq!(tested, [true; 4]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn window_sash_furnished_room_population() {
    let mut studied = 0;
    let mut opening = 0;
    let mut closing = 0;
    for seed in 97500..97650 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.65, 2, 0.)
                .unwrap();
        if !scene
            .envelope
            .as_ref()
            .unwrap()
            .walls
            .iter()
            .filter_map(|w| w.facade.as_ref())
            .any(|f| {
                f.allows_open_sash()
                    && f.openings.iter().any(|o| {
                        o.operable && f.pane_installations(o).iter().any(|p| p.handle.is_some())
                    })
            })
        {
            continue;
        }
        scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
        let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare(&mut scene, &mut g);
        studied += 1;
        for r in &scene.indoor_motion.as_ref().unwrap().mechanisms {
            let sash = r.window_sash.unwrap();
            if r.rejection.is_none() {
                opening += usize::from(r.angle_radians > 0.);
                closing += usize::from(r.angle_radians < 0.);
            }
            eprintln!(
                "furnished window {seed} pane {} {:?} {:.4} -> {:.4} {}",
                sash.pane_index,
                sash.hinge,
                sash.initial_angle_radians,
                r.angle_radians,
                r.rejection.as_deref().unwrap_or("admitted")
            );
        }
        if studied >= 6 {
            break;
        }
    }
    assert!(
        studied >= 4 && opening > 0 && closing > 0,
        "{studied} {opening} {closing}"
    );
}
