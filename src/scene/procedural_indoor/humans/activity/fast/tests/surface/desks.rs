use super::*;
use crate::scene::procedural_indoor::{
    humans::{self, activity::digits, contact::WorktopContact},
    layout::ObjectKind,
    motion,
    preparation::SceneGeometry,
};

/// Test the fitted sleeve, skin and individual fingers against the actual
/// support perimeter. A wrist position alone cannot detect a buried cuff.
fn desktop_depth(body: &HumanAssembly, support: &WorktopContact, f: &Frame) -> [f32; 2] {
    let skin = body.activity_skin.as_ref().unwrap();
    let m: Vec<_> = skin.palette.iter().map(|b| b.matrix(f)).collect();
    let mut peak = [0_f32; 2];
    for (&surface, part) in &body.parts {
        if !matches!(
            surface,
            HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top
        ) {
            continue;
        }
        for (p, &bind) in part.positions.iter().zip(&skin.parts[&surface]) {
            let bone = digits::body_bone(skin.palette[bind as usize].bones[0] as usize);
            if !matches!(bone,6..=8|10..=12) {
                continue;
            }
            let q = m[bind as usize].transform_point3(Vec3::from(*p));
            let d = support.height - q.y;
            let arm = usize::from(bone >= 10);
            if d > peak[arm] && d < 0.07 && support.contains(q, 0.) {
                peak[arm] = d;
            }
        }
    }
    peak
}

#[test]
#[ignore = "full moving office silhouettes against the rib cage and desk"]
fn desk_motion_fitted_population() {
    let preset = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    let policy = preset.effective_human_motion().unwrap().unwrap();
    let mut population = 0;
    let mut animated = 0;
    let mut mobile = 0;
    let mut bound = 0;
    for (layout, seed) in [IndoorLayout::Coworking, IndoorLayout::OpenOffice]
        .into_iter()
        .flat_map(|l| [549, 543, 546, 557, 564, 583, 550, 563, 589, 599].map(|s| (l, s)))
    {
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.).unwrap();
        stage(&mut scene, &policy);
        scene.indoor_motion = preset
            .effective_indoor_motion()
            .unwrap()
            .map(motion::IndoorMotionReport::new);
        select(&mut scene, &policy);
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare_world(&mut scene, &mut geometry);
        humans::validate(&scene).unwrap();
        for (h, b) in scene.humans.iter().zip(&geometry.humans) {
            let Some(table) = h
                .chair
                .and_then(|i| scene.objects[i].interaction_target)
                .map(|i| &scene.objects[i])
                .filter(|t| t.kind == ObjectKind::Desk && h.pose.seated())
            else {
                continue;
            };
            population += 1;
            let palms = h.worktop_contact.as_ref().map_or([false; 2], |c| c.palms);
            bound += usize::from(palms != [false; 2]);
            let Some(a) = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
            else {
                continue;
            };
            animated += 1;
            let ribs = contact::RibCage::dressed_arms(b);
            let support = WorktopContact::new(h, table);
            let mut excursion = [0_f32; 2];
            let mut torso = 0_f32;
            let mut pad_hit = 0_f32;
            let pads = Pads::new(&scene, h);
            let mut depth = [0_f32; 2];
            let mut points = [Vec::new(), Vec::new()];
            for i in 0..=20 {
                let f = b.fast_clip.as_ref().unwrap().at(a.phase(i as f32 / 20.));
                let d = desktop_depth(b, &support, &f);
                let d1 = ribs.depth(b, &f)[1];
                if let Some(pads) = &pads {
                    let [x, y] = pads.measure(b, &f);
                    pad_hit = pad_hit.max(x.max(y));
                }
                assert!(d1.is_finite());
                torso = torso.max(d1);
                for (side, k) in [7, 11].into_iter().enumerate() {
                    depth[side] = depth[side].max(d[side]);
                    if palms[side] {
                        assert!(f.joints[k].distance(b.local_joints[k]) < 1e-5);
                    }
                    for &p in &points[side] {
                        excursion[side] = excursion[side].max(f.joints[k].distance(p));
                    }
                    points[side].push(f.joints[k]);
                }
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert!(f.joints[k].distance(b.local_joints[k]) < 1e-5);
                }
            }
            assert!(
                depth.iter().all(|&d| d < 0.005),
                "room {seed} person {} desk {depth:?}",
                h.id
            );
            assert!(
                torso < 0.005 && pad_hit < 0.003,
                "room {seed} person {} ribs {torso} pads {pad_hit}",
                h.id
            );
            mobile += usize::from(excursion[0].max(excursion[1]) > 0.08);
            eprintln!("OFFICE {layout:?} {seed} {} {:?} {palms:?} wrist={excursion:.4?} rib={torso:.4} pad={pad_hit:.4} desk={depth:.4?} contacts={:?}",h.id,h.pose,h.worktop_contact.as_ref().map(|_|&b.contacts));
        }
    }
    eprintln!("OFFICE_SUMMARY n={population} animated={animated} mobile={mobile} contact={bound}");
    assert!(population > 20 && bound > 0 && animated > 6 && mobile > 2);
}

/// Render geometry is fitted to the individual. Check the inside of the
/// dressed torso at rest as well as during the moving fixture above.
#[test]
#[ignore = "dressed seated pose population"]
fn dressed_seated_census() {
    check_seated_surfaces(
        [
            IndoorLayout::Coworking,
            IndoorLayout::OpenOffice,
            IndoorLayout::Conference,
        ]
        .into_iter()
        .flat_map(|layout| (543..562).map(move |seed| (layout, seed, 0.52, 1.))),
    );
}

#[test]
#[ignore = "dressed forearm, fingertip and pad contacts in mixed layouts"]
fn dressed_seated_mixed_room_census() {
    check_seated_surfaces(
        (93000..93012)
            .map(|seed| (IndoorLayout::Conference, seed, 0.65, 0.85))
            .chain((0..260).map(|seed| (IndoorLayout::Mixed, seed, 0.7, 0.7))),
    );
}

fn check_seated_surfaces(rooms: impl IntoIterator<Item = (IndoorLayout, u64, f32, f32)>) {
    let mut seen = 0;
    let mut seats = 0;
    let mut armrests = 0;
    let mut deep = 0;
    let mut buried = 0;
    for (layout, seed, density, population) in rooms {
        let scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
        for h in scene
            .humans
            .iter()
            .filter(|h| h.pose.seated() && h.exercise_support().is_none())
        {
            let b = humans::body::build_gesturing(h);
            let f = Frame {
                joints: b.local_joints.as_slice().try_into().unwrap(),
                bones: [Mat4::IDENTITY; 21],
                fingers: [None, None],
                face: None,
                head: b.local_head_rotation,
            };
            let ribs = contact::RibCage::dressed_arms(&b);
            let t = h
                .chair
                .and_then(|i| scene.objects[i].interaction_target)
                .map(|i| &scene.objects[i])
                .filter(|t| matches!(t.kind, ObjectKind::Desk | ObjectKind::Table));
            let depth = t.map_or([0.; 2], |t| {
                desktop_depth(&b, &WorktopContact::new(h, t), &f)
            });
            if let Some(pads) = Pads::new(&scene, h) {
                let [l, r] = pads.measure(&b, &f);
                seats += 1;
                armrests += usize::from(l.max(r) > 0.003);
                eprintln!(
                    "PADS {layout:?} {seed} {} {:.6} {:.6} {:.5?} {:.5?} {:.5?}",
                    h.id,
                    l,
                    r,
                    pads.lo.to_array(),
                    pads.hi.to_array(),
                    h.joints[5..=12]
                        .iter()
                        .map(|x| x.to_array())
                        .collect::<Vec<_>>()
                );
            }
            for (i, side) in [-1., 1.].into_iter().enumerate() {
                let [s, e, w, p] = std::array::from_fn(|n| f.joints[5 + 4 * i + n]);
                let anchors = b.hand_rig.as_ref().unwrap()[i].anchors();
                let forward = (p - w).normalize();
                let normal = forward.cross(anchors[1][0] - anchors[4][0]).normalize() * side;
                let upper = (e - s).normalize();
                let lower = (w - e).normalize();
                let zero = upper.cross(lower).normalize_or(Vec3::X) * side;
                let top = (-upper).reject_from_normalized(lower).normalize_or(Vec3::Y);
                let aligned = Quat::from_rotation_arc(forward, lower) * normal;
                let roll = aligned.dot(top).atan2(aligned.dot(zero)).to_degrees();
                let wrist = (p - w).angle_between(w - e).to_degrees();
                let elbow = (w - e).angle_between(e - s).to_degrees();
                let finger = [1, 2, 3, 4].map(|finger| {
                    let [knuckle, middle] = anchors[finger];
                    let v = (middle - knuckle).normalize();
                    (-normal.dot(v)).atan2(forward.dot(v)).to_degrees()
                });
                let planted = h.worktop_contact.as_ref().is_some_and(|c| c.palms[i]);
                let lap = humans::poses::lap::palm_down(h, &f.joints, i);
                let position = if planted {
                    "table"
                } else if lap {
                    "lap"
                } else {
                    "free"
                };
                let height = t.map_or(-9., |t| w.y - WorktopContact::new(h, t).height);
                eprintln!("ROLL {layout:?} {seed} {} {:?} {i} {position} {elbow:.1} {wrist:.1} {roll:.1} {:.2} {height:.3} {finger:.1?}",h.id,h.pose,normal.y);
            }
            let intrusion = ribs.depth(&b, &f)[1];
            let local = h.pose_program.as_ref().unwrap().torso_rotation().inverse();
            let coords =
                [6, 7, 8, 10, 11, 12].map(|i| (local * (h.joints[i] - h.joints[0])).to_array());
            eprintln!("SITTER {layout:?} {seed} {} {:?} {:?} {:.6} {:.6} {:.6} {} {:.3} {:.3} {:.3} {coords:.4?}",h.id,h.pose,t.map(|t|t.kind),intrusion,depth[0],depth[1],h.neighbor,h.stature,h.build,h.shoulder_width);
            buried += usize::from(depth.iter().any(|&d| d > 0.010));
            deep += usize::from(intrusion > 0.005);
            seen += 1;
        }
    }
    eprintln!(
        "SITTERS people={seen} deep={deep} buried={buried} padded={seats} pad_hits={armrests}"
    );
    assert_eq!(buried, 0);
    assert!(seen > 250 && seats > 100);
    assert_eq!((deep, armrests), (0, 0));
}

#[test]
fn tight_office_chairs_do_not_pin_a_hand_inside_the_wearer() {
    // Includes two listeners with different builds, one with the chair
    // hemmed in by other desks. Test the dressed mesh, not a wrist target.
    for (layout, seed, person, density, population) in [
        (IndoorLayout::Coworking, 549, 187, 0.52, 1.),
        (IndoorLayout::Coworking, 557, 98, 0.52, 1.),
        (IndoorLayout::OpenOffice, 560, 241, 0.52, 1.),
        (IndoorLayout::Conference, 554, 49, 0.52, 1.),
        (IndoorLayout::Coworking, 550, 289, 0.52, 1.),
        (IndoorLayout::Coworking, 561, 169, 0.52, 1.),
        (IndoorLayout::Conference, 550, 130, 0.52, 1.),
        (IndoorLayout::Conference, 554, 53, 0.52, 1.),
        // The backrest and the shirt must both clear the new arm pose.
        (IndoorLayout::Coworking, 547, 167, 0.52, 1.),
        (IndoorLayout::OpenOffice, 553, 204, 0.52, 1.),
        (IndoorLayout::Conference, 561, 103, 0.52, 1.),
        // Tight desks, including one wearer with a shoulder already on
        // the support and another with no room to spread the elbows.
        (IndoorLayout::Mixed, 5, 256, 0.7, 0.7),
        (IndoorLayout::Mixed, 37, 98, 0.7, 0.7),
        (IndoorLayout::Mixed, 116, 201, 0.7, 0.7),
        (IndoorLayout::Mixed, 225, 58, 0.7, 0.7),
        (IndoorLayout::Mixed, 232, 139, 0.7, 0.7),
        (IndoorLayout::Mixed, 258, 139, 0.7, 0.7),
        // A deeper cushion fit lowers the real elbow below its estimate.
        (IndoorLayout::Coworking, 93004, 75, 0.65, 0.85),
    ] {
        let scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
        let h = scene.humans.iter().find(|h| h.id == person).unwrap();
        assert!(h.pose.seated());
        let b = humans::body::build_gesturing(h);
        let f = Frame {
            joints: b.local_joints.as_slice().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            fingers: [None, None],
            face: None,
            head: b.local_head_rotation,
        };
        if let Some(pads) = Pads::new(&scene, h) {
            let overlap = pads.measure(&b, &f);
            assert!(
                overlap.iter().all(|&v| v < 0.003),
                "chair {seed} {person} {overlap:?}"
            );
        }
        let depth = contact::RibCage::dressed_arms(&b).depth(&b, &f)[1];
        assert!(
            depth < 0.005,
            "room {seed}, wearer {person}, intrusion {depth}"
        );
    }
}

// The ordinary human clearance mask deliberately skips the occupied chair.
// Test points against the curved upper/lower faces of the pad actually built
// for this product, not just the rectangular proposal clearance.
struct Pads {
    lo: Vec3,
    hi: Vec3,
    triangles: Vec<[Vec3; 3]>,
}
impl Pads {
    fn new(scene: &IndoorManifest, h: &IndoorHuman) -> Option<Self> {
        use crate::scene::procedural_indoor::objects;
        let chair = scene.objects.get(h.chair?)?;
        if chair.kind != ObjectKind::Chair || !matches!(chair.variant, 0..=5 | 9) {
            return None;
        }
        let p = objects::chairs::parameters_at(chair, scene.generator_version);
        let (lo, hi) = p.arm_pad_bounds(chair, scene.generator_version)?;
        let (lo, hi) = (lo - Vec3::splat(1e-5), hi + Vec3::splat(1e-5));
        let mut triangles = vec![];
        let a = objects::build_object(chair);
        for g in a.parts.values() {
            for indices in g.indices.as_chunks::<3>().0 {
                let tri = indices.map(|i| Vec3::from_array(g.positions[i as usize]));
                if tri.iter().all(|v| v.cmpge(lo).all() && v.cmple(hi).all()) {
                    triangles.push(tri);
                }
            }
        }
        assert!(
            triangles.len() >= 144,
            "{} {:?}",
            triangles.len(),
            chair.variant
        );
        Some(Self { lo, hi, triangles })
    }
    fn measure(&self, body: &HumanAssembly, f: &Frame) -> [f32; 2] {
        let rig = body.activity_skin.as_ref().unwrap();
        let palette: Vec<_> = rig.palette.iter().map(|b| b.matrix(f)).collect();
        let mut peak = [0_f32; 2];
        for (&s, g) in &body.parts {
            if !matches!(
                s,
                HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top
            ) {
                continue;
            }
            for (&p, &k) in g.positions.iter().zip(&rig.parts[&s]) {
                let bone = digits::body_bone(rig.palette[k as usize].bones[0] as usize);
                if !matches!(bone, 5..=12) {
                    continue;
                }
                let mut v = palette[k as usize].transform_point3(Vec3::from(p));
                v.x = v.x.abs();
                let arm = usize::from(bone >= 9);
                if !(v.cmpge(self.lo).all() && v.cmple(self.hi).all()) {
                    continue;
                }
                let mut top = f32::NEG_INFINITY;
                let mut base = f32::INFINITY;
                for &[a, b, c] in &self.triangles {
                    let e = b - a;
                    let g = c - a;
                    let det = e.xz().perp_dot(g.xz());
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let d = v - a;
                    let t = d.xz().perp_dot(g.xz()) / det;
                    let u = e.xz().perp_dot(d.xz()) / det;
                    if t >= 0. && u >= 0. && t + u <= 1. {
                        let y = a.y + t * e.y + u * g.y;
                        top = top.max(y);
                        base = base.min(y);
                    }
                }
                peak[arm] = peak[arm].max((v.y - base).min(top - v.y));
            }
        }
        peak
    }
}

/// The chair blocked the first gesture. Its replacement planted the
/// elbow and lifted a rotated thumb 31 mm inside the wearer's shirt.
/// The final accepted clip, including articulated fingers, is the test.
#[test]
fn a_compact_response_still_moves_and_keeps_the_thumb_outside_the_shirt() {
    let mut scene =
        IndoorManifest::generate_with_humans(93003, IndoorLayout::Conference, 0.65, 0, 0.85)
            .unwrap();
    let cfg = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    let mut activity = policy();
    activity.locomotion_fraction = 0.;
    stage(&mut scene, &activity);
    scene.indoor_motion = cfg
        .effective_indoor_motion()
        .unwrap()
        .map(motion::IndoorMotionReport::new);
    select(&mut scene, &activity);
    let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
    motion::prepare_world(&mut scene, &mut geometry);
    humans::validate(&scene).unwrap();

    let (who, actor) = scene
        .humans
        .iter()
        .enumerate()
        .find(|(_, h)| h.seed == 1_702_615_953_611_218_326)
        .unwrap();
    let a = scene
        .supported_activities
        .iter()
        .find(|a| a.actor_id == actor.id)
        .unwrap();
    assert!(matches!(
        a.action,
        SupportedAction::Seated {
            hands: [SeatedHandMotion::Forearm, _]
        }
    ));
    let b = &geometry.humans[who];
    let clip = b.fast_clip.as_ref().unwrap();
    let chest = contact::RibCage::dressed_arms(b);
    let pads = Pads::new(&scene, actor).unwrap();
    let mut travel = 0_f32;
    let mut depth = 0_f32;
    for f in &clip.0 {
        assert!(f.joints[6].distance(b.local_joints[6]) < 1e-5);
        travel = travel.max(f.joints[7].distance(b.local_joints[7]));
        depth = depth.max(chest.depth(b, f)[1]);
        assert!(pads.measure(b, f).iter().all(|&v| v < 0.003));
    }
    eprintln!("FITTED_RESPONSE travel_m={travel} depth_m={depth}");
    assert!(travel > 0.06 && depth < 0.004);
}
