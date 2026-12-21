//! Check moving triangles against moving triangles. A bent finger can go
//! through a thigh with both the elbow and the wrist well clear of the knee.
use super::*;
use crate::scene::procedural_indoor::{
    humans::activity::equipment::DrivePart,
    humans::{
        self,
        activity::{binding::shoe_side, digits},
        poses::contact_tests::crosses,
        HumanAssembly, HumanSurface,
    },
    layout::IndoorManifest,
    materials::Surface,
    objects::{self, public::cardio},
};

struct Triangle {
    points: [Vec3; 3],
    lo: Vec3,
    hi: Vec3,
}

impl Triangle {
    fn new(points: [Vec3; 3]) -> Self {
        let [a, b, c] = points;
        Self {
            points,
            lo: a.min(b).min(c),
            hi: a.max(b).max(c),
        }
    }

    fn cuts(&self, b: &Self) -> bool {
        self.lo.cmplt(b.hi).all()
            && self.hi.cmpgt(b.lo).all()
            && (crosses(self.points, b.points, f32::NEG_INFINITY)
                || crosses(b.points, self.points, f32::NEG_INFINITY))
    }
}

fn limbs(body: &HumanAssembly, f: &Frame, hands_only: bool) -> (Vec<Triangle>, Vec<Triangle>) {
    let skin = body.activity_skin.as_ref().unwrap();
    let palette: Vec<_> = skin.palette.iter().map(|w| w.matrix(f)).collect();
    let mut arms = Vec::new();
    let mut legs = Vec::new();
    for (&s, g) in &body.parts {
        if !matches!(
            s,
            HumanSurface::Skin
                | HumanSurface::Trousers
                | HumanSurface::Shirt
                | HumanSurface::Top
                | HumanSurface::Seam
                | HumanSurface::Socks
                | HumanSurface::Shoes
                | HumanSurface::Sole
                | HumanSurface::ShoeDetail
        ) {
            continue;
        }
        let weights = &skin.parts[&s];
        let vertex = |k: u32| {
            let k = k as usize;
            palette[weights[k] as usize].transform_point3(Vec3::from(g.positions[k]))
        };
        for t in g.indices.as_chunks::<3>().0 {
            let owns = |k: u32| {
                digits::body_bone(skin.palette[weights[k as usize] as usize].bones[0] as usize)
            };
            let joints = t.map(owns);
            if joints.into_iter().any(|b| {
                matches!(b, 7 | 8 | 11 | 12) || (!hands_only && matches!(b, 5 | 6 | 9 | 10))
            }) {
                arms.push(Triangle::new(t.map(vertex)));
            } else if joints.into_iter().any(|b| (13..=20).contains(&b)) {
                legs.push(Triangle::new(t.map(vertex)));
            }
        }
    }
    assert!(!arms.is_empty() && !legs.is_empty());
    (arms, legs)
}

fn rubs(arms: &[Triangle], legs: &[Triangle]) -> bool {
    let lo = arms.iter().fold(Vec3::INFINITY, |a, t| a.min(t.lo));
    let hi = arms.iter().fold(Vec3::NEG_INFINITY, |a, t| a.max(t.hi));
    legs.iter()
        .filter(|t| t.lo.cmplt(hi).all() && t.hi.cmpgt(lo).all())
        .any(|leg| arms.iter().any(|arm| arm.cuts(leg)))
}

fn intersects(body: &HumanAssembly, f: &Frame, hands_only: bool) -> bool {
    let (arms, legs) = limbs(body, f, hands_only);
    rubs(&arms, &legs)
}

// The saddle and the tops of the pedals are intentional contacts.
// Check trousers, socks and shoes against the rest of the machine,
// using the same pivots and phase as the driven equipment.
fn check_drive(scene: &IndoorManifest, machine: &objects::Assembly, t: f32, legs: &[Triangle]) {
    let station = &scene.objects[scene.supported_activities[0].support_id];
    let mut crank = false;
    let mut wheel = false;
    for ((surface, label), mesh) in &machine.parts {
        if *surface == Surface::Leather || label.contains("#drive_pedal") {
            continue;
        }
        let drive = DrivePart::new(scene, station, label);
        crank |= drive.is_some() && label.ends_with("#drive_crank");
        wheel |= drive.is_some() && label.ends_with("#drive_wheel");
        let tf = drive.map_or(bevy::prelude::Transform::IDENTITY, |d| d.transform(t));
        let points = mesh
            .positions
            .iter()
            .map(|&p| {
                // Equipment faces +Z while a seated rider faces -Z.
                tf.transform_point(Vec3::from(p)) * Vec3::new(-1., 1., -1.)
            })
            .collect::<Vec<_>>();
        let part = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|tri| Triangle::new(tri.map(|k| points[k as usize])))
            .collect::<Vec<_>>();
        assert!(
            !rubs(&part, legs),
            "station {} {label} {surface:?} t={t}",
            station.seed
        );
    }
    assert!(wheel && crank);
}

fn rest(body: &HumanAssembly) -> Frame {
    Frame {
        joints: body.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        fingers: [None, None],
        face: None,
        head: body.local_head_rotation,
    }
}

#[test]
fn a_low_hand_clears_the_moving_hips_and_thighs() {
    for (room, person) in [
        (7_200_015, 7_357_432_929_940_108_627),
        (7_200_055, 3_824_553_164_879_702_233),
        (7_200_079, 697_719_669_161_242_395),
    ] {
        let scene =
            IndoorManifest::furnished_fixture(549, room, IndoorLayout::Mixed, 0.65, 0.45).unwrap();
        let h = scene.wearer(person);
        assert_eq!(h.pose, HumanPoseKind::StandingWalking);
        let body = humans::body::build_gesturing(h);
        assert!(!intersects(&body, &rest(&body), true), "{room} bind pose");
        let mut take = walking::walk_version(h, room, 549);
        take.sample_gestures(room, h, 180, 549);
        let clip = take.clip_at_version(180, h, &body, 549);
        let ankles = [body.local_joints[15], body.local_joints[19]];
        let mut soles = [vec![], vec![]];
        for (&surface, mesh) in &body.parts {
            if matches!(
                surface,
                HumanSurface::Sole | HumanSurface::Shoes | HumanSurface::ShoeDetail
            ) {
                for &p in &mesh.positions {
                    let v = Vec3::from(p);
                    soles[shoe_side(v, ankles)].push(v);
                }
            }
        }
        let mut stride = 0.0_f32;
        for i in 0..=24 {
            let f = clip.normalized(i as f32 / 24.);
            assert!(!intersects(&body, &f, true), "{room} step {i}");
            let mut ground = f32::INFINITY;
            for (side, shoe) in soles.iter().enumerate() {
                let m = f.bones[15 + side * 4];
                for &point in shoe {
                    ground = ground.min(m.transform_point3(point).y);
                }
            }
            assert!(ground.abs() < 0.002, "{room} ground {ground}");
            stride = stride.max((f.joints[15].z - f.joints[19].z).abs());
        }
        assert!(stride > 0.18, "{room} stride {stride}");
    }
}

#[test]
fn riders_track_the_pedals_without_folding_their_wrists_or_striking_a_sleeve() {
    for (room, person) in [
        (93_540, 17_165_720_891_253_652_562),
        (94_329, 15_632_614_748_567_510_454),
        (97_300, 9_671_746_130_774_225_977),
        (97_369, 814_794_596_256_433_721),
        (751_249, 5_795_091_095_365_179_267),
        (97_250, 2_471_698_909_281_131_807),
        // A steep, narrow stem and a tall grip close to the rider.
        (94_149, 16_746_891_646_836_513_214),
        (97_668, 9_256_760_759_220_801_537),
    ] {
        let mut scene =
            IndoorManifest::furnished_fixture(548, room, IndoorLayout::CyclingStudio, 0.65, 1.)
                .unwrap();
        let h = scene.wearer(person);
        assert_eq!(h.pose, HumanPoseKind::Cycling);
        let body = humans::body::build_gesturing(h);
        let mut a = SupportedActivity::sample(h, 1.).unwrap();
        assert!(fit_pedals(&mut a, h, &body.local_joints));
        a.cardio_form = Some(CardioForm {
            effort: 0.99,
            attention: CardioAttention::Ahead,
        });
        a.start_cycle = 0.;
        a.cadence_variation = 0.;
        let clip = Clip::new(&a, h, &body);
        let mut machine = objects::Assembly::default();
        cardio::driven_station(
            &mut machine,
            &scene.objects[a.support_id],
            scene.generator_version,
        );
        scene.supported_activities = vec![a.clone()];
        assert!(!intersects(&body, &rest(&body), false), "{room} resting");
        let mut travel = 0.0_f32;
        for i in 0..=24 {
            let t = i as f32 / (24. * a.cycles);
            let f = clip.at(a.phase(t));
            let (arms, legs) = limbs(&body, &f, false);
            check_drive(&scene, &machine, t, &legs);
            assert!(!rubs(&arms, &legs), "{room} step {i}");
            for (arm, leg) in [(5, 13), (9, 17)] {
                let wrist = f.joints[arm + 2];
                let forearm = wrist - f.joints[arm + 1];
                let hand = f.joints[arm + 3] - wrist;
                assert!(f.joints[arm].z - wrist.z > 0.1, "{room} step {i}");
                assert!(
                    forearm.angle_between(hand).to_degrees() < 57.,
                    "{room} step {i}"
                );
                let ankle = f.joints[leg + 2];
                assert!(
                    (f.joints[leg + 1].x - ankle.x).abs() < 0.08,
                    "{room} step {i}"
                );
                travel = travel.max(ankle.distance(body.local_joints[leg + 2]));
            }
        }
        assert!(travel > 0.18, "{room} pedal travel {travel}");
    }
}

#[test]
fn short_turns_clear_the_supporting_shoe_without_a_lunge() {
    // One tight pivot and one short segment ending at a stop. Exercise the
    // actual motion planner, then check both skinning keys and interpolations.
    for (seed, id) in [
        (8_328_039, 3_300_333_210_583_219_622),
        (8_328_044, 4_890_490_483_469_643_201),
    ] {
        let mut room =
            IndoorManifest::furnished_fixture(549, seed, IndoorLayout::Mixed, 0.65, 0.45).unwrap();
        let config = HumanMotionConfig {
            engine: HumanMotionEngine::Procedural,
            fraction: 1.,
            locomotion_fraction: 0.85,
            frames: 180,
            ..Default::default()
        };
        crate::human_motion::planning::prepare_scene(&mut room, &config).unwrap();
        let h = room.wearer(id);
        let take = room
            .fast_human_motion
            .as_ref()
            .unwrap()
            .actors
            .iter()
            .find(|a| a.actor_id == h.id && a.action == Action::Walk)
            .unwrap();
        let body = humans::body::build_gesturing(h);
        let clip = take.clip_at_version(180, h, &body, 549);
        let ankles = [body.local_joints[15], body.local_joints[19]];
        let mut shoes: [Vec<Triangle>; 2] = Default::default();
        for (&s, g) in &body.parts {
            if !matches!(s, HumanSurface::Sole | HumanSurface::Shoes) {
                continue;
            }
            let (faces, trailing) = g.indices.as_chunks::<3>();
            assert!(trailing.is_empty());
            for face in faces {
                let p = face.map(|i| Vec3::from(g.positions[i as usize]));
                let side = shoe_side(p[0], ankles);
                shoes[side].push(Triangle::new(p));
            }
        }
        let [left, right] = shoes;
        assert!(!left.is_empty() && !right.is_empty());
        let mut transformed = Vec::with_capacity(right.len());
        let mut tallest = 0f32;
        let mut lowest = f32::INFINITY;
        let mut longest = 0f32;
        for k in 0..=358 {
            let f = clip.normalized(k as f32 / 358.);
            tallest = tallest.max(f.joints[0].y);
            lowest = lowest.min(f.joints[0].y);
            longest = longest.max(f.joints[15].xz().distance(f.joints[19].xz()));
            let local = f.bones[15].inverse() * f.bones[19];
            transformed.clear();
            transformed.extend(
                right
                    .iter()
                    .map(|t| Triangle::new(t.points.map(|v| local.transform_point3(v)))),
            );
            assert!(
                !rubs(&left, &transformed),
                "{seed} overlapping shoes at {k}/358"
            );
            if k % 9 == 0 {
                assert!(
                    !intersects(&body, &f, true),
                    "{seed} passing hand at {k}/358"
                );
            }
        }
        assert!(longest < 0.45 * h.stature, "{seed} split {longest}");
        assert!(
            tallest - lowest < 0.065 * h.stature,
            "{seed} hip range {}",
            tallest - lowest
        );
    }
}

#[test]
fn a_visitor_can_wait_with_an_arm_down_without_reaching_into_their_clothes() {
    // An occupied chair with no desk, worktop or focus partner. The hand
    // can rest on a knee, drop beside the chair or meet the armrest.
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let mut changed = 0;
    let mut frames = 0;
    for (seed, layout, person) in [
        (7200029, IndoorLayout::Mixed, 4_482_988_897_977_492_741),
        (7200391, IndoorLayout::Mixed, 13_823_892_711_957_898_513),
        (7201060, IndoorLayout::Mixed, 5_802_422_544_683_631_962),
        (7202515, IndoorLayout::Cafeteria, 12_074_740_375_131_819_000),
        (7202556, IndoorLayout::Classroom, 9_345_545_729_563_916_678),
        (
            7202944,
            IndoorLayout::CyclingStudio,
            11_637_724_854_255_241_047,
        ),
    ] {
        let make = |v| IndoorManifest::furnished_fixture(v, seed, layout, 0.65, 0.45).unwrap();
        let old = make(549);
        let mut room = make(550);
        let before = old.wearer(person);
        let i = room.wearer_index(person);
        let h = &room.humans[i];
        assert_eq!(before.position, h.position);
        assert_eq!(before.chair, h.chair);
        assert_eq!(before.stature, h.stature);
        assert_eq!(before.yaw, h.yaw);
        assert!(h.pose.seated() && h.worktop_contact.is_none());
        assert!(room.objects[h.chair.unwrap()].interaction_target.is_none());
        let low = |h: &humans::IndoorHuman| {
            [7, 11]
                .into_iter()
                .any(|k| h.joints[k].y - h.joints[0].y < 0.245 * h.stature / 1.75)
        };
        if h.joints != before.joints {
            assert!(low(h), "{seed}");
            changed += 1;
        }
        if seed == 7200029 {
            assert_eq!(h.pose, humans::HumanPoseKind::SeatedListening);
        }
        let rest_body = humans::body::build_gesturing(h);
        assert!(
            !intersects(&rest_body, &rest(&rest_body), false),
            "{seed} rest"
        );
        assert_eq!(make(550).wearer(person), h);
        let id = h.id;
        let geometry = super::desks::prepare_seated_motion(&mut room, true);
        let activity = room
            .supported_activities
            .iter()
            .find(|a| a.actor_id == id)
            .unwrap();
        let body = &geometry.humans[i];
        let clip = body.fast_clip.as_ref().unwrap();
        for sample in 0..=32 {
            let f = clip.at(activity.phase(sample as f32 / 32.));
            assert!(!intersects(body, &f, false), "{seed} phase {sample}");
            frames += 1;
        }
    }
    assert!(changed >= 5);
    assert_eq!(frames, 198);
}

// Check all trouser triangles here, including those supported by the pelvis
// itself. The arm-vs-leg test intentionally classifies by limb bones only.
#[test]
fn pressure_stays_on_the_saddle_through_a_pedal_stroke() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    for (room, person) in [
        (93_568, 12_483_574_047_258_005_706),
        (94_725, 17_319_046_683_101_540_441),
        (94_730, 2_475_674_237_882_089_193),
        (94_783, 6_237_524_261_376_866_722),
        (94_785, 5_306_909_147_078_175_508),
        (97_288, 12_215_887_552_199_556_080),
    ] {
        let scene = IndoorManifest::furnished_fixture(
            cardio::HANDLE_VERSION,
            room,
            IndoorLayout::CyclingStudio,
            0.65,
            1.,
        )
        .unwrap();
        let h = scene.wearer(person);
        let body = humans::body::build_gesturing(h);
        let seat = h.exercise_support().unwrap().cycle().unwrap().saddle;
        let mut a = SupportedActivity::sample(h, 1.).unwrap();
        assert!(fit_pedals(&mut a, h, &body.local_joints));
        let clip = Clip::new(&a, h, &body);
        let mut machine = objects::Assembly::default();
        cardio::driven_station(
            &mut machine,
            &scene.objects[a.support_id],
            scene.generator_version,
        );
        let mut cushion = Vec::new();
        for ((surface, _), g) in &machine.parts {
            if *surface == Surface::Leather {
                cushion.extend(g.indices.as_chunks::<3>().0.iter().map(|t| {
                    Triangle::new(t.map(|k| {
                        let [x, y, z] = g.positions[k as usize];
                        // Leave twelve millimetres of upholstery compliance.
                        Vec3::new(-x, y - 0.012, -z) - seat
                    }))
                }));
            }
        }
        assert!(!cushion.is_empty());
        let skin = body.activity_skin.as_ref().unwrap();
        let g = &body.parts[&HumanSurface::Trousers];
        let weights = &skin.parts[&HumanSurface::Trousers];
        for i in 0..=32 {
            let f = clip.normalized(i as f32 / 32.);
            let palette: Vec<_> = skin.palette.iter().map(|b| b.matrix(&f)).collect();
            let cloth: Vec<_> = g
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    Triangle::new(t.map(|v| {
                        let k = v as usize;
                        palette[weights[k] as usize].transform_point3(Vec3::from(g.positions[k]))
                            - seat
                    }))
                })
                .filter(|t| {
                    t.lo.cmplt(Vec3::splat(0.18)).all() && t.hi.cmpgt(Vec3::splat(-0.18)).all()
                })
                .collect();
            assert!(!rubs(&cushion, &cloth), "{room} step {i} saddle");
            // At least one loaded contact on the platform. Merely touching
            // the nose of the saddle with the extended leg is insufficient.
            let mut gap = f32::INFINITY;
            for x in [-0.036, 0., 0.036] {
                for z in [0., 0.043, 0.073] {
                    let origin = Vec3::new(x, -0.15, z);
                    for t in &cloth {
                        if let Some(d) = ray_triangle(origin, Vec3::Y, t.points) {
                            gap = gap.min(d - 0.15);
                        }
                    }
                }
            }
            assert!(
                (-0.012..0.016).contains(&gap),
                "{room} step {i} saddle gap {gap}"
            );
            assert!(!intersects(&body, &f, false), "{room} step {i} sleeve");
            for leg in [13, 17] {
                let knee = f.joints[leg + 1];
                let thigh = f.joints[leg] - knee;
                assert!(thigh.z > 0.17 * thigh.length(), "{room} step {i} knee");
            }
        }
    }
}
