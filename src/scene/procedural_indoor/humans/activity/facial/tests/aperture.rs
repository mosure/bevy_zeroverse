use super::*;
use crate::scene::procedural_indoor::humans::body;

#[derive(Default, Copy, Clone)]
struct Exposure {
    zones: [u32; 5],
    iris: u32,
    pupil: u32,
}
impl Exposure {
    fn area(self) -> u32 {
        self.zones.iter().sum()
    }
}

// Sample the first surface over both entire orbits at a fifth of a millimetre.
// Unlike a center ray, this sees gaps in the lid away from the pupil and at the corners.
fn exposed(body: &HumanAssembly, frame: &pose::Frame, yaw: f32) -> [Exposure; 2] {
    let skin = body.activity_skin.as_ref().unwrap();
    let rig = body.facial_rig.as_ref().unwrap();
    let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(frame)).collect();
    let inverse = (rig.head * Quat::from_rotation_y(yaw)).inverse();
    const W: usize = 180;
    const H: usize = 120;
    let centre = (rig.eyes[0] + rig.eyes[1]) * 0.5;
    let centers = rig.eyes.map(|p| inverse * (p - centre) * 5000.);
    let mut depth = [(); 2].map(|_| vec![(f32::INFINITY, None); W * H]);
    let optics = rig.optics.unwrap().0;
    for surface in [HumanSurface::Skin, HumanSurface::Eye] {
        let Some(g) = body.parts.get(&surface) else {
            continue;
        };
        let positions: Vec<_> = g
            .positions
            .iter()
            .zip(&skin.parts[&surface])
            .map(|(p, &i)| {
                inverse
                    * (matrices[usize::from(i)].transform_point3(Vec3::from(*p)) - centre)
                    * 5000.
            })
            .collect();
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| positions[i as usize]);
            let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
            if lo.y > 70. || hi.y < -70. {
                continue;
            }
            // Do not let a gesturing hand occlude the subject of this test.
            if hi.z < -300. || lo.z > 300. {
                continue;
            }
            for (j, &ctr) in centers.iter().enumerate() {
                let o = Vec2::new((W as f32 - 1.) * 0.5, (H as f32 - 1.) * 0.5) - ctr.truncate();
                let low = (lo.truncate() + o).ceil().max(Vec2::ZERO);
                let high = (hi.truncate() + o)
                    .floor()
                    .min(Vec2::new(W as f32 - 1., H as f32 - 1.));
                if low.cmpgt(high).any() {
                    continue;
                }
                let (ab, ac) = (b - a, c - a);
                let det = ab.truncate().perp_dot(ac.truncate());
                if det >= -1e-6 {
                    continue;
                }
                for y in low.y as usize..=high.y as usize {
                    for x in low.x as usize..=high.x as usize {
                        let q = Vec2::new(x as f32, y as f32) - o - a.truncate();
                        let u = q.perp_dot(ac.truncate()) / det;
                        let v = ab.truncate().perp_dot(q) / det;
                        if u.min(v) < 0. || u + v > 1. {
                            continue;
                        }
                        let z = a.z + u * ab.z + v * ac.z;
                        let hit = &mut depth[j][y * W + x];
                        if z < hit.0 {
                            let radius = (surface == HumanSurface::Eye).then(|| {
                                let [r, s, t] = tri.map(|i| Vec2::from(g.uvs[i as usize]));
                                let uv = r + u * (s - r) + v * (t - r);
                                (uv - 0.5).length()
                                    * 2.
                                    * crate::scene::procedural_indoor::humans::eyes::CHART_EXTENT
                            });
                            *hit = (z, radius);
                        }
                    }
                }
            }
        }
    }
    depth.map(|d| {
        let mut n = Exposure::default();
        for (i, (_, eye)) in d.into_iter().enumerate() {
            if let Some(r) = eye {
                n.zones[(i % W) * 5 / W] += 1;
                n.iris += u32::from(r < 1.);
                n.pupil += u32::from(r < optics.pupil_fraction);
            }
        }
        n
    })
}

fn check(seed: u64, activity: HumanPoseKind, legacy: bool, report: bool) {
    let mut h = sample_person(
        seed,
        seed as usize,
        Vec3::ZERO,
        0.,
        activity,
        activity.seated().then_some(0),
        false,
    );
    if legacy {
        h.appearance.as_mut().unwrap().face.portrait = None;
    }
    crate::scene::procedural_indoor::humans::eyes::attend_to_hands(&mut h);
    let body = body::build_expressive(&h);
    let rig = body.facial_rig.as_ref().unwrap();
    let fr = |blink, squint| pose::Frame {
        joints: body.local_joints.clone().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        fingers: Default::default(),
        face: Some(Box::new(rig.matrices(
            Action {
                blink,
                squint,
                smile: squint * 0.8,
                ..default()
            },
            Mat4::IDENTITY,
        ))),
        head: body.local_head_rotation,
    };
    for yaw in [0., 0.52] {
        let [open, partial, near, closed] = [0., 0.5, 0.95, 1.].map(|blink| {
            let a = exposed(&body, &fr(blink, 0.), yaw);
            if report {
                println!(
                    "APERTURE {}",
                    serde_json::json!({"seed":seed,"blink":blink,"yaw":yaw,"closure":rig.closure,
                 "v":a.map(|s|s.zones),"iris":a.map(|s|s.iris),"pupil":a.map(|s|s.pupil)})
                );
            }
            a
        });
        let smiling = exposed(&body, &fr(0., 1.), yaw);
        let closed_smile = exposed(&body, &fr(1., 1.), yaw);
        for eye in 0..2 {
            let area = open[eye].area() as f32;
            assert!(
                area > 600.,
                "seed {seed} yaw {yaw} eye {eye} open area {area}"
            );
            if legacy {
                continue;
            }
            assert!(
                open[eye].pupil > 20,
                "seed {seed} yaw {yaw} eye {eye} hidden pupil"
            );
            let ratio = smiling[eye].area() as f32 / area;
            if report {
                println!(
                    "SQUINT {seed} {eye} {yaw} {ratio:.4} {}",
                    smiling[eye].pupil
                );
            }
            assert!(
                (0.66..1.).contains(&ratio) && smiling[eye].pupil > 20,
                "{seed} {eye} {yaw}: ratio {ratio}, pupil {}",
                smiling[eye].pupil
            );
            assert_eq!(closed_smile[eye].zones, closed[eye].zones);
            let half = partial[eye].area() as f32 / area;
            assert!(
                (0.35..0.69).contains(&half),
                "seed {seed} yaw {yaw} eye {eye} half {half}"
            );
            for v in [near[eye], closed[eye]] {
                let gap = v.area() as f32 / area;
                assert!(
                    gap < if yaw == 0. { 0.035 } else { 0.085 },
                    "seed {seed} yaw {yaw} eye {eye} exposed {gap}"
                );
            }
        }
    }
}
#[test]
fn complete_blinks_close_both_corners_and_preserve_partial_blinks() {
    for seed in [0, 8, 18, 43, 49, 83, 94, 228, 368, 456] {
        check(seed, HumanPoseKind::SeatedTalking, false, false);
    }
}

#[test]
fn lowering_the_lids_for_a_near_task_preserves_fixation_and_blink_contact() {
    for activity in [
        HumanPoseKind::StandingReading,
        HumanPoseKind::StandingPreparing,
        HumanPoseKind::SeatedWorking,
    ] {
        for seed in [1, 3, 4] {
            check(seed, activity, false, false);
        }
    }
}

#[test]
#[ignore = "full-aperture sweep of seeded fitted blinks, including oblique views"]
fn measure_fitted_aperture() {
    let count = std::env::var("ZV_EYE_COUNT").map_or(96, |s| s.parse().unwrap());
    let legacy = std::env::var_os("ZV_PORTRAIT_LEGACY").is_some();
    for seed in 0..count {
        check(seed, HumanPoseKind::SeatedTalking, legacy, true);
    }
}

#[test]
#[ignore = "fitted orbit and pupil visibility across contrasting activities"]
fn measure_near_and_far_attention() {
    let legacy = std::env::var_os("ZV_PORTRAIT_LEGACY").is_some();
    for activity in [
        HumanPoseKind::StandingReading,
        HumanPoseKind::StandingPreparing,
        HumanPoseKind::SeatedWorking,
        HumanPoseKind::SeatedTalking,
    ] {
        let mut hidden = 0;
        for seed in 0..64 {
            let mut h = sample_person(
                seed,
                seed as usize,
                Vec3::ZERO,
                0.,
                activity,
                activity.seated().then_some(0),
                false,
            );
            if legacy {
                h.appearance.as_mut().unwrap().face.portrait = None;
            }
            crate::scene::procedural_indoor::humans::eyes::attend_to_hands(&mut h);
            let b = body::build_expressive(&h);
            let rig = b.facial_rig.as_ref().unwrap();
            let fr = pose::Frame {
                joints: b.local_joints.clone().try_into().unwrap(),
                bones: [Mat4::IDENTITY; 21],
                fingers: default(),
                face: None,
                head: rig.head,
            };
            let (optics, target) = rig.optics.unwrap();
            let pitch = target.y.atan2(target.xz().length());
            let disk = std::f32::consts::PI
                * (optics.iris_radius_m * 5000. * optics.pupil_fraction).powi(2);
            let v = exposed(&b, &fr, 0.);
            let pupil = v.map(|e| e.pupil as f32 / disk);
            let iris = v.map(|e| e.iris as f32 / e.area() as f32);
            let area = v.map(|e| e.area());
            hidden += pupil.iter().filter(|&&p| p < 0.05).count();
            println!("ATTEND {activity:?} {seed} {pitch:.3} {pupil:.3?} {iris:.3?} {area:?}");
        }
        println!("HIDDEN {activity:?} {hidden} / 128");
        if !legacy {
            assert_eq!(hidden, 0, "{activity:?}");
        }
    }
}
