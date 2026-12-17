//! Test real fingers and trouser surfaces. A negative vertical distance alone
//! would also count a hand hanging safely down beside the leg.
use super::*;
use crate::scene::procedural_indoor::humans::{
    activity::digits::body_bone,
    poses::{contact_tests::crosses, lap::palm_down},
};

impl LapSurface {
    fn hand_intersects(&self, body: &HumanAssembly) -> bool {
        let binding = body.activity_skin.as_ref().unwrap();
        let skin = &body.parts[&HumanSurface::Skin];
        let attached = &binding.parts[&HumanSurface::Skin];
        for face in skin.indices.as_chunks::<3>().0 {
            if !face.iter().any(|&i| {
                let entry = binding.palette[attached[i as usize] as usize];
                matches!(body_bone(entry.bones[0] as usize), 7 | 11)
            }) {
                continue;
            }
            let p = face.map(|v| Vec3::from(skin.positions[v as usize]));
            let lo = p[0].min(p[1]).min(p[2]);
            let hi = p[0].max(p[1]).max(p[2]);
            for x in Self::cell(lo.x)..=Self::cell(hi.x) {
                for z in Self::cell(lo.z)..=Self::cell(hi.z) {
                    let Some(candidates) = self.0.get(&(x, z)) else {
                        continue;
                    };
                    for &q in candidates {
                        let min = q[0].min(q[1]).min(q[2]);
                        let max = q[0].max(q[1]).max(q[2]);
                        if min.cmpgt(hi).any() || max.cmplt(lo).any() {
                            continue;
                        }
                        if crosses(p, q, f32::NEG_INFINITY) || crosses(q, p, f32::NEG_INFINITY) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

#[test]
fn fitting_to_a_near_desk_keeps_both_hands_clear_of_the_trousers() {
    for (layout, seed, seat) in [
        (IndoorLayout::Conference, 93011, 10),
        (IndoorLayout::Coworking, 549, 36),
        (IndoorLayout::Coworking, 552, 19),
        (IndoorLayout::Coworking, 555, 2),
    ] {
        let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
        assert!(room.objects[seat].interaction_target.is_some());
        let person = room
            .humans
            .iter()
            .find(|h| h.chair == Some(seat))
            .expect("retained sitter");
        let body = build_gesturing(person);
        assert!(
            !LapSurface::new(&body).hand_intersects(&body),
            "{layout:?} {seed}"
        );
    }
}

#[test]
fn resting_fingers_open_in_the_palm_plane_and_bend_around_the_lap() {
    let mut room =
        IndoorManifest::generate_with_humans(93011, IndoorLayout::Conference, 0.65, 0, 0.75)
            .unwrap();
    let (mut lap, mut desk) = (0, 0);
    for h in room.humans.iter().filter(|h| h.pose.seated()) {
        let body = build_gesturing(h);
        let hands = body.hand_rig.as_ref().unwrap();
        for (arm, hand) in hands.iter().enumerate() {
            let planted = h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]);
            if !planted && !palm_down(h, &body.local_joints, arm) {
                continue;
            }
            let k = 7 + arm * 4;
            let axis = (body.local_joints[k + 1] - body.local_joints[k]).normalize();
            let points = hand.anchors();
            let across = (points[4][0] - points[1][0])
                .reject_from_normalized(axis)
                .normalize();
            let up = axis.cross(across) * if arm == 0 { 1. } else { -1. };
            if planted {
                desk += 1;
                let [close, open] = [0., 1.].map(|amount| {
                    let mut posed = h.clone();
                    posed.pose_program.as_mut().unwrap().resting_spread = Some([amount; 2]);
                    let posed = build_gesturing(&posed);
                    let anchors = posed.hand_rig.as_ref().unwrap()[arm].anchors();
                    for ([base, next], [knuckle, _]) in anchors[1..].iter().zip(&points[1..]) {
                        assert!(base.distance(*knuckle) < 1e-5);
                        assert!((base.y - next.y).abs() < 1e-5);
                    }
                    across.dot(anchors[4][1] - anchors[1][1])
                });
                assert!(open > close + 0.005, "{open} vs {close}");
            } else {
                lap += 1;
                let mean = points[1..]
                    .iter()
                    .map(|[a, b]| (-up.dot((*b - *a).normalize())).asin().to_degrees())
                    .sum::<f32>()
                    / 4.;
                assert!((3.0..28.).contains(&mean), "mean finger flexion {mean}");
            }
        }
    }
    assert!(desk >= 2 && lap >= 2);
    let h = room.humans.iter_mut().find(|h| h.pose.seated()).unwrap();
    h.pose_program.as_mut().unwrap().resting_spread = Some([f32::NAN, 0.]);
    assert!(crate::scene::procedural_indoor::humans::validate(&room)
        .unwrap_err()
        .contains("hand pose"));
}
