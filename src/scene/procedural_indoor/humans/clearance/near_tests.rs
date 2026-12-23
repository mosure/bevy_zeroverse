use super::*;
use crate::scene::procedural_indoor::objects::audit::fixture;

#[test]
fn yaw_rejection_keeps_every_padded_person_and_prop_contact() {
    let mut seat = fixture(ObjectKind::Chair, 721);
    let mut person = sample_person(
        392,
        1,
        Vec3::new(-4.6, 0.135, 11.65),
        0.,
        HumanPoseKind::SeatedWorking,
        Some(0),
        false,
    );
    // The largest corner can be behind or to one side of the root.
    person.bounds_min = Vec3::new(-0.24, -0.04, -0.84);
    person.bounds_max = Vec3::new(0.84, 1.24, 0.18);
    seat.position = person.position;
    for i in 0..256 {
        person.yaw = i as f32 * std::f32::consts::TAU / 256.;
        seat.yaw = -person.yaw;
        seat.size = Vec3::new(0.68, 0.9, if i % 2 == 0 { 0.68 } else { 0.25 });
        for axis in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            let center =
                |(lo, hi): (Vec3, Vec3), gap: f32| (lo + hi) * 0.5 + axis * ((hi - lo) * 0.5 + gap);
            let probe = |bounds, gap| {
                let p = center(bounds, gap);
                (p, p)
            };
            for gap in [-0.001, 0., 0.00999, 0.01, 0.01001, 0.1, 3.] {
                let human = person.bounds();
                let point = probe(human, gap);
                let candidate = person_near(&person, point);
                if near_furniture(human, point) {
                    assert_eq!(candidate, Some(human));
                } else if gap > 2. {
                    assert!(candidate.is_none());
                }
                let expected = seat.bounds();
                let point = probe(expected, gap);
                assert_eq!(
                    fixture_near(&seat, point),
                    near_furniture(point, expected).then_some(expected)
                );
            }
        }
    }
}

#[test]
fn pitched_decks_do_not_use_the_origin_of_a_standing_person() {
    let mut user = sample_person(
        487,
        1,
        Vec3::ZERO,
        0.6,
        HumanPoseKind::SeatedWorking,
        Some(0),
        false,
    );
    user.bounds_min = Vec3::new(-0.2, 0., -0.22);
    user.bounds_max = Vec3::new(0.2, 1.84, 0.22);
    user.pose_program.as_mut().unwrap().exercise = Some(exercise::ExerciseSupport::Treadmill {
        station: 0,
        center_m: Vec3::new(0., 0.24, 0.6),
        pitch_radians: 0.16,
        usable_m: Vec2::new(0.65, 1.8),
    });
    let (lo, hi) = user.bounds();
    let edge = (hi - Vec3::splat(0.01), hi);
    assert!(separated(user.position, 0.22, edge));
    assert_eq!(person_near(&user, edge), Some((lo, hi)));
}
