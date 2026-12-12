//! One recipe for fast-cast participants and already moving exercise
//! equipment. Moving the same exerciser between selection paths must not
//! change their tempo, exertion, or the phase of the first exposure.
use super::*;

pub(super) fn configure(
    support: &mut SupportedActivity,
    h: &IndoorHuman,
    scene: &IndoorManifest,
    policy: &HumanMotionConfig,
    seconds: f32,
) {
    let mut rng = stream(
        h.seed ^ scene.seed.rotate_left(17),
        u64::from_le_bytes(*b"FastTake"),
    );
    support.table_attention = TableAttention::sample(scene, h);
    let hz = match support.action {
        SupportedAction::Seated { .. } => rng.random_range(0.15..0.45),
        SupportedAction::Stretch => rng.random_range(0.08..0.23),
        SupportedAction::Pedal { .. } => rng.random_range(0.65..1.25),
        SupportedAction::BeltWalk => rng.random_range(0.63..1.02),
    };
    support.cycles = seconds * hz;
    support.cadence_variation = match support.action {
        SupportedAction::BeltWalk => rng.random_range(0.015..0.045),
        SupportedAction::Pedal { .. } => rng.random_range(0.04..0.12),
        _ => rng.random_range(0.08..0.22),
    };
    if support.action == SupportedAction::Stretch {
        let count = if scene.generator_version >= 372 { 6 } else { 3 };
        support.mat_flow = Some(
            [
                MatFlow::OverheadReach,
                MatFlow::SideBend,
                MatFlow::TrunkTurn,
                MatFlow::ChairPose,
                MatFlow::HipHinge,
                MatFlow::LateralWeightShift,
            ][rng.random_range(0..count)],
        );
    }
    if scene.generator_version >= 371 {
        support.start_cycle = rng.random();
        if matches!(support.action, SupportedAction::Seated { .. }) {
            support.seated_gesture = Some(SeatedGesture::sample(h.pose, &mut rng));
        }
    }
    if scene.generator_version >= 401 && matches!(support.action, SupportedAction::Seated { .. }) {
        let mut speech_rng = stream(
            h.seed ^ scene.seed.rotate_left(31),
            u64::from_le_bytes(*b"SeatTalk"),
        );
        if let Some(mut speech) = SeatedPhrases::sample(
            h,
            support,
            hz,
            policy.prompt_sampling.gesture,
            &mut speech_rng,
        ) {
            if scene.generator_version >= 402 {
                gesture::vary_waves(&mut speech.strokes, h.seed ^ scene.seed.rotate_left(31));
            }
            support.cycles = seconds / speech.period_s;
            support.seated_gesture = None;
            support.seated_phrases = Some(speech);
        }
    }
    if scene.generator_version >= 373
        && matches!(
            support.action,
            SupportedAction::Pedal { .. } | SupportedAction::BeltWalk
        )
    {
        let mut form_rng = stream(
            h.seed ^ scene.seed.rotate_left(31),
            u64::from_le_bytes(*b"CardForm"),
        );
        let (form, cadence) =
            CardioForm::sample(support.action, policy.energetic_fraction, &mut form_rng);
        support.cardio_form = Some(form);
        support.cycles = seconds * cadence;
    }
    if let SupportedAction::Seated { hands } = support.action {
        support.facial_motion = FacialMotion::sample(h, scene, seconds / support.cycles, false);
        support.fit_seated_hands(hands, h.meeting_table(scene).is_some());
    } else if scene.generator_version >= facial::TAKE_VERSION {
        support.facial_motion = Some(FacialMotion {
            seed: stream(
                h.seed ^ scene.seed.rotate_left(9),
                u64::from_le_bytes(*b"FaceMove"),
            )
            .random(),
            seconds,
            speaking: false,
            articulated: false,
        });
    }
}
