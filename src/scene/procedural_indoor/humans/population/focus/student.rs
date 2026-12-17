//! Briefly look down at the student's own work, from the seated posture.
//! This is a fixation in the initial layout, never a constraint on an
//! animated prop or a continuously tracked attachment to the book.
use super::*;
use crate::scene::procedural_indoor::{
    clutter::tabletop::pad,
    materials::{paper, variants, Surface},
    objects::literature,
};

pub(super) fn choice(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    sight: &mut sight::Sightlines,
) -> Option<(Look, Vec3)> {
    let p = h.pose_program.as_ref()?;
    if p.hand_fixation.is_some() || p.exercise.is_some() {
        return None;
    }
    let chance = match h.pose {
        HumanPoseKind::SeatedWorking => 0.74,
        HumanPoseKind::SeatedListening => 0.48,
        _ => return None,
    };
    let seat = h.chair?;
    let desk = scene
        .objects
        .get(scene.objects.get(seat)?.interaction_target?)?;
    if !scene.has_study_places(desk) {
        return None;
    }
    let mut r = stream(h.seed, u64::from_le_bytes(*b"PageLook"));
    if !r.random_bool(chance) {
        return None;
    }
    let page = scene.objects.iter().find(|o| {
        o.interaction_target == Some(seat)
            && o.support == Some(desk.id)
            && matches!(o.kind, ObjectKind::Notebook | ObjectKind::Notepad)
    })?;
    let u = r.random_range(0.32..0.68);
    let v = r.random_range(0.22..0.60);
    // Layout precedes any appearance intervention. Choose a mark on the
    // original sheet without baking pixels or posing people again on a restyle.
    let book = (page.kind == ObjectKind::Notebook)
        .then(|| literature::parameters_at(page, scene.generator_version));
    let (slot, x) = match book.as_ref() {
        Some(b) if !b.opened => return None,
        Some(_) => (
            paper::spread_slot(page.seed),
            0.5 + if r.random() { u * 0.5 } else { -u * 0.5 },
        ),
        None => (
            variants::object_slot(Surface::PrintedPaper, page.seed, page.finish_seed),
            u,
        ),
    };
    let content = variants::content_seed(scene.seed, Surface::PrintedPaper, slot);
    let mark = |x, y| paper::reading_point(content, book.is_some(), Vec2::new(x, y));
    let mut focus = Focus::new(h)?;
    let local = h.transform().compute_affine().inverse();
    let mut try_point = |uv: Vec2| {
        let at = if let Some(b) = &book {
            literature::spread::Spread::new(page, b)
                .leaf(b, uv.x >= 0.5, (uv.x * 2. - 1.).abs(), uv.y)
                .0
        } else {
            pad::parameters(page).point(uv.x, uv.y)
        };
        let target = page.transform().transform_point(at);
        let look = aim_at_page(&mut focus, target, &mut r)?;
        // Sightlines excludes the reader's own bounds. A lifted wrist can
        // hide just one side of a line of writing from one eye.
        let head = focus.base * Quat::from_euler(EulerRot::YXZ, look.yaw, look.pitch, focus.roll);
        let right = head * Vec3::X * (0.035 * focus.scale);
        let point = local.transform_point3(target);
        let clear = [look.eyes - right, look.eyes + right]
            .into_iter()
            .all(|eye| {
                clear_arm_path(h, local.transform_point3(eye), point)
                    && sight.visible_object(scene, h, page.id, eye, target)
            });
        clear.then_some((look, point))
    };
    let first = mark(x, v);
    try_point(first).or_else(|| {
        // One alternative on the other side, nearer the far edge of the
        // sheet. Do not move hands or deepen the permitted neck bend.
        let other = mark(if first.x < 0.5 { 0.76 } else { 0.24 }, 0.20);
        if first.distance_squared(other) < 0.01 {
            return None;
        }
        try_point(other)
    })
}

fn aim_at_page(focus: &mut Focus, target: Vec3, r: &mut ChaCha8Rng) -> Option<Look> {
    // Share the inclination with the eyes. Release a page that's too
    // steep to look at comfortably instead of saturating the neck.
    let delta = focus.base.inverse() * (target - focus.eye);
    let angle = delta.y.atan2(delta.xz().length());
    let yaw = r.random_range(-0.09..0.09);
    let mut aim = |pitch: f32| {
        focus.aim = Quat::from_euler(EulerRot::ZYX, focus.roll, yaw, pitch) * Vec3::NEG_Z;
        focus.toward(target)
    };
    // For a steeply inclined page a second, deeper eye movement can
    // spare the neck. Neither attempt is allowed beyond the usual pose.
    let down = (angle * r.random_range(0.40..0.62)).clamp(-0.36, -0.12);
    aim(down).or_else(|| aim(r.random_range(-0.391..-0.361)))
}

fn clear_arm_path(h: &IndoorHuman, eye: Vec3, target: Vec3) -> bool {
    use crate::scene::procedural_indoor::objects::equipment::wires::segment_distance_squared;
    let scale = h.stature / 1.75;
    [6, 10].into_iter().all(|base| {
        let elbow = h.joints[base];
        let wrist = h.joints[base + 1];
        let palm = h.joints[base + 2];
        let tip = palm + (palm - wrist).normalize_or_zero() * (0.071 * scale);
        let sleeve = 0.056 * h.build.max(scale);
        segment_distance_squared(eye, target, elbow, wrist) > f64::from(sleeve).powi(2)
            && segment_distance_squared(eye, target, wrist, tip) > f64::from(0.057 * scale).powi(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_seat_only_offers_its_own_visible_work_and_never_supersedes_the_hands() {
        let mut scene =
            IndoorManifest::generate_with_humans(9, IndoorLayout::LectureHall, 0.65, 0, 0.75)
                .unwrap();
        let mut h = scene
            .humans
            .iter()
            .find(|h| h.pose_program.as_ref().unwrap().page_target_m().is_some())
            .unwrap()
            .clone();
        let look = |scene: &IndoorManifest, h: &IndoorHuman| {
            choice(scene, h, &mut sight::Sightlines::default())
        };
        let (eyes, point) = look(&scene, &h).unwrap();
        assert_eq!(
            Some(point),
            h.pose_program.as_ref().unwrap().page_target_m()
        );
        let mut raised = h.clone();
        let origin = h
            .transform()
            .compute_affine()
            .inverse()
            .transform_point3(eyes.eyes);
        let occluder = origin.lerp(point, 0.65);
        raised.joints[7] = occluder;
        raised.joints[8] = occluder + Vec3::X * 0.09;
        assert!(look(&scene, &raised).is_none());
        let page = scene
            .objects
            .iter()
            .find(|p| p.interaction_target == h.chair && p.kind == ObjectKind::Notepad)
            .unwrap()
            .id;
        let mut obstruction = scene.objects[page].clone();
        obstruction.position = eyes.eyes.midpoint(h.transform().transform_point(point));
        obstruction.position.y -= 0.08;
        obstruction.size = Vec3::splat(0.16);
        obstruction.id = scene.objects.len();
        scene.objects.push(obstruction);
        assert!(look(&scene, &h).is_none());
        scene.objects.pop();
        scene.objects[page].interaction_target = None;
        assert!(look(&scene, &h).is_none());
        scene.objects[page].interaction_target = h.chair;
        h.pose_program.as_mut().unwrap().hand_fixation = Some(eyes::HandFixation {
            right_hand_weight: 0.5,
            engagement: 0.9,
        });
        assert!(look(&scene, &h).is_none());
    }
}
