//! A free camera near a person can be much harder to place than camera zero.
//! Propose a reference from that sightline without exchanging their roles.
use super::super::viewpoint::MAX_EYE_HEIGHT_M;
use super::*;
use crate::scene::procedural_indoor::layout::CAMERA_CLEARANCE;
use rand::seq::SliceRandom;

pub(in super::super) fn peer_slot(scene: &IndoorManifest) -> Option<usize> {
    let s = &scene.camera_settings;
    let slot = scene.camera_diagnostics.person_framing_camera?;
    let policy = s.multiview.as_ref()?;
    (scene.generator_version >= 554
        && slot != 0
        && policy.graph == OverlapGraph::Reference
        && policy.min_overlap > 0.
        && s.primary_room
        && s.handheld.is_none()
        && s.overlap_mixture.is_none()
        && !s.ceiling_mounted(scene.seed, 0)
        && !s.ceiling_mounted(scene.seed, slot))
    .then_some(slot)
}

pub(super) fn follow_sightline(
    camera: &mut IndoorCamera,
    peer: &IndoorCamera,
    policy: &MultiViewSettings,
    rng: &mut impl Rng,
) {
    let shift = (camera.start - peer.start) * rng.random_range(0.0..=policy.target_variation);
    camera.aim_at(peer.target + shift);
}

/// Reuse the normal metric baseline, target, lens and trajectory samplers in
/// reverse. The caller must still certify the edge with camera zero first.
pub(in super::super) fn reference_near(
    scene: &IndoorManifest,
    peer: &IndoorCamera,
    policy: &MultiViewSettings,
    coverage: &Coverage,
    shared_aim: bool,
    rng: &mut impl Rng,
) -> Option<IndoorCamera> {
    let settings = &scene.camera_settings;
    let floor = scene.floor_height(peer.start.xz());
    let ceiling = (scene.ceiling_height(peer.start.xz())
        - scene.program.as_ref().map_or(0.5, |p| p.light_drop)
        - 0.04
        - CAMERA_CLEARANCE)
        .min(floor + MAX_EYE_HEIGHT_M);
    let heights = Vec2::new(floor + 0.70 - peer.start.y, ceiling - peer.start.y);
    let mut camera = propose(
        peer,
        peer.path_length().max(0.001),
        policy.max_baseline,
        heights,
        policy,
        settings,
        rng,
    );
    // Some views of a person look down a narrow aisle. On alternate trials,
    // follow the same line of sight with a sampled amount of convergence.
    if shared_aim && policy.target_variation > 0. {
        follow_sightline(&mut camera, peer, policy, rng);
    }
    settings.prepare_motion(scene.seed, 0, &mut camera, rng);
    (settings.accepts_motion(scene.seed, 0, &camera)
        && coverage.clearance.point_clear(scene, camera.start)
        && coverage.clearance.curve_clear(scene, &camera)
        && coverage.suitable(&camera, false))
    .then_some(camera)
}

pub(super) struct Pair {
    pub reference: IndoorCamera,
    pub views: Vec<VisibilityView>,
    pub person: IndoorCamera,
    pub summary: super::super::program::ViewSummary,
}

/// A valid view of a person can fail only the edge to the current anchor.
/// Give such paths another partner, or find a path for that exact slot.
/// Both searches are charged to this group's independent proposal allowance.
/// No pair from this helper bypasses the metric or visibility requirements.
pub(super) fn pair(
    scene: &mut IndoorManifest,
    coverage: &Coverage,
    policy: &MultiViewSettings,
    slot: usize,
    group: usize,
    clear_views: &[IndoorCamera],
) -> Option<Pair> {
    let mut rng = stream(scene.seed, 0x4e45_4152_5045_4552 + group as u64);
    let person = if clear_views.is_empty() {
        scene
            .sample_slots_with_budget(
                slot,
                1,
                &mut rng,
                coverage,
                super::super::sampling::INDEPENDENT_ATTEMPTS / 4,
                None,
            )
            .ok()?;
        let person = scene.cameras.pop()?;
        if !coverage.clearance.point_clear(scene, person.start) {
            return None;
        }
        person
    } else {
        clear_views[(group / 2) % clear_views.len()].clone()
    };
    let track = Track::new(&person);
    let person_views = checkpoint_views(coverage, &person, scene.camera_aspect_ratio);
    let rule = EdgeRule::reference(policy, None);
    for attempt in 0..VIEW_ATTEMPTS {
        scene.camera_diagnostics.reference_proposals += 1;
        let Some(reference) = reference_near(
            scene,
            &person,
            policy,
            coverage,
            !clear_views.is_empty() && attempt % 2 == 1,
            &mut rng,
        ) else {
            continue;
        };
        if !super::super::diversity::accepts_extension(
            policy,
            &[Track::new(&reference)],
            &track,
            false,
        ) {
            continue;
        }
        // Trace only up to the first failed checkpoint, keeping the direction
        // of the reference edge even though the proposals came in reverse.
        if let Some(views) = qualifying_peer_views(
            coverage,
            &person,
            &person_views,
            &reference,
            scene.camera_aspect_ratio,
            |_, peer, anchor| rule.accepts(coverage, anchor, peer),
        ) {
            return Some(Pair {
                reference,
                views,
                person,
                summary: super::super::program::ViewSummary::new(&person_views[0], scene),
            });
        }
    }
    None
}

/// A stair, post or jamb can hide the person from every other view even
/// when the room has plenty of shared content. Try a small change in bearing
/// only on a rig recovered from that person's path. Preserve each peer's
/// height, starting baseline to camera zero, lens, path shape and world aim.
pub(super) fn sidestep(
    scene: &mut IndoorManifest,
    slot: usize,
    coverage: &Coverage,
    policy: &MultiViewSettings,
    reference_views: &[VisibilityView],
) {
    if scene.generator_version < 555 || policy.target_variation == 0. {
        return;
    }
    let subject = &scene.cameras[slot];
    let Some((point, _)) = coverage.person_in_view(&coverage.frustum_at(subject, 0.)) else {
        return;
    };
    let sees = |c: &IndoorCamera| {
        CHECK_TIMES
            .iter()
            .all(|&t| coverage.sees_body_patch(&coverage.frustum_at(c, t), point))
    };
    if !sees(subject)
        || scene
            .cameras
            .iter()
            .enumerate()
            .any(|(i, c)| i != slot && sees(c))
    {
        return;
    }
    let origin = scene.cameras[0].start.xz();
    let Some(bearing) = (subject.start.xz() - origin).try_normalize() else {
        return;
    };

    // Vary the amount of the turn and which peer gets first refusal.
    // The reverse search spent at most a quarter of the independent
    // allowance plus VIEW_ATTEMPTS. Reserve at most four unused proposals.
    let mut rng = stream(scene.seed, 0x5349_4445_5354_4550);
    let mut peers: Vec<_> = (1..scene.cameras.len())
        .filter(|&i| i != slot)
        .map(|i| (i, rng.random_range(0.25..=0.75)))
        .collect();
    peers.shuffle(&mut rng);
    for (i, fraction) in peers.into_iter().take(4) {
        scene.camera_diagnostics.shared_subject_candidates += 1;
        let mut candidate = scene.cameras[i].clone();
        let radial = candidate.start.xz() - origin;
        let turn = Vec2::from_angle(radial.angle_to(bearing) * fraction);
        let shift = turn.rotate(radial) - radial;
        candidate.offset_path(Vec3::new(shift.x, 0., shift.y));
        if !coverage.clearance.point_clear(scene, candidate.start)
            || !sees(&candidate)
            || !scene
                .camera_settings
                .accepts_motion(scene.seed, i, &candidate)
            || !coverage.clearance.curve_clear(scene, &candidate)
            || !coverage.suitable(&candidate, false)
            || !super::super::diversity::accepts_replacement(&scene.cameras, i, &candidate, policy)
        {
            continue;
        }

        // In this graph only the reference edge for this peer changed.
        let rule = EdgeRule::reference(policy, None);
        if qualifying_peer_views(
            coverage,
            &scene.cameras[0],
            reference_views,
            &candidate,
            scene.camera_aspect_ratio,
            |_, a, b| rule.accepts(coverage, a, b),
        )
        .is_some()
        {
            scene.cameras[i] = candidate;
            scene.camera_diagnostics.shared_subject_updates += 1;
            return;
        }
    }
}

#[cfg(test)]
mod tests;
