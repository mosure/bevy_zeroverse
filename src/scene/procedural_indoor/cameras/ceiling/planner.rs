//! Joint search for mixed room/ceiling rigs. Roles and lenses are fixed before
//! search; all cameras share synchronized geometry and visibility constraints.
use super::*;
use super::{placement::MountSpace, proposal::Prototype};
use crate::scene::procedural_indoor::{
    cameras::{
        coverage::{Coverage, VisibilityView},
        diversity::Track,
        multiview::{accepts_metric_edge, checkpoint_views, EdgeRule, OverlapGraph},
        program::ViewSummary,
        rig::{self, MixedRigContract},
    },
    layout::{stream, IndoorManifest},
};
use bevy::platform::collections::HashMap;
use rand::{seq::SliceRandom, Rng};

struct Candidate {
    camera: IndoorCamera,
    track: Track,
    views: Vec<VisibilityView>,
    summary: ViewSummary,
    score: f32,
}

/// Return the logical camera framing the side room when the optional
/// peer pass must run on the final, rolled rig.
pub(crate) fn sample(
    scene: &mut IndoorManifest,
    count: usize,
    peers: bool,
) -> Result<Option<usize>, String> {
    scene.camera_settings.validate()?;
    scene.cameras.clear();
    if count == 0 {
        return Ok(None);
    }
    let mounting = scene
        .camera_settings
        .ceiling_mount
        .clone()
        .unwrap_or_default();
    let policy = scene.camera_settings.multiview.clone();
    let policy = policy.as_ref();
    let contract = policy
        .and_then(MixedRigContract::new)
        .filter(|_| count > 1 && scene.camera_settings.overlap_mixture.is_none());
    let coherence = peers
        .then(|| super::super::coherence::CameraCoherencePolicy::new(&scene.camera_settings, count))
        .flatten();
    let targets = scene
        .camera_settings
        .overlap_mixture
        .as_ref()
        .map_or_else(Vec::new, |m| m.targets(scene.seed, count));
    let mounted = (0..count).any(|i| scene.camera_settings.ceiling_mounted(scene.seed, i));
    // Exact metric rigs constrain every peer's distance to the reference at
    // t=0. A mixed rig necessarily includes a cross-role reference pair.
    if let Some(p) = policy.filter(|_| {
        contract.is_none()
            && scene.camera_settings.overlap_mixture.is_none()
            && scene.camera_settings.handheld.is_none()
            && mounted
            && (0..count).any(|i| !scene.camera_settings.ceiling_mounted(scene.seed, i))
    }) {
        if let Some(gap) = super::surface::impossible_metric_baseline(
            scene,
            mounting.standoff_m[1],
            p.max_baseline,
        ) {
            return Err(format!(
                "seed {} needs at least {gap:.4} m of vertical separation between ceiling and room cameras, exceeding the maximum reference baseline of {:.4} m",
                scene.seed, p.max_baseline
            ));
        }
    }
    let coverage = if mounted {
        Coverage::for_ceiling_search(scene)
    } else {
        Coverage::new(scene)
    };
    let space = MountSpace::new(scene);
    let (lo, hi) = scene.primary_room_bounds();
    let lo = lo + Vec2::splat(mounting.wall_clearance_m);
    let hi = hi - Vec2::splat(mounting.wall_clearance_m);
    if lo.cmpge(hi).any() {
        return Err("ceiling camera wall clearance leaves no mounting area".into());
    }
    let mut rng = stream(scene.seed, 0x4343_5456);
    // Fix lens, initial standoff, tilt and roll per slot before placement.
    // Bounded recovery may redraw standoff within its configured range when
    // a slot has no clear rail; lens family and mounting role never change.
    // The pinhole reference retains the content-conditioned intrinsic sampler:
    // a narrow fixed draw may not frame a person plus the required room content.
    // Peers keep their draws; their gaze can change to find rich shared content.
    let prototypes: Vec<_> = (0..count)
        .map(|index| Prototype::sample(scene, index, &mounting))
        .collect();
    // A mounted anchor sees the corridor floor. A free camera looking into a
    // side office can share that surface only near the relevant doorway.
    let side_room_slot = scene
        .camera_diagnostics
        .person_framing_camera
        .filter(|&slot| {
            mounted
                && !scene.camera_settings.primary_room
                && scene.camera_settings.handheld.is_none()
                && !scene.camera_settings.ceiling_mounted(scene.seed, slot)
                && contract.is_none()
                && policy.is_some_and(|p| p.graph == OverlapGraph::Connected)
                && scene.camera_settings.overlap_mixture.is_none()
                && !scene
                    .humans
                    .iter()
                    .any(|h| !h.neighbor && scene.in_primary_room(h.position, 0.))
        });
    let free_slots: Vec<_> = side_room_slot
        .into_iter()
        .flat_map(|first| (0..count).map(move |i| (first + i) % count))
        .filter(|&i| !scene.camera_settings.ceiling_mounted(scene.seed, i))
        .collect();
    let mut mounted_subjects = Vec::new();
    if scene
        .camera_diagnostics
        .person_framing_camera
        .is_some_and(|i| scene.camera_settings.ceiling_mounted(scene.seed, i))
    {
        mounted_subjects.extend(
            scene
                .humans
                .iter()
                .filter(|h| !h.neighbor && scene.in_primary_room(h.position, 0.))
                .map(|h| h.transform().transform_point(h.joints[2])),
        );
    }
    let narrowest_room_fov = prototypes
        .iter()
        .enumerate()
        .filter(|(i, p)| {
            *i > 0 && p.lens.is_none() && !scene.camera_settings.ceiling_mounted(scene.seed, *i)
        })
        .map(|(_, p)| p.fov_degrees)
        .min_by(f32::total_cmp);
    // With a ceiling reference and a compact baseline the other room
    // cameras have to fit both its footprint and one another's much
    // smaller radius. Keep sampling the shared surface or a nearby
    // room path on late attempts too. Every fourth proposal remains
    // independent. The peer pass, explicit metric policies, admission
    // tests and total proposal budget are unchanged.
    let compact_overview = scene.generator_version >= 505
        && !peers
        && targets.is_empty()
        && contract.is_some()
        && scene.camera_settings.handheld.is_none()
        && scene.camera_settings.ceiling_mounted(scene.seed, 0)
        && policy.is_some_and(|p| p.graph == OverlapGraph::Reference && p.max_baseline < 1.);
    // Keep camera zero as the reference, then place constrained mounts before
    // free room paths. Slot identities remain fixed; restore export order below.
    let mut most = 0;
    let mut rejected = [0usize; 4];
    let mut room_rejected = [0usize; 3];
    // Peer intrinsics are fixed per slot. Caps do not depend on positions;
    // changing the content-conditioned reference invalidates the cache below.
    // Exact metric and typed overlap policies don't use these floors. Cache
    // only the directed slot pairs the search actually compares.
    let mut overlap_floors = HashMap::new();
    let mut peer_floors = HashMap::new();
    // The baseline program uses informed proposals. Keep failures bounded rather
    // than spending the legacy exact-policy budget on an infeasible mixed rig.
    let restarts = if peers {
        2
    } else if contract.is_some() {
        8
    } else {
        32
    };
    let mut recovered = false;
    let original_diagnostics = side_room_slot.map(|_| scene.camera_diagnostics.clone());
    let constrained_occupant = scene.generator_version >= 432
        && side_room_slot.is_some()
        && !peers
        && (4..=24).contains(&count);
    for pass in 0_u64..restarts {
        let guided_doorway = side_room_slot.is_some() && pass == 0;
        let restart = if side_room_slot.is_some() {
            pass.saturating_sub(1)
        } else {
            pass
        };
        if let Some(original) = original_diagnostics.as_ref().filter(|_| pass == 1) {
            let spent = std::mem::replace(&mut scene.camera_diagnostics, original.clone());
            scene
                .camera_diagnostics
                .peer_search_discarded_reference_proposals += spent.reference_proposals;
            scene.camera_diagnostics.peer_search_discarded_proposals += spent.peer_proposals;
            rng = stream(scene.seed, 0x4343_5456);
        }
        if peers
            && (scene.camera_diagnostics.peer_proposals >= 1536
                || scene.camera_diagnostics.reference_proposals >= 8192)
        {
            break;
        }
        if !free_slots.is_empty() {
            // If the first search fails, another allowed lens and path may
            // have a clear view. The logical slot keeps its own calibration.
            scene.camera_diagnostics.person_framing_camera =
                Some(free_slots[restart.saturating_sub(3) as usize % free_slots.len()]);
        }
        let mut order: Vec<_> = (0..count).collect();
        // Different constrained slots can block each other. Retry order, never
        // the roles or lens assignments, with an independent deterministic RNG.
        if restart % 4 >= 2 {
            order[1..].shuffle(&mut stream(scene.seed, 0x4f52_4445 + restart));
        }
        if restart % 2 == 0 {
            order[1..].sort_by_key(|&i| !scene.camera_settings.ceiling_mounted(scene.seed, i));
        }
        if contract.is_some() && restart % 4 == 1 {
            // Place the most constrained optics before broad views consume the
            // useful paths. Slot identities/calibrations remain fixed, and the
            // original order is still tried first for already-feasible rigs.
            let angle = |i: usize| {
                prototypes[i].lens.map_or(prototypes[i].fov_degrees, |l| {
                    2. * l.lens.max_angle.to_degrees()
                })
            };
            order[1..].sort_by(|&a, &b| {
                scene
                    .camera_settings
                    .ceiling_mounted(scene.seed, b)
                    .cmp(&scene.camera_settings.ceiling_mounted(scene.seed, a))
                    .then_with(|| angle(a).total_cmp(&angle(b)))
            });
        }
        if let Some(slot) = scene
            .camera_diagnostics
            .person_framing_camera
            .filter(|&i| i != 0 && policy.is_some_and(|p| p.graph == OverlapGraph::Reference))
        {
            if let Some(i) = order.iter().position(|&candidate| candidate == slot) {
                order[1..=i].rotate_right(1);
            }
        }
        scene.cameras.clear();
        let mut tracks = Vec::with_capacity(count);
        let mut views: Vec<Vec<_>> = Vec::with_capacity(count);
        let mut summaries = Vec::with_capacity(count);
        // Retain a few feasible alternatives per prefix. A late constrained
        // slot can replace its predecessor rather than discard a good anchor.
        // All attempts share the original worst-case per-restart budget.
        let mut alternatives: Vec<Vec<Candidate>> = Vec::with_capacity(count);
        let mut proposals = 0;
        // A sightline through a side door has few possible origins. Bound this
        // specialized pass and spend the remaining restarts on other eligible optics.
        let pass_budget = if constrained_occupant && guided_doorway {
            240 * count
        } else {
            384 * count
        };
        while scene.cameras.len() < count && proposals < pass_budget {
            let stage = scene.cameras.len();
            let index = order[stage];
            let prototype = prototypes[index];
            let fov = prototype.fov_degrees;
            let mut pool: Vec<Candidate> = Vec::with_capacity(4);
            let mut first = None;
            for attempt in 0..384 {
                if proposals >= pass_budget
                    || (peers && scene.camera_diagnostics.peer_proposals >= 1536)
                    || (!recovered
                        && contract.is_some()
                        && scene.camera_diagnostics.reference_proposals >= 8192)
                    || first.is_some_and(|a| attempt >= a + 12)
                {
                    break;
                }
                proposals += 1;
                scene.camera_diagnostics.peer_proposals += 1;
                let camera = if !scene.camera_settings.ceiling_mounted(scene.seed, index) {
                    let proposed = if let Some(contract) = contract.filter(|_| {
                        stage > 0 && (attempt < 64 || compact_overview) && attempt % 4 != 3
                    }) {
                        super::coherent::room(
                            scene,
                            index,
                            fov,
                            views.first().and_then(|v| v.first()),
                            contract,
                            &mut rng,
                        )
                    } else {
                        super::room::propose(
                            scene,
                            index,
                            &mut rng,
                            &coverage,
                            contract.filter(|_| index != 0).map(|_| fov),
                            super::room::RoomProposal {
                                independent: contract.is_some() && stage > 0 && attempt >= 64,
                                prefer_primary: mounted && contract.is_some(),
                                guide_occupant: guided_doorway,
                            },
                        )
                    };
                    let Some(mut camera) = proposed else {
                        rejected[0] += 1;
                        continue;
                    };
                    if let Some(contract) = contract {
                        // Every proposal must be qualified with its assigned
                        // calibration, not accepted wide and narrowed afterwards.
                        debug_assert!(index == 0 || camera.fov_degrees == fov);
                        if stage == 0
                            && mounted
                            && scene.camera_settings.handheld.is_none()
                            && rng.random_bool((0.65 * (1.0 - contract.baseline)) as f64)
                        {
                            // A room anchor aimed at upper walls cannot share
                            // much content with a downward overview. Propose a
                            // lower furnished target before visibility admission.
                            let old = camera.target.y;
                            camera.target.y = scene.floor_height(camera.target.xz())
                                + rng.random_range(0.2..=1.0);
                            if let Some(motion) = &mut camera.motion {
                                motion.target_end.y += camera.target.y - old;
                            }
                        }
                        if mounted && contract.baseline < 0.5 {
                            super::coherent::motion(
                                scene,
                                index,
                                count,
                                &mut camera,
                                contract,
                                &mut rng,
                            );
                        }
                        // Qualify a rich anchor before spending a whole prefix
                        // on it. Small lenses otherwise discover a blank patch
                        // only after many broad views have already been placed.
                        // Later proposals retain unrestricted anchor recovery;
                        // this is a search preference, not an admission rule.
                        if (contract.baseline < 0.5 || restart > 0)
                            && attempt < 128
                            && scene.cameras.iter().all(IndoorCamera::is_ceiling_mounted)
                        {
                            if let Some(fov) = narrowest_room_fov.filter(|f| *f < 60.) {
                                let mut probe = camera.clone();
                                probe.fisheye = None;
                                probe.fov_degrees = fov;
                                if !coverage.suitable(&probe, false) {
                                    rejected[0] += 1;
                                    room_rejected[2] += 1;
                                    continue;
                                }
                            }
                        }
                        let require_person = super::super::sampling::requires_person(scene, index);
                        let reason = if !scene
                            .camera_settings
                            .accepts_motion(scene.seed, index, &camera)
                        {
                            Some(0)
                        } else if !coverage.clearance.curve_clear(scene, &camera) {
                            Some(1)
                        } else if !coverage.suitable(&camera, require_person) {
                            Some(2)
                        } else {
                            None
                        };
                        if let Some(reason) = reason {
                            room_rejected[reason] += 1;
                            rejected[0] += 1;
                            continue;
                        }
                    }
                    camera
                } else {
                    let guided = if scene.camera_diagnostics.person_framing_camera == Some(index)
                        && !mounted_subjects.is_empty()
                        && attempt % 2 == 0
                    {
                        let subject = mounted_subjects[rng.random_range(0..mounted_subjects.len())];
                        let offset = Vec2::from_angle(rng.random_range(0.0..std::f32::consts::TAU))
                            * rng.random_range(0.25..1.65);
                        prototype.overlooking(scene, subject + Vec3::new(offset.x, 0., offset.y))
                    } else if stage == 0 && guided_doorway && attempt % 3 != 2 {
                        use rand::seq::IteratorRandom;
                        scene
                            .humans
                            .iter()
                            .filter(|h| !h.neighbor)
                            .choose(&mut rng)
                            .and_then(|h| {
                                coverage.person_doorway_eye(
                                    scene,
                                    h.transform().transform_point(h.joints[2]),
                                    &mut rng,
                                )
                            })
                            .and_then(|eye| {
                                prototype.overlooking(
                                    scene,
                                    Vec3::new(eye.x, scene.floor_height(eye) + 0.25, eye.y),
                                )
                            })
                    } else if contract.is_some() && stage > 0 && attempt % 4 == 0 {
                        views.first().and_then(|v| v.first()).and_then(|view| {
                            super::coherent::mounted_point(scene, prototype, view, &mut rng)
                        })
                    } else {
                        None
                    };
                    let p = if let Some(p) = guided {
                        p
                    } else if let Some(contract) =
                        contract.filter(|_| stage > 0 && attempt % 4 != 3)
                    {
                        super::coherent::point(scene, true, contract, &mut rng).unwrap()
                    } else if let Some(policy) = policy.filter(|_| index > 0 && attempt % 3 != 0) {
                        let a = rng.random_range(0.0..std::f32::consts::TAU);
                        let d = rng.random_range(
                            policy.min_baseline.max(policy.min_reference_baseline)
                                ..=policy.max_baseline,
                        );
                        scene.cameras[0].start.xz() + Vec2::new(a.cos(), a.sin()) * d
                    } else if let Some(roof) = scene.envelope.as_ref().and_then(|e| e.courtyard) {
                        let Some(point) =
                            roof.sample_mount(lo, hi, mounting.body_radius_m, &mut rng)
                        else {
                            continue;
                        };
                        point
                    } else {
                        Vec2::new(rng.random_range(lo.x..hi.x), rng.random_range(lo.y..hi.y))
                    };
                    if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                        continue;
                    }
                    let mut camera = prototype.mounted_at(scene, index, p, &mut rng);
                    if let Some(contract) = contract {
                        super::coherent::motion(
                            scene,
                            index,
                            count,
                            &mut camera,
                            contract,
                            &mut rng,
                        );
                    }
                    if !space.clear(scene, &camera)
                        || !scene
                            .camera_settings
                            .accepts_motion(scene.seed, index, &camera)
                    {
                        rejected[0] += 1;
                        continue;
                    }
                    camera
                };
                if scene
                    .cameras
                    .iter()
                    .any(|c| super::bodies_overlap(c, &camera))
                {
                    rejected[0] += 1;
                    continue;
                }
                let start = camera.start;
                if scene.cameras.iter().any(|c| {
                    c.start.distance(start) < 0.18_f32.min(policy.map_or(0.18, |p| p.min_baseline))
                }) {
                    continue;
                }
                let track = Track::new(&camera);
                if policy.is_some_and(|p| {
                    if contract.is_none() {
                        return !super::super::diversity::accepts_extension(
                            p,
                            &tracks,
                            &track,
                            stage + 1 == count,
                        );
                    }
                    !rig::accepts_geometry(
                        p,
                        contract,
                        &scene.cameras,
                        &tracks,
                        Some((&camera, &track)),
                        stage + 1 == count,
                    )
                }) {
                    rejected[1] += 1;
                    continue;
                }
                let candidate_views =
                    checkpoint_views(&coverage, &camera, scene.camera_aspect_ratio);
                // Qualify the downward overview independently of peripheral
                // ceiling context in >180-degree lenses. Pair visibility below
                // still uses the complete calibrated sensor at every time.
                if camera.is_ceiling_mounted()
                    && !super::overview::accepts_slot(
                        scene,
                        index,
                        &camera,
                        &candidate_views,
                        &coverage,
                    )
                {
                    rejected[2] += 1;
                    continue;
                }
                if let Some(policy) = policy.filter(|_| index > 0) {
                    let mut accepts = |parent: usize| {
                        // Connected graphs use an ordinary parent edge, also for
                        // pair mixtures. Reference mixtures have an upper bound
                        // as well and use the full policy below.
                        if contract.filter(|_| targets.is_empty()).is_none()
                            && (policy.graph == OverlapGraph::Connected
                                || targets.get(index - 1).is_none())
                        {
                            let reference = &scene.cameras[parent];
                            return accepts_metric_edge(
                                &coverage,
                                reference,
                                &views[parent],
                                &camera,
                                &candidate_views,
                                policy,
                            );
                        }
                        let rule = if let Some(contract) = contract.filter(|_| targets.is_empty()) {
                            let floor = *overlap_floors
                                .entry((order[parent], index))
                                .or_insert_with(|| {
                                    contract.pair_overlap_floor(
                                        &scene.cameras[parent],
                                        &camera,
                                        scene.camera_aspect_ratio,
                                    )
                                });
                            EdgeRule::mixed(
                                contract,
                                policy,
                                &scene.cameras[parent],
                                &camera,
                                floor,
                            )
                        } else {
                            EdgeRule::reference(policy, targets.get(index - 1))
                        };
                        rule.accepts_views(
                            &coverage,
                            &scene.cameras[parent],
                            &views[parent],
                            &camera,
                            &candidate_views,
                        )
                    };
                    if !(if policy.graph == OverlapGraph::Connected {
                        (0..stage).any(accepts)
                    } else {
                        accepts(0)
                    }) {
                        rejected[3] += 1;
                        continue;
                    }
                }
                if let Some(coherence) = coherence {
                    if !(1..stage).all(|parent| {
                        let floor =
                            *peer_floors
                                .entry((order[parent], index))
                                .or_insert_with(|| {
                                    coherence.preferred_floor(
                                        &scene.cameras[parent],
                                        &camera,
                                        scene.camera_aspect_ratio,
                                    )
                                });
                        coherence.supports(&coverage, &views[parent], &candidate_views, floor)
                    }) {
                        rejected[3] += 1;
                        continue;
                    }
                }
                let summary = ViewSummary::new(&candidate_views[0], scene);
                let score = summary.score(&summaries, count, scene);
                first.get_or_insert(attempt);
                let candidate = Candidate {
                    camera,
                    track,
                    views: candidate_views,
                    summary,
                    score,
                };
                // Descending stable ordering keeps the first proposal on ties.
                let position = pool.partition_point(|c| c.score >= score);
                pool.insert(position, candidate);
                pool.truncate(4);
            }
            let selected = if pool.is_empty() {
                if let Some(contract) = contract.filter(|_| {
                    !peers
                        && !recovered
                        && targets.is_empty()
                        && policy.is_some_and(|p| p.graph == OverlapGraph::Reference)
                }) {
                    recovered = true;
                    let prefix = scene.cameras.clone();
                    if super::recovery::sample(
                        scene,
                        &coverage,
                        &space,
                        &prototypes,
                        &order,
                        contract,
                    ) {
                        return Ok(None);
                    }
                    scene.cameras = prefix;
                }
                most = most.max(scene.cameras.len());
                let mut selected = None;
                while let Some(mut previous) = alternatives.pop() {
                    scene.cameras.pop();
                    tracks.pop();
                    views.pop();
                    summaries.pop();
                    if !previous.is_empty() {
                        selected = Some(previous.remove(0));
                        alternatives.push(previous);
                        scene.camera_diagnostics.prefix_backtracks += 1;
                        break;
                    }
                }
                selected
            } else {
                let selected = pool.remove(0);
                alternatives.push(pool);
                Some(selected)
            };
            let Some(candidate) = selected else {
                break;
            };
            if scene.cameras.is_empty() {
                // An alternate reference may have a different admitted pinhole
                // focal length. Never reuse caps from the previous calibration.
                overlap_floors.clear();
            }
            scene.cameras.push(candidate.camera);
            tracks.push(candidate.track);
            views.push(candidate.views);
            summaries.push(candidate.summary);
        }
        if scene.cameras.len() == count {
            // The search bank has provisional roll. Its content grid can reject
            // a clear view through a narrow opening, or accept one that the
            // requested roll would crop. Use the calibrated bank when available.
            let defer = constrained_occupant
                && scene.generator_version >= super::occupant::DETAIL_VERSION
                && scene.camera_settings.roll.support_degrees() > 0.;
            if constrained_occupant && !defer {
                if let Some(subject) = order
                    .iter()
                    .position(|&i| Some(i) == scene.camera_diagnostics.person_framing_camera)
                {
                    super::occupant::share_occupant(scene, subject, &coverage, &mut views);
                }
            }
            let mut ordered: Vec<_> = std::mem::take(&mut scene.cameras)
                .into_iter()
                .zip(&order)
                .collect();
            ordered.sort_by_key(|(_, index)| **index);
            scene.cameras = ordered.into_iter().map(|(camera, _)| camera).collect();
            return Ok(scene
                .camera_diagnostics
                .person_framing_camera
                .filter(|_| defer));
        }
        most = most.max(scene.cameras.len());
        scene.camera_diagnostics.group_restarts += 1;
    }
    Err(format!(
        "seed {}: mixed mounting rig placed {most}/{count} cameras within the search budget; rejections proposal_or_clearance/spacing/overview/overlap={rejected:?}, room_motion/clearance/content={room_rejected:?}; mounting clearance, lens assignments and overlap constraints were retained",
        scene.seed
    ))
}
