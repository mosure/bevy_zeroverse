//! Admit the same linear skin poses that playback will use. Sharing the room
//! collision tree with riders and furnishings gives all mechanisms one set of
//! reservations and keeps collision work out of the capture clock.
use super::*;
use crate::scene::procedural_indoor::humans::activity::fast::{Action, Audience};

pub(super) fn admit(
    scene: &mut IndoorManifest,
    g: &mut SceneGeometry,
    tree: &mut Tree,
    cameras: &[Bounds],
    people: &mut [Bounds],
) {
    let Some(mut fast) = scene.fast_human_motion.take() else {
        return;
    };
    let frames = fast.frames;
    let allow_gesture = fast.clearance_fallbacks.contains(&Action::Converse);
    let allow_look = fast.clearance_fallbacks.contains(&Action::Look);
    let mut fallback_audience = (scene.generator_version >= 376
        && allow_gesture
        && fast.actors.iter().any(|t| t.action == Action::Walk))
    .then(|| Audience::new(&fast.actors));
    fast.actors.retain_mut(|take| {
        let Some(i) = scene.humans.iter().position(|h| h.id == take.actor_id) else {
            return false;
        };
        let h = &scene.humans[i];
        let body = &mut g.humans[i];
        let Some(skin) = &body.activity_skin else {
            return false;
        };
        let tf = h.transform();
        // A blocked walk or arm extension can still leave room for a smaller
        // stationary gesture. Record the realized action and clear the route.
        let proposed = take.action;
        // A raised hand may meet a shelf even when the gait itself clears.
        // Preserve travel before trying the stationary fallbacks.
        enum Attempt {
            Full,
            FreeSwing,
            Smaller,
            Look,
        }
        let free_swing =
            (proposed == Action::Walk && take.gestures.is_some()).then_some(Attempt::FreeSwing);
        for attempt in [
            Some(Attempt::Full),
            free_swing,
            Some(Attempt::Smaller),
            Some(Attempt::Look),
        ]
        .into_iter()
        .flatten()
        {
            let before = take.action;
            if matches!(attempt, Attempt::FreeSwing) {
                take.gestures = None;
            } else if matches!(attempt, Attempt::Smaller) {
                if take.action == Action::Walk {
                    if !allow_gesture {
                        continue;
                    }
                    take.action = Action::Converse;
                    take.route.clear();
                    take.gaze_lead_seconds = 0.;
                    take.walking_form = None;
                    if scene.generator_version >= 376 {
                        take.sample_gestures(scene.seed, h, frames, scene.generator_version);
                        if let (Some(g), Some(audience)) =
                            (&mut take.gestures, &mut fallback_audience)
                        {
                            g.listener = audience.listener(scene, h);
                        }
                    }
                } else if take.pickup.take().is_some() {
                    take.action = Action::FloorReach;
                    if scene.generator_version >= 377 {
                        take.sample_floor_motion(scene.seed, h, frames);
                    }
                }
                take.amplitude *= 0.6;
            } else if matches!(attempt, Attempt::Look) {
                if !allow_look {
                    break;
                }
                take.action = Action::Look;
                take.route.clear();
                take.gaze_lead_seconds = 0.;
                take.walking_form = None;
                take.gestures = None;
                take.floor_motion = None;
                take.amplitude = 0.42;
            }
            if take.action != before {
                if let Some(face) = take.facial_motion {
                    take.facial_motion =
                        super::super::super::humans::activity::FacialMotion::sample(
                            h,
                            scene,
                            face.seconds,
                            take.action == Action::Converse,
                        );
                }
            }
            let clip = take.clip(frames, h, body);
            if take
                .pickup
                .is_some_and(|p| !p.clears_body(&clip, take.frequency_hz))
            {
                continue;
            }
            let carried = take.pickup.map(|p| p.object_id);
            let mut all = EMPTY_BOUNDS;
            let mut sections = Vec::new();
            let record = scene.fits_world_before_rig();
            let walking = take.action == Action::Walk;
            let mut clear = |local| {
                let sweep = Sweep {
                    frame: tf,
                    local,
                    shape: SweepShape::Box,
                };
                let b = sweep.world();
                let clear = !cameras.iter().any(|&c| overlaps(c, b))
                    && !people
                        .iter()
                        .enumerate()
                        .any(|(k, &p)| k != i && overlaps(p, b))
                    && !tree.hits_context(
                        sweep,
                        b,
                        None,
                        &[],
                        None,
                        Some(h.position.y),
                        None,
                        carried.as_slice(),
                    );
                if clear {
                    all = union(all, b);
                    if record && walking {
                        sections.push(b);
                    }
                }
                clear
            };
            // Independently bounding the influences of a twisted sleeve can
            // reach well beyond the dressed arm. Check the blended skin only
            // when the cheap bound actually hits an obstacle.
            let refine = (scene.generator_version >= 378 && take.floor_motion.is_some())
                || take.walking_form.is_some_and(|f| f.carriage.is_some());
            if skin
                .pose_sweeps(&clip)
                .enumerate()
                .all(|(block, bb)| clear(bb) || (refine && clear(skin.blended_sweep(&clip, block))))
                && take.pickup.is_none_or(|p| clear(p.swept()))
            {
                take.proposed = take
                    .proposed
                    .or((proposed != take.action).then_some(proposed));
                if record {
                    if !walking && all.0.is_finite() {
                        sections.push(all);
                    }
                    take.swept_bounds = sections;
                }
                people[i] = union(people[i], all);
                body.fast_clip = Some(clip);
                return true;
            }
        }
        false
    });
    scene.fast_human_motion = Some(fast);
}
