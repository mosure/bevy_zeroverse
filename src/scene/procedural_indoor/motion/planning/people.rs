//! Admit the same linear skin poses that playback will use. Sharing the room
//! collision tree with riders and furnishings gives all mechanisms one set of
//! reservations and keeps collision work out of the capture clock.
use super::*;
use crate::scene::procedural_indoor::humans::activity::{
    fast::{Action, Audience, Take},
    Clip, FacialMotion, SupportedSkin,
};

const STANDING_SWEEP_VERSION: u32 = 494;

/// A walker and its rest pose have different lifetimes. Keep the rest
/// reservation even if a participant is missing while assets are uploaded.
pub(super) struct Walker {
    person: usize,
    rest: Bounds,
    admitted: usize,
}

/// Both free clips sample the same progress, with the same frame count.
/// Consecutive five-interval sweeps share an endpoint. Also protect the two
/// adjacent sweeps so people do not pass through each other on a block edge.
fn separated(b: Bounds, block: Option<usize>, path: &[Bounds]) -> bool {
    let Some(block) = block else {
        // A stationary motion must miss every section, including during
        // holds. The empty inside corner of a bent path can stay occupied.
        return !path.is_empty() && path.iter().all(|&part| !overlaps(b, part));
    };
    block < path.len()
        && path[block.saturating_sub(1)..=(block + 1).min(path.len() - 1)]
            .iter()
            .all(|&other| !overlaps(b, other))
}

pub(super) fn clear_of_walker(
    walkers: &[Walker],
    earlier: &[Take],
    person: usize,
    b: Bounds,
    block: Option<usize>,
) -> bool {
    walkers
        .iter()
        .find(|p| p.person == person)
        .is_some_and(|p| {
            !overlaps(b, p.rest) && separated(b, block, &earlier[p.admitted].swept_bounds)
        })
}

/// Keep the broad phase and the final triangle test on the same enclosure.
/// Every partial test is read-only with respect to the accepted reservations.
struct Clearance<'a> {
    tree: &'a mut Tree,
    cameras: &'a [Bounds],
    people: &'a [Bounds],
    walkers: &'a [Walker],
    earlier: &'a [Take],
    person: usize,
    walking: bool,
    carried: Option<usize>,
    floor: f32,
    version: u32,
}

impl Clearance<'_> {
    fn obstructed(&self, b: Bounds, block: usize) -> bool {
        if self.cameras.iter().any(|&c| overlaps(c, b)) {
            return true;
        }
        self.people.iter().enumerate().any(|(k, &p)| {
            if k == self.person || !overlaps(p, b) {
                return false;
            }
            if !self.walking && self.version < 459 {
                return true;
            }
            !clear_of_walker(
                self.walkers,
                self.earlier,
                k,
                b,
                self.walking.then_some(block),
            )
        })
    }

    fn hits(&mut self, sweep: Sweep, b: Bounds) -> bool {
        self.tree.hits_context(
            sweep,
            b,
            Contacts {
                floor: Some(self.floor),
                carried: self.carried.as_slice(),
                ..default()
            },
        )
    }

    fn fit(&mut self, block: usize, sweep: Sweep, b: Bounds) -> Option<Bounds> {
        (!self.obstructed(b, block) && !self.hits(sweep, b)).then_some(b)
    }

    fn fit_oriented(&mut self, block: usize, sweep: Sweep, direct: Bounds) -> Option<Bounds> {
        let (lo, hi) = sweep.world();
        // Both boxes contain the dressed person. Reserve their intersection
        // and let either prove triangle clearance.
        let b = (lo.max(direct.0), hi.min(direct.1));
        if self.obstructed(b, block) {
            return None;
        }
        let room = Sweep {
            frame: Transform::IDENTITY,
            local: b,
            shape: SweepShape::Box,
        };
        (!self.hits(sweep, b) || !self.hits(room, b)).then_some(b)
    }

    fn sections(
        &mut self,
        take: &Take,
        tf: Transform,
        skin: &SupportedSkin,
        clip: &Clip,
        record: bool,
    ) -> Option<(Bounds, Vec<Bounds>)> {
        // Walking can be diagonal to the skeleton. Bound the posed bones in
        // room axes first to avoid rotating the empty corners of a local box.
        let world = (self.walking && self.version >= 459).then(|| tf.to_matrix());
        let standing = self.version >= STANDING_SWEEP_VERSION
            && matches!(take.action, Action::Stretch | Action::Sway);
        let refine = (self.version >= 378 && take.floor_motion.is_some())
            || take.walking_form.is_some_and(|f| f.carriage.is_some());
        let rest_box = |local| Sweep {
            frame: tf,
            local,
            shape: SweepShape::Box,
        };
        let room_box = |local| Sweep {
            frame: Transform::IDENTITY,
            local,
            shape: SweepShape::Box,
        };
        // Cover roundoff from composing the fitted palette with the room transform.
        let padded = |(lo, hi): Bounds| (lo - 0.00002, hi + 0.00002);
        let mut all = EMPTY_BOUNDS;
        let mut sections = Vec::new();
        let mut room_blocks = None;
        for (block, bb) in skin.pose_sweeps(clip, world).enumerate() {
            let broad = if world.is_some() {
                let b = padded(bb);
                self.fit(block, room_box(b), b)
            } else {
                let sweep = rest_box(bb);
                self.fit(block, sweep, sweep.world())
            };
            let b = broad.or_else(|| {
                // A wide reach can cross a neighbour or stair in the empty
                // corner of a rotated box. Retain the first fit when clear.
                // Only on conflict, bound the same bones directly in the
                // room axes. Visit each block at most once per orientation.
                if standing {
                    let (_, direct) = room_blocks
                        .get_or_insert_with(|| {
                            skin.pose_sweeps(clip, Some(tf.to_matrix())).enumerate()
                        })
                        .find(|&(i, _)| i == block)?;
                    return self.fit_oriented(block, rest_box(bb), padded(direct));
                }
                if !refine {
                    return None;
                }
                if let Some(world) = world {
                    return skin.fit_walk_sweep(clip, block, world, |local, direct| {
                        self.fit_oriented(block, rest_box(local), padded(direct))
                    });
                }
                let sweep = rest_box(skin.blended_sweep(clip, block));
                self.fit(block, sweep, sweep.world())
            })?;
            all = union(all, b);
            if record && self.walking {
                sections.push(b);
            }
        }
        if let Some(prop) = take.pickup {
            let sweep = rest_box(prop.swept());
            all = union(all, self.fit(0, sweep, sweep.world())?);
        }
        if record && !self.walking && all.0.is_finite() {
            sections.push(all);
        }
        Some((all, sections))
    }
}

pub(super) async fn admit(
    scene: &mut IndoorManifest,
    g: &mut SceneGeometry,
    tree: &mut Tree,
    cameras: &[Bounds],
    people: &mut [Bounds],
) -> Vec<Walker> {
    let Some(mut fast) = scene.fast_human_motion.take() else {
        return Vec::new();
    };
    let frames = fast.frames;
    let allow_gesture = fast.clearance_fallbacks.contains(&Action::Converse);
    let allow_reach = fast.clearance_fallbacks.contains(&Action::Reach);
    let allow_look = fast.clearance_fallbacks.contains(&Action::Look);
    let mut fallback_audience = (scene.generator_version >= 376
        && allow_gesture
        && fast.actors.iter().any(|t| t.action == Action::Walk))
    .then(|| Audience::new(&fast.actors));
    // Compact accepted takes in place. Borrow their recorded sections for
    // subsequent walkers without copying the paths or keeping a second grid.
    let mut walkers: Vec<Walker> = Vec::new();
    let mut accepted = 0;
    for next in 0..fast.actors.len() {
        cooperate().await;
        let (past, pending) = fast.actors.split_at_mut(next);
        let take = &mut pending[0];
        let Some(i) = scene.humans.iter().position(|h| h.id == take.actor_id) else {
            continue;
        };
        let h = &scene.humans[i];
        if scene.generator_version >= 460 && take.action == Action::Walk {
            if let Some(audience) = &mut fallback_audience {
                audience.fit_encounter(
                    scene,
                    h,
                    take,
                    walkers.iter().filter_map(|w| {
                        Some((
                            &scene.humans[w.person],
                            g.humans[w.person].fast_clip.as_ref()?,
                        ))
                    }),
                );
            }
        }
        let body = &mut g.humans[i];
        let Some(skin) = &body.activity_skin else {
            continue;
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
                    if !allow_gesture && !allow_reach {
                        continue;
                    }
                    let listener = fallback_audience
                        .as_mut()
                        .and_then(|a| a.listener(scene, h));
                    take.wait_in_place(scene, h, frames, listener, &fast.clearance_fallbacks);
                } else {
                    if take.pickup.take().is_some() {
                        take.action = Action::FloorReach;
                        if scene.generator_version >= 377 {
                            take.sample_floor_motion(scene.seed, h, frames);
                        }
                    }
                    take.amplitude *= 0.6;
                }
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
                    take.facial_motion = FacialMotion::sample(
                        h,
                        scene,
                        face.seconds,
                        take.action == Action::Converse,
                    );
                }
            }
            if proposed == Action::Walk
                && !matches!(take.action, Action::Walk | Action::Converse)
                && scene.generator_version >= 459
            {
                if let Some(face) = &mut take.facial_motion {
                    face.speaking = false;
                }
            }
            let clip = take.clip_at_version(frames, h, body, scene.generator_version);
            if take
                .pickup
                .is_some_and(|p| !p.clears_body(&clip, take.frequency_hz))
            {
                continue;
            }
            let walking = take.action == Action::Walk;
            let record = scene.fits_world_before_rig();
            let mut clearance = Clearance {
                tree,
                cameras,
                people,
                walkers: &walkers,
                earlier: &past[..accepted],
                person: i,
                walking,
                carried: take.pickup.map(|p| p.object_id),
                floor: h.position.y,
                version: scene.generator_version,
            };
            if let Some((all, sections)) = clearance.sections(take, tf, skin, &clip, record) {
                take.proposed = take
                    .proposed
                    .or((proposed != take.action).then_some(proposed));
                if record {
                    take.swept_bounds = sections;
                }
                if walking && scene.generator_version >= 458 {
                    walkers.push(Walker {
                        person: i,
                        rest: people[i],
                        admitted: accepted,
                    });
                }
                if scene.generator_version >= 458 && proposed == Action::Walk && !walking {
                    if let Some(audience) = &mut fallback_audience {
                        audience.settled(h.id);
                    }
                }
                people[i] = union(people[i], all);
                body.fast_clip = Some(clip);
                fast.actors.swap(next, accepted);
                accepted += 1;
                break;
            }
        }
    }
    fast.actors.truncate(accepted);
    scene.fast_human_motion = Some(fast);
    walkers
}

#[test]
fn walkers_protect_neighboring_sweeps_and_reuse_an_empty_aisle() {
    let a = (Vec3::ZERO, Vec3::ONE);
    let b = (Vec3::X * 3., Vec3::ONE + Vec3::X * 3.);
    let path = [a, b, b, b, a];
    assert!(!separated(a, Some(0), &path));
    assert!(!separated(a, Some(1), &path));
    assert!(separated(a, Some(2), &path));
    assert!(!separated(a, Some(3), &path));
    assert!(!separated(a, Some(4), &path));
    assert!(!separated(b, Some(5), &path));
    assert!(!separated(b, Some(0), &[]));
    let corner = (
        Vec3::X * 3. + Vec3::Z * 3.,
        Vec3::ONE + Vec3::X * 3. + Vec3::Z * 3.,
    );
    let inside = (Vec3::Z * 3., Vec3::ONE + Vec3::Z * 3.);
    let bend = [union(a, b), union(b, corner)];
    assert!(overlaps(inside, union(a, corner)));
    assert!(separated(inside, None, &bend));
    assert!(!separated(corner, None, &bend));
    assert!(!separated(inside, None, &[]));
}
