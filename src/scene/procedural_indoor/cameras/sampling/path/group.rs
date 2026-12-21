//! In a narrow aisle a moving reference can have good peer viewpoints at
//! both ends, yet drawing a complete peer trajectory almost never finds both.
//! Solve the most constrained (person) view first, then join compatible
//! endpoints. This is a final bounded search, with the same admission rules.
use super::*;
use crate::scene::procedural_indoor::{
    cameras::{
        coverage::VisibilityView,
        diversity::{horizontal_spread, Track},
        multiview::{checkpoint_views, qualifying_peer_views, EdgeRule, MultiViewSettings},
        rig::{accepts_geometry, MixedRigContract},
    },
    layout::stream,
};

mod endpoints;
mod peer;

const ANCHORS: usize = 32;
const ANCHOR_SWEEPS: usize = 4 * SWEEPS;
const PEER_SWEEPS: usize = 8 * SWEEPS;
const VIEW_TESTS: usize = 16_384;
const TRACK_TESTS: usize = 32_768;

// Try different placements only after a complete group failed to fit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Standard,
    // A wider view increases common coverage through an opening.
    Wide,
    // With many peers, early choices can leave too few distinct endpoints.
    MoreEndpoints,
    // Follow the reference gaze as the rig moves along a narrow aisle.
    Follow,
    // Place the peers just outside the required baseline.
    Nearby,
    // Try a wide pinhole peer alongside a calibrated angular lens.
    WidePeers,
}

struct Attempt {
    pass: Pass,
    stream: u64,
    divisor: usize,
}

impl Attempt {
    const fn new(pass: Pass, stream: u64, divisor: usize) -> Self {
        Self {
            pass,
            stream,
            divisor,
        }
    }

    // Keep three full search budgets. Split the last one for small rigs.
    // Reusing a stream gives a promising anchor a second chance with a
    // different set of peer positions or lenses.
    fn plan(count: usize, mixed: bool, version: u32) -> &'static [Self] {
        use Pass::*;
        const LARGE: &[Attempt] = &[
            Attempt::new(Standard, 0, 1),
            Attempt::new(MoreEndpoints, 1, 1),
            Attempt::new(Follow, 2, 1),
        ];
        const PINHOLE: &[Attempt] = &[
            Attempt::new(Standard, 0, 1),
            Attempt::new(Wide, 1, 1),
            Attempt::new(Follow, 2, 2),
            Attempt::new(Nearby, 1, 2),
        ];
        const MIXED: &[Attempt] = &[
            Attempt::new(Standard, 0, 1),
            Attempt::new(Wide, 1, 1),
            Attempt::new(Follow, 2, 2),
            Attempt::new(WidePeers, 0, 4),
            Attempt::new(WidePeers, 3, 4),
        ];
        // A fourth independent path can fit just outside the minimum
        // reference baseline even when all the room-wide peers fail. Split
        // the last pass with that shell. For three pinholes also try a fresh
        // wide reference rather than repeatedly following a blocked gaze.
        const FOUR: &[Attempt] = &[
            Attempt::new(Standard, 0, 1),
            Attempt::new(MoreEndpoints, 1, 1),
            Attempt::new(Follow, 2, 2),
            Attempt::new(Nearby, 1, 2),
        ];
        const THREE_PINHOLE: &[Attempt] = &[
            Attempt::new(Standard, 0, 1),
            Attempt::new(Wide, 1, 1),
            Attempt::new(Follow, 2, 4),
            Attempt::new(Nearby, 1, 4),
            Attempt::new(WidePeers, 5, 2),
        ];
        match (count, mixed) {
            (4, _) if version >= FITTED_RECOVERY_VERSION => FOUR,
            (3, false) if version >= FITTED_RECOVERY_VERSION => THREE_PINHOLE,
            (4.., _) => LARGE,
            (_, true) => MIXED,
            _ => PINHOLE,
        }
    }
}

#[test]
fn splitting_recovery_never_increases_the_three_pass_budget() {
    for version in [516, FITTED_RECOVERY_VERSION] {
        for count in 2..=8 {
            for mixed in [false, true] {
                let attempts = Attempt::plan(count, mixed, version);
                for limit in [ANCHORS, PEER_SWEEPS, VIEW_TESTS, TRACK_TESTS] {
                    let total: usize = attempts.iter().map(|a| limit / a.divisor).sum();
                    assert!(total <= 3 * limit);
                }
            }
        }
    }
}

struct Group<'a> {
    pass: Pass,
    divisor: usize,
    room: &'a IndoorManifest,
    count: usize,
    coverage: &'a Coverage,
    policy: &'a MultiViewSettings,
    mixed: Option<MixedRigContract>,
    eyes: Vec<Vec3>,
    anchor_sweeps: usize,
    peer_sweeps: usize,
    view_tests: usize,
    track_tests: usize,
}

struct Prefix {
    cameras: Vec<IndoorCamera>,
    tracks: Vec<Track>,
    views: Vec<VisibilityView>,
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::cameras) fn recover_moving_group(
        &mut self,
        count: usize,
    ) -> bool {
        let settings = &self.camera_settings;
        let Some(policy) = settings.multiview.as_ref() else {
            return false;
        };
        // The endpoint search constructs a reference star of individually
        // moving room cameras. Preserve rigid rigs, special motion programs,
        // fixed slots, mounts and sampled overlap strata in their own solvers.
        if !(2..=8).contains(&count)
            || settings.handheld.is_some()
            || settings.overlap_mixture.is_some()
            || settings.path_length_min <= 0.
            || policy.trajectory_variation <= 0.
            || policy.target_variation <= 0.
            || settings.validate().is_err()
            || (0..count).any(|i| {
                settings.ceiling_mounted(self.seed, i) || !settings.camera_moves(self.seed, i)
            })
        {
            return false;
        }
        let mixed = MixedRigContract::new(policy)
            .filter(|_| (0..count).any(|i| settings.lens_for(self.seed, i).is_some()));
        let coverage = Coverage::new(self);
        let mut proposals = 0;
        let mut solution = None;
        // Each anchor needs room for a complete single-camera search.
        // Share actual sweep usage across retries: rounding a fractional
        // budget down to whole searches can starve an almost complete rig.
        let mut anchor_budget = 3 * ANCHOR_SWEEPS;
        for attempt in Attempt::plan(count, mixed.is_some(), self.generator_version) {
            if anchor_budget < SWEEPS {
                break;
            }
            let mut search = Group {
                pass: attempt.pass,
                divisor: attempt.divisor,
                room: self,
                count,
                coverage: &coverage,
                policy,
                mixed,
                eyes: Vec::new(),
                anchor_sweeps: 0,
                peer_sweeps: 0,
                view_tests: 0,
                track_tests: 0,
            };
            let domain = u64::from_le_bytes(*b"RoomPair")
                .wrapping_add(attempt.stream.wrapping_mul(0x517c_c1b7_2722_0a95));
            solution = search.solve(stream(self.seed, domain), anchor_budget.min(ANCHOR_SWEEPS));
            anchor_budget -= search.anchor_sweeps;
            proposals += search.anchor_sweeps + search.peer_sweeps;
            if solution.is_some() {
                break;
            }
        }
        self.camera_diagnostics.recovery_path_proposals += proposals;
        if let Some(cameras) = solution {
            self.cameras = cameras;
            true
        } else {
            false
        }
    }
}

impl Group<'_> {
    fn exhausted(&self) -> bool {
        self.view_tests >= VIEW_TESTS / self.divisor
            || self.track_tests >= TRACK_TESTS / self.divisor
            || self.peer_sweeps >= PEER_SWEEPS / self.divisor
    }

    fn solve(&mut self, mut rng: ChaCha8Rng, anchor_limit: usize) -> Option<Vec<IndoorCamera>> {
        let first = self
            .room
            .camera_diagnostics
            .person_framing_camera
            .unwrap_or(0);
        let person = requires_person(self.room, first);
        let mut peers: Vec<_> = (0..self.count).filter(|&slot| slot != first).collect();
        if matches!(self.pass, Pass::Follow | Pass::WidePeers) && self.mixed.is_some() {
            // Always establish the logical reference first. Solve constrained
            // lenses before filling the remaining slots with pinhole views.
            peers.sort_by_key(|&slot| {
                (
                    slot != 0,
                    self.room
                        .camera_settings
                        .lens_for(self.room.seed, slot)
                        .is_none(),
                )
            });
        }
        let mut anchor = Search::new(self.room, self.coverage, first)?;
        self.eyes = anchor.sample_eyes(&mut rng);
        if self.eyes.len() < 2 {
            return None;
        }
        let mut misses = 0;
        for attempt in 0..ANCHORS / self.divisor {
            if self.exhausted() || self.anchor_sweeps + SWEEPS > anchor_limit {
                break;
            }
            anchor.proposals = 0;
            let camera = anchor.connect(&mut rng, person);
            self.anchor_sweeps += anchor.proposals;
            let Some(mut camera) = camera else {
                misses += 1;
                if misses == 2 {
                    break;
                }
                continue;
            };
            if matches!(self.pass, Pass::Wide | Pass::WidePeers) && camera.fisheye.is_none() {
                let original = camera.fov_degrees;
                camera.fov_degrees = self.room.camera_settings.intrinsics.recovery(100.);
                // The near-plane corners move outwards when widening the lens.
                if (camera.fov_degrees > original
                    && !self.coverage.clearance.curve_clear(self.room, &camera))
                    || !self.coverage.suitable(&camera, person)
                {
                    camera.fov_degrees = original;
                }
            }
            let mut group = Prefix {
                tracks: vec![Track::new(&camera)],
                views: checkpoint_views(self.coverage, &camera, self.room.camera_aspect_ratio),
                cameras: vec![camera],
            };
            for &slot in &peers {
                let Some((camera, track, views)) =
                    self.peer(&group, slot, attempt % 2 != 0, &mut rng)
                else {
                    break;
                };
                if slot == 0 {
                    // The person/reference edge is symmetric. Every subsequent
                    // edge must be tested against logical camera zero.
                    group.views = views;
                    group.cameras.insert(0, camera);
                    group.tracks.insert(0, track);
                } else {
                    group.cameras.push(camera);
                    group.tracks.push(track);
                }
            }
            if group.cameras.len() == self.count {
                // A camera's lens, roll and sensor size are tied to its logical
                // slot. Undo the search order before emitting the manifest.
                let mut slots = peers.clone();
                slots.insert(usize::from(first != 0), first);
                let mut ordered: Vec<_> = slots.into_iter().zip(group.cameras).collect();
                ordered.sort_unstable_by_key(|(slot, _)| *slot);
                let cameras: Vec<_> = ordered.into_iter().map(|(_, c)| c).collect();
                // Covariance accumulation is sensitive to order at the boundary.
                let tracks: Vec<_> = cameras.iter().map(Track::new).collect();
                if accepts_geometry(self.policy, self.mixed, &cameras, &tracks, None, true) {
                    return Some(cameras);
                }
            }
        }
        None
    }
}
