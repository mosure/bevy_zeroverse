//! Time from observing the new optical root to releasing or abandoning it.
//! Submission is queue ordering, independent of window acquisition or scanout.
use super::{BevyZeroverseConfig, KioskPlayback, SceneCaptureState};
use crate::scene::capture_ready::SceneDrawStats;
use bevy::prelude::{warn, Entity, World};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum KioskDrawOutcome {
    /// Every requested logical view reached the GPU queue.
    Submitted,
    /// A terminal preparation or render failure was observed.
    Failed,
    /// The draw did not reach the queue within the playback deadline.
    TimedOut,
}

/// Last completed first-draw decision for a kiosk's RGB grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct KioskFirstDraw {
    pub seed: u64,
    pub outcome: KioskDrawOutcome,
    /// Active wait, excluding hidden time and background preparation.
    pub elapsed_ms: u64,
    /// Main-world updates held before this decision.
    pub checks: u32,
    /// Render-world observations for the final optical ticket, when available.
    pub render: Option<SceneDrawStats>,
}

impl KioskFirstDraw {
    /// Read without advancing playback or polling the device.
    pub fn last(world: &World) -> Option<Self> {
        world.get_resource::<KioskPlayback>()?.last_draw
    }
}

/// Preserve the wait that ended in this update. The next update can have a
/// different root even when replaying the very same seed.
pub(super) struct DrawEvent {
    root: Entity,
    outcome: KioskDrawOutcome,
    wait: Option<DrawWait>,
    now: Duration,
}

impl DrawEvent {
    pub(super) fn record(self, seed: u64, ready: &SceneCaptureState) -> KioskFirstDraw {
        let Self {
            root,
            outcome,
            wait,
            now,
        } = self;
        let elapsed = wait.map_or(Duration::ZERO, |w| now.saturating_sub(w.since));
        KioskFirstDraw {
            seed,
            outcome,
            elapsed_ms: elapsed.as_millis().try_into().unwrap_or(u64::MAX),
            checks: wait.map_or(0, |w| w.checks),
            render: ready.draw_stats(root),
        }
    }
}

// The first submitted optical draw has its own deadline after room installation.
const MAX_HOLD: Duration = Duration::from_secs(18);
// At cold start CPU lighting may still be running for an installed root.
// Later rooms normally finish their lighting in the background.
const COLD_HOLD: Duration = Duration::from_secs(45);

#[derive(Clone, Copy)]
struct DrawWait {
    root: Entity,
    since: Duration,
    checks: u32,
}

impl DrawWait {
    fn waiting(&mut self, now: Duration, limit: Duration, cold_web: bool) -> bool {
        let elapsed = now.saturating_sub(self.since);
        self.checks = self.checks.saturating_add(1);
        // Cold WebGPU pipeline compilation can occupy the entire first
        // animation frame. Give extraction, upload and draw a chance to run
        // before skipping the requested seed. A responsive browser keeps
        // the normal deadline, and even a starved one has a hard limit.
        elapsed < limit || (cold_web && self.checks <= 4 && elapsed < Duration::from_secs(120))
    }
}

#[derive(Default)]
pub(super) struct Handoff {
    room: Option<DrawWait>,
    displayed: Option<Entity>,
    skipped: Option<Entity>,
    pub(super) withheld: Option<Entity>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Decision {
    Hold,
    Show,
    Replace,
}

impl Handoff {
    pub(super) fn checks(&self) -> Option<u32> {
        self.room.map(|wait| wait.checks)
    }

    pub(super) fn observe(
        &mut self,
        root: Option<Entity>,
        ready: Option<Entity>,
        failed: bool,
        now: Duration,
        args: &BevyZeroverseConfig,
    ) -> (Decision, Option<DrawEvent>) {
        let first = root.filter(|&r| Some(r) != self.displayed && Some(r) != self.skipped);
        let wait = self.room;
        if failed && args.regenerate_ms != 0 && first.is_some() {
            self.skipped = first;
        }
        let decision = self.decide(root, ready, now, args);
        let event = first
            .filter(|_| decision != Decision::Hold)
            .map(|root| DrawEvent {
                root,
                outcome: if failed {
                    KioskDrawOutcome::Failed
                } else if ready == Some(root) {
                    KioskDrawOutcome::Submitted
                } else {
                    KioskDrawOutcome::TimedOut
                },
                wait: wait.filter(|w| w.root == root),
                now,
            });
        (decision, event)
    }

    fn decide(
        &mut self,
        root: Option<Entity>,
        ready: Option<Entity>,
        now: Duration,
        args: &BevyZeroverseConfig,
    ) -> Decision {
        let automatic = args.regenerate_ms != 0;
        let Some(root) = root else {
            self.room = None;
            return Decision::Show;
        };
        if self.displayed == Some(root) {
            return Decision::Show;
        }
        // A late draw must not briefly flash a room already being replaced.
        if automatic && self.skipped == Some(root) {
            return Decision::Replace;
        }
        if ready != Some(root) {
            let cold = automatic && self.displayed.is_none() && self.skipped.is_none();
            let limit = if cold && args.indoor_quality.diffuse_gi() {
                COLD_HOLD
            } else {
                MAX_HOLD
            };
            if self.room.as_ref().is_some_and(|wait| wait.root != root) {
                self.room = None;
            }
            let wait = self.room.get_or_insert(DrawWait {
                root,
                since: now,
                checks: 0,
            });
            if wait.waiting(now, limit, cold && cfg!(target_arch = "wasm32")) {
                return Decision::Hold;
            }
            if automatic {
                self.skipped = Some(root);
                return Decision::Replace;
            }
            warn!(
                ?root,
                "Kiosk RGB readiness timed out, resuming live presentation"
            );
        }
        self.room = None;
        self.displayed = Some(root);
        Decision::Show
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    #[test]
    fn cold_webgpu_compilation_cannot_consume_all_draw_attempts_or_wait_forever() {
        let wait = || DrawWait {
            root: Entity::PLACEHOLDER,
            since: Duration::ZERO,
            checks: 0,
        };
        let mut slow = wait();
        for t in [0, 59, 101, 102] {
            assert!(slow.waiting(Duration::from_secs(t), MAX_HOLD, true));
        }
        assert!(!slow.waiting(Duration::from_secs(103), MAX_HOLD, true));
        assert!(!wait().waiting(Duration::from_secs(120), MAX_HOLD, true));
        assert!(!wait().waiting(MAX_HOLD, MAX_HOLD, false));
        let mut active = wait();
        for _ in 0..30 {
            assert!(active.waiting(Duration::from_secs(1), MAX_HOLD, true));
        }
        assert!(!active.waiting(MAX_HOLD, MAX_HOLD, true));
    }

    #[test]
    fn automated_handoff_skips_an_incomplete_room_even_if_a_late_receipt_arrives() {
        let mut world = World::new();
        let a = world.spawn_empty().id();
        let b = world.spawn_empty().id();
        let mut config = crate::app::presentation::parse_cli(["viewer", "--kiosk"]).unwrap();
        let mut gate = Handoff::default();
        let now = Duration::from_secs(63);
        assert_eq!(gate.decide(None, None, now, &config), Decision::Show);
        assert_eq!(gate.decide(Some(a), None, now, &config), Decision::Hold);
        assert_eq!(
            gate.decide(Some(a), None, now + MAX_HOLD, &config),
            Decision::Hold
        );
        let now = now + MAX_HOLD;
        assert_eq!(gate.decide(Some(a), Some(a), now, &config), Decision::Show);
        // The same seed can be reissued. A late callback is for the old entity.
        assert_eq!(gate.decide(Some(b), Some(a), now, &config), Decision::Hold);
        let deadline = now + MAX_HOLD;
        assert_eq!(
            gate.decide(Some(b), None, deadline - Duration::from_millis(1), &config),
            Decision::Hold
        );
        assert_eq!(
            gate.decide(Some(b), None, deadline, &config),
            Decision::Replace
        );
        assert_eq!(
            gate.decide(Some(b), Some(b), deadline, &config),
            Decision::Replace
        );
        assert_eq!(gate.displayed, Some(a));
        let c = world.spawn_empty().id();
        assert_eq!(
            gate.decide(Some(c), Some(b), deadline, &config),
            Decision::Hold
        );
        assert_eq!(
            gate.decide(Some(c), Some(c), deadline, &config),
            Decision::Show
        );
        // Manual mode keeps the user-selected seed.
        config.regenerate_ms = 0;
        assert_eq!(
            gate.decide(Some(b), None, deadline, &config),
            Decision::Hold
        );
        assert_eq!(
            gate.decide(Some(b), None, deadline + MAX_HOLD, &config),
            Decision::Show
        );
    }

    #[test]
    fn each_root_gets_one_decision_even_when_replaying_a_seed() {
        let mut world = World::new();
        let config = crate::app::presentation::parse_cli(["viewer", "--kiosk"]).unwrap();
        let ready = SceneCaptureState::default();
        let mut gate = Handoff::default();
        let a = Some(world.spawn_empty().id());
        let b = Some(world.spawn_empty().id());
        let c = Some(world.spawn_empty().id());
        let start = Duration::from_secs(2);
        let now = start + Duration::from_millis(143);
        assert!(gate.observe(a, None, false, start, &config).1.is_none());
        let (decision, first) = gate.observe(a, a, false, now, &config);
        let first = first.unwrap().record(7, &ready);
        assert_eq!(decision, Decision::Show);
        assert_eq!((first.elapsed_ms, first.checks), (143, 1));
        assert_eq!(first.outcome, KioskDrawOutcome::Submitted);
        assert!(gate.observe(a, None, true, now, &config).1.is_none());
        let (decision, second) = gate.observe(b, a, true, now, &config);
        let second = second.unwrap().record(7, &ready);
        assert_eq!(decision, Decision::Replace);
        assert_eq!(second.outcome, KioskDrawOutcome::Failed);
        assert_eq!((second.elapsed_ms, second.checks), (0, 0));
        assert!(gate.observe(b, b, false, now, &config).1.is_none());
        assert!(gate.observe(c, b, false, now, &config).1.is_none());
        let (decision, timeout) = gate.observe(c, b, false, now + MAX_HOLD, &config);
        assert_eq!(decision, Decision::Replace);
        let timeout = timeout.unwrap().record(7, &ready);
        assert_eq!(timeout.outcome, KioskDrawOutcome::TimedOut);
        assert_eq!(timeout.checks, 1);
        assert_eq!(timeout.elapsed_ms, MAX_HOLD.as_millis() as u64);
        assert!(gate
            .observe(c, c, false, now + MAX_HOLD, &config)
            .1
            .is_none());
    }
}
