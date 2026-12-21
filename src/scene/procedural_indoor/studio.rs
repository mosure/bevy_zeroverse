//! One interactive successor. Only promotion sends the ordinary regeneration
//! event, so camera playback, scene roots and grid keep drawing during construction.
use super::*;
use bevy::ecs::message::MessageCursor;
use preparation::pipeline::{PreparationJob, Request};
use std::time::Duration;

const ROOM_DEADLINE: Duration = Duration::from_secs(60);

mod progress;
pub use progress::{StudioProgress, StudioSkip, StudioSkipReason, StudioStage, StudioStageTimes};

struct Work {
    seed: u64,
    started: Duration,
    phase: StudioStage,
    elapsed_ms: u64,
    stage_ms: StudioStageTimes,
    uploaded: preparation::studio_upload::UploadTotals,
}

#[derive(Default)]
pub(super) struct Automation {
    since: Option<Duration>,
    work: Option<Work>,
    last_prepared: Option<StudioProgress>,
    last_skipped: Option<StudioSkip>,
    candidate: Option<(Request, PreparationJob)>,
    uploads: Option<preparation::studio_upload::Uploads>,
    blocked: Option<Request>,
    cpu_materials: bool,
    pub(super) recover_empty_viewport: bool,
    waiting_for_bakes: Option<Duration>,
    pub(super) retry_after: Option<Duration>,
}
/// Validate the request only on a failure. A broken worker with valid inputs can
/// recover on another seed, while a malformed configuration needs an edit.
pub(super) fn next_attempt(
    key: &Request,
    error: &crate::sample::failure::CaptureError,
    automatic: bool,
    now: Duration,
) -> Option<Duration> {
    match error {
        crate::sample::failure::CaptureError::Rejected { .. } => Some(now),
        crate::sample::failure::CaptureError::Failed(_) if automatic && key.valid_inputs() => {
            Some(now + Duration::from_secs(1))
        }
        _ => None,
    }
}
impl Automation {
    fn discard_candidate(&mut self) {
        self.candidate = None;
        self.uploads = None;
        self.waiting_for_bakes = None;
    }

    fn begin(&mut self, seed: u64, now: Duration, phase: StudioStage) {
        if self.work.as_ref().is_none_or(|w| w.seed != seed) {
            info!(seed, ?phase, "Studio starting indoor room");
            self.work = Some(Work {
                seed,
                started: now,
                phase,
                elapsed_ms: 0,
                stage_ms: default(),
                uploaded: default(),
            });
        } else if let Some(work) = &mut self.work {
            if work.phase != StudioStage::Ready {
                // Round the total only once. Summing rounded frame deltas
                // would systematically lose time on high-refresh displays.
                let elapsed = now.saturating_sub(work.started).as_millis() as u64;
                work.stage_ms
                    .charge(work.phase, elapsed.saturating_sub(work.elapsed_ms));
                work.elapsed_ms = elapsed;
            }
        }
    }

    fn phase(&mut self, phase: StudioStage) {
        if let Some(work) = &mut self.work {
            work.phase = phase;
        }
    }

    fn expired(&self, now: Duration) -> bool {
        self.work.as_ref().is_some_and(|work| {
            work.phase != StudioStage::Ready && now.saturating_sub(work.started) >= ROOM_DEADLINE
        })
    }

    pub(super) fn record_skip(&mut self, reason: StudioSkipReason) {
        if let Some(progress) = StudioProgress::snapshot(self) {
            let skipped = StudioSkip {
                count: self.last_skipped.map_or(1, |s| s.count.saturating_add(1)),
                reason,
                progress,
            };
            self.last_skipped = Some(skipped);
            debug!(target: "bevy_zeroverse::studio_progress", "Studio skipped {}",
                serde_json::to_string(&skipped).unwrap_or_default());
            self.work = None;
        }
    }

    pub(super) fn expire(
        &mut self,
        now: Duration,
        sequence: &mut IndoorSequence,
        status: &mut IndoorGenerationStatus,
    ) {
        let work = self.work.as_ref().expect("expired indoor work");
        let seed = work.seed;
        error!(seed, next_seed = seed.wrapping_add(1), phase = ?work.phase,
            remaining_assets = self.uploads.as_ref().map(|uploads| uploads.remaining_assets()),
            upload_batches = work.uploaded.batches, staged_bytes = work.uploaded.bytes,
            elapsed_seconds = now.saturating_sub(work.started).as_secs_f32(),
            "Studio room exceeded the 60-second generation deadline; skipping seed");
        self.record_skip(StudioSkipReason::TimedOut);
        self.discard_candidate();
        sequence.index = sequence.index.wrapping_add(1);
        status.skipped_seed = Some(seed);
        status.consecutive_timeouts = status.consecutive_timeouts.saturating_add(1);
    }

    pub(super) fn requested_expired(
        &mut self,
        seed: u64,
        now: Duration,
        waiting_for_humans: bool,
    ) -> bool {
        let phase = if waiting_for_humans {
            StudioStage::HumanReference
        } else {
            StudioStage::Preparation
        };
        self.begin(seed, now, phase);
        // A promoted successor is already complete, even after a long display interval.
        if self
            .work
            .as_ref()
            .is_some_and(|w| w.phase != StudioStage::Ready)
        {
            self.phase(phase);
        }
        self.expired(now)
    }

    pub fn presented(&mut self, now: Duration) {
        self.since = Some(now);
        self.phase(StudioStage::Ready);
        self.last_prepared = StudioProgress::snapshot(self);
        if let Some(prepared) = self.last_prepared {
            debug!(target: "bevy_zeroverse::studio_progress", "Studio prepared {}",
                serde_json::to_string(&prepared).unwrap_or_default());
        }
        self.work = None;
        self.recover_empty_viewport = false;
        self.blocked = None;
        self.retry_after = None;
    }
    pub fn gpu_available(&self, available: bool) -> bool {
        available && !self.cpu_materials
    }
    pub fn block(&mut self, key: Request) {
        self.work = None;
        self.blocked = Some(key);
    }
    pub fn take(&mut self, key: &Request) -> Option<PreparationJob> {
        self.retry_after = None;
        self.uploads = None;
        self.waiting_for_bakes = None;
        self.blocked = None;
        let matched = self
            .candidate
            .take()
            .and_then(|(k, job)| (k == *key).then_some(job));
        if matched.is_none()
            && self
                .work
                .as_ref()
                .is_some_and(|w| w.phase == StudioStage::Ready)
        {
            self.work = None;
        }
        matched
    }
}

pub(super) fn enabled_or_armed(
    args: Res<BevyZeroverseConfig>,
    pending: Res<PendingIndoor>,
) -> bool {
    (!args.headless
        && args.regenerate_ms > 0
        && args.scene_type == ZeroverseSceneType::ProceduralIndoor)
        || pending.studio.since.is_some()
        || pending.studio.candidate.is_some()
        || pending.studio.blocked.is_some()
        || pending.studio.work.is_some()
        || pending.studio.last_prepared.is_some()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance(
    args: Res<BevyZeroverseConfig>,
    settings: Res<ZeroverseSceneSettings>,
    gi: Res<gi::IndoorGiSettings>,
    compute: Res<materials::gpu::MaterialComputeAvailable>,
    sampler: Option<Res<crate::sample::SamplerState>>,
    time: crate::app::StudioTime,
    human_assets: Option<Res<bevy_burn_human::BurnHumanAssets>>,
    mut events: ResMut<Messages<RegenerateSceneEvent>>,
    mut cursor: Local<MessageCursor<RegenerateSceneEvent>>,
    mut pending: ResMut<PendingIndoor>,
    mut sequence: ResMut<IndoorSequence>,
    mut assets: preparation::studio_upload::StudioAssets,
    mut status: ResMut<IndoorGenerationStatus>,
    mut commands: Commands,
) {
    let explicit = !cursor.is_empty(&events);
    cursor.clear(&events);
    if args.headless
        || args.regenerate_ms == 0
        || args.scene_type != ZeroverseSceneType::ProceduralIndoor
        || settings.scene_type != ZeroverseSceneType::ProceduralIndoor
        || sampler.as_ref().is_some_and(|s| s.enabled)
    {
        if pending.studio.candidate.is_some() {
            assets.cancel();
        }
        pending.studio = Automation::default();
        status.skipped_seed = None;
        status.attempted_seed = None;
        status.consecutive_timeouts = 0;
        return;
    }
    if explicit || pending.requested {
        return;
    }
    // Bevy change flags are only visible on this update. Invalidate stale
    // work before a hidden window, a redraw or a retry can defer preparation.
    // An edit gets its own deadline, even if the old job was about to expire.
    if args.is_changed() || settings.is_changed() || gi.is_changed() || compute.is_changed() {
        let studio = &mut pending.studio;
        if studio.candidate.as_ref().is_some_and(|(key, _)| {
            !key.matches_config(&args, &settings, *gi, studio.gpu_available(compute.0))
        }) {
            studio.discard_candidate();
            studio.work = None;
            assets.cancel();
        }
    }
    let now = time.elapsed();
    // The last presented image still belongs to the previous room. Reuse
    // the empty-viewport recovery path (including rejection, upload pacing
    // and preparation deadlines) without waiting out a display interval.
    if time.needs_replacement() {
        pending.studio.recover_empty_viewport = true;
    }
    if time.defer_preparation(pending.studio.recover_empty_viewport) {
        // Prioritize getting the first complete image on screen. Do not
        // compete with it for uploads or spend the new room's display time.
        if pending.studio.work.is_none() {
            pending.studio.since = Some(now);
        }
        return;
    }
    if pending.studio.retry_after.is_some_and(|time| now < time) {
        return;
    }
    let due = pending.studio.recover_empty_viewport
        || now.saturating_sub(*pending.studio.since.get_or_insert(now))
            >= Duration::from_millis(args.regenerate_ms.into());
    let Some(base) = sequence.base_seed else {
        // Also support viewers launched with initialize_scene=false.
        if due {
            events.write(RegenerateSceneEvent);
            cursor.clear(&events);
        }
        return;
    };
    let seed = base.wrapping_add(sequence.index);
    if status.attempted_seed != Some(seed) {
        status.attempted_seed = Some(seed);
    }
    let studio = &mut pending.studio;
    let available = studio.gpu_available(compute.0);
    if let Some(blocked) = &studio.blocked {
        if blocked.seed == seed && blocked.matches_config(&args, &settings, *gi, available) {
            return; // An invalid configuration cannot be repaired by sampling another seed.
        }
        studio.blocked = None;
    }
    if args.indoor_human_density > 0.0 && human_assets.is_none() {
        // The startup/recovery request owns this prerequisite and its deadline.
        // Do not enqueue construction in parallel with an unavailable reference.
        if due {
            events.write(RegenerateSceneEvent);
            cursor.clear(&events);
        }
        return;
    }
    studio.begin(seed, now, StudioStage::Preparation);
    if !due
        && studio
            .work
            .as_ref()
            .is_some_and(|w| w.phase == StudioStage::Ready)
    {
        // The completed candidate holds its assets. Configuration changes
        // were reconciled above, so idle frames need no further job polls.
        return;
    }
    if studio.expired(now) {
        studio.expire(now, &mut sequence, &mut status);
        assets.cancel();
        return;
    }
    if studio
        .candidate
        .as_ref()
        .is_none_or(|(key, _)| key.seed != seed)
    {
        let mut key = Request::new(seed, &args, &settings, *gi);
        key.gpu_materials_available(available);
        assets.cancel();
        studio.discard_candidate();
        let job = assets.spawn(&key);
        studio.candidate = Some((key, job));
    }
    let (key, job) = studio.candidate.as_mut().unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    let wait_for_lighting = args.kiosk && !studio.recover_empty_viewport;
    let Some(result) = assets.poll(
        job,
        #[cfg(not(target_arch = "wasm32"))]
        wait_for_lighting,
    ) else {
        return;
    };
    let room = match result {
        Ok(room) => room,
        Err(error) => {
            warn!("Studio could not prepare seed {seed}: {error}");
            if let Some(retry_at) = next_attempt(key, &error, true, now) {
                studio.record_skip((&error).into());
                studio.retry_after = Some(retry_at);
                sequence.index = sequence.index.wrapping_add(1);
                status.skipped_seed = Some(seed);
            } else {
                let request = key.clone();
                studio.block(request);
                status.skipped_seed = None;
                status.consecutive_timeouts = 0;
                commands.insert_resource(crate::sample::CaptureFailure(Some(error.to_string())));
            }
            studio.discard_candidate();
            assets.cancel();
            return;
        }
    };
    let work = studio.work.as_mut().expect("preparing an indoor room");
    if work.phase != StudioStage::Ready {
        work.phase = StudioStage::Uploads;
    }
    let uploads = studio.uploads.get_or_insert_with(|| {
        let uploads = preparation::studio_upload::Uploads::new(room);
        debug!(
            seed,
            assets = uploads.remaining_assets(),
            recipes = room.material_set.gpu_bakes.materials().len(),
            elapsed_seconds = now.saturating_sub(work.started).as_secs_f32(),
            "Studio room prepared, staging assets"
        );
        uploads
    });
    if !uploads.stage(room, &mut assets, &time, &mut work.uploaded) {
        return;
    }
    let recipes = &room.material_set.gpu_bakes;
    if !recipes.ready() {
        work.phase = StudioStage::MaterialBake;
        let waiting = now.saturating_sub(*studio.waiting_for_bakes.get_or_insert(now));
        if recipes.failure().is_some() || waiting >= Duration::from_secs(10) {
            // Rebuild the exact same seed with the existing CPU material oracle.
            // A failed/lost compute pipeline must neither expose blank maps
            // nor hold the displayed room indefinitely.
            warn!("Studio material bake for seed {seed} unavailable; retrying on CPU");
            studio.cpu_materials = true;
            work.phase = StudioStage::Preparation;
            // A CPU retry keeps the original seed's deadline.
            studio.discard_candidate();
            assets.cancel();
        }
        return;
    }
    // The volume can finish in the background, independently of the
    // scene root. Keep playing the old room instead of retiring it for
    // a long lighting-only wait or showing a half-lit replacement.
    #[cfg(not(target_arch = "wasm32"))]
    if wait_for_lighting && room.cpu_bake.is_some() {
        work.phase = StudioStage::Lighting;
        return;
    }
    work.phase = StudioStage::Ready;
    if due {
        debug!(seed, "Studio presenting prepared successor");
        events.write(RegenerateSceneEvent);
        cursor.clear(&events);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
