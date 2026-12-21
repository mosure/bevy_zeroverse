//! Read-only progress for the automated indoor viewer. This reports the
//! pending room independently of the room currently visible in the viewport.
use super::{Automation, PendingIndoor, World};
use crate::sample::failure::CaptureError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StudioSkipReason {
    /// The sampled scene could not satisfy a construction constraint.
    Rejected,
    /// A job failed with valid inputs, for example a broken worker.
    Failed,
    /// Preparation, staging or a prerequisite missed the room deadline.
    TimedOut,
}

impl From<&CaptureError> for StudioSkipReason {
    fn from(value: &CaptureError) -> Self {
        match value {
            CaptureError::Rejected { .. } => Self::Rejected,
            CaptureError::Failed(_) => Self::Failed,
        }
    }
}

/// Last preparation skipped by automation. Installed rooms that miss their
/// first optical draw are tracked separately by the presentation system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct StudioSkip {
    /// Number of preparations skipped since automation was enabled.
    pub count: u64,
    pub reason: StudioSkipReason,
    pub progress: StudioProgress,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StudioStage {
    HumanReference,
    Preparation,
    Uploads,
    MaterialBake,
    Lighting,
    /// Prepared for installation. Display and capture readiness are separate.
    Ready,
}

/// Active wall-clock milliseconds spent waiting in each stage. These
/// intervals partition the total even when several jobs execute in parallel.
/// A CPU retry adds to the same seed's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct StudioStageTimes {
    pub human_reference: u64,
    pub preparation: u64,
    pub uploads: u64,
    pub material_bake: u64,
    pub lighting: u64,
}

impl StudioStageTimes {
    pub(super) fn charge(&mut self, stage: StudioStage, ms: u64) {
        let counter = match stage {
            StudioStage::HumanReference => &mut self.human_reference,
            StudioStage::Preparation => &mut self.preparation,
            StudioStage::Uploads => &mut self.uploads,
            StudioStage::MaterialBake => &mut self.material_bake,
            StudioStage::Lighting => &mut self.lighting,
            StudioStage::Ready => return,
        };
        *counter += ms;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct StudioProgress {
    pub seed: u64,
    pub stage: StudioStage,
    /// Active preparation time, excluding suspended playback and time spent
    /// waiting for a display interval after the successor is ready.
    pub elapsed_ms: u64,
    pub stage_ms: StudioStageTimes,
    /// CPU assets left to stage. None until staging begins. A zero count
    /// can still be waiting for a queue signal or material bake.
    pub remaining_assets: Option<usize>,
    /// Background staging batches across this seed's attempts, including
    /// batches that submit only material recipes.
    pub upload_batches: u32,
    /// Nominal image and mesh bytes staged in those batches. Excludes GPU
    /// scratch storage, texture generation and synchronous startup uploads.
    pub staged_bytes: u64,
    pub cpu_material_fallback: bool,
}

impl StudioProgress {
    /// Snapshot one automated attempt without polling a job or advancing time.
    /// Idle, manual and dataset sessions have no automated attempt.
    pub fn current(world: &World) -> Option<Self> {
        Self::snapshot(&world.get_resource::<PendingIndoor>()?.studio)
    }

    /// Most recent successful automated preparation. A successor can be
    /// installed in the update that finishes it, with no intervening ready
    /// snapshot. This does not imply its first RGB exposure was submitted.
    pub fn last_prepared(world: &World) -> Option<Self> {
        world.get_resource::<PendingIndoor>()?.studio.last_prepared
    }

    /// Snapshot of the most recent skipped attempt, retained across later
    /// successes so a brief failure stays observable without per-frame polling.
    pub fn last_skipped(world: &World) -> Option<StudioSkip> {
        world.get_resource::<PendingIndoor>()?.studio.last_skipped
    }

    pub(super) fn snapshot(studio: &Automation) -> Option<Self> {
        let work = studio.work.as_ref()?;
        Some(Self {
            seed: work.seed,
            stage: work.phase,
            elapsed_ms: work.elapsed_ms,
            stage_ms: work.stage_ms,
            remaining_assets: studio
                .uploads
                .as_ref()
                .map(|uploads| uploads.remaining_assets())
                .or_else(|| {
                    (work.phase == StudioStage::Ready && work.uploaded.batches > 0).then_some(0)
                }),
            upload_batches: work.uploaded.batches,
            staged_bytes: work.uploaded.bytes,
            cpu_material_fallback: studio.cpu_materials,
        })
    }
}
