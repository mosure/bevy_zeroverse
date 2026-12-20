//! Search effort and recovery receipts. Counts include discarded anchors; final
//! path distributions are exported separately from these proposal diagnostics.
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraSamplingDiagnostics {
    /// Zero-based logical slot admitted for person framing, after any search recovery.
    /// A ceiling camera is eligible when the mounting room has an occupant. A
    /// connected mixed rig can switch free slots to frame a side-room occupant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_framing_camera: Option<usize>,
    /// Bounded redraws from the configured pinhole PDF after fixed-lens recovery.
    /// Fisheye assignments and explicitly fixed FOVs are never redrawn.
    #[serde(default)]
    pub recovery_intrinsic_draws: usize,
    /// Full path trials. A single moving camera has 1,024. Mixed-rig recovery
    /// has 16,384. A final moving-group search shares up to 36,864 more
    /// across all cameras and retries. This excludes preliminary point probes.
    #[serde(default)]
    pub recovery_path_proposals: usize,
    pub reference_proposals: usize,
    pub long_reference_requests: usize,
    pub short_reference_recoveries: usize,
    pub reference_rejections: [usize; 5],
    pub group_restarts: usize,
    /// Bounded mixed-rig search reused another feasible prefix candidate.
    #[serde(default)]
    pub prefix_backtracks: usize,
    /// Connected search may use the stricter reference-star search to complete
    /// a cramped rig. This is recorded; no overlap or spacing bound is relaxed.
    #[serde(default)]
    pub connected_reference_recoveries: usize,
    pub peer_proposals: usize,
    pub peer_rejections: [usize; 6],
    pub endpoint_adjustments: usize,
    /// A bounded peer-aware placement attempt succeeded without fallback.
    #[serde(default)]
    pub peer_search_succeeded: bool,
    #[serde(default)]
    pub peer_search_fallbacks: usize,
    /// Additional discarded work before the ordinary sampler's counters above.
    #[serde(default)]
    pub peer_search_discarded_proposals: usize,
    #[serde(default)]
    pub peer_search_discarded_reference_proposals: usize,
    /// Gaze-only refinement of already-valid rigs; never placement retries.
    #[serde(default)]
    pub peer_framing_candidates: usize,
    #[serde(default)]
    pub peer_framing_updates: usize,
    /// Optional peer-camera proposals and accepted revisions to share a visible occupant.
    #[serde(default)]
    pub shared_subject_candidates: usize,
    #[serde(default)]
    pub shared_subject_updates: usize,
    #[serde(default)]
    pub peer_weak_pairs_before: usize,
    #[serde(default)]
    pub peer_weak_pairs_after: usize,
}
