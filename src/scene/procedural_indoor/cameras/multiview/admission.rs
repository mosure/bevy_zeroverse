//! Decisions only. Exports still compute every directed fraction and angle.
use super::*;
use crate::scene::procedural_indoor::cameras::{mixture::PairTarget, rig::MixedRigContract};

#[derive(Clone, Copy)]
pub(in super::super) enum EdgeRule {
    Metric {
        min: f32,
        max: f32,
        overlap: [f32; 2],
    },
    // The mixed rig checks physical separation separately on full tracks.
    Mixed {
        floor: f32,
        containment: f32,
    },
}

impl EdgeRule {
    pub(in super::super) fn reference(
        policy: &MultiViewSettings,
        target: Option<&PairTarget>,
    ) -> Self {
        Self::Metric {
            min: policy.min_baseline.max(policy.min_reference_baseline),
            max: policy.max_baseline,
            overlap: target.map_or([policy.min_overlap, 1.], |t| t.proxy_overlap_range),
        }
    }

    pub(in super::super) fn mixed(
        contract: MixedRigContract,
        policy: &MultiViewSettings,
        a: &IndoorCamera,
        b: &IndoorCamera,
        floor: f32,
    ) -> Self {
        Self::Mixed {
            floor,
            containment: contract.containment(policy, a, b),
        }
    }

    pub(in super::super) fn accepts(
        self,
        coverage: &Coverage,
        a: &VisibilityView,
        b: &VisibilityView,
    ) -> bool {
        match self {
            Self::Metric { min, max, overlap } => {
                let d = a.pose.translation.distance(b.pose.translation);
                d + 1e-5 >= min
                    && d <= max + 1e-5
                    && coverage.overlap_in_range(a, b, overlap)
                    && coverage.overlap_in_range(b, a, overlap)
            }
            Self::Mixed { floor, containment } => coverage.mutual_support(a, b, floor, containment),
        }
    }

    pub(in super::super) fn accepts_views(
        self,
        coverage: &Coverage,
        reference: &IndoorCamera,
        a: &[VisibilityView],
        candidate: &IndoorCamera,
        b: &[VisibilityView],
    ) -> bool {
        if a.len() != CHECK_TIMES.len() || b.len() != CHECK_TIMES.len() {
            return false;
        }
        let fixed = [reference, candidate]
            .into_iter()
            .all(|c| c.motion.is_none() && c.start == c.end);
        a.iter()
            .zip(b)
            .take(if fixed { 1 } else { CHECK_TIMES.len() })
            .all(|(a, b)| self.accepts(coverage, a, b))
    }
}

impl IndoorManifest {
    /// Check a reference edge after changing the gaze or roll of a camera.
    /// Keep the complete mixed-mount track check used by accepts_camera_pair.
    pub(in super::super) fn accepts_cached_reference(
        &self,
        coverage: &Coverage,
        peer: usize,
        reference_views: &[VisibilityView],
        views: &[VisibilityView],
        targets: &[PairTarget],
    ) -> bool {
        let Some(policy) = self.camera_settings.multiview.as_ref() else {
            return true;
        };
        let a = &self.cameras[0];
        let b = &self.cameras[peer];
        let rule = if let Some(contract) = self.mixed_rig_contract() {
            let tracks = [Track::new(a), Track::new(b)];
            if !contract.accepts_geometry(policy, &[a, b], &[&tracks[0], &tracks[1]], false) {
                return false;
            }
            EdgeRule::mixed(
                contract,
                policy,
                a,
                b,
                contract.pair_overlap_floor(a, b, self.camera_aspect_ratio),
            )
        } else {
            EdgeRule::reference(policy, targets.get(peer - 1))
        };
        rule.accepts_views(coverage, a, reference_views, b, views)
    }
}

#[cfg(test)]
#[test]
fn final_visibility_follows_complete_reports_for_good_and_rejected_pairs() {
    use crate::scene::procedural_indoor::{cameras::mixture::OverlapMixture, layout::IndoorLayout};
    for seed in [17, 128, 465012] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 2, 0.).unwrap();
        scene
            .camera_settings
            .multiview
            .get_or_insert_with(Default::default)
            .graph = OverlapGraph::Reference;
        for duplicate in [false, true] {
            if duplicate {
                scene.cameras[1] = scene.cameras[0].clone();
            }
            for weights in [
                None,
                Some([1., 0., 0.]),
                Some([0., 1., 0.]),
                Some([0., 0., 1.]),
            ] {
                scene.camera_settings.overlap_mixture = weights.map(|weights| OverlapMixture {
                    weights,
                    ..default()
                });
                let full = scene
                    .camera_overlap()
                    .iter()
                    .all(|pair| scene.accepts_camera_pair(pair));
                assert_eq!(
                    scene.accepts_camera_visibility(),
                    full,
                    "{seed} {weights:?} {duplicate}"
                );
                if duplicate {
                    assert!(!full);
                }
            }
        }
    }
}
