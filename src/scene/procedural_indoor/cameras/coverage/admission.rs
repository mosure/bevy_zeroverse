//! Threshold-only queries over the same first-hit rays as Coverage::shared.
//! No estimated fractions escape into the calibrated overlap reports.
use super::{Coverage, VisibilityView};

#[derive(PartialEq, Eq)]
enum Support {
    Below,
    Between,
    AtLeast,
}

// At most 117 samples. A product can round onto the adjacent integer.
// Resolve that boundary using the same f32 division as the exported fraction.
fn required(fraction: f32, denominator: f32) -> usize {
    if fraction <= 0. {
        return 0;
    }
    if fraction > 1. || fraction.is_nan() {
        return usize::MAX;
    }
    let lower = (fraction * denominator) as usize;
    lower + usize::from((lower as f32 / denominator) < fraction)
}

impl Coverage {
    /// Classify one direction against two inclusive lower bounds in a
    /// single walk. Stop once the unanswered rays cannot affect the result.
    fn classify(
        &self,
        source: &VisibilityView,
        target: &VisibilityView,
        low: f32,
        high: f32,
    ) -> Support {
        let denominator = Self::overlap_denominator(source);
        let min = required(low, denominator);
        let goal = required(high, denominator);
        let inverse = target.pose.rotation.inverse();
        let mut hits = 0;
        let mut possible = source.points.len();
        for &point in &source.points {
            if possible < min {
                return Support::Below;
            }
            if hits >= goal {
                return Support::AtLeast;
            }
            if hits >= min && possible < goal {
                return Support::Between;
            }
            if self.visible_direction(point, target, inverse).is_some() {
                hits += 1;
            } else {
                possible -= 1;
            }
        }
        if hits < min {
            Support::Below
        } else if hits < goal {
            Support::Between
        } else {
            Support::AtLeast
        }
    }

    pub(in super::super) fn reaches_overlap(
        &self,
        source: &VisibilityView,
        target: &VisibilityView,
        floor: f32,
    ) -> bool {
        self.classify(source, target, floor, floor) == Support::AtLeast
    }

    pub(in super::super) fn overlap_in_range(
        &self,
        source: &VisibilityView,
        target: &VisibilityView,
        [lo, hi]: [f32; 2],
    ) -> bool {
        if hi >= 1. {
            self.reaches_overlap(source, target, lo)
        } else {
            // A ratio exactly on the upper edge is still in range.
            self.classify(source, target, lo, hi.next_up()) == Support::Between
        }
    }

    pub(in super::super) fn mutual_support(
        &self,
        a: &VisibilityView,
        b: &VisibilityView,
        floor: f32,
        containment: f32,
    ) -> bool {
        match self.classify(a, b, floor, containment.max(floor)) {
            Support::Below => false,
            Support::Between => self.reaches_overlap(b, a, containment),
            Support::AtLeast => self.reaches_overlap(b, a, floor),
        }
    }
}

#[cfg(test)]
#[test]
fn ray_counts_follow_reported_fractions_for_every_sensor_mask_size() {
    for pixels in 1..=117 {
        let denominator = pixels as f32;
        for hits in 0..=pixels {
            let fraction = hits as f32 / denominator;
            for threshold in [fraction.next_down(), fraction, fraction.next_up()] {
                assert_eq!(
                    hits >= required(threshold, denominator),
                    fraction >= threshold
                );
            }
        }
    }
}
