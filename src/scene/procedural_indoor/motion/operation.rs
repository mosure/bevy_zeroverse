//! An admitted rigid stroke can be traversed, held at its stop and retraced.
//! Sampling the stroke does not depend on frame order or repeat collision work.
use super::*;

/// A smaller adjustment after a movable item has returned to rest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RepositionAdjustment {
    pub starts_at: f32,
    pub peaks_at: f32,
    /// Fraction of the admitted displacement.
    pub amplitude: f32,
}

/// An outward stroke, dwell and return on the room’s normalized clock.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OperationCycle {
    pub starts_at: f32,
    pub reaches_stop_at: f32,
    pub leaves_stop_at: f32,
    pub returns_at: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjustment: Option<RepositionAdjustment>,
}

impl OperationCycle {
    pub(super) fn sample(joint: &Joint, policy: &IndoorMotionConfig, version: u32) -> Option<Self> {
        let surface = version >= SURFACE_SLIDE_VERSION
            && joint.kind == MotionKind::Prop
            && joint.contact == Contact::Surface;
        // The pickup stroke already lifts and sets down. Retracing that arc
        // would launch the item again. A clearance-limited planar slide may return.
        if surface && joint.effective_lift() > 0. {
            return None;
        }
        let expanded = version >= REPOSITION_RETURN_VERSION;
        let mobile = (policy.reposition_return_fraction, *b"MoveBack");
        let operated = (policy.operation_return_fraction, *b"OpReturn");
        let (fraction, domain) = match joint.kind {
            MotionKind::Chair | MotionKind::Cart if expanded => mobile,
            MotionKind::Prop if joint.contact != Contact::Free && expanded => mobile,
            MotionKind::Covering if expanded => (policy.covering_return_fraction, *b"DrawBack"),
            MotionKind::WindowSash
            | MotionKind::TeachingBoard
            | MotionKind::Cabinet
            | MotionKind::Appliance => operated,
            // Synchronized sliding leaves share a cycle; revolving wings keep their direction.
            MotionKind::Door if !joint.coupled || joint.angle.abs() < 1e-6 => operated,
            // A hinged laptop lid and a loose tabletop object both report as a prop.
            MotionKind::Prop if joint.contact == Contact::Free && joint.angle != 0. => operated,
            _ => return None,
        };
        if fraction <= 0. {
            return None;
        }
        let mut r = stream(joint.program_seed, u64::from_le_bytes(domain));
        if r.random::<f32>() >= fraction {
            return None;
        }
        let sustained = domain != *b"OpReturn";
        let (start, end, duration) = if surface {
            let [start, end] = joint.interval;
            (start, end, end - start)
        } else {
            let duration = r.random_range(if sustained { 0.84..0.99 } else { 0.39..0.95 });
            let start = r.random_range(0.0..1. - duration);
            (start, start + duration, duration)
        };
        // A seated swivel or hand adjustment can recur within a take. A loaded
        // cart or a long pull gets the entire interval for its single round trip.
        let adjustment = (domain == *b"MoveBack"
            && !surface
            && joint.kind != MotionKind::Cart
            && joint.effective_translation().length_squared() <= 1.
            && r.random_bool(0.8))
        .then(|| {
            let starts_at = start + duration * r.random_range(0.54..0.68);
            RepositionAdjustment {
                starts_at,
                peaks_at: starts_at + (end - starts_at) * r.random_range(0.43..0.6),
                amplitude: r.random_range(0.42..0.76),
            }
        });
        let first = adjustment.map_or(duration, |a| a.starts_at - start);
        let dwell = r.random_range(if sustained { 0.045..0.15 } else { 0.12..0.43 }) * first;
        let outward = (first - dwell) * r.random_range(0.32..0.65);
        Some(Self {
            starts_at: start,
            reaches_stop_at: start + outward,
            leaves_stop_at: start + outward + dwell,
            returns_at: end,
            adjustment,
        })
    }

    /// Zero at rest, one at the admitted stop. Times are normalized scene progress.
    pub fn stroke_fraction_at(self, progress: f32) -> f32 {
        if progress <= self.starts_at || progress >= self.returns_at {
            return 0.;
        }
        let mut end = self.returns_at;
        if let Some(adjustment) = self.adjustment {
            if progress >= adjustment.starts_at {
                let t = if progress <= adjustment.peaks_at {
                    (progress - adjustment.starts_at) / (adjustment.peaks_at - adjustment.starts_at)
                } else {
                    (end - progress) / (end - adjustment.peaks_at)
                };
                return adjustment.amplitude * smooth(t);
            }
            end = adjustment.starts_at;
        }
        let t = if progress < self.reaches_stop_at {
            (progress - self.starts_at) / (self.reaches_stop_at - self.starts_at)
        } else if progress > self.leaves_stop_at {
            (end - progress) / (end - self.leaves_stop_at)
        } else {
            return 1.;
        };
        smooth(t)
    }
}

fn smooth(t: f32) -> f32 {
    t * t * (3. - 2. * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy(operate: f32, reposition: f32, covering: f32) -> IndoorMotionConfig {
        IndoorMotionConfig {
            operation_return_fraction: operate,
            reposition_return_fraction: reposition,
            covering_return_fraction: covering,
            ..Default::default()
        }
    }
    #[test]
    fn operation_cycles_have_distinct_timing_nested_selection_and_exact_holds() {
        let mut selected = [0; 3];
        let mut midpoints = Vec::new();
        for seed in 0..384 {
            let joint = construction::rigid(
                MotionKind::Cabinet,
                seed,
                Vec3::ZERO,
                Vec3::Y,
                0.9,
                Vec3::ZERO,
            );
            let full = OperationCycle::sample(&joint, &policy(1., 0., 0.), OPERATION_CYCLE_VERSION)
                .unwrap();
            for (i, p) in [0., 0.5, 1.].into_iter().enumerate() {
                if let Some(c) =
                    OperationCycle::sample(&joint, &policy(p, 0., 0.), SURFACE_SLIDE_VERSION)
                {
                    assert_eq!(c, full);
                    selected[i] += 1;
                }
            }
            let c = full;
            assert!(
                0. <= c.starts_at
                    && c.starts_at < c.reaches_stop_at
                    && c.reaches_stop_at < c.leaves_stop_at
                    && c.leaves_stop_at < c.returns_at
                    && c.returns_at <= 1.
            );
            midpoints.push((c.reaches_stop_at + c.leaves_stop_at) * 0.5);
            for (t, val) in [
                (0., 0.),
                (c.starts_at, 0.),
                (c.reaches_stop_at, 1.),
                (c.leaves_stop_at, 1.),
                (c.returns_at, 0.),
                (1., 0.),
            ] {
                assert_eq!(c.stroke_fraction_at(t), val);
            }
            for s in [0.04, 0.25, 0.56, 0.91] {
                let out = c.stroke_fraction_at(c.starts_at.lerp(c.reaches_stop_at, s));
                let back = c.stroke_fraction_at(c.returns_at.lerp(c.leaves_stop_at, s));
                assert!((out - back).abs() < 0.00001);
            }
        }
        midpoints.sort_by(f32::total_cmp);
        assert_eq!((selected[0], selected[2]), (0, 384));
        assert!((150..235).contains(&selected[1]));
        assert!(midpoints[345] - midpoints[38] > 0.22);
        eprintln!("operation cycles across 384 seeds: half-policy {}, stop midpoint p10/p50/p90 {:.3}/{:.3}/{:.3}",selected[1],midpoints[38],midpoints[192],midpoints[345]);
    }

    #[test]
    fn cyclic_operation_is_limited_to_hardware_that_can_physically_return() {
        for (kind, contact, coupled, angle, can_return) in [
            (MotionKind::Door, Contact::Free, true, 0., true),
            (MotionKind::Door, Contact::Free, true, 1.3, false),
            (MotionKind::Door, Contact::Free, false, 0.5, true),
            (MotionKind::Appliance, Contact::Free, false, 0.5, true),
            (MotionKind::TeachingBoard, Contact::Free, false, 0.7, true),
            (MotionKind::Prop, Contact::Free, false, 0.3, true),
            (MotionKind::Prop, Contact::Surface, false, 0.3, false),
            (MotionKind::Chair, Contact::Floor, false, 0.7, false),
            (MotionKind::Cart, Contact::Floor, false, 0.3, false),
            (MotionKind::Fan, Contact::Free, false, 8., false),
            (MotionKind::Covering, Contact::Free, false, 0., false),
        ] {
            let mut joint = construction::rigid(kind, 2, Vec3::ZERO, Vec3::Y, angle, Vec3::X);
            joint.coupled = coupled;
            joint.contact = contact;
            assert_eq!(
                OperationCycle::sample(&joint, &policy(1., 0., 0.), SURFACE_SLIDE_VERSION)
                    .is_some(),
                can_return,
                "{kind:?}"
            );
            let reposition = matches!(kind, MotionKind::Chair | MotionKind::Cart)
                || (kind == MotionKind::Prop && contact != Contact::Free);
            assert_eq!(
                OperationCycle::sample(&joint, &policy(0., 1., 0.), SURFACE_SLIDE_VERSION)
                    .is_some(),
                reposition
            );
            assert_eq!(
                OperationCycle::sample(&joint, &policy(0., 0., 1.), SURFACE_SLIDE_VERSION)
                    .is_some(),
                kind == MotionKind::Covering
            );
            assert!(
                OperationCycle::sample(&joint, &policy(0., 1., 1.), OPERATION_CYCLE_VERSION)
                    .is_none()
            );
        }
    }

    #[test]
    fn short_adjustments_seek_within_the_original_sweep_and_exclude_loaded_carts() {
        let policy = policy(0., 1., 1.);
        let mut count = 0;
        for seed in 0..128 {
            let mut joint = construction::rigid(
                MotionKind::Chair,
                seed,
                Vec3::ZERO,
                Vec3::Y,
                0.7,
                Vec3::X * 0.4,
            );
            let cycle = OperationCycle::sample(&joint, &policy, SURFACE_SLIDE_VERSION).unwrap();
            if let Some(a) = cycle.adjustment {
                count += 1;
                assert!(
                    cycle.leaves_stop_at < a.starts_at
                        && a.starts_at < a.peaks_at
                        && a.peaks_at < cycle.returns_at
                );
                assert!((0.42..0.76).contains(&a.amplitude));
                for (t, expected) in [
                    (1., 0.),
                    (a.peaks_at, a.amplitude),
                    (a.starts_at, 0.),
                    (cycle.reaches_stop_at, 1.),
                    (0., 0.),
                ] {
                    assert_eq!(cycle.stroke_fraction_at(t), expected);
                }
                assert!((0..=200)
                    .all(|i| (0.0..=1.).contains(&cycle.stroke_fraction_at(i as f32 / 200.))));
            }
            joint.kind = MotionKind::Cart;
            assert!(
                OperationCycle::sample(&joint, &policy, SURFACE_SLIDE_VERSION)
                    .unwrap()
                    .adjustment
                    .is_none()
            );
            joint.kind = MotionKind::Chair;
            joint.translation = Vec3::X * 1.4;
            assert!(
                OperationCycle::sample(&joint, &policy, SURFACE_SLIDE_VERSION)
                    .unwrap()
                    .adjustment
                    .is_none()
            );
        }
        assert!((64..123).contains(&count));
    }
}
