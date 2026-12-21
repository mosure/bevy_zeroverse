//! Turn a moving bout into alternating support intervals. The last plant
//! gathers both feet at the destination, so only count-1 plants advance.
use super::*;

#[derive(Default)]
pub(super) struct Rhythm {
    // A private coordinate along the polyline, never exported as distance.
    // In a corner a long rotation can cost a step even in very little space.
    turns: Vec<RouteKey>,
    handoffs: Vec<f32>,
    pub(super) clock: Vec<f32>,
}

impl Rhythm {
    pub(super) fn plan(
        &mut self,
        bout: &Bout,
        take: &Take,
        variation: f32,
        reach: Reach,
        rng: &mut impl Rng,
    ) {
        let route = &take.route[bout.keys.clone()];
        let lead = route[0];
        let total_frames = bout.end_frame - bout.start_frame;
        let duration = total_frames as f32 / crate::human_motion::POSE_HZ;
        let start = lead.distance_m;
        self.turns.clear();
        let mut end = start;
        self.turns.push(lead);
        for w in route.windows(2) {
            let (a, b) = (w[0], w[1]);
            let seconds = (b.frame - a.frame) as f32 / crate::human_motion::POSE_HZ;
            end += super::super::timing::turn_cost(a, b, reach.stature).max(0.45 * seconds);
            self.turns.push(RouteKey {
                distance_m: end,
                ..b
            });
        }
        let advance = end - start;
        let preferred = reach
            .style
            .step_length(advance / duration, take.step_m, reach.stature);
        let rhythmic = (advance / preferred + 0.85).round();
        let needed = (advance / reach.limit).ceil() + 1.;
        let count = (rhythmic.max(needed) as usize).clamp(2, total_frames.max(2));
        let beats = &mut self.handoffs;
        beats.clear();
        beat_times(beats, count, start, advance, variation, 0.56, rng);
        beats[count] = end;
        self.snap(bout);

        // A planted foot supports the hip until the other foot lands. Aim
        // just short of the middle of this interval, reserving enough reach
        // to finish without a lunge. Keep the two closing contacts together.
        let beats = &mut self.handoffs;
        let mean = advance / (count - 1) as f32;
        let limit = reach.limit.max(mean);
        let min = 0.68 * mean;
        let mut previous = start;
        for k in 1..count - 1 {
            let target = beats[k] + 0.46 * (beats[k + 1] - beats[k]);
            let regular = start + k as f32 * mean;
            let remaining = (count - k - 1) as f32;
            let reserve = end - remaining * limit;
            let lower = (previous + min).max(reserve);
            let upper = (previous + limit).min(end - remaining * min);
            let goal = regular + 0.88 * (target - regular);
            previous = goal
                .clamp(lower.min(upper), upper)
                .max(reserve)
                .clamp(start, end);
            beats[k] = previous;
        }
        beats[count - 1] = end;
    }

    // Each contact falls on a unique source frame so interpolation always
    // has a stationary foot, including for non-integral exposure times.
    fn snap(&mut self, bout: &Bout) {
        self.clock.clear();
        let mut previous = bout.start_frame;
        let count = self.handoffs.len() - 1;
        self.clock.push(previous as f32);
        for (k, &edge) in self.handoffs.iter().enumerate().take(count).skip(1) {
            let i = self
                .turns
                .partition_point(|q| q.distance_m < edge)
                .clamp(1, self.turns.len() - 1);
            let (a, b) = (self.turns[i - 1], self.turns[i]);
            let t = (edge - a.distance_m) / (b.distance_m - a.distance_m).max(1e-7);
            let target = (a.frame as f32 + t * (b.frame - a.frame) as f32).round();
            let latest = bout.end_frame.saturating_sub(count - k).max(previous + 1);
            previous = (target as usize).clamp(previous + 1, latest);
            self.clock.push(previous as f32);
        }
        self.clock.push(bout.end_frame as f32);
    }

    pub(super) fn plant(&self, k: usize) -> (Vec2, f32, f32) {
        at(&self.turns, self.handoffs[k + 1], |v| v.distance_m)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Reach {
    pub(super) stature: f32,
    pub(super) style: Footwork,
    pub(super) limit: f32,
}

impl Reach {
    pub(super) fn new(body: &HumanAssembly, stature: f32, step_m: f32, style: Footwork) -> Self {
        // Respect the shorter fitted leg. Leave room for the actor's
        // preferred step length and leg-to-torso proportion to matter.
        let j = &body.local_joints;
        let leg = |k: usize| j[k].distance(j[k + 1]) + j[k + 1].distance(j[k + 2]);
        let length = leg(13).min(leg(17));
        let proportion = 0.37 * 0.305
            + 0.63 * 0.305 * length / (0.45 * stature)
            + 0.18 * (step_m / stature - 0.308);
        Self {
            style,
            stature,
            limit: stature * proportion.clamp(0.24, 0.37),
        }
    }
}

pub(super) fn beat_times(
    edges: &mut Vec<f32>,
    count: usize,
    origin: f32,
    total: f32,
    variation: f32,
    boundary: f32,
    rng: &mut impl Rng,
) {
    edges.push(0.);
    let mut sum = 0.;
    for k in 0..count {
        let end_step = k == 0 || k + 1 == count;
        let weight = rng.random_range(-1.0..1.) * variation + 1.;
        sum += weight * if end_step { boundary } else { 1. };
        edges.push(sum);
    }
    for d in edges {
        *d = origin + total * (*d / sum);
    }
}
/// Accelerate and brake over the ends of the swing. Cruise through the
/// middle instead of peaking in speed just as the shoes pass one another.
pub(super) fn swing(t: f32) -> f32 {
    const RAMP: f32 = 0.215;
    let u = t.min(1. - t);
    let d = if u < RAMP {
        0.5 * u * u / RAMP
    } else {
        u - 0.5 * RAMP
    };
    let f = d / (1. - RAMP);
    if t < 0.5 {
        f
    } else {
        1. - f
    }
}
