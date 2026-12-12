//! A moving recipient can only be chosen once their actual walk has cleared.
//! The second walker follows the fitted head on the same source clock. This
//! never reserves a route, changes a previous take or requires a runtime query.
use super::*;
use crate::human_motion::POSE_HZ;

impl PassingGreeting {
    /// Four intervals into the gesture midpoint and four out. This preserves
    /// the look before the hand lifts and the return to the path on release.
    fn elapsed(s: &Stroke, i: usize) -> f32 {
        let mid = 0.5 * s.duration_s;
        mid + (i as f32 - 4.) * 0.25 * (mid + if i < 4 { 0.30 } else { 0.10 })
    }

    pub(crate) fn target(&self, stroke: &Stroke, elapsed: f32) -> Vec3 {
        let Some(keys) = &self.moving_head_local_m else {
            return self.listener.head_local_m;
        };
        let mid = 0.5 * stroke.duration_s;
        let span = mid + if elapsed < mid { 0.30 } else { 0.10 };
        let u = (4. + 4. * (elapsed - mid) / span).clamp(0., 8.);
        let i = (u as usize).min(7);
        keys[i].lerp(keys[i + 1], u - i as f32)
    }
}

/// Interpolate just the head landmark. Sampling a whole frame here would
/// allocate finger and facial palettes even for distant, ineligible peers.
fn head(clip: &Clip, frame: f32) -> Vec3 {
    let last = clip.0.len() - 1;
    let u = frame.clamp(0., last as f32);
    let i = (u as usize).min(last - 1);
    clip.0[i].joints[4].lerp(clip.0[i + 1].joints[4], u - i as f32)
}

struct Approach {
    speaker: [Vec3; 9],
    target: [Vec3; 9],
    side: f32,
}

impl Approach {
    fn along(
        h: &IndoorHuman,
        route: &[RouteKey],
        s: &Stroke,
        peer: &IndoorHuman,
        clip: &Clip,
    ) -> Option<Self> {
        if h.id == peer.id
            || h.neighbor != peer.neighbor
            || clip.0.len() < 2
            || clip.0.len() != route.last()?.frame + 1
        {
            return None;
        }
        let tf = peer.transform();
        let mut sight = Self {
            speaker: [Vec3::ZERO; 9],
            target: [Vec3::ZERO; 9],
            side: 0.,
        };
        // Reject distant peers and pairs walking away before any geometry tests.
        for i in [4, 2, 6, 0, 8, 1, 3, 5, 7] {
            let frame = (s.start_s + PassingGreeting::elapsed(s, i)) * POSE_HZ;
            let (p, heading, _) = gait::at(route, frame, |k| k.frame as f32);
            let yaw = Quat::from_rotation_y(heading);
            let eye = Vec3::new(p.x, h.position.y, p.y) + yaw * h.joints[4];
            let target = tf.transform_point(head(clip, frame));
            let d = yaw.inverse() * (target - eye);
            if i == 4 {
                let key = clip.0.get(frame.round() as usize)?;
                let forward = tf.rotation * key.head * Vec3::NEG_Z;
                if !(1.15_f32.powi(2)..=4.7_f32.powi(2)).contains(&d.length_squared())
                    || forward.dot(eye - target) < 0.10 * d.length()
                {
                    return None;
                }
                sight.side = d.x;
            }
            let horizontal = d.xz().length();
            if (2..=6).contains(&i)
                && (-d.z < 0.59 * horizontal || horizontal < 0.90 || d.y.abs() > 0.36 * horizontal)
            {
                return None;
            }
            if i < 7 && -d.z < 0.18 * horizontal {
                return None;
            }
            sight.speaker[i] = eye;
            sight.target[i] = target;
        }
        // Both people must actually travel during the gesture. A long hold
        // at a waypoint should not attract waves just because it lasts longer.
        (sight.speaker[1].xz().distance(sight.speaker[7].xz()) > 0.35
            && sight.target[1].xz().distance(sight.target[7].xz()) > 0.35)
            .then_some(sight)
    }

    fn cue(&self, h: &IndoorHuman, peer: usize, stroke: usize) -> PassingGreeting {
        let tf = h.transform();
        let inv = tf.rotation.inverse();
        let keys = self.target.map(|p| inv * (p - tf.translation));
        PassingGreeting {
            stroke,
            listener: Listener {
                actor_id: peer,
                head_local_m: keys[4],
            },
            moving_head_local_m: Some(keys),
        }
    }

    fn clear(
        &self,
        sight: &mut sight::Sightlines,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        peer: usize,
    ) -> bool {
        for i in [4, 0, 8, 2, 6, 1, 3, 5, 7] {
            if !sight.visible(scene, h, peer, self.speaker[i], self.target[i]) {
                return false;
            }
        }
        // During each interval both ends of the sightline move. All four
        // triangles cover the convex hull regardless of the order of the ends.
        let lo = self
            .speaker
            .iter()
            .chain(&self.target)
            .copied()
            .reduce(Vec3::min)
            .unwrap()
            - 0.08;
        let hi = self
            .speaker
            .iter()
            .chain(&self.target)
            .copied()
            .reduce(Vec3::max)
            .unwrap()
            + 0.08;
        !sight.blockers(scene).iter().any(|&(id, bounds)| {
            id != Some(h.id)
                && id != Some(peer)
                && bounds.0.cmple(hi).all()
                && bounds.1.cmpge(lo).all()
                && (0..8).any(|i| {
                    let (a, b) = (self.speaker[i], self.speaker[i + 1]);
                    let (c, d) = (self.target[i], self.target[i + 1]);
                    passing::crosses(a, b, c, bounds)
                        || passing::crosses(a, b, d, bounds)
                        || passing::crosses(c, d, a, bounds)
                        || passing::crosses(c, d, b, bounds)
                })
        })
    }
}

impl Audience {
    pub(crate) fn fit_encounter<'a>(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        take: &mut Take,
        peers: impl Iterator<Item = (&'a IndoorHuman, &'a Clip)> + Clone,
    ) {
        let Some(g) = &mut take.gestures else { return };
        if !take.swept_bounds.is_empty() {
            // Keep stroke choice, timing and handedness on re-admission. An
            // earlier walker may have lost a gesture or the entire route.
            if let Some(cue) = g
                .passing_greeting
                .as_ref()
                .filter(|c| c.moving_head_local_m.is_some())
            {
                let peer_id = cue.listener.actor_id;
                let index = cue.stroke;
                g.passing_greeting = peers
                    .clone()
                    .find(|(peer, _)| peer.id == peer_id)
                    .and_then(|(peer, clip)| {
                        Approach::along(h, &take.route, g.strokes.get(index)?, peer, clip)
                    })
                    .filter(|path| path.clear(&mut self.sight, scene, h, peer_id))
                    .map(|path| path.cue(h, peer_id, index));
            }
            return;
        }
        if g.strokes.is_empty() || take.route.len() < 2 {
            return;
        }
        if g.passing_greeting.is_none() && peers.clone().next().is_some() {
            self.passing_walker(scene, h, &take.route, g, peers);
        }
        // An unaddressed emphatic wave can be directed off camera. Make
        // that occasional and vary the other hand motions independently.
        let mut rng = stream(
            h.seed ^ scene.seed.rotate_left(19),
            u64::from_le_bytes(*b"WalkSolo"),
        );
        let addressed = g.passing_greeting.as_ref().map(|c| c.stroke);
        for (i, s) in g.strokes.iter_mut().enumerate() {
            if addressed == Some(i) || !(s.kind.is_wave() || s.kind == StrokeKind::Beckon) {
                continue;
            }
            // Keep an occasional broad call for attention in a populated
            // room, but only beckon to an identified person.
            if s.kind == StrokeKind::Greeting && scene.humans.len() > 1 && rng.random_bool(0.36) {
                continue;
            }
            s.wave_arc = None;
            s.other_hand = 0.;
            if s.duration_s >= 1.85 && g.finger_expression.is_some() && rng.random_bool(0.60) {
                s.kind = StrokeKind::HandStretch;
                s.peak_fraction = rng.random_range(0.39..0.44);
                s.hold_fraction = rng.random_range(0.13..0.18);
            } else {
                s.kind = StrokeKind::Beat;
                s.height *= 0.65;
                s.hold_fraction = rng.random_range(0.08..0.16);
            }
        }
    }

    fn passing_walker<'a>(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        route: &[RouteKey],
        g: &mut GestureSequence,
        peers: impl Iterator<Item = (&'a IndoorHuman, &'a Clip)> + Clone,
    ) {
        let Some(last) = route.last() else { return };
        let mut r = stream(
            h.seed ^ scene.seed.rotate_left(19),
            u64::from_le_bytes(*b"WalkPeer"),
        );
        let mut queries = 0;
        // Sample the available gap, not just the original stroke time.
        // No extra strokes or changes to the requested gesture frequency.
        // Limit both candidate windows and expensive visibility queries.
        let first = r.random_range(0..g.strokes.len());
        for offset in 0..g.strokes.len().min(3) {
            let i = (first + offset) % g.strokes.len();
            let original = &g.strokes[i];
            let mut s = *original;
            let from = if i == 0 {
                0.
            } else {
                let prev = g.strokes[i - 1];
                prev.start_s + prev.duration_s + 0.45
            };
            let until = g
                .strokes
                .get(i + 1)
                .map_or(last.frame as f32 / POSE_HZ, |v| v.start_s - 0.45);
            s.duration_s = s.duration_s.clamp(1.58, 2.20).min(until - from);
            let latest = until - s.duration_s;
            if s.duration_s < 1.50 || latest < from {
                continue;
            }
            let initial = s.start_s.clamp(from, latest);
            let slots = ((latest - from) / 0.45).ceil().min(12.) as usize;
            let phase = r.random_range(0.0..1.0);
            // Jittered strata avoid repeatedly greeting at clip boundaries.
            let times = (0..slots)
                .map(|slot| from + (latest - from) * ((slot as f32 + phase) / slots as f32));
            for t in std::iter::once(initial).chain(times) {
                s.start_s = t;
                for (peer, clip) in peers.clone() {
                    let Some(path) = Approach::along(h, route, &s, peer, clip) else {
                        continue;
                    };
                    if queries >= 4 {
                        return;
                    }
                    queries += 1;
                    if !path.clear(&mut self.sight, scene, h, peer.id) {
                        continue;
                    }
                    if path.side.abs() > 0.28 {
                        s.right_lead = path.side > 0.;
                    }
                    if (!s.kind.is_wave()
                        && !matches!(s.kind, StrokeKind::OfferPalm | StrokeKind::Beckon))
                        || (s.kind == StrokeKind::Greeting && s.duration_s < 1.95)
                    {
                        s.kind = if s.duration_s >= 1.95 && r.random_bool(0.36) {
                            StrokeKind::Greeting
                        } else {
                            StrokeKind::WristWave
                        };
                        s.other_hand = 0.;
                        s.peak_fraction = r.random_range(0.37..0.42);
                        s.wave_arc = Some(WaveArc::in_passing(&mut r));
                        s.hold_fraction = r.random_range(0.22..0.33);
                    }
                    g.passing_greeting = Some(path.cue(h, peer.id, i));
                    g.strokes[i] = s;
                    return;
                }
            }
        }
    }
}
