//! A walker can acknowledge someone they pass without stopping or diverting.
//! Resolve the sightline once when choosing a take, before skin admission.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassingGreeting {
    pub stroke: usize,
    /// Head position at mid-stroke in the walker's original fitted frame.
    pub listener: Listener,
    /// A moving recipient's fitted head over the look, including anticipation
    /// and release. Fixed recipients use the single point above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moving_head_local_m: Option<[Vec3; 9]>,
}

impl PassingGreeting {
    pub(super) fn valid(self, g: &GestureSequence, t: &Take, scene: &IndoorManifest) -> bool {
        t.action == Action::Walk
            && g.listener.is_none()
            && self.listener.head_local_m.is_finite()
            && self.listener.actor_id != t.actor_id
            && scene.humans.iter().any(|h| h.id == self.listener.actor_id)
            && self.moving_head_local_m.as_ref().is_none_or(|keys| {
                scene.generator_version >= 460
                    && keys[4] == self.listener.head_local_m
                    && keys.iter().all(|key| key.is_finite())
            })
            && g.strokes.get(self.stroke).is_some_and(|s| {
                s.kind.is_wave() || matches!(s.kind, StrokeKind::OfferPalm | StrokeKind::Beckon)
            })
    }

    /// Local yaw/pitch to the listener and eased attention. Look up before
    /// the hand rises and return to the route as the listener passes abeam.
    pub(in super::super) fn attention(
        &self,
        stroke: &Stroke,
        t: f32,
        eye: Vec3,
        yaw: Quat,
    ) -> (Vec2, f32) {
        let elapsed = t - stroke.start_s;
        if elapsed <= -0.30 || elapsed >= stroke.duration_s + 0.10 {
            return (Vec2::ZERO, 0.);
        }
        let d = yaw.inverse() * (self.target(stroke, elapsed) - eye);
        let horizontal = d.xz().length();
        let forward = (-d.z / horizontal.max(0.001)).clamp(0., 1.);
        if forward == 0. {
            return (Vec2::ZERO, 0.);
        }
        let weight = smooth(elapsed, -0.30, 0.24)
            * (1. - smooth(elapsed, 0.70 * stroke.duration_s, stroke.duration_s + 0.10))
            * smooth(forward, 0., 0.42);
        (
            Vec2::new(
                (-d.x).atan2(-d.z).clamp(-0.99, 0.99),
                d.y.atan2(horizontal).clamp(-0.38, 0.34),
            ),
            weight,
        )
    }
}

/// The sightlines from a moving eye to a fixed listener sweep a triangle.
/// Test its height band and footprint against a blocker, including thin
/// posts that are clear at both endpoints. Low tables stay below the band.
pub(super) fn crosses(a: Vec3, b: Vec3, head: Vec3, bounds: (Vec3, Vec3)) -> bool {
    let (lo, hi) = bounds;
    let pad = Vec3::splat(0.08);
    let (lo, hi) = (lo - pad, hi + pad);
    if a.min(b).min(head).cmpgt(hi).any() || a.max(b).max(head).cmplt(lo).any() {
        return false;
    }
    let center = lo.xz().midpoint(hi.xz());
    let half = hi.xz() - center;
    let p = [a, b, head].map(|v| v.xz() - center);
    (0..3).all(|i| {
        let n = (p[(i + 1) % 3] - p[i]).perp();
        let r = half.dot(n.abs());
        let d = p.map(|v| v.dot(n));
        d[0].min(d[1]).min(d[2]) <= r && d[0].max(d[1]).max(d[2]) >= -r
    })
}

impl Audience {
    pub(super) fn greet_in_passing(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        route: &[RouteKey],
        g: &mut GestureSequence,
    ) {
        if route.len() < 2 || g.strokes.is_empty() {
            return;
        }
        let mut rng = stream(
            scene.seed ^ h.seed.rotate_left(31),
            u64::from_le_bytes(*b"PassWave"),
        );
        let first = rng.random_range(0..g.strokes.len());
        // Give short and long takes the same bounded cost. Unaddressed phrases
        // and quiet walkers retain their independently sampled behavior.
        for step in 0..g.strokes.len().min(3) {
            let index = (first + step) % g.strokes.len();
            let s = &mut g.strokes[index];
            if !(s.kind.is_wave()
                || matches!(
                    s.kind,
                    StrokeKind::Beat | StrokeKind::OfferPalm | StrokeKind::Beckon
                ))
            {
                continue;
            }
            let eye = |p: Vec2, heading: f32| {
                let yaw = Quat::from_rotation_y(heading);
                (Vec3::new(p.x, h.position.y, p.y) + yaw * h.joints[4], yaw)
            };
            let eye_at = |frame| {
                let (p, heading, _) = gait::at(route, frame, |k| k.frame as f32);
                eye(p, heading)
            };
            let hz = crate::human_motion::POSE_HZ;
            let eyes = [-0.30, 0.48 * s.duration_s, 0.83 * s.duration_s]
                .map(|dt| eye_at((s.start_s + dt) * hz));
            let mut path = None;
            let (mid, facing) = eyes[1];
            let mut chosen = None;
            let mut total = 0.;
            for peer in &scene.humans {
                if !self.available(scene, h, peer) {
                    continue;
                }
                let head = peer.transform().transform_point(peer.joints[4]);
                let d = facing.inverse() * (head - mid);
                let distance = d.length_squared();
                if !(0.90_f32.powi(2)..=4.2_f32.powi(2)).contains(&distance)
                    || -d.z < 0.43 * d.xz().length()
                    || d.y.abs() > 0.51 * d.xz().length()
                    || !eyes.iter().all(|&(eye, yaw)| {
                        (yaw * Vec3::NEG_Z).dot(head - eye) > 0.12
                            && self.sight.visible(scene, h, peer.id, eye, head)
                    })
                {
                    continue;
                }
                let path = path.get_or_insert_with(|| {
                    let from = ((s.start_s - 0.30) * hz).max(0.);
                    let to = ((s.start_s + s.duration_s + 0.10) * hz)
                        .min(route.last().unwrap().frame as f32);
                    let start = route.partition_point(|k| k.frame as f32 <= from);
                    let inside = route[start..].iter().take_while(|k| (k.frame as f32) < to);
                    std::iter::once(eye_at(from).0)
                        .chain(inside.map(|k| eye(k.position, k.yaw).0))
                        .chain(std::iter::once(eye_at(to).0))
                        .collect::<Vec<_>>()
                });
                if self.sight.blockers(scene).iter().any(|&(id, bounds)| {
                    id != Some(h.id)
                        && id != Some(peer.id)
                        && path.windows(2).any(|w| crosses(w[0], w[1], head, bounds))
                }) {
                    continue;
                }
                let w = 1. / distance;
                total += w;
                if rng.random_range(0.0..total) < w {
                    chosen = Some((peer.id, head, d.x));
                }
            }
            if let Some((actor_id, head, side)) = chosen {
                let tf = h.transform();
                g.passing_greeting = Some(PassingGreeting {
                    stroke: index,
                    moving_head_local_m: None,
                    listener: Listener {
                        actor_id,
                        head_local_m: tf.rotation.inverse() * (head - tf.translation),
                    },
                });
                if side.abs() > 0.30 {
                    s.right_lead = side > 0.;
                }
                if s.kind == StrokeKind::Beat {
                    s.kind = StrokeKind::WristWave;
                    s.wave_arc = Some(WaveArc::in_passing(&mut rng));
                }
                return;
            }
        }
    }
}

#[cfg(test)]
#[test]
fn a_post_between_clear_rays_interrupts_a_greeting_but_a_low_cabinet_does_not() {
    let a = Vec3::new(0., 1.65, 0.);
    let b = a - 2. * Vec3::Z;
    let peer = Vec3::new(2., 1.48, -3.);
    let post = Vec3::new(1., 1.58, -2.);
    let ends = |p: Vec3| (p - Vec3::splat(0.03), p + Vec3::splat(0.03));
    let (lo, hi) = ends(post);
    for p in [a, b] {
        assert!(!crate::scene::procedural_indoor::layout::segment_hits_box(
            p, peer, lo, hi
        ));
    }
    assert!(crosses(a, b, peer, (lo, hi)));
    assert!(!crosses(a, b, peer, ends(post - 0.75 * Vec3::Y)));
    assert!(!crosses(a, b, peer, ends(Vec3::new(1.7, 1.58, -0.35))));
}
