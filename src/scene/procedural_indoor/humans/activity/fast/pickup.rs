//! Two-handed floor pickup. The existing ball retains its material, semantic
//! class and instance ID at every instant, including release back on the floor.
use super::*;
use crate::scene::procedural_indoor::layout::IndoorObject;
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pickup {
    pub object_id: usize,
    /// Centre at rest, in the fitted person's coordinate system.
    pub center: Vec3,
    pub radius: f32,
    pub lift_m: f32,
}
fn ease(p: f32) -> f32 {
    let p = p.clamp(0., 1.);
    p * p * (3. - 2. * p)
}
impl Pickup {
    pub(super) fn body_distances(
        self,
        c: Vec3,
        joints: &[Vec3; 21],
    ) -> impl Iterator<Item = (usize, f32, f32)> + '_ {
        [
            (0, 2, 0.10),
            (2, 3, 0.10),
            (3, 4, 0.07),
            (5, 6, 0.035),
            (6, 7, 0.025),
            (9, 10, 0.035),
            (10, 11, 0.025),
            (13, 14, 0.065),
            (14, 15, 0.045),
            (15, 16, 0.04),
            (17, 18, 0.065),
            (18, 19, 0.045),
            (19, 20, 0.04),
        ]
        .into_iter()
        .map(move |(a, b, r)| {
            let edge = joints[b] - joints[a];
            let u = ((c - joints[a]).dot(edge) / edge.length_squared().max(1e-8)).clamp(0., 1.);
            (a, c.distance_squared(joints[a] + edge * u), self.radius + r)
        })
    }
    /// Grip closes before liftoff, and opens only after floor contact.
    pub(super) fn movement(self, seconds: f32, hz: f32) -> (f32, f32, f32) {
        let u = (seconds * hz).fract();
        let grip = ease(u / 0.22) * (1. - ease((u - 0.82) / 0.18));
        let lift = ease((u - 0.26) / 0.23) * (1. - ease((u - 0.58) / 0.22));
        let bend = grip * (1. - 0.72 * lift);
        (grip, bend, lift * self.lift_m)
    }
    pub(crate) fn swept(self) -> (Vec3, Vec3) {
        let radial = Vec3::splat(self.radius);
        (
            self.center - radial,
            self.center + radial + Vec3::Y * self.lift_m,
        )
    }
    /// Reject poses that cannot grasp the ball with both hands or carry it
    /// through the legs or torso. The ball is stationary outside the grasp.
    pub(crate) fn clears_body(self, clip: &Clip, hz: f32) -> bool {
        clip.0.iter().enumerate().all(|(i, frame)| {
            let (grip, _, lift) = self.movement(i as f32 / 20., hz);
            let c = self.center + Vec3::Y * lift;
            let j = &frame.joints;
            let hands = grip < 0.999
                || [(8, -1.), (12, 1.)]
                    .into_iter()
                    .all(|(k, side)| j[k].distance(c + Vec3::X * (self.radius * side)) <= 0.012);
            hands
                && self
                    .body_distances(c, j)
                    .all(|(_, distance, clearance)| distance >= clearance * clearance)
        })
    }
    pub(super) fn valid(self, h: &IndoorHuman, o: &IndoorObject) -> bool {
        matches!(o.kind, ObjectKind::Basketball | ObjectKind::Volleyball)
            && o.support.is_none()
            && self.center.is_finite()
            && (0.08..=0.16).contains(&self.radius)
            && (0.25..=0.9).contains(&self.lift_m)
            && (self.radius - o.size.y * 0.5).abs() < 0.0001
            && h.transform()
                .transform_point(self.center)
                .distance(o.position + Vec3::Y * self.radius)
                < 0.001
    }
}

fn ball(o: &IndoorObject) -> bool {
    matches!(o.kind, ObjectKind::Basketball | ObjectKind::Volleyball)
        && o.support.is_none()
        && o.position.y.abs() < 0.005
}
/// Some gym participants start beside a real loose ball. This occurs before
/// the camera solve, retaining all original objects, actor IDs and morphology.
pub(crate) fn stage(scene: &mut IndoorManifest, cfg: &HumanMotionConfig) -> bool {
    if cfg.fraction <= 0.
        || cfg.locomotion_fraction >= 1.
        || cfg.prompt_sampling.floor <= 0.
        || !scene.objects.iter().any(ball)
    {
        return false;
    }
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"BallCast"));
    let w = &cfg.prompt_sampling;
    // Nearby sports equipment makes a pickup more likely than an unprompted
    // floor gesture. The caller's relative weights still control this choice.
    let floor = 5. * w.floor;
    if !rng.random_bool((floor / (floor + w.gesture + w.idle + w.dance + w.exercise)) as f64) {
        return false;
    }
    let selected = super::cast(scene, cfg);
    let Some(i) = selected
        .iter()
        .filter_map(|id| {
            let i = scene.humans.iter().position(|h| h.id == *id)?;
            let h = &scene.humans[i];
            (!super::wants_walk(scene, h, cfg)
                && !h.neighbor
                && h.workstation.is_none()
                && h.exercise_support().is_none())
            .then_some(i)
        })
        .min_by_key(|&i| scene.humans[i].pose.seated())
    else {
        return false;
    };
    let mut balls: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| ball(o) && !o.neighbor)
        .map(|o| o.position)
        .collect();
    balls.shuffle(&mut rng);
    let mut pose = None;
    for p in balls {
        for _ in 0..8 {
            let yaw = rng.random_range(-PI..PI);
            let pos = p + Quat::from_rotation_y(yaw) * Vec3::Z * rng.random_range(0.41..0.50);
            if scene.floor_height(pos.xz()).abs() > 0.002 {
                continue;
            }
            let model = pose
                .get_or_insert_with(|| WalkingPose::new(&scene.humans[i], scene.generator_version))
                .at(pos, yaw, false);
            if placement_clear(scene, model) {
                scene.humans[i] = model.clone();
                return true;
            }
        }
    }
    false
}
pub(super) fn nearby(scene: &IndoorManifest, h: &IndoorHuman) -> Option<Pickup> {
    let inv = h.transform().compute_affine().inverse();
    scene
        .objects
        .iter()
        .filter(|o| ball(o) && o.neighbor == h.neighbor)
        .find_map(|o| {
            let radius = o.size.y * 0.5;
            let center = inv.transform_point3(o.position + Vec3::Y * radius);
            (center.x.abs() < 0.085 && (-0.53..=-0.37).contains(&center.z)).then_some(Pickup {
                object_id: o.id,
                center,
                radius,
                lift_m: (0.40 * h.stature).clamp(0.55, 0.77),
            })
        })
}

#[derive(Component)]
pub(crate) struct LiftedBall {
    rest: Transform,
    pickup: Pickup,
    frames: usize,
    hz: f32,
}
impl LiftedBall {
    pub(crate) fn new(m: &FastHumanMotion, id: usize, rest: Transform) -> Option<Self> {
        let take = m
            .actors
            .iter()
            .find(|a| a.pickup.is_some_and(|p| p.object_id == id))?;
        Some(Self {
            rest,
            pickup: take.pickup?,
            frames: m.frames,
            hz: take.frequency_hz,
        })
    }
    pub(crate) fn transform(&self, t: f32) -> Transform {
        let f = t.clamp(0., 1.) * (self.frames - 1) as f32;
        let i = f.floor() as usize;
        let a = self.pickup.movement(i as f32 / 20., self.hz).2;
        let b = self
            .pickup
            .movement((i + 1).min(self.frames - 1) as f32 / 20., self.hz)
            .2;
        self.rest
            .with_translation(self.rest.translation + Vec3::Y * (a + (b - a) * f.fract()))
    }
}
pub(crate) fn animate(
    clock: Res<crate::camera::Playback>,
    mut balls: Query<(&LiftedBall, &mut Transform)>,
) {
    let t = clock.trajectory_progress();
    for (ball, mut tf) in &mut balls {
        tf.set_if_neq(ball.transform(t));
    }
}
