//! The rubber sleeve crosses the palm. Resolve its roll once in the
//! pose program so rendering and replay need no station or scene lookup.
use super::*;
use poses::{PalmPose, PoseProgram};

#[derive(Clone, Copy)]
pub(in super::super) struct Grasp {
    center: Vec3,
    pub(in super::super) up: Vec3,
    outward: Vec3,
    back: Vec3,
    opening: f32,
}

pub(super) fn palms(station: &IndoorObject, seed: u64) -> [PalmPose; 2] {
    let pronation_rad = std::f32::consts::FRAC_PI_2 - cardio::handle_rise(station);
    let mut rng = stream(seed, u64::from_le_bytes(*b"GripEase"));
    std::array::from_fn(|_| PalmPose {
        pronation_rad,
        opening: rng.random_range(0.02..0.23),
    })
}

pub(super) fn valid(h: &IndoorHuman, station: &IndoorObject, version: u32) -> bool {
    if version < cardio::HANDLE_VERSION || station.kind != ObjectKind::StationaryBike {
        return true;
    }
    let Some(pair) = h.pose_program.as_ref().and_then(|p| p.palm_pose) else {
        return false;
    };
    let roll = std::f32::consts::FRAC_PI_2 - cardio::handle_rise(station);
    pair.iter().all(|p| (p.pronation_rad - roll).abs() < 1e-5)
}

impl PoseProgram {
    /// A high stem can force a bent wrist even if the grip is within
    /// reach. Leave room for the shoulders to move through the pedal
    /// stroke. Only try a second solve for a loaded wrist, once when
    /// fitting the rider. Both hands must still reach the same grips.
    pub(super) fn ease_wrist_load(
        &mut self,
        joints: &mut Vec<Vec3>,
        stature: f32,
        build: f32,
        width: f32,
        seated: bool,
    ) {
        let bend = |j: &[Vec3]| {
            [7, 11]
                .into_iter()
                .map(|k| (j[k] - j[k - 1]).angle_between(j[k + 1] - j[k]))
                .fold(0_f32, f32::max)
        };
        let initial = bend(joints);
        let excess = initial - 0.56;
        if excess <= 0. || self.lean.y >= 0. {
            return;
        }
        let previous = (self.lean.y, self.head_pitch);
        let ease = (excess * 0.74).min(-0.56 * self.lean.y);
        self.lean.y += ease;
        self.head_pitch -= 0.66 * ease;
        let trial = self.solve(stature, build, width, seated);
        let both = [0, 1].into_iter().all(|arm| {
            self.handle(arm).is_some_and(|grip| {
                grip.wrist(stature / 1.75)
                    .distance_squared(trial[arm * 4 + 7])
                    < 0.0005_f32.powi(2)
            })
        });
        if both && bend(&trial) < initial {
            *joints = trial;
        } else {
            (self.lean.y, self.head_pitch) = previous;
        }
    }

    pub(in super::super) fn handle(&self, arm: usize) -> Option<Grasp> {
        let contacts = self.exercise.as_ref()?.cycle()?;
        let center = contacts.grips[arm];
        let palm = self.palm_pose?[arm];
        let side = [-1., 1.][arm];
        let (across, rise) = palm.pronation_rad.sin_cos();
        // A short, high reach approaches the sleeve more steeply.
        // Roll palm, thumb and finger tangents together about the bar.
        let reach = contacts.saddle.z - center.z;
        let lift = center.y - contacts.saddle.y;
        let pitch = -self.lean.y;
        let roll = 0.39 + 1.04 * (lift - 0.31) - 0.46 * (reach - 0.5) + 0.36 * (pitch - 0.27);
        // Leave room for the fingers to turn under the rubber.
        let (front, dorsal) = roll.clamp(0.21, 0.442).sin_cos();
        let normal = Vec3::new(-side * rise, across, 0.);
        Some(Grasp {
            center,
            up: normal * dorsal + Vec3::Z * front,
            back: Vec3::Z * dorsal - normal * front,
            outward: Vec3::new(side * across, rise, 0.),
            opening: palm.opening,
        })
    }
}

impl Grasp {
    /// Lay the shaped palm over the grip, instead of steering the
    /// middle knuckle through its axis. The sleeve radius is metric,
    /// while the extra clearance for the heel of the hand scales.
    pub(in super::super) fn wrist(self, s: f32) -> Vec3 {
        self.center + self.up * (0.0564 + 0.0285 * (s - 1.)) + self.back * (0.0558 * s)
    }

    pub(in super::super) fn knuckle(self) -> Vec3 {
        self.center + self.up * 0.0414
    }

    /// Leaning over a low bar brings the elbows into the path of
    /// the knees. Ease them outward without changing either contact.
    pub(in super::super) fn elbow_pole(self, pitch: f32, saddle_y: f32, scale: f32) -> f32 {
        let rise = (self.center.y - saddle_y) / scale;
        let t = ((-pitch - 0.05 + 0.9 * (0.236 - rise)) / 0.6).clamp(0., 1.);
        // Narrow grips need room between sleeve and thigh even at
        // moderate lean. Higher grips let the elbows hang closer in.
        let wing = 0.6 + 0.83 * (t * t * (3. - 2. * t));
        (wing - 3.1 * (self.center.x.abs() - 0.24) - 0.55 * (rise - 0.25)).clamp(0.05, 1.85)
    }

    /// Oppose the thumb on the rider's side of the bar. Curl the
    /// fingers along the tangent of a sleeve expanded by the taper
    /// of the digit. The reference distal bone continues past the
    /// fingertip, so the final segment needs less bend.
    pub(in super::super) fn direction(self, f: usize, j: usize, p: Vec3) -> (Vec3, f32) {
        let delta = p - self.center;
        let y = delta.dot(self.up);
        let z = delta.dot(self.back);
        let (pitch, across, weight) = if f == 0 {
            (
                [1.56, 1.68, 1.35][j],
                [-0.78, -0.222, -0.012][j],
                [0.816, 0.816, 0.05][j],
            )
        } else {
            let finger = (f as f32 - 2.5) / 1.5;
            let angle = if j == 2 {
                1.90
            } else {
                let radius = cardio::HANDLE_RADIUS_M
                    + [0.01655, 0.01255][j]
                    + 0.0006 * finger
                    + 0.002 * (self.opening - 0.125);
                let tangent = (-z).atan2(y) + (radius / z.hypot(y)).min(1.).acos();
                tangent.clamp([0., 1.28][j], [1.64, 2.77][j])
            };
            (
                angle,
                -0.042 * finger - 0.44 * delta.dot(self.outward),
                [0.956, 0.89, 0.954][j],
            )
        };
        let (sn, cs) = pitch.sin_cos();
        (
            self.outward * across - self.up * sn - self.back * cs,
            weight,
        )
    }
}
