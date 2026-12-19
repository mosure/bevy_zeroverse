//! One purchase per café, cut to the local seat width and height.
//! The back is built in a single reclined frame. The uprights finish
//! at its sides, keeping the face clear from either direction.
use super::*;

const TOP_REVEAL: f32 = 0.012;

#[derive(Clone, Copy, Debug)]
enum Base {
    Timber,
    Sled,
    Tube,
}

#[derive(Clone, Copy, Debug)]
enum Back {
    Boards(usize),
    Spindles(usize),
    Canvas,
    Cross,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Chair {
    base: Base,
    back: Back,
    slats: usize,
    gap: f32,
    tilt: f32,
    opening: f32,
    post: f32,
    arm: Option<f32>,
}

impl Chair {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        let base = match r.random_range(0..10) {
            0..4 => Base::Timber,
            4..7 => Base::Sled,
            _ => Base::Tube,
        };
        let back = match r.random_range(0..10) {
            0..4 => Back::Boards(r.random_range(1..=4)),
            4..6 => Back::Spindles(r.random_range(3..=6)),
            6..8 => Back::Canvas,
            _ => Back::Cross,
        };
        Self {
            base,
            back,
            slats: r.random_range(2..=5),
            gap: r.random_range(0.006..0.014),
            tilt: r.random_range(0.065..0.22),
            opening: match back {
                Back::Boards(1) => r.random_range(0.38..0.67),
                Back::Boards(_) => r.random_range(0.14..0.38),
                Back::Canvas => r.random_range(0.13..0.44),
                _ => r.random_range(0.10..0.25),
            },
            post: match base {
                Base::Timber => r.random_range(0.031..0.043),
                _ => r.random_range(0.024..0.032),
            },
            arm: r.random_bool(0.29).then(|| r.random_range(0.16..0.23)),
        }
    }

    fn recline(self, s: &Seat) -> f32 {
        // A narrow, tall chair has less room to recline in the same
        // keepout. Limit the top overhang, not the back height.
        let rise = s.back - s.height + 0.036;
        self.tilt
            .min(((0.24 * s.width - self.post * 0.5) / rise).atan())
    }

    pub(super) fn measure(&self, out: &mut Vec<(&'static str, f32)>, seat: &Seat) {
        let tilt = self.recline(seat);
        let clear = self.opening - TOP_REVEAL * tilt.cos() / (seat.back - seat.height);
        out.extend([
            ("exterior_patio_chair_slats", self.slats as f32),
            ("exterior_patio_chair_back_opening", clear),
            ("exterior_patio_chair_recline_rad", tilt),
            (
                "exterior_patio_chair_arms",
                u8::from(self.arm.is_some()) as f32,
            ),
        ]);
    }

    pub(super) fn build(
        self,
        a: &mut Assembly,
        s: &Seat,
        stock: Surface,
        seed: u64,
        tf: Transform,
    ) {
        let (w, h) = (s.width, s.height);
        let frame = match self.base {
            Base::Timber => Surface::WoodEdge,
            _ => Surface::Metal,
        };
        let g = a.part(frame, &exterior::label(frame, "chair", seed));
        let x = 0.408 * w;
        let rear = -0.396 * w;
        let front = 0.414 * w;
        let leg = self.post * 0.5;
        let beam_y = h - 0.048;
        let start = rear + leg + 0.005;
        let pitch = (w * 0.53 - start + self.gap) / self.slats as f32;
        let rise = s.back - beam_y - 0.012;
        let tilt = self.recline(s);
        for sign in [-1., 1.] {
            let side = tf * Transform::from_xyz(x * sign, 0., 0.);
            let point = |dx: f32, y, z| side.transform_point(Vec3::new(sign * dx, y, z));
            let bearing = beam_y + 0.004;
            match self.base {
                Base::Sled => {
                    // Two straight stations put the underside of the
                    // runner on the paving between the bent corners.
                    g.planar_tube(
                        &[
                            point(0., bearing, rear),
                            point(0., leg, rear - 0.012),
                            point(0., leg, rear + 0.035),
                            point(0., leg, front - 0.035),
                            point(0., leg, front + 0.02),
                            point(0., bearing, front),
                        ],
                        leg,
                        8,
                        tf.rotation * Vec3::X,
                    );
                }
                Base::Tube => {
                    for (z, delta) in [(rear, -0.029), (front, 0.036)] {
                        let foot = point(0.017, 0.011, z + delta);
                        g.tapered_tube(&[foot, point(0., bearing, z)], leg * 0.77, leg, 7);
                        g.lathe(
                            &[(leg, 0.), (leg, 0.016), (leg * 0.88, 0.020)],
                            7,
                            Transform::from_translation(foot - Vec3::Y * 0.011),
                        );
                    }
                }
                Base::Timber => {
                    for z in [rear, front] {
                        plank(
                            g,
                            Vec3::new(self.post, bearing, self.post),
                            0.0028,
                            side * Transform::from_xyz(0., bearing * 0.5, z),
                        );
                    }
                }
            }
            // Side rails bridge both leg tops. Leave a tongue to carry
            // the uprights behind the last seat board.
            g.cuboid(
                Vec3::new(self.post * 1.06, 0.040, front - rear + self.post),
                0.,
                side * Transform::from_xyz(0., beam_y, (rear + front) * 0.5),
            );
            if let Some(arm) = self.arm {
                // Bear on the middle of the front board. Even an arm
                // under a square corner stays below the lowest worktop.
                let y = (h + arm).min(0.658) - 0.014;
                let z = start + pitch * (self.slats as f32 - 0.5) - 0.5 * self.gap;
                let joint = rear - tilt.tan() * (y - beam_y - 0.012);
                let end = z + 0.028;
                g.cuboid(
                    Vec3::new(0.025, y - h, 0.025),
                    0.,
                    side * Transform::from_xyz(0., (h + y) * 0.5 - 0.003, z),
                );
                plank(
                    g,
                    Vec3::new(0.052, 0.028, end - joint),
                    0.004,
                    side * Transform::from_xyz(0., y, (end + joint) * 0.5),
                );
            }
        }
        let plane = tf
            * Transform::from_xyz(0., beam_y + 0.012, rear)
            * Transform::from_rotation(Quat::from_rotation_x(-tilt));
        let length = rise / tilt.cos();
        for sign in [-1., 1.] {
            plank(
                g,
                Vec3::new(self.post, length, self.post),
                0.003,
                plane * Transform::from_xyz(sign * x, length * 0.5, 0.),
            );
        }
        let deck = a.part(stock, &exterior::label(stock, "chair", seed));
        for i in 0..self.slats {
            let z = start + pitch * (i as f32 + 0.5) - 0.5 * self.gap;
            plank(
                deck,
                Vec3::new(w, 0.028, pitch - self.gap),
                0.004,
                tf * Transform::from_xyz(0., h - 0.014, z),
            );
        }
        let span = (s.back - h) * (1. - self.opening) / tilt.cos();
        let center = plane * Transform::from_xyz(0., length - TOP_REVEAL - span * 0.5, 0.);
        // The back meets the insides of the posts. No rail behind the
        // slats, so the gaps genuinely see through to the other side.
        let width = 2. * x;
        let board = self.post * 0.65;
        match self.back {
            Back::Boards(n) => {
                let gap = self.gap * 1.8;
                let pitch = (span + gap) / n as f32;
                for i in 0..n {
                    let y = -0.5 * span + pitch * (i as f32 + 0.5) - 0.5 * gap;
                    plank(
                        deck,
                        Vec3::new(width, board, pitch - gap),
                        0.003,
                        center
                            * Transform::from_xyz(0., y, 0.)
                            * Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2)),
                    );
                }
            }
            Back::Spindles(_) | Back::Cross => {
                let height = span - 0.034;
                for y in [-0.5 * height, 0.5 * height] {
                    plank(
                        deck,
                        Vec3::new(width, board, 0.034),
                        0.003,
                        center
                            * Transform::from_xyz(0., y, 0.)
                            * Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2)),
                    );
                }
                if let Back::Spindles(n) = self.back {
                    let pitch = (width - self.post) / n as f32;
                    for i in 0..n {
                        let x = pitch * (i as f32 + 0.5 - n as f32 * 0.5);
                        deck.cuboid(
                            Vec3::new(pitch * 0.51, height - 0.020, board * 0.7),
                            0.,
                            center * Transform::from_xyz(x, 0., 0.),
                        );
                    }
                } else {
                    let dx = width - self.post * 2.4;
                    let dy = height - 0.022;
                    // Two crossing strips separated by a thin reveal.
                    for side in [-1., 1.] {
                        deck.cuboid(
                            Vec3::new(0.025, dx.hypot(dy), board * 0.36),
                            0.,
                            center
                                * Transform::from_xyz(0., 0., board * 0.21 * side)
                                * Transform::from_rotation(Quat::from_rotation_z(
                                    side * dx.atan2(dy),
                                )),
                        );
                    }
                }
            }
            Back::Canvas => {
                let cloth = a.part(Surface::FabricAlt, &exterior::patio_cushion(seed, "chair"));
                cloth.cuboid(Vec3::new(width, span, 0.014), 0.005, center);
            }
        }
    }
}
