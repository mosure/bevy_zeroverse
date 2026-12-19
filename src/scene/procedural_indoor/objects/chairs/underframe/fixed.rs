//! Independent front/rear floor stations. The upper stations belong to the
//! seat, so thicker upholstery lowers the carpentry without lifting the feet.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Legs {
    square: bool,
    pub(super) toe_m: f32,
    shoulder_m: f32,
    front: f32,
    rear: f32,
    mount_x: f32,
    mount_z: f32,
}

impl Legs {
    pub(super) fn sample(r: &mut impl Rng, timber: bool) -> Self {
        let shoulder_m = if timber {
            r.random_range(0.017..0.024)
        } else {
            r.random_range(0.011..0.018)
        };
        Self {
            square: r.random_bool(if timber { 0.76 } else { 0.29 }),
            toe_m: shoulder_m
                * if timber {
                    r.random_range(0.54..0.83)
                } else {
                    r.random_range(0.83..1.0)
                },
            shoulder_m,
            front: r.random_range(0.39..0.51),
            rear: r.random_range(0.40..0.53),
            mount_x: r.random_range(0.33..0.39),
            mount_z: r.random_range(0.275..0.355),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Trestle {
    pub(super) rail_radius_m: f32,
    rail_height_m: f32,
    front: f32,
    rear: f32,
    mount_x: f32,
    mount_z: f32,
    pub(crate) paired: bool,
    square: bool,
    rake: f32,
    column_m: f32,
}

impl Trestle {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        let paired = r.random_bool(0.38);
        Self {
            rail_radius_m: r.random_range(0.014..0.021),
            rail_height_m: r.random_range(0.021..0.0265),
            front: r.random_range(0.402..0.52),
            rear: r.random_range(0.405..0.52),
            mount_x: r.random_range(0.34..0.396),
            mount_z: r.random_range(0.29..0.37),
            paired,
            square: r.random_bool(0.59),
            rake: r.random_range(-0.14..0.19),
            column_m: if paired {
                r.random_range(0.010..0.015)
            } else {
                r.random_range(0.016..0.023)
            },
        }
    }

    fn side(self, g: &mut Geometry, depth: f32, top: f32, sole: f32) {
        let h = self.rail_height_m;
        let rail = |g: &mut Geometry, start: f32, end: f32, y: f32| {
            let section = Vec2::new(self.rail_radius_m, h * 0.5);
            stock(
                g,
                &[(start, section), (end, section)],
                Transform::from_xyz(0., y, 0.).with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
        };
        let bottom = sole - 0.002 + h * 0.5;
        rail(
            g,
            -depth * self.front - 0.011,
            depth * self.rear + 0.011,
            bottom,
        );
        rail(
            g,
            -depth * self.mount_z,
            // The formed back stay begins at 0.35 depths behind centre.
            // Carry it beyond that socket even on a short front rail.
            depth * (self.mount_z + 0.08),
            top - h * 0.5,
        );
        let half = Vec2::splat(self.column_m);
        let mut upright = |lower: f32, upper: f32| {
            post(
                g,
                Vec3::new(0., bottom, lower * depth),
                Vec3::new(0., top - h * 0.5, upper * depth),
                half,
                half,
                self.square,
            )
        };
        if self.paired {
            for sign in [-1., 1.] {
                upright(0.24 * sign, 0.14 * sign + 0.4 * self.rake);
            }
        } else {
            upright(self.rake, -self.rake * 0.35);
        }
    }
}

impl Support {
    /// Lateral station, forward reach and stock envelope at the front glides.
    pub(in super::super) fn front_foot(self, p: &ChairProgram, pan: Vec2) -> Option<(Vec2, f32)> {
        let (x, z, clearance) = match self {
            Self::Splayed { glide, legs } => (
                0.43 * (1. + p.leg_splay),
                legs.front,
                glide.radius_m.max(legs.shoulder_m * 1.42),
            ),
            Self::Trestle { glide, frame } => (
                frame.mount_x,
                frame.front,
                glide.radius_m.max(frame.rail_radius_m * 1.42),
            ),
            _ => return None,
        };
        Some((pan * Vec2::new(x, z), clearance))
    }

    pub(super) fn fit_carriers(&mut self) {
        match self {
            Self::Splayed { legs, .. } => legs.mount_x = formed::SIDE_STATION,
            Self::Trestle { frame, .. } => frame.mount_x = formed::SIDE_STATION,
            _ => {}
        }
    }

    pub(in super::super) fn fixed(
        self,
        a: &mut Assembly,
        p: &ChairProgram,
        pan: Vec2,
        underside: f32,
    ) {
        let formed = p.formed_seat.is_some();
        let top = if formed {
            formed::carrier_underside(p.base_style) + (p.seat_height_m - UPRIGHT_SEAT_HEIGHT)
        } else {
            underside
        } + 0.003;
        let frame = a.part(p.frame_surface, "chair");
        let (glide, x, front, rear) = match self {
            Self::Splayed { glide, legs: l } => {
                let x = pan.x * 0.43 * (1. + p.leg_splay);
                let shoulder = l.mount_x * pan.x;
                for side in [-1., 1.] {
                    for (sign, reach) in [(-1., l.front), (1., l.rear)] {
                        post(
                            frame,
                            Vec3::new(side * x, glide.height_m - 0.002, sign * reach * pan.y),
                            Vec3::new(side * shoulder, top, sign * pan.y * l.mount_z),
                            Vec2::splat(l.toe_m),
                            Vec2::splat(l.shoulder_m),
                            l.square,
                        );
                    }
                }
                (glide, x, l.front, l.rear)
            }
            Self::Trestle { glide, frame: t } => {
                let x = pan.x * t.mount_x;
                let mut side = Geometry::default();
                t.side(&mut side, pan.y, top, glide.height_m);
                for at in [-x, x] {
                    frame.append_translated(&side, Vec3::X * at, Vec2::ZERO);
                }
                (glide, x, t.front, t.rear)
            }
            _ => unreachable!("only four-leg and trestle bases use fixed supports"),
        };
        let blank = glide.mesh();
        let rubber = a.part(Surface::Rubber, "chair");
        for x in [-x, x] {
            for z in [-front, rear] {
                rubber.append_translated(&blank, Vec3::new(x, 0., z * pan.y), Vec2::ZERO);
            }
        }
    }
}
