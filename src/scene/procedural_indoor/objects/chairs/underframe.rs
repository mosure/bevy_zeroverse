//! Floor hardware for chairs without runners, wheels or a continuous plinth.
//! Sample a product in its own stream, then fit it to the actual seat bearing.
use super::super::metalwork::{post, stock};
use super::*;
mod fixed;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
mod teaching;
#[cfg(test)]
mod tests;

pub(crate) const INTRODUCED: u32 = 454;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Underframe {
    pub shared_stock: bool,
    pub support: Support,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Support {
    Leveler {
        glide: Glide,
        stem_radius_m: f32,
        mount_m: f32,
    },
    Splayed {
        glide: Glide,
        legs: fixed::Legs,
    },
    Trestle {
        glide: Glide,
        frame: fixed::Trestle,
    },
    Classroom {
        glide: Glide,
        tube: teaching::Tube,
    },
    Standard(teaching::Standard),
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Glide {
    pub radius_m: f32,
    pub height_m: f32,
    pub profile: Profile,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Profile {
    Button,
    Ferrule,
    Bell,
}

impl ChairProgram {
    pub(crate) fn underframe(&self, o: &IndoorObject, version: u32) -> Option<Underframe> {
        let fixed = matches!(self.base_style, 4 | 7);
        let star = self.base_style < 3 && !self.casters;
        if version < INTRODUCED
            || o.kind != ObjectKind::Chair
            || !matches!(o.variant, 0..=5 | 9)
            || !(fixed || star)
        {
            return None;
        }
        let mut stock = Underframe::sample(o, self.base_style);
        // Report installed socket positions, including fixed points on
        // a formed seat where the sampled padded-pan station cannot apply.
        if self.formed_seat.is_some() {
            stock.support.fit_carriers();
        }
        Some(stock)
    }
}

impl Underframe {
    pub(super) fn teaching(o: &IndoorObject, version: u32, seat_width: f32) -> Option<Self> {
        if version < INTRODUCED || !matches!(o.variant, 10..=12) {
            return None;
        }
        let mut stock = Self::sample(o, o.variant as u8);
        if let Support::Classroom { glide, tube } = &mut stock.support {
            let rim = (o.size.x - seat_width) * 0.5 - audience::BEARING_OFFSET - 0.001;
            glide.radius_m = glide.radius_m.min(rim);
            tube.flare_m = if tube.cantilever {
                0.
            } else {
                tube.flare_m.min(rim - glide.radius_m)
            };
        }
        Some(stock)
    }

    fn sample(o: &IndoorObject, style: u8) -> Self {
        // Lecture rows share their finish order. Dining sets can also have
        // independently sourced replacement chairs at the same table.
        let shared = o.finish_seed.filter(|_| {
            style >= 10 || stream(o.seed, u64::from_le_bytes(*b"FeetOrdr")).random_bool(0.81)
        });
        let key = shared.map_or(o.seed, |finish| {
            let table = if style >= 10 {
                0
            } else {
                o.interaction_target.unwrap_or(0)
            };
            finish ^ (table as u64).rotate_left(19)
        });
        let mut r = stream(
            key,
            u64::from_le_bytes(*b"SeatSole")
                ^ u64::from(o.variant).rotate_left(40)
                ^ u64::from(style),
        );
        let support = match style {
            4 => {
                let legs = fixed::Legs::sample(&mut r, o.variant == 3);
                Support::Splayed {
                    glide: Glide::sample(&mut r, legs.toe_m),
                    legs,
                }
            }
            7 => {
                let frame = fixed::Trestle::sample(&mut r);
                Support::Trestle {
                    glide: Glide::sample(&mut r, frame.rail_radius_m),
                    frame,
                }
            }
            10 | 12 => {
                let tube = teaching::Tube::sample(&mut r);
                Support::Classroom {
                    glide: Glide::sample(&mut r, tube.radius_m),
                    tube,
                }
            }
            11 => Support::Standard(teaching::Standard::sample(&mut r)),
            _ => Support::Leveler {
                glide: Glide::sample(&mut r, 0.016),
                stem_radius_m: r.random_range(0.008..0.012),
                mount_m: r.random_range(0.054..0.090),
            },
        };
        Self {
            shared_stock: shared.is_some(),
            support,
        }
    }
}

impl Glide {
    fn sample(r: &mut impl Rng, bearing: f32) -> Self {
        let (profile, height_m) = match r.random_range(0..3) {
            0 => (Profile::Button, r.random_range(0.008..0.014)),
            1 => (Profile::Ferrule, r.random_range(0.015..0.025)),
            _ => (Profile::Bell, r.random_range(0.012..0.020)),
        };
        let radius_m = bearing + r.random_range(0.002..0.009);
        Self {
            radius_m,
            height_m,
            profile,
        }
    }

    fn mesh(self) -> Geometry {
        let mut g = Geometry::default();
        let h = self.height_m;
        let r = self.radius_m;
        let (base, top) = match self.profile {
            Profile::Button => (r * 0.78, r),
            Profile::Ferrule => (r * 0.96, r),
            Profile::Bell => (r, r * 0.81),
        };
        g.lathe(
            &[(0., 0.), (base, 0.), (top, h), (0., h)],
            12,
            Transform::IDENTITY,
        );
        g
    }
}

/// Reuse one rubber sole and one stem across the entire star.
pub(super) struct Levelers {
    pub reach: f32,
    pub mount: f32,
    stem: Geometry,
    sole: Geometry,
}

impl Levelers {
    pub(super) fn fit(support: Support, radius: f32, span: f32) -> Option<Self> {
        let Support::Leveler {
            glide,
            stem_radius_m: r,
            mount_m,
        } = support
        else {
            return None;
        };
        let mut stem = Geometry::default();
        let h = glide.height_m - 0.002;
        stem.lathe(
            &[(0., h), (r, h), (r, mount_m), (0., mount_m)],
            10,
            Transform::IDENTITY,
        );
        Some(Self {
            reach: radius.min(span * 0.5 - glide.radius_m - 0.001),
            mount: mount_m,
            stem,
            sole: glide.mesh(),
        })
    }

    pub(super) fn build(&self, a: &mut Assembly, frame: Surface, end: Vec3) {
        let at = end.with_y(0.);
        a.part(frame, "chair")
            .append_translated(&self.stem, at, Vec2::ZERO);
        a.part(Surface::Rubber, "chair")
            .append_translated(&self.sole, at, Vec2::ZERO);
    }
}
