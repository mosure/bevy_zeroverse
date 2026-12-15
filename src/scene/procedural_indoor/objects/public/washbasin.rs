//! Wall-hung lavatories and shared wash troughs. Local +Z faces the user.
//! The mounting plates, deck, waste and tap outlets share one metric section.
use super::*;
use crate::scene::procedural_indoor::objects::kitchen::sink::tap::TapFitting;
mod mesh;
mod sight;
#[cfg(test)]
mod tests;
pub(super) use mesh::build;
pub(crate) const VERSION: u32 = 341;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum BasinForm {
    Oval,
    Rectangular,
    Trough,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TapControl {
    Sensor,
    Lever,
    Crossheads,
}

struct Stock {
    form: BasinForm,
    size: Vec3,
    deck_m: f32,
}

impl Stock {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"WashBody"));
        let (form, w, d) = match r.random_range(0..10) {
            0..3 => (BasinForm::Oval, 0.44..0.65, 0.375..0.49),
            3..6 => (BasinForm::Rectangular, 0.48..0.75, 0.395..0.52),
            _ => (BasinForm::Trough, 0.71..1.50, 0.405..0.555),
        };
        let deck_m = r.random_range(0.37..0.425);
        Self {
            form,
            size: Vec3::new(
                r.random_range(w),
                deck_m + r.random_range(0.185..0.28),
                r.random_range(d),
            ),
            deck_m,
        }
    }
}

pub(super) fn dimensions(seed: u64) -> Vec3 {
    Stock::sample(seed).size
}

pub fn mount_height_m(seed: u64) -> f32 {
    // The collision/access tests query this frequently; no sampler is needed.
    let u = (seed.wrapping_mul(0x94d0_49bb_1331_11eb) >> 48) as u16;
    0.408 + 0.093 * (f32::from(u) / f32::from(u16::MAX))
}

#[derive(Clone, Debug, Serialize)]
pub struct Washbasin {
    pub form: BasinForm,
    pub control: TapControl,
    pub tap: TapFitting,
    pub taps: usize,
    pub deck_m: f32,
    pub depth_m: f32,
    pub roundness: f32,
    pub waste_center_m: Vec2,
    pub strainer_radius_m: f32,
    pub tap_spacing_m: f32,
    pub tap_bias_m: f32,
    pub reach_m: f32,
    pub tube_radius_m: f32,
    pub backsplash_m: f32,
    pub soap_x_m: Option<f32>,
}

impl Washbasin {
    pub fn for_object(o: &IndoorObject) -> Self {
        let stock = Stock::sample(o.seed);
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WashFit "));
        let trough = stock.form == BasinForm::Trough;
        let taps = if trough && o.size.x > 0.98 { 2 } else { 1 };
        let control = match r.random_range(0..10) {
            0..4 => TapControl::Sensor,
            4..8 => TapControl::Lever,
            _ => TapControl::Crossheads,
        };
        let spout = if control == TapControl::Sensor && r.random_bool(0.78) {
            2
        } else {
            r.random_range(0..3)
        };
        let side = if r.random_bool(0.5) { -1. } else { 1. };
        let mut basin = Self {
            form: stock.form,
            control,
            tap: TapFitting::sample(o.seed, spout),
            taps,
            deck_m: o.size.y * (stock.deck_m / stock.size.y),
            depth_m: o.size.z
                * if trough {
                    r.random_range(0.30..0.375)
                } else {
                    r.random_range(0.265..0.345)
                },
            roundness: match stock.form {
                BasinForm::Oval => r.random_range(2.0..2.9),
                BasinForm::Rectangular => r.random_range(3.1..6.0),
                BasinForm::Trough => r.random_range(6.0..12.),
            },
            waste_center_m: Vec2::new(
                o.size.x * r.random_range(if trough { -0.148..0.148 } else { -0.04..0.04 }),
                o.size.z * r.random_range(0.02..0.13),
            ),
            strainer_radius_m: r.random_range(0.015..0.022),
            tap_spacing_m: if taps == 2 {
                o.size.x * r.random_range(0.46..0.56)
            } else {
                0.
            },
            tap_bias_m: o.size.x * r.random_range(-0.038..0.038),
            reach_m: o.size.z * r.random_range(0.32..0.455),
            tube_radius_m: r.random_range(0.010..0.015),
            backsplash_m: r.random_range(0.047..if trough { 0.16 } else { 0.095 }),
            soap_x_m: r.random_bool(0.67).then(|| {
                if taps == 2 {
                    side * o.size.x * 0.035
                } else {
                    side * o.size.x * r.random_range(0.225..0.26)
                }
            }),
        };
        // Reserve the deck footprints of both the pump and the valve handles
        // through their operating arc. Try the other back corner on compact bowls.
        basin.soap_x_m = basin.soap_x_m.and_then(|x| {
            [x, -x].into_iter().find(|&x| {
                (0..taps).all(|i| {
                    let tap = basin.tap_mount(o.size, i).x;
                    let delta = x - tap;
                    delta.abs() >= 0.056
                        && match control {
                            TapControl::Sensor => true,
                            TapControl::Crossheads => (delta.abs() - 0.060).abs() >= 0.047,
                            TapControl::Lever => {
                                (delta - basin.lever_side(tap) * 0.060).abs() >= 0.062
                            }
                        }
                })
            })
        });
        basin
    }
    pub(super) fn lever_side(&self, tap_x: f32) -> f32 {
        if tap_x > 0. {
            -1.
        } else {
            1.
        }
    }
    pub fn surface(&self) -> Surface {
        if self.form == BasinForm::Trough {
            Surface::Metal
        } else {
            Surface::Ceramic
        }
    }
    fn spout_path(&self, size: Vec3, at: Vec3) -> Vec<Vec3> {
        let height = size.y - self.deck_m;
        self.tap
            .centerline(at, Vec3::Z * self.reach_m, height * 0.93, height)
    }

    pub(crate) fn tap_mount(&self, size: Vec3, index: usize) -> Vec3 {
        Vec3::new(
            self.tap_bias_m + (index as f32 - (self.taps - 1) as f32 * 0.5) * self.tap_spacing_m,
            self.deck_m,
            -0.361 * size.z,
        )
    }
}
