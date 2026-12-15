//! Folded stock is dimensioned in the accepted box envelope, including raised flaps.
use super::*;
use crate::scene::procedural_indoor::materials::{drinkware::KRAFT_SLOT, paper::packing};

mod mesh;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;

pub(super) use packing::VERSION;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(tag = "construction", rename_all = "snake_case")]
pub enum Closure {
    SlottedClosed {
        seam_gap_m: f32,
        tape_width_m: Option<f32>,
        tape_return_m: f32,
    },
    SlottedOpen {
        flap_length_m: f32,
        outward_lean_rad: [f32; 4],
    },
    FileBox {
        lid_skirt_m: f32,
        lid_overhang_m: f32,
        grip_width_m: f32,
        grip_height_m: f32,
        grip_center_y_m: f32,
    },
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum BoardStock {
    Kraft,
    Recycled,
    White,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
struct IndexLabel {
    wall: usize,
    center_fraction: Vec2,
    width_height_m: Vec2,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Carton {
    #[serde(flatten)]
    pub closure: Closure,
    pub long_axis: Vec3,
    /// Half spans along the long and short axes at the outside of the walls.
    pub half_m: Vec2,
    pub wall_height_m: f32,
    pub board_gauge_m: f32,
    stock: BoardStock,
    buff_film: bool,
    two_tone_lid: bool,
    index_label: Option<IndexLabel>,
}

impl Carton {
    pub(super) fn sample(o: &IndoorObject) -> Option<Self> {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"Carton  "));
        if !r.random_bool(if o.support.is_some() { 0.39 } else { 0.63 }) {
            return None;
        }
        let s = o.size;
        let (long_axis, span, width) = if s.x >= s.z {
            (Vec3::X, s.x, s.z)
        } else {
            (Vec3::Z, s.z, s.x)
        };
        let gauge = r
            .random_range(0.0020_f32..0.0048)
            .min(0.033 * s.min_element());
        let mut half = Vec2::new(span, width) * 0.5;
        let mut height = s.y;
        // A closed file box must fit both A4 and letter sheets inside the liners.
        let file_sized = span >= (0.297 + 5.8 * gauge).max(0.315)
            && width >= (0.216 + 5.8 * gauge).max(0.228)
            && height >= 0.158;
        let closure = if file_sized && r.random_bool(0.35) {
            let overhang = r.random_range(1.05..1.9) * gauge;
            half -= Vec2::splat(overhang);
            let skirt = (height * r.random_range(0.12..0.23)).min(0.075);
            height -= skirt;
            let grip_height = r.random_range(0.023_f32..0.040).min(height * 0.23);
            Closure::FileBox {
                lid_skirt_m: skirt,
                lid_overhang_m: overhang,
                grip_width_m: r.random_range(0.074_f32..0.119).min(half.y * 1.03),
                grip_height_m: grip_height,
                grip_center_y_m: height
                    - 0.5 * grip_height
                    - r.random_range(0.016_f32..0.034).min(height * 0.17),
            }
        } else {
            // All four flaps use the same blank depth. Solve its width and the outside
            // panel span together so even the most splayed flap stays within its shelf.
            let lean: [f32; 4] = std::array::from_fn(|_| r.random_range(4.0_f32..54.).to_radians());
            let reach = lean.map(f32::sin);
            let length = (width - 2. * gauge) / (2. + 2. * reach[2].max(reach[3]));
            let rise = length * lean.into_iter().map(f32::cos).fold(0., f32::max);
            if r.random_bool(0.41) && s.y - rise >= (0.43 * s.y).max(0.046) {
                half.x -= length * reach[0].max(reach[1]);
                half.y -= length * reach[2].max(reach[3]);
                height -= rise;
                Closure::SlottedOpen {
                    flap_length_m: length,
                    outward_lean_rad: lean,
                }
            } else {
                Closure::SlottedClosed {
                    seam_gap_m: r.random_range(0.0012_f32..0.0036).min(width * 0.018),
                    tape_width_m: r
                        .random_bool(0.72)
                        .then(|| r.random_range(0.032_f32..0.056).min(width * 0.31)),
                    tape_return_m: r.random_range(0.026_f32..0.084).min(height * 0.56),
                }
            }
        };
        let index_label = r
            .random_bool(if matches!(closure, Closure::FileBox { .. }) {
                0.79
            } else {
                0.36
            })
            .then(|| IndexLabel {
                wall: r.random_range(2..4),
                center_fraction: Vec2::new(r.random_range(-0.47..0.47), r.random_range(0.40..0.73)),
                width_height_m: Vec2::new(
                    r.random_range(0.069_f32..0.129).min(0.80 * half.x),
                    r.random_range(0.028_f32..0.064).min(0.36 * height),
                ),
            });
        let mut f = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"BoxStock"),
        );
        Some(Self {
            closure,
            long_axis,
            half_m: half,
            wall_height_m: height,
            board_gauge_m: gauge,
            stock: match f.random_range(0..100) {
                0..=38 => BoardStock::Kraft,
                39..=59 => BoardStock::Recycled,
                60..=81 if !matches!(closure, Closure::FileBox { .. }) => BoardStock::Kraft,
                _ => BoardStock::White,
            },
            buff_film: matches!(
                closure,
                Closure::SlottedClosed {
                    tape_width_m: Some(_),
                    ..
                }
            ) && f.random_bool(0.72),
            two_tone_lid: matches!(closure, Closure::FileBox { .. }) && f.random_bool(0.34),
            index_label,
        })
    }

    pub(super) fn build(self, a: &mut Assembly, class: &str, version: u32) {
        let kraft = format!("{class}#finish{KRAFT_SLOT}");
        let liner;
        let board = match self.stock {
            BoardStock::Kraft => kraft.as_str(),
            BoardStock::White => class,
            BoardStock::Recycled => {
                liner = format!("{class}#finish{}", packing::LINER);
                &liner
            }
        };
        let contrast = if matches!(self.stock, BoardStock::White) {
            kraft.as_str()
        } else {
            class
        };
        let film;
        let tape = if self.buff_film {
            film = format!("{class}#finish{}", packing::FILM);
            (Surface::Plastic, film.as_str())
        } else {
            (
                Surface::Paper,
                if matches!(self.stock, BoardStock::Kraft) {
                    class
                } else {
                    kraft.as_str()
                },
            )
        };
        mesh::build(self, a, board, contrast, class, tape, version);
    }
}
