//! Flat-shelved portfolios and large books share a bearing surface. Their
//! reserved end of the deck is removed before packing the upright collection.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct FlatFolio {
    pub bay: usize,
    pub side: i8,
    pub level: usize,
    pub edition: u64,
    /// Binding thickness, cover height and cover width in the upright book's axes.
    pub book_size_m: Vec3,
    pub center_m: Vec3,
    pub yaw_rad: f32,
    pub front_up: bool,
}

impl FlatFolio {
    pub fn transform(&self) -> Transform {
        Transform::from_translation(self.center_m).with_rotation(
            Quat::from_rotation_y(self.yaw_rad)
                * Quat::from_rotation_z(if self.front_up { FRAC_PI_2 } else { -FRAC_PI_2 }),
        )
    }

    pub(super) fn build(&self, a: &mut Assembly, version: u32) {
        Book {
            edition: self.edition,
            jacket_slot: jacket::slot(version, self.edition, false),
            size: self.book_size_m,
            tf: self.transform(),
        }
        .build(a, version);
    }
}

pub(super) fn fit(
    seed: u64,
    cell: &mut Cell,
    bay: usize,
    level: usize,
    chance: f64,
    mut emit: impl FnMut(FlatFolio),
) {
    let mut r = stream(
        seed,
        u64::from_le_bytes(*b"LibFolio") + cell.index(bay, level),
    );
    // Heavy formats are more often shelved low. A display can already occupy
    // either end of this cell.
    let relative_height = f64::from(cell.floor) / 1.25;
    if !r.random_bool(chance / (1. + relative_height.powi(4))) {
        return;
    }
    let extent = Vec2::new(r.random_range(0.25..0.42_f32), r.random_range(0.17..0.31));
    let turn = r.random_range(-0.15_f32..0.15);
    let sway = r.random_range(0.01_f32..0.085);
    // Enclose the largest cover at every permitted yaw plus up to 2% offset.
    let cross = (turn.abs() + sway).sin();
    let bound = extent * 1.04 + Vec2::new(extent.y, extent.x) * cross;
    let scale = 1.0_f32
        .min((cell.width - 0.095) / bound.x)
        .min((cell.depth - 0.012) / bound.y);
    if scale <= 0. || extent.x * scale < 0.215 || extent.y * scale < 0.143 {
        return;
    }
    let extent = extent * scale;
    let bound = bound * scale;
    let gap = r.random_range(0.005..0.026);
    let left = r.random_bool(0.5);
    let x = if left {
        cell.left + gap + bound.x * 0.5
    } else {
        cell.left + cell.width - gap - bound.x * 0.5
    };
    let setback = r.random_range(0.004..(cell.depth - bound.y - 0.003).clamp(0.006, 0.065));
    let z = f32::from(cell.side) * (cell.outer - setback - bound.y * 0.5);
    let mut floor = cell.floor;
    for _ in 0..r.random_range(1..=4) {
        let thickness = r.random_range(0.014..0.048);
        if floor + thickness > cell.floor + cell.height - 0.008 {
            break;
        }
        let yaw = (if cell.side < 0 { PI } else { 0. }) + turn + r.random_range(-sway..sway);
        emit(FlatFolio {
            bay,
            side: cell.side,
            level,
            edition: r.random(),
            book_size_m: Vec3::new(
                thickness,
                extent.x * r.random_range(0.80..1.),
                extent.y * r.random_range(0.82..1.),
            ),
            center_m: Vec3::new(
                x + extent.x * r.random_range(-0.02..0.02),
                floor + thickness * 0.5,
                z + extent.y * r.random_range(-0.02..0.02),
            ),
            yaw_rad: yaw,
            front_up: r.random_bool(0.82),
        });
        floor += thickness;
    }
    if floor > cell.floor {
        let reserved = gap + bound.x + 0.012;
        if left {
            cell.left += reserved;
        }
        cell.width -= reserved;
    }
}
