//! One label sheet for a whole shop. The product lot picks a row and the
//! packaging material a column, so repeat purchases have the same price.
use super::*;
use crate::scene::procedural_indoor::objects::public::retail;

pub(crate) const VERSION: u32 = 483;
pub(crate) const FINISH: usize = 2236;
pub(crate) const LABEL: &str = "retail_fixture#finish2236#uv_local";
const CELL_W: i32 = 84;
const CELL_H: i32 = 42;

/// Most shops label the edge. Some leave it plain. All of a shop's matching
/// racks use the same convention. This draw never advances the stock stream.
pub(crate) fn used(o: &IndoorObject, version: u32) -> bool {
    version >= VERSION
        && retail::dry_gondola(o)
        && stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"PriceRow"),
        )
        .random_bool(0.86)
}

fn origin(column: usize, lot: usize) -> [i32; 2] {
    [2 + column as i32 * CELL_W, 2 + lot as i32 * CELL_H]
}

pub(crate) fn chart(surface: Surface, lot: usize) -> [[f32; 2]; 4] {
    let column = match surface {
        Surface::Metal => 0,
        Surface::Plastic => 1,
        _ => 2,
    };
    let [x, y] = origin(column, lot);
    // Each cell has its own paper-colored gutter on all four sides.
    let (left, right) = (x + 4, x + CELL_W - 4);
    let (top, bottom) = (y + 3, y + CELL_H - 3);
    [[left, bottom], [right, bottom], [right, top], [left, top]]
        .map(|point| point.map(|v| v as f32 / raster::N as f32))
}

fn numeral(c: &mut raster::Canvas, value: u32, x: i32, y: i32, [w, h]: [i32; 2], ink: [u8; 3]) {
    for (j, row) in raster::number_rows(value as usize).into_iter().enumerate() {
        for i in 0..3 {
            if row & (4 >> i) != 0 {
                c.rect(x + i * w, y + j as i32 * h, w, h, ink);
            }
        }
    }
}

pub(super) fn pixels(r: &mut impl Rng) -> Vec<u8> {
    let paper = [
        [246, 244, 230],
        [225, 234, 239],
        [237, 234, 217],
        [220, 225, 218],
    ][r.random_range(0..4)];
    let brand = [
        [31, 68, 109],
        [35, 91, 66],
        [160, 42, 32],
        [75, 52, 114],
        [26, 107, 124],
    ][r.random_range(0..5)];
    let ink = [27, 30, 37];
    let promo = r.random_range(0.05..0.32);
    let electronic = r.random_bool(0.22);
    let price_first = r.random_bool(0.54);
    let mut canvas = raster::Canvas::new(paper);
    for lot in 0..LOTS {
        for col in 0..3 {
            let [x, y] = origin(col, lot);
            let sale = r.random_bool(promo);
            let accent = if sale { [179, 38, 26] } else { brand };
            let bg = if sale && !electronic {
                [255, 218, 85]
            } else {
                paper
            };
            canvas.rect(x, y, CELL_W, CELL_H, bg);
            let (price, info) = if price_first {
                (x + 7, x + 46)
            } else {
                (x + 40, x + 7)
            };
            let units = r.random_range(1..=[4, 5, 9][col]);
            let cents = [19, 29, 39, 49, 59, 75, 79, 89, 95, 99][r.random_range(0..10)];
            let digits = [units, cents / 10, cents % 10];
            let color = if sale { accent } else { ink };
            if electronic {
                canvas.digit_scaled(digits[0], price, y + 7, [3, 3], color);
                canvas.digit_scaled(digits[1], price + 20, y + 7, [1, 2], color);
                canvas.digit_scaled(digits[2], price + 28, y + 7, [1, 2], color);
            } else {
                for (i, digit) in digits.into_iter().enumerate() {
                    let size = if i == 0 { [5, 5] } else { [2, 3] };
                    numeral(
                        &mut canvas,
                        digit,
                        price + [0, 20, 29][i],
                        y + 8,
                        size,
                        color,
                    );
                }
            }
            canvas.rect(price + 16, y + 30, 3, 3, color);
            canvas.rect(price + 20, y + 27, 14, 1, color);
            canvas.rect(info, y + 6, 31, 9, accent);
            canvas.text(
                if sale {
                    "SPECIAL"
                } else {
                    ["CAN", "DRINK", "PANTRY"][col]
                },
                info + 2,
                y + 8,
                1,
                bg,
            );
            for i in 0..7 {
                numeral(
                    &mut canvas,
                    r.random_range(0..10),
                    info + i * 4,
                    y + 17,
                    [1, 1],
                    ink,
                );
            }
            for i in 0..31 {
                if i == 0 || i == 30 || r.random_bool(0.53) {
                    canvas.rect(info + i, y + 24, 1, 11, ink);
                }
            }
        }
    }
    canvas.0
}
