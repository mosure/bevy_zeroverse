//! A shared, filtered sheet for self-service fountain keys and tank badges.
//! The same choice determines a juice's colour and the sign above its tap.
use super::*;

pub(crate) const FINISH: usize = 2237;
pub(crate) const LABEL: &str = "appliance#finish2237#uv_local";
const JUICE: usize = 2238;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Beverage {
    Water,
    Orange,
    Apple,
    Berry,
    Lemon,
    IcedTea,
    Cola,
    Soda,
    Lime,
    Coffee,
    Decaf,
    Tea,
}

impl Beverage {
    const TYPES: [Self; 12] = [
        Self::Water,
        Self::Orange,
        Self::Apple,
        Self::Berry,
        Self::Lemon,
        Self::IcedTea,
        Self::Cola,
        Self::Soda,
        Self::Lime,
        Self::Coffee,
        Self::Decaf,
        Self::Tea,
    ];

    fn badge(self) -> (&'static str, [u8; 3]) {
        use Beverage::*;
        match self {
            Water => ("WATER", [24, 106, 169]),
            Orange => ("ORANGE", [202, 83, 12]),
            Apple => ("APPLE", [97, 124, 45]),
            Berry => ("BERRY", [145, 40, 78]),
            Lemon => ("LEMON", [194, 142, 14]),
            IcedTea => ("ICED TEA", [157, 70, 34]),
            Cola => ("COLA", [155, 25, 34]),
            Soda => ("SODA", [28, 67, 118]),
            Lime => ("LIME", [27, 126, 82]),
            Coffee => ("COFFEE", [72, 38, 27]),
            Decaf => ("DECAF", [35, 94, 68]),
            Tea => ("TEA", [105, 53, 43]),
        }
    }

    pub(crate) fn juice(self) -> Option<usize> {
        Some(
            JUICE
                + match self {
                    Self::Orange => 0,
                    Self::Apple => 1,
                    Self::Berry => 2,
                    Self::Lemon => 3,
                    Self::IcedTea => 4,
                    _ => return None,
                },
        )
    }

    fn origin(self) -> [i32; 2] {
        let i = self as i32;
        [2 + i % 3 * 84, i / 3 * 64]
    }

    pub(crate) fn chart(self) -> [[f32; 2]; 4] {
        let [x, y] = self.origin();
        [[6, 58], [78, 58], [78, 6], [6, 6]].map(|[u, v]| {
            [
                (x + u) as f32 / raster::N as f32,
                (y + v) as f32 / raster::N as f32,
            ]
        })
    }
}

pub(super) fn juice_color(slot: usize) -> Option<[u8; 3]> {
    let colors = [
        [233, 121, 24],
        [199, 146, 54],
        [115, 26, 52],
        [234, 206, 95],
        [126, 57, 26],
    ];
    colors.get(slot.checked_sub(JUICE)?).copied()
}

pub(super) fn pixels(r: &mut impl Rng) -> Vec<u8> {
    use Beverage::*;
    let paper = [247, 244, 231];
    let ink = [35, 30, 34];
    let mut c = raster::Canvas::new(paper);
    let reversed = r.random_bool(0.56);
    let top = r.random_bool(0.38);
    let accent = r.random_range(0.86..1.08);
    let roundel = r.random_bool(0.45);
    for b in Beverage::TYPES {
        let [x, y] = b.origin();
        let (name, base) = b.badge();
        let color = base.map(|channel| (channel as f32 * accent) as u8);
        let (field, art) = if reversed {
            (color, paper)
        } else {
            (paper, color)
        };
        c.rect(x, y, 84, 64, field);
        let cy = y + if top { 41 } else { 22 };
        let tx = x + 42 - (name.len() as i32 * 4 - 1);
        let ty = y + if top { 11 } else { 42 };
        if roundel {
            c.ellipse([(x + 42) as f32, cy as f32], [13., 13.], art);
        }
        let (fg, bg) = if roundel { (field, art) } else { (art, field) };
        let cx = x + 42;
        let oval = |c: &mut raster::Canvas, dx: i32, dy: i32, rx: f32, ry: f32, fill| {
            c.ellipse([(cx + dx) as f32, (cy + dy) as f32], [rx, ry], fill);
        };
        match b {
            Coffee | Decaf | Tea => {
                oval(&mut c, 6, 1, 4., 4., fg);
                oval(&mut c, 6, 1, 2., 2., bg);
                c.rect(cx - 7, cy - 2, 13, 7, fg);
                c.rect(cx - 5, cy + 5, 9, 1, fg);
                c.rect(cx - 8, cy + 7, 17, 1, fg);
                for k in [-3, 0, 3] {
                    c.rect(cx + k, cy - 8, 1, 4, fg);
                }
            }
            IcedTea => {
                c.rect(cx - 6, cy - 4, 12, 11, fg);
                c.rect(cx - 5, cy + 7, 10, 2, fg);
                c.rect(cx - 7, cy - 6, 14, 2, fg);
                c.rect(cx + 1, cy - 10, 2, 5, fg);
                c.rect(cx + 3, cy - 10, 4, 2, fg);
                c.rect(cx - 4, cy - 2, 8, 3, bg);
            }
            Berry => {
                for (dx, dy) in [(-4, 0), (4, 0), (0, 6)] {
                    oval(&mut c, dx, dy, 4., 4., fg);
                    oval(&mut c, dx - 1, dy - 1, 1., 1., bg);
                }
                oval(&mut c, 2, -6, 4., 2., fg);
            }
            Water | Soda | Cola => {
                for (dx, dy, size) in [(-3, 3, 5.), (5, -3, 3.), (-3, -6, 2.)] {
                    oval(&mut c, dx, dy, size, size, fg);
                    oval(&mut c, dx, dy, size - 1.5, size - 1.5, bg);
                }
            }
            _ => {
                oval(&mut c, 0, 2, 8., 7., fg);
                oval(&mut c, 0, 2, 6., 5., bg);
                c.rect(cx - 6, cy + 1, 12, 2, fg);
                c.rect(cx - 1, cy - 4, 2, 12, fg);
                oval(&mut c, 4, -7, 4., 2., fg);
            }
        }
        c.text(name, tx, ty, 2, if reversed { paper } else { ink });
        c.rect(x + 7, y + 7, 3, 50, art);
        c.rect(x + 74, y + 7, 3, 50, art);
    }
    c.0
}
