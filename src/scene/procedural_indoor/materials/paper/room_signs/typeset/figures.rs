//! Tabular figures for engraved and printed room numbers. The clip is only
//! a few dozen texels high. Four chords per quarter curve keep the edge
//! error below the ink transition without rasterising another font atlas.
use super::{Canvas, Design, Vec2};
use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Face {
    width: f32,
    foot: bool,
    open_four: bool,
    bar: bool,
    flat_three: bool,
}

impl Face {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        Self {
            width: r.random_range(0.52..=0.74),
            foot: r.random_bool(0.62),
            open_four: r.random_bool(0.38),
            bar: r.random_bool(0.32),
            flat_three: r.random_bool(0.44),
        }
    }

    pub(super) fn draw(
        self,
        c: &mut Canvas,
        design: &Design,
        number: &str,
        [left, middle, width]: [f32; 3],
        aspect: f32,
    ) {
        // Keep the counters open on condensed plates. Use the same advance
        // for every digit so that the units column lines up down the hall.
        let count = number.len() as f32;
        let weight = design.weight;
        let gap = weight as f32 + 1.8;
        let step = (design.cap * self.width / aspect)
            .min((width - weight as f32 - (count - 1.) * gap) / count);
        let span = step * count + gap * (count - 1.);
        let origin = Vec2::new(
            left + design.alignment * (width - 1. - span),
            middle - 0.5 * design.cap,
        );
        let unit = Vec2::new(step / 16., design.cap / 24.);
        for (i, digit) in number.bytes().enumerate() {
            let offset = origin + Vec2::X * (i as f32 * (step + gap));
            self.outline(digit, |a, b| {
                let point = |p: Vec2| (offset + unit * p).to_array();
                c.ink_stroke(point(a), point(b), weight, design.ink);
            });
        }
    }

    fn outline(self, digit: u8, mut stroke: impl FnMut(Vec2, Vec2)) {
        // Coordinates span 16 by 24. Rotating the six keeps the two tails
        // consistent when a manufacturer uses both sixes and nines.
        let point = |x: u8, y: u8| {
            let p = Vec2::new(f32::from(x), f32::from(y));
            if digit == b'9' {
                Vec2::new(16., 24.) - p
            } else {
                p
            }
        };
        enum Mark {
            Start(u8, u8),
            Line(u8, u8),
            Curve(u8, u8, u8, u8),
        }
        use Mark::*;
        let mut path = |marks: &[Mark]| {
            let mut last = Vec2::ZERO;
            for m in marks {
                match *m {
                    Start(x, y) => last = point(x, y),
                    Line(x, y) => {
                        let end = point(x, y);
                        stroke(last, end);
                        last = end;
                    }
                    Curve(u, v, x, y) => {
                        let (from, bend, end) = (last, point(u, v), point(x, y));
                        for i in 1..=4 {
                            let t = i as f32 * 0.25;
                            let p = from.lerp(bend, t).lerp(bend.lerp(end, t), t);
                            stroke(last, p);
                            last = p;
                        }
                    }
                }
            }
        };
        match digit {
            b'0' => path(&[
                Start(8, 0),
                Curve(0, 0, 0, 12),
                Curve(0, 24, 8, 24),
                Curve(16, 24, 16, 12),
                Curve(16, 0, 8, 0),
            ]),
            b'1' => {
                path(&[Start(2, 5), Line(9, 0), Line(9, 24)]);
                if self.foot {
                    path(&[Start(2, 24), Line(16, 24)]);
                }
            }
            b'2' => path(&[
                Start(0, 6),
                Curve(1, 0, 8, 0),
                Curve(16, 0, 16, 6),
                Curve(16, 9, 12, 13),
                Line(0, 24),
                Line(16, 24),
            ]),
            b'3' => {
                if self.flat_three {
                    path(&[Start(1, 0), Line(15, 0), Line(6, 11)]);
                } else {
                    path(&[
                        Start(1, 4),
                        Curve(3, 0, 8, 0),
                        Curve(15, 0, 15, 5),
                        Curve(15, 11, 7, 11),
                        Line(6, 11),
                    ]);
                }
                path(&[
                    Start(6, 11),
                    Curve(16, 10, 16, 17),
                    Curve(16, 24, 8, 24),
                    Curve(3, 24, 0, 20),
                ]);
            }
            b'4' => {
                if self.open_four {
                    path(&[Start(9, 0), Line(0, 17), Line(16, 17)]);
                    path(&[Start(12, 8), Line(12, 24)]);
                } else {
                    path(&[Start(12, 24), Line(12, 0), Line(0, 17), Line(16, 17)]);
                }
            }
            b'5' => path(&[
                Start(15, 0),
                Line(2, 0),
                Line(1, 11),
                Curve(4, 9, 8, 9),
                Curve(16, 9, 16, 16),
                Curve(16, 24, 8, 24),
                Curve(2, 24, 0, 20),
            ]),
            b'6' | b'9' => path(&[
                Start(14, 1),
                Curve(12, 0, 9, 0),
                Curve(0, 0, 0, 15),
                Curve(0, 24, 8, 24),
                Curve(16, 24, 16, 17),
                Curve(16, 10, 8, 10),
                Curve(2, 10, 0, 16),
            ]),
            b'7' => {
                path(&[Start(0, 0), Line(16, 0), Line(5, 24)]);
                if self.bar {
                    path(&[Start(6, 12), Line(15, 12)]);
                }
            }
            b'8' => {
                path(&[
                    Start(8, 11),
                    Curve(1, 11, 1, 5),
                    Curve(1, 0, 8, 0),
                    Curve(15, 0, 15, 5),
                    Curve(15, 11, 8, 11),
                ]);
                path(&[
                    Start(8, 11),
                    Curve(0, 11, 0, 17),
                    Curve(0, 24, 8, 24),
                    Curve(16, 24, 16, 17),
                    Curve(16, 11, 8, 11),
                ]);
            }
            _ => unreachable!("room numbers are unsigned integers"),
        }
    }
}
