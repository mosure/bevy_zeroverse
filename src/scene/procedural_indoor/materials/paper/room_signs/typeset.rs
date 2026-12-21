//! One family of plaques per corridor. The colour and layout depend on the
//! finish seed, never the room number, zone order, mounting surface or use.
use super::*;

mod figures;

type Color = [u8; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Layout {
    Numeral,
    Keyline,
    Spine,
    Header,
    Caption,
    Rule,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Design {
    layout: Layout,
    stock: Color,
    ink: Color,
    accent: Color,
    alignment: f32,
    far_side: bool,
    padding: i32,
    weight: i32,
    cap: f32,
    figures: Option<figures::Face>,
}

impl Design {
    fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"SuiteSet"));
        let layout = match rng.random_range(0..100) {
            0..23 => Layout::Numeral,
            23..36 => Layout::Keyline,
            36..47 => Layout::Spine,
            47..63 => Layout::Header,
            63..83 => Layout::Caption,
            _ => Layout::Rule,
        };
        // White, warm ivory, cool grey or a light tint on a powder coated,
        // engraved or laminated panel. Either polarity can carry any layout.
        let light = [
            [242, 242, 237],
            [245, 231, 204],
            [221, 231, 240],
            [219, 237, 228],
        ];
        let dark = [
            [28, 35, 38],
            [33, 52, 80],
            [20, 66, 65],
            [72, 46, 32],
            [78, 31, 48],
            [36, 36, 38],
        ];
        let pigments = [
            [204, 130, 52],
            [61, 124, 151],
            [62, 143, 119],
            [184, 79, 60],
            [137, 128, 98],
        ];
        let mut tone = |set: &[Color]| {
            let lift = rng.random_range(-7i16..=7);
            set[rng.random_range(0..set.len())].map(|v| (i16::from(v) + lift) as u8)
        };
        let (mut stock, mut ink, accent) = (tone(&light), tone(&dark), tone(&pigments));
        if rng.random_bool(0.48) {
            std::mem::swap(&mut stock, &mut ink);
        }
        let alignment = if layout == Layout::Keyline || rng.random_bool(0.45) {
            0.5
        } else if rng.random_bool(0.68) {
            0.
        } else {
            1.
        };
        let cap = match layout {
            Layout::Caption | Layout::Header => rng.random_range(23.0..=26.),
            Layout::Keyline | Layout::Rule => rng.random_range(26.0..=31.),
            _ => rng.random_range(28.0..=36.),
        };
        Self {
            layout,
            stock,
            ink,
            accent,
            alignment,
            cap,
            weight: if cap >= 28. && rng.random_bool(0.64) {
                4
            } else {
                3
            },
            padding: rng.random_range(8..=13),
            far_side: rng.random_bool(0.5),
            figures: rng
                .random_bool(0.82)
                .then(|| figures::Face::sample(&mut rng)),
        }
    }

    fn plaque(
        &self,
        c: &mut Canvas,
        [x, y, w, h]: [i32; 4],
        aspect: f32,
        name: &str,
        number: &str,
    ) {
        let mut left = x + self.padding;
        let mut width = w - 2 * self.padding;
        let mut middle = y as f32 + (h - 1) as f32 * 0.5;
        let direction = if self.far_side { -1. } else { 1. };
        match self.layout {
            Layout::Numeral => {}
            Layout::Keyline => {
                let a = if self.far_side { self.ink } else { self.accent };
                for dx in [3, w - 5] {
                    c.rect(x + dx, y + 3, 2, h - 6, a);
                }
                for dy in [3, h - 5] {
                    c.rect(x + 5, y + dy, w - 10, 2, a);
                }
            }
            Layout::Rule => {
                c.rect(
                    x + 3,
                    y + if self.far_side { h - 9 } else { 3 },
                    w - 6,
                    6,
                    self.accent,
                );
                middle += direction * 3.;
            }
            Layout::Spine => {
                let spine = if self.far_side { x + w - 19 } else { x };
                c.rect(spine, y, 19, h, self.ink);
                let label = lettering::Type::on_sheet(name, (h - 7) as f32, 9., 1. / aspect, 1);
                let center = Vec2::new(spine as f32 + 9., middle);
                let along = Vec2::NEG_Y * direction;
                let origin = center - along * (label.cap_span(name) * 0.5) - along.perp() * 4.5;
                label.draw_along(c, name, origin, along, self.stock);
                width -= 19;
                if !self.far_side {
                    left += 19;
                }
            }
            Layout::Caption | Layout::Header => {
                let top = y + if self.far_side { h - 15 } else { 0 };
                let ink = if self.layout == Layout::Header {
                    c.rect(x, top, w, 15, self.ink);
                    self.stock
                } else {
                    let rule = if self.far_side { top - 2 } else { top + 15 };
                    c.rect(left, rule, width, 2, self.accent);
                    self.ink
                };
                let label = lettering::Type::on_sheet(name, width as f32, 9., aspect, 1);
                let start =
                    left as f32 + self.alignment * (width as f32 - 1. - label.cap_span(name));
                label.draw(c, name, Vec2::new(start, (top + 3) as f32), false, ink);
                middle += direction * 8.;
            }
        }
        if let Some(face) = self.figures {
            face.draw(c, self, number, [left as f32, middle, width as f32], aspect);
            return;
        }
        // Measure the visible run, excluding the trailing advance. Keep ink
        // out of the atlas gutters even for the widest three-digit numbers.
        let digits = lettering::Type::on_sheet(number, width as f32, self.cap, aspect, self.weight);
        let x = left as f32 + self.alignment * (width as f32 - 1. - digits.cap_span(number));
        digits.draw(
            c,
            number,
            Vec2::new(x, middle - self.cap * 0.5),
            false,
            self.ink,
        );
    }
}

pub(super) fn print(p: &IndoorProgram, seed: u64) -> Vec<u8> {
    let design = Design::sample(seed);
    let mut c = Canvas::new(design.stock);
    for (i, sign) in p.room_signs.iter().enumerate() {
        let bounds = print_rect(i).map(|v| v as i32);
        let aspect = (sign.size.x / sign.size.y) * bounds[3] as f32 / bounds[2] as f32;
        let label = destination(p, sign.zone);
        let number = sign.number.to_string();
        c.clipped(bounds, |c| design.plaque(c, bounds, aspect, label, &number));
    }
    c.0
}

#[cfg(test)]
mod tests;
