//! The spine occupies its own 28-pixel fold in the existing jacket chart.
use super::*;

type Ink = [u8; 3];

#[derive(Clone, Copy, Debug)]
enum Ornament {
    Plain,
    Rule(i32),
    Roundel(i32),
    Band(i32),
    Cartouche,
}

pub(super) struct Design {
    reverse: bool,
    two_lines: bool,
    ornament: Ornament,
    at_head: bool,
    contrast: bool,
    indent: i32,
    offset: f32,
    scale: f32,
    tracking: f32,
    stroke: i32,
}

impl Design {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"Imprints"));
        let two_lines = rng.random_bool(0.26);
        let ornament = match rng.random_range(0..10) {
            0..=2 => Ornament::Plain,
            3..=4 => Ornament::Rule(rng.random_range(2..7)),
            5..=6 => Ornament::Roundel(rng.random_range(5..10)),
            7..=8 => Ornament::Band(rng.random_range(10..31)),
            _ => Ornament::Cartouche,
        };
        Self {
            reverse: rng.random_bool(0.24),
            two_lines,
            ornament,
            at_head: rng.random_bool(0.43),
            contrast: rng.random_bool(0.26),
            indent: rng.random_range(6..26),
            offset: rng.random::<f32>(),
            scale: if two_lines {
                rng.random_range(6.5..9.5)
            } else {
                rng.random_range(8.0..16.)
            },
            tracking: rng.random_range(1.8..4.9),
            stroke: if !two_lines && rng.random_bool(0.22) {
                2
            } else {
                1
            },
        }
    }

    pub(super) fn draw(
        &self,
        c: &mut Canvas,
        words: [&str; 2],
        [mut ground, mut ink, accent]: [Ink; 3],
    ) {
        let w = FRONT_START - BACK_END;
        let cx = BACK_END + w / 2;
        c.clipped([BACK_END, 0, w, 256], |c| {
            if self.contrast {
                std::mem::swap(&mut ground, &mut ink);
                c.rect(BACK_END, 0, w, 256, ground);
            }
            let mut low = 9;
            let mut high = 247;
            let mut reserve = |height: i32| {
                if self.at_head {
                    low = self.indent + height + 8;
                    self.indent
                } else {
                    high = 256 - self.indent - height - 8;
                    high + 8
                }
            };
            match self.ornament {
                Ornament::Plain => (),
                Ornament::Rule(height) => {
                    let at = reserve(height + 5);
                    c.rect(BACK_END + 2, at, w - 4, height, accent);
                    c.rect(BACK_END + 2, at + height + 3, w - 4, 2, ink);
                }
                Ornament::Roundel(radius) => {
                    let cy = reserve(2 * radius + 1) + radius;
                    let center = [cx as f32, cy as f32];
                    c.ellipse(center, [radius as f32; 2], accent);
                    c.ellipse(center, [(radius - 3) as f32; 2], ground);
                }
                Ornament::Band(height) => {
                    let at = reserve(height);
                    c.rect(BACK_END, at, w, height, accent);
                    c.rect(cx - 4, at + height / 2 - 1, 8, 2, ground);
                }
                Ornament::Cartouche => {
                    low += self.indent;
                    high -= self.indent;
                    c.rect(BACK_END + 1, low - 6, w - 2, high - low + 12, ink);
                    std::mem::swap(&mut ink, &mut ground);
                }
            }
            let direction = if self.reverse { Vec2::NEG_Y } else { Vec2::Y };
            let paint = |c: &mut Canvas, text: &str, center: f32| {
                let face = lettering::Type::fit(
                    &[text],
                    (high - low) as f32,
                    self.scale,
                    self.tracking,
                    self.stroke,
                );
                let remaining = ((high - low) as f32 - face.line_width(text)).max(0.);
                let along = if self.reverse {
                    high as f32 - remaining * self.offset
                } else {
                    low as f32 + remaining * self.offset
                };
                let origin = Vec2::new(center + direction.y * self.scale * 0.5, along);
                face.draw_along(c, text, origin, direction, ink);
            };
            if self.two_lines {
                for (word, side) in words.into_iter().zip([1., -1.]) {
                    paint(c, word, cx as f32 + side * 5.8 * direction.y);
                }
            } else {
                paint(c, &format!("{} {}", words[0], words[1]), cx as f32);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_title_direction_and_layout_without_a_fixed_stripe() {
        let mut layouts = [[0; 2]; 2];
        let mut motifs = [0; 5];
        let mut retained_stripes = 0;
        let previous = BINDING_VERSION - 1;
        for seed in 0..512 {
            let d = Design::sample(seed);
            layouts[usize::from(d.reverse)][usize::from(d.two_lines)] += 1;
            motifs[match d.ornament {
                Ornament::Plain => 0,
                Ornament::Rule(_) => 1,
                Ornament::Roundel(_) => 2,
                Ornament::Band(_) => 3,
                Ornament::Cartouche => 4,
            }] += 1;
            if seed >= 64 {
                continue;
            }
            let (old, accent) = artwork::print(seed, false, previous, None);
            let (new, pigment) = artwork::print(seed, false, BINDING_VERSION, None);
            assert_eq!(accent, pigment);
            assert_ne!(old, new);
            const STRIDE: usize = 256 * 4;
            for (a, b) in old
                .as_chunks::<STRIDE>()
                .0
                .iter()
                .zip(new.as_chunks::<STRIDE>().0)
            {
                let lo = BACK_END as usize * 4;
                let hi = FRONT_START as usize * 4;
                assert_eq!(a[..lo], b[..lo]);
                assert_eq!(a[hi..], b[hi..]);
            }
            let stripe = |pixels: &[u8]| {
                (BACK_END + 4..FRONT_START - 4).all(|x| {
                    let start = (256 * 228 + x as usize) * 4;
                    pixels[start..start + 3] == accent
                })
            };
            assert!(stripe(&old));
            retained_stripes += usize::from(stripe(&new));
            if seed < 8 {
                let (a, _) = artwork::print(seed, true, previous, None);
                let (b, _) = artwork::print(seed, true, BINDING_VERSION, None);
                assert_eq!(a, b);
            }
        }
        eprintln!(
            "spine layouts {layouts:?}, ornaments {motifs:?}, old stripe {retained_stripes}/64"
        );
        assert!(layouts.iter().flatten().all(|&n| n >= 12));
        assert!(motifs.iter().all(|&n| n >= 30));
        assert!(retained_stripes < 12);
    }
}
