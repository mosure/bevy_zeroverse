//! Handwritten marks on ruled rows, with optional annotations and sketches.
//! All distances are texels in the same 256 by 256 paper chart.
use super::*;
use lettering::Type;
mod plan;
mod strokes;
use plan::{Block, Prefix};

type Rgb = [u8; 3];
type Region = [i32; 4];

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|k| (a[k] as f32 * (1. - t) + b[k] as f32 * t).round() as u8)
}

/// Both leaves of a notebook belong to the same writer. Pen and title
/// choices stay together, but marks and coverage use a stream per leaf.
pub(super) struct Pen {
    body: Rgb,
    emphasis: Rgb,
    highlight: Rgb,
    height: f32,
    slant: f32,
    advance: f32,
    ordered: bool,
    texel_aspect: f32,
    label: &'static str,
    number: u8,
}
impl Pen {
    pub(super) fn new(p: &PaperProgram, seed: u64, texel_aspect: f32) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"Notebook"));
        let pitch = p.spacing;
        let ink = match r.random_range(0..4) {
            0 => [174, 56, 45],
            1 => [12, 105, 99],
            2 => [53, 80, 144],
            _ => [115, 51, 113],
        };
        Self {
            body: p.ink,
            emphasis: if r.random_bool(0.68) { ink } else { p.ink },
            highlight: mix(
                p.paper,
                [[247, 217, 81], [248, 135, 125], [128, 212, 186]][r.random_range(0..3)],
                r.random_range(0.39..0.87),
            ),
            height: (pitch as f32 * r.random_range(0.26..0.40)).clamp(3., 6.6),
            slant: p.slant + 0.10,
            advance: r.random_range(0.63..0.91) / texel_aspect.sqrt(),
            texel_aspect,
            ordered: r.random_bool(0.25),

            label: match p.layout {
                4 => ["WEEK", "DAY", "TASKS", "LIST"][r.random_range(0..4)],
                2 | 5 if r.random_bool(0.68) => {
                    ["FIG", "DATA", "TEST", "LAB", "PLOT", "EX"][r.random_range(0..6)]
                }
                _ => [
                    "PART", "UNIT", "WEEK", "DAY", "SET", "NOTES", "LIST", "READ", "NO",
                ][r.random_range(0..9)],
            },
            number: r.random_range(1..=24),
        }
    }
    pub(super) fn write(
        &self,
        c: &mut Canvas,
        p: &PaperProgram,
        seed: u64,
        bounds: Region,
        right: bool,
    ) {
        if p.writing == 0. {
            return;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"NibColor"));
        plan::blocks(p, seed, bounds, |block| match block {
            Block::Title => self.title(c, bounds, p.spacing as i32, right, &mut r),
            Block::Figure(region) => strokes::sketch(c, region, self, &mut r),
            Block::Writing {
                column,
                start,
                end,
                baseline,
                prefix,
                emphasis,
            } => c.clipped(column, |c| {
                match prefix {
                    Some(Prefix::Box { size, done }) => {
                        let start = start - size - 5;
                        let y = baseline - size;
                        let color = mix(p.ink, p.paper, 0.39);
                        c.rect(start, y, size + 1, 1, color);
                        c.rect(start, y + size, size + 1, 1, color);
                        c.rect(start, y, 1, size, color);
                        c.rect(start + size, y, 1, size, color);
                        if done {
                            let a = [(start + size / 2) as f32, (baseline - 1) as f32];
                            c.ink_stroke([start as f32, a[1] - 2.], a, 1, self.emphasis);
                            c.ink_stroke(
                                a,
                                [(start + size + 2) as f32, (y - 1) as f32],
                                1,
                                self.emphasis,
                            );
                        }
                    }
                    Some(Prefix::Bullet) => c.rect(start - 5, baseline - 3, 2, 2, self.emphasis),
                    None => {}
                }
                self.line(c, start, end, baseline, emphasis, &mut r);
            }),
        })
    }
}

/// The initial look falls near a written line when one is in reach.
/// On an unused sheet, preserve the reader's original sightline.
pub(crate) fn reading_point(seed: u64, spread: bool, wish: Vec2) -> Vec2 {
    let stock = parameters(seed);
    if stock.writing == 0. {
        return wish;
    }
    let width = if spread { 128 } else { 256 };
    let aim = wish * 256.;
    let mut nearest = (f32::INFINITY, aim);
    let mut leaf = |p: &PaperProgram, seed, x0| {
        let bounds = p.text_area(x0, width);
        plan::blocks(p, seed, bounds, |mark| {
            let point = match mark {
                Block::Title => Vec2::new(
                    bounds[0] as f32 + 0.21 * bounds[2] as f32,
                    (bounds[1] + p.spacing as i32 * 2 / 3) as f32,
                ),
                Block::Writing {
                    start,
                    end,
                    baseline,
                    ..
                } => Vec2::new(
                    aim.x
                        .clamp((start + 3) as f32, (end - 9).max(start + 3) as f32),
                    baseline as f32 - 1.5,
                ),
                Block::Figure([x, y, w, h]) => Vec2::new((x + w / 2) as f32, (y + h / 2) as f32),
            };
            // Keep clear of the binding, dog-ears, and outer edges. A
            // foreshortened extreme can force the chin into the chest.
            let inset = 0.14 * width as f32;
            let spot = Vec2::new(
                point
                    .x
                    .clamp(x0 as f32 + inset, (x0 + width) as f32 - inset),
                point.y.clamp(38., 174.),
            );
            let score = point.distance_squared(aim) + 2. * spot.distance_squared(point);
            if score < nearest.0 {
                nearest = (score, spot);
            }
        });
    };
    if spread {
        super::spread::for_each_leaf(&stock, seed, leaf);
    } else {
        leaf(&stock, seed, 0);
    }
    nearest.1 / 256.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_books_prefer_a_marked_leaf_when_only_one_has_been_used() {
        let mut used = 0;
        let mut single = 0;
        let mut blank = 0;
        let mut near = 0;
        for seed in 0..192 {
            let pixels = super::super::spread::pixels(seed);
            let ink = |x: usize, y: usize| {
                let i = (x + y * 256) * 4;
                pixels[i..i + 3].iter().any(|&c| c < 108)
            };
            let leaves = [0, 128].map(|x| (x..x + 128).any(|i| (0..256).any(|j| ink(i, j))));
            let wish = Vec2::new(if seed % 2 == 0 { 0.25 } else { 0.75 }, 0.42);
            let at = reading_point(seed, true, wish);
            assert_eq!(at, reading_point(seed, true, wish));
            if !leaves.contains(&true) {
                blank += 1;
                assert_eq!(wish, at);
                continue;
            }
            used += 1;
            single += usize::from(leaves[0] != leaves[1]);
            let [x, y] = at.to_array().map(|f| (f * 256.) as usize);
            assert!(
                leaves[usize::from(x >= 128)],
                "seed {seed} {leaves:?} {at:?}"
            );
            assert!((17..111).contains(&(x % 128)) && (38..=174).contains(&y));
            near += usize::from((x - 7..=x + 7).any(|i| (y - 7..=y + 7).any(|j| ink(i, j))));
        }
        assert!(
            used > 100 && single > 10 && blank > 16 && near * 5 > used * 4,
            "{used} {single} {blank} {near}"
        );
    }

    #[test]
    fn writing_respects_the_margins_even_on_narrow_leaves() {
        let blank = [243, 244, 245];
        let mut accent_count = [0_usize; 6];
        let mut marked = [0_usize; 6];
        for seed in 0..96 {
            let mut stock = parameters(seed);
            stock.layout = (seed % 6) as u8;
            stock.columns = 2;
            stock.writing = 1.;
            // Unusually close lines, alternating with long strokes and
            // tall figures. Cover the one/two column boundary on a leaf.
            stock.spacing = if seed / 6 % 2 == 0 { 8 } else { 22 };
            let width = [87, 107, 108, 226][seed as usize / 12 % 4];
            let x0 = if width <= 128 { 136 } else { 14 };
            let bounds = [x0, 27, width, 197];
            let pen = Pen::new(&stock, seed, if width <= 128 { 1.5 } else { 0.8 });
            let paint = |p: &PaperProgram| {
                let mut c = Canvas::new(blank);
                c.clipped(bounds, |c| pen.write(c, p, seed, bounds, x0 == 136));
                c.0
            };
            let ink = paint(&stock);
            let mut count = 0;
            let mut accent = 0;
            for (i, texel) in ink.as_chunks::<4>().0.iter().enumerate() {
                if texel[..3] == blank {
                    continue;
                }
                assert!((x0..x0 + width).contains(&(i as i32 % 256)));
                assert!((27..224).contains(&(i as i32 / 256)));
                count += 1;
                accent += usize::from(
                    texel[..3] == pen.highlight
                        || (pen.emphasis != stock.ink && texel[..3] == pen.emphasis),
                );
            }
            assert!(count > 20, "empty notes on seed {seed}");
            marked[stock.layout as usize] += 1;
            accent_count[stock.layout as usize] += usize::from(accent > 0);
            stock.writing = 0.;
            assert_eq!(paint(&stock), Canvas::new(blank).0);
        }
        assert!(marked.into_iter().all(|n| n == 16));
        assert!(accent_count.into_iter().all(|n| n >= 6), "{accent_count:?}");
    }
}
