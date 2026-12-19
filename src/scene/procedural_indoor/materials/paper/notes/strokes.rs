//! Letter forms and diagrams at printed size. The body text suggests a
//! hand and line weight. Only the heading and diagram keys spell out labels.
use super::*;
impl Pen {
    pub(super) fn title(
        &self,
        c: &mut Canvas,
        [left, top, w, _]: Region,
        pitch: i32,
        right: bool,
        r: &mut impl Rng,
    ) {
        let heading = format!("{} {}", self.label, self.number + u8::from(right));
        let cap = (pitch as f32 * 0.71).clamp(6., 12.);
        let ty = Type::on_sheet(&heading, w as f32 * 0.76, cap, self.texel_aspect, 1);
        let length = ty.line_width(&heading);
        let offset = if r.random_bool(0.20) {
            (w as f32 - length) * 0.5
        } else {
            r.random_range(0.0..0.06) * w as f32
        };
        let origin = Vec2::new(left as f32 + offset + 1., (top + pitch - 1) as f32 - cap);
        if self.ordered || r.random_bool(0.36) {
            ty.draw(c, &heading, origin, false, self.emphasis);
        } else {
            ty.handwritten(c, &heading, origin, self.emphasis, r);
        }
        if r.random_bool(0.59) {
            let x = origin.x;
            let y = origin.y + cap + 2.;
            c.ink_stroke(
                [x, y],
                [x + length, y + r.random_range(-2.0..2.)],
                1,
                self.emphasis,
            );
        }
    }
    /// Imitate connected lower case at the scale of a few pixels.
    /// A hand retains its slant, letter width and nib but the baseline,
    /// ascenders, spacing and pen pressure vary across a line.
    pub(super) fn line(
        &self,
        c: &mut Canvas,
        x: i32,
        end: i32,
        y: i32,
        emphasis: bool,
        r: &mut impl Rng,
    ) {
        let mut pen = x as f32;
        let h = self.height;
        let ascent = if emphasis { 1.12 } else { 1. };
        let rise = h * ascent;
        let drift = if self.ordered {
            0.
        } else {
            r.random_range(-0.014..0.008)
        };
        let spacing = h * self.advance;
        let mut color = if emphasis { self.emphasis } else { self.body };
        if !emphasis && r.random_bool(0.35) {
            color = mix(color, [243; 3], r.random_range(0.10..0.26));
        }
        let len = end - x;
        if len > 18 && r.random_bool(if emphasis { 0.26 } else { 0.068 }) {
            let start = x + r.random_range(0..len / 2);
            let width = r.random_range((len / 4)..=(end - start));
            c.rect(
                start,
                y - rise as i32,
                width,
                rise as i32 + 2,
                self.highlight,
            );
        }
        // X-height can be as small as two texels. Keep the nib one
        // pixel across and let the existing print mips integrate the
        // coverage. Use a dot, loop, ascender or descending tail.
        let mut word = 0;
        while pen + spacing < end as f32 {
            let letters = r.random_range(2..=8);
            let base = y as f32
                + (drift * (pen - x as f32) + r.random_range(-0.43..0.43))
                    .round()
                    .clamp(-0.32 * h, 0.13 * h);
            let shade = if word == 0 || r.random_bool(0.25) {
                color
            } else {
                mix(color, [245; 3], r.random_range(0.1..0.37))
            };
            for _ in 0..letters {
                let w = (spacing * r.random_range(0.71..1.29)).max(2.);
                if pen + w > end as f32 {
                    break;
                }
                let cap = rise * r.random_range(0.38..0.72);
                let a = [pen, base];
                let b = [pen + w * 0.24 + cap * self.slant, base - cap];
                let far = pen + w;
                let e = [far - 0.47, base];
                let kind = r.random_range(0..14);
                let mut stroke = |p, q| c.line(p, q, 1, shade);
                match kind {
                    0..=1 => {
                        let top = [pen + 0.36 * w + rise * self.slant, base - rise];
                        stroke(top, [pen + 0.35 * w, base]);
                        stroke([pen + 0.35 * w, base], [e[0], base - 0.6]);
                    }
                    2 | 3 => {
                        stroke(b, a);
                        stroke(a, [e[0] + self.slant * cap, base - cap * 0.43]);
                        if kind == 2 {
                            c.rect(b[0].round() as i32, b[1].round() as i32 - 2, 1, 1, shade);
                        }
                    }
                    4..=6 => {
                        let peak = [pen + 0.74 * w + cap * self.slant, b[1]];
                        stroke(a, peak);
                        stroke(peak, e);
                        if kind == 4 {
                            stroke(b, a);
                        }
                    }
                    7 | 8 => {
                        let top = [e[0] + cap * self.slant, b[1]];
                        stroke(b, e);
                        stroke(e, top);
                        stroke(top, [pen, base + 0.31 * rise]);
                    }
                    _ => {
                        let peak = [b[0] + 0.4 * w, b[1]];
                        stroke(a, b);
                        stroke(b, peak);
                        stroke(peak, e);
                        if kind == 10 {
                            stroke(a, e);
                        }
                    }
                }
                pen = far + if self.ordered { 1.25 } else { 0. };
            }
            pen += spacing * r.random_range(1.04..2.33);
            word += 1;
        }
        if len > 12 && emphasis && r.random_bool(0.30) {
            c.ink_stroke(
                [x as f32, y as f32 + 1.4],
                [end as f32, y as f32 + 0.8],
                1,
                self.emphasis,
            );
        }
    }
}

pub(super) fn sketch(c: &mut Canvas, [x, y, w, h]: Region, pen: &Pen, r: &mut impl Rng) {
    let a = x as f32;
    let b = y as f32;
    let width = w as f32;
    let height = h as f32;
    let at = |u: f32, v: f32| [a + u * width, b + v * height];
    let num = r.random_range(4..=8);
    match r.random_range(0..4) {
        0 | 1 => {
            c.ink_stroke(at(0.07, 0.), at(0.07, 0.92), 1, pen.body);
            c.ink_stroke(at(0.07, 0.92), at(0.98, 0.92), 1, pen.body);
            let bars = r.random_bool(0.43);
            let mut last = at(0.08, 0.65);
            for i in 0..num {
                let x = 0.11 + 0.85 * (i as f32 + 0.44) / num as f32;
                let y = r.random_range(0.06..0.79);
                let [u, v] = at(x, y);
                if bars {
                    let color = if i + 1 == num { pen.emphasis } else { pen.body };
                    let bar = (0.61 * width / num as f32).round() as i32;
                    let bottom = at(x, 0.92)[1] as i32;
                    c.rect(
                        u as i32 - bar / 2,
                        v as i32,
                        bar,
                        bottom - v as i32,
                        mix(color, [233; 3], 0.48),
                    );
                    c.rect(u as i32 - bar / 2, v as i32, bar, 1, color);
                } else {
                    c.ink_stroke(last, [u, v], 1, pen.emphasis);
                    c.rect(u as i32 - 1, v as i32 - 1, 2, 2, pen.body);
                    last = [u, v];
                }
            }
        }
        2 => {
            let flow = if width > 70. && width * pen.texel_aspect > height * 1.7 {
                3
            } else {
                2
            };
            let symbols = [
                ["A", "B", "C"],
                ["X", "Y", "Z"],
                ["P", "Q", "R"],
                ["L", "M", "N"],
            ][r.random_range(0..4)];
            let radius = r.random_range(0.22..0.35);
            let lift = r.random_range(0.39..0.60);
            let aspect = r.random_range(0.59..0.98);
            for (i, &symbol) in symbols.iter().take(flow).enumerate() {
                let x = (i as f32 + 0.5) / flow as f32;
                let u = radius / flow as f32;
                let cy = at(x, lift);
                let half = (height * 0.33)
                    .min(width * u * pen.texel_aspect * aspect)
                    .max(4.);
                let mut prev = [cy[0] + width * u, cy[1]];
                for step in 1..=24 {
                    let (s, cx) = (step as f32 * std::f32::consts::TAU / 24.).sin_cos();
                    let point = [cy[0] + width * u * cx, cy[1] + half * s];
                    c.ink_stroke(prev, point, 1, pen.body);
                    prev = point;
                }
                if i != 0 {
                    let tip = at(x - u, lift);
                    c.ink_stroke(at(x - 1. / flow as f32 + u, lift), tip, 1, pen.emphasis);
                    for dy in [-2., 2.] {
                        c.ink_stroke([tip[0] - 3., tip[1] + dy], tip, 1, pen.emphasis);
                    }
                }
                c.text(
                    symbol,
                    cy[0].round() as i32 - 1,
                    cy[1].round() as i32 - 2,
                    1,
                    pen.body,
                );
            }
        }
        _ => {
            let apex = at(r.random_range(0.21..0.72), 0.08);
            let foot = [apex[0], at(0., 0.87)[1]];
            let start = at(0.03, 0.87);
            let finish = at(0.96, 0.87);
            c.ink_stroke(start, finish, 1, pen.body);
            c.ink_stroke(start, apex, 1, pen.body);
            c.ink_stroke(apex, finish, 1, pen.body);
            c.ink_stroke(apex, foot, 1, pen.emphasis);
            c.rect(foot[0] as i32, foot[1] as i32 - 4, 4, 1, pen.emphasis);
            c.rect(foot[0] as i32 + 4, foot[1] as i32 - 4, 1, 4, pen.emphasis);
        }
    }
}
