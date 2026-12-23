use super::*;
use rand_chacha::ChaCha8Rng;

type Rgb = [u8; 3];
const MONTHS: [&str; 12] = [
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
];
const DAYS: [&str; 7] = ["SU", "MO", "TU", "WE", "TH", "FR", "SA"];

#[derive(Clone, Copy, Debug)]
pub(super) struct Month {
    pub(super) year: i32,
    /// One-based Gregorian month.
    pub(super) number: usize,
}

impl Month {
    pub(super) fn for_room(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"DeskDate"));
        Self {
            year: r.random_range(2018..=2041),
            number: r.random_range(1..=12),
        }
    }
    pub(super) fn days(self) -> i32 {
        match self.number {
            4 | 6 | 9 | 11 => 30,
            2 => {
                28 + i32::from(self.year % 4 == 0 && (self.year % 100 != 0 || self.year % 400 == 0))
            }
            _ => 31,
        }
    }
    /// Gregorian weekday of the first, zero at Sunday or Monday according to the print house.
    pub(super) fn first_column(self, monday: bool) -> i32 {
        let y = self.year - i32::from(self.number < 3);
        let offset = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4][self.number - 1];
        (y + y / 4 - y / 100 + y / 400 + offset + 1 - i32::from(monday)).rem_euclid(7)
    }
    pub(super) fn date(self, r: &mut ChaCha8Rng) -> String {
        let day = r.random_range(1..=self.days());
        let weekday = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"]
            [((self.first_column(false) + day - 1) % 7) as usize];
        let month = &MONTHS[self.number - 1][..3];
        format!("{weekday} {day} {month}")
    }
}

struct Page<'a> {
    c: &'a mut Canvas,
    origin: Vec2,
    aspect: f32,
    /// First printable row, below the upper margin occupied by the tack.
    ink_top: i32,
    paper: Rgb,
    ink: Rgb,
    accent: Rgb,
}
fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|i| (f32::from(a[i]) * (1. - t) + f32::from(b[i]) * t).round() as u8)
}
impl Page<'_> {
    fn text(&mut self, text: &str, x: f32, y: f32, width: f32, height: f32, color: Rgb) {
        lettering::Type::on_sheet(
            text,
            width,
            height,
            self.aspect,
            if height >= 19. { 2 } else { 1 },
        )
        .draw(self.c, text, self.origin + Vec2::new(x, y), false, color);
    }
    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgb) {
        self.c.rect(
            self.origin.x as i32 + x,
            self.origin.y as i32 + y,
            w,
            h,
            color,
        );
    }
    fn hand(&mut self, text: &str, x: i32, y: i32, width: i32, height: f32, r: &mut ChaCha8Rng) {
        let ty = lettering::Type::on_sheet(text, width as f32, height, self.aspect, 1);
        ty.handwritten(
            self.c,
            text,
            self.origin + Vec2::new(x as f32, y as f32),
            self.ink,
            r,
        );
    }
    fn task(&mut self, todo: tasks::Task, margin: i32, r: &mut ChaCha8Rng) {
        // Allow for a wandering baseline on a handwritten slip.
        let y = r.random_range(15..26_i32).max(self.ink_top + 6);
        let width = 120 - 2 * margin;
        self.hand(todo.action.0, margin, y, width, 14., r);
        self.hand(todo.action.1, margin, y + 23, width, 18., r);
        let x = if r.random_bool(0.65) {
            margin
        } else {
            103 - margin
        };
        let top = r.random_range(79..88_i32).max(y + 51);
        let origin = self.origin + Vec2::new(x as f32, top as f32);
        for (dx, dy, w, h) in [(0, 0, 16, 1), (0, 15, 16, 1), (0, 0, 1, 16), (15, 0, 1, 16)] {
            self.rect(x + dx, top + dy, w, h, self.ink);
        }
        if todo.done {
            let middle = origin + Vec2::new(7., 13.);
            for end in [Vec2::new(2., 6.), Vec2::new(20., -4.)] {
                self.c
                    .ink_stroke(middle.to_array(), (origin + end).to_array(), 2, self.accent);
            }
        }
    }

    fn month(&mut self, month: Month, margin: i32, r: &mut ChaCha8Rng) {
        let monday = r.random_bool(0.57);
        let w = (120 - 2 * margin) / 7;
        let x0 = (120 - 7 * w) / 2;
        let headline = self.ink_top.max(9) as f32;
        self.text(
            MONTHS[month.number - 1],
            x0 as f32,
            headline,
            (82 - x0) as f32,
            14_f32.min(26. - headline),
            self.ink,
        );
        self.text(
            &month.year.to_string(),
            89.,
            headline.max(13.),
            23.,
            8.,
            self.accent,
        );
        let first = month.first_column(monday);
        let rows = (first + month.days() + 6) / 7;
        let pitch = 74 / rows;
        let muted = mix(self.paper, self.ink, 0.21);
        let marked = r.random_range(1..=month.days());
        for col in 0..7 {
            self.text(
                DAYS[(col as usize + usize::from(monday)) % 7],
                (x0 + col * w + 1) as f32,
                28.,
                (w - 2) as f32,
                6.,
                self.accent,
            );
        }
        for row in 0..=rows {
            self.rect(x0, 39 + row * pitch, 7 * w, 1, muted);
        }
        for day in 1..=month.days() {
            let index = first + day - 1;
            let x = x0 + index % 7 * w;
            let y = 40 + index / 7 * pitch;
            if day == marked {
                self.rect(x, y, w - 1, pitch - 1, mix(self.paper, self.accent, 0.31));
            }
            self.text(
                &day.to_string(),
                (x + 1) as f32,
                (y + 1) as f32,
                (w - 3) as f32,
                6.5,
                self.ink,
            );
        }
    }
    fn rota(&mut self, subject: &str, margin: i32, r: &mut ChaCha8Rng) {
        let width = 120 - 2 * margin;
        let title = self.ink_top.max(8) as f32;
        let detail = 24_f32.max(title + 12.);
        self.text(
            ["DUTY ROTA", "THIS WEEK", "SIGN UP"][r.random_range(0..3)],
            margin as f32,
            title,
            width as f32,
            13_f32.min(detail - title - 2.),
            self.ink,
        );
        self.text(
            subject,
            margin as f32,
            detail,
            width as f32,
            6.,
            self.accent,
        );
        let start = r.random_range(7..12);
        for day in 0..5 {
            let y = 35 + day * 15;
            if day % 2 == 0 {
                self.rect(margin, y, width, 14, mix(self.paper, self.accent, 0.17));
            }
            self.text(
                DAYS[day as usize + 1],
                (margin + 2) as f32,
                (y + 3) as f32,
                17.,
                7.,
                self.ink,
            );
            if r.random_bool(0.82) {
                let hour = start + r.random_range(0..7);
                self.text(
                    &format!("{hour:02}{}", if r.random_bool(0.5) { "30" } else { "00" }),
                    (margin + 23) as f32,
                    (y + 3) as f32,
                    26.,
                    7.,
                    self.ink,
                );
                self.text(
                    [
                        "FRONT DESK",
                        "STUDIO",
                        "TEAM A",
                        "TEAM B",
                        "ROOM 2",
                        "OFFICE",
                    ][r.random_range(0..6)],
                    (margin + 54) as f32,
                    (y + 3) as f32,
                    (width - 55) as f32,
                    7.,
                    self.accent,
                );
            }
        }
    }
    fn poster(&mut self, heading: &str, sub: &str, margin: i32, r: &mut ChaCha8Rng) {
        let w = 120 - 2 * margin;
        let y = if r.random_bool(0.52) { 8 } else { 43 };
        let h = r.random_range(40..54);
        let edge = if r.random_bool(0.44) { 0 } else { margin };
        let pw = 120 - edge * 2;
        self.rect(edge, y, pw, h, mix(self.paper, self.accent, 0.36));
        let origin = self.origin + Vec2::new(edge as f32, y as f32);
        match r.random_range(0..3) {
            0 => {
                let orb =
                    origin + Vec2::new(pw as f32 * r.random_range(0.25..0.77), h as f32 * 0.28);
                self.c.ellipse(
                    orb.to_array(),
                    [h as f32 * 0.13 / self.aspect, h as f32 * 0.13],
                    self.paper,
                );
                for band in 0..2 {
                    let mut silhouette = [[0.; 2]; 8];
                    for (i, p) in silhouette[..6].iter_mut().enumerate() {
                        *p = (origin
                            + Vec2::new(
                                pw as f32 * i as f32 / 5.,
                                h as f32
                                    * r.random_range(if band == 0 {
                                        0.25..0.72
                                    } else {
                                        0.64..0.95
                                    }),
                            ))
                        .to_array();
                    }
                    silhouette[6] = (origin + Vec2::new(pw as f32, h as f32)).to_array();
                    silhouette[7] = (origin + Vec2::Y * h as f32).to_array();
                    self.c
                        .polygon(&silhouette, if band == 0 { self.accent } else { self.ink });
                }
            }
            1 => {
                // A block-printed streetscape. Windows belong to their own facade.
                let bays = r.random_range(3..=6);
                for i in 0..bays {
                    let left = edge + pw * i / bays;
                    let width = edge + pw * (i + 1) / bays - left;
                    let rise = r.random_range(h / 3..h - 4);
                    let top = y + h - rise;
                    let wall = if i % 2 == 0 { self.ink } else { self.accent };
                    self.rect(left, top, width, rise, wall);
                    let floors = rise / 9;
                    for floor in 0..floors {
                        for j in 0..2 {
                            self.rect(
                                left + width * (1 + 2 * j) / 5,
                                top + 3 + floor * 8,
                                (width / 7).max(2),
                                3,
                                self.paper,
                            );
                        }
                    }
                }
            }
            _ => {
                // Screen-printed forms share a restricted palette; their crops vary.
                let colors = [self.ink, self.paper, self.accent];
                self.c
                    .clipped([origin.x as i32, origin.y as i32, pw, h], |c| {
                        for i in 0..r.random_range(4..8) {
                            let center = origin
                                + Vec2::new(
                                    pw as f32 * r.random_range(0.0..1.0),
                                    h as f32 * r.random_range(0.0..1.0),
                                );
                            let radius = h as f32 * r.random_range(0.15..0.52);
                            c.ellipse(
                                center.to_array(),
                                [radius / self.aspect, radius],
                                colors[i % 3],
                            );
                        }
                    });
            }
        }
        let ty = if y == 8 {
            y + h + 5
        } else {
            self.ink_top.max(7)
        };
        self.text(heading, margin as f32, ty as f32, w as f32, 17., self.ink);
        self.text(
            sub,
            margin as f32,
            (ty + 20) as f32,
            w as f32,
            7.,
            self.accent,
        );
        self.text(
            ["DOORS OPEN AT SIX", "DROP IN", "ALL WELCOME", "FREE ENTRY"][r.random_range(0..4)],
            margin as f32,
            105.,
            w as f32,
            7.,
            self.ink,
        );
    }
}

pub(super) fn draw(
    c: &mut Canvas,
    tile: usize,
    note: &Pinup,
    edition: Edition,
    layout: IndoorLayout,
    seed: u64,
    month: Month,
) {
    let mut r = stream(note.seed ^ seed, u64::from_le_bytes(*b"NoticeAd"));
    let kind = edition.kind;
    let (heading, sub) = edition
        .topic
        .unwrap_or_else(|| copy::legacy_topic(layout, &mut r));
    let dye = [
        [249, 227, 145],
        [187, 219, 206],
        [230, 198, 207],
        [199, 216, 231],
        [236, 208, 172],
        [224, 223, 179],
    ][edition
        .task
        .map_or_else(|| r.random_range(0..6), |t| t.color)];
    let paper = mix(
        [247, 245, 239],
        dye,
        r.random_range(if kind == Posting::Reminder {
            0.32..0.98
        } else {
            0.03..0.48
        }),
    );
    let ink = [[43, 53, 58], [47, 58, 76], [55, 53, 51], [46, 65, 59]][r.random_range(0..4)];
    let accent = mix(
        [
            [163, 66, 45],
            [47, 112, 121],
            [111, 82, 134],
            [89, 112, 68],
            [148, 95, 32],
            [65, 90, 145],
        ][r.random_range(0..6)],
        ink,
        r.random_range(0.01..0.28),
    );
    let [x, y] = tile_origin(tile);
    c.rect(x, y, TILE, TILE, paper); // Paper-coloured gutters protect the edges during minification.
    let margin = r.random_range(6..15);
    c.clipped(
        [x + GUTTER, y + GUTTER, TILE - 2 * GUTTER, TILE - 2 * GUTTER],
        |c| {
            let mut p = Page {
                c,
                origin: Vec2::new((x + GUTTER) as f32, (y + GUTTER) as f32),
                aspect: note.size.x / note.size.y,
                ink_top: edition.ink_top,
                paper,
                ink,
                accent,
            };
            match kind {
                Posting::Reminder => {
                    if let Some(task) = edition.task {
                        p.task(task, margin, &mut r);
                        return;
                    }
                    let (line, detail) = copy::reminder(layout, month, &mut r);
                    let y = r.random_range(18..42_i32).max(p.ink_top + 6);
                    let inset = r.random_range(0..7);
                    let gap = r.random_range(21..31);
                    p.hand(line, margin, y, 120 - 2 * margin, 13., &mut r);
                    p.hand(
                        &detail,
                        margin + inset,
                        y + gap,
                        120 - 2 * margin - inset,
                        15.,
                        &mut r,
                    );
                    if r.random_bool(0.56) {
                        let a = p.origin + Vec2::new((margin + 2) as f32, (y + gap + 20) as f32);
                        p.c.ink_stroke(
                            a.to_array(),
                            (a + Vec2::new(r.random_range(26.0..67.), r.random_range(-3.0..2.)))
                                .to_array(),
                            1,
                            p.ink,
                        );
                    }
                }
                Posting::Announcement => {
                    let x = margin as f32;
                    let width = (120 - 2 * margin) as f32;
                    // Keep the footer in place on very short landscape slips.
                    let shift = (p.ink_top - 20).max(0) as f32;
                    let line = |y: f32| y + shift * (101. - y) / 81.;
                    p.rect(margin, 11 + shift as i32, 120 - 2 * margin, 3, accent);
                    p.text(heading, x, line(20.), width, 14., ink);
                    p.text(sub, x, line(43.), width, 9., accent);
                    let where_at = [
                        "AT RECEPTION",
                        "MEETING ROOM",
                        "ON THE TERRACE",
                        "IN THE LOBBY",
                    ][r.random_range(0..4)];
                    p.text(where_at, x, line(64.), width, 7., ink);
                    let when = format!("{}  {}", month.date(&mut r), copy::hour(&mut r));
                    p.text(&when, x, line(78.), width, 7., ink);
                    p.text(
                        ["RSVP PLEASE", "ALL WELCOME", "SIGN UP HERE", "ASK AT DESK"]
                            [r.random_range(0..4)],
                        x,
                        101.,
                        width,
                        8.,
                        accent,
                    );
                }
                Posting::EventPoster => p.poster(heading, sub, margin, &mut r),
                Posting::WeeklyRota => p.rota(sub, margin, &mut r),
                Posting::MonthPlanner => p.month(month, margin, &mut r),
            }
        },
    );
}
