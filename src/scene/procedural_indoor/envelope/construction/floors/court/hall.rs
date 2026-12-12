//! Floor paint is cut into the structural floor. Intersecting lines are
//! partitioned into a single visible finish, including at shooting stations.
use super::*;
use crate::scene::procedural_indoor::{layout::stream, program::court::GymUse};
use rand::Rng;

type Ribbon = (Rect, &'static str);

fn badminton(c: VolleyballCourt, ink: &'static str, lines: &mut Vec<Ribbon>) {
    // Outside doubles dimensions 13.40 x 6.10 m, singles width 5.18 m.
    // The centre service lines stop at the short service lines, leaving the forecourt open.
    let mut rect = |x0, z0, x1, z1| {
        lines.push((
            Rect::from_corners(c.world(Vec2::new(x0, z0)), c.world(Vec2::new(x1, z1))),
            ink,
        ))
    };
    for side in [-1., 1.] {
        for x in [3.05, 2.59] {
            rect(side * x, -6.70, side * (x - 0.04), 6.70);
        }
        for z in [6.70, 5.94] {
            rect(-3.05, side * z, 3.05, side * (z - 0.04));
        }
        rect(-3.05, side * 1.98, 3.05, side * 2.02);
        rect(-0.02, side * 1.98, 0.02, side * 6.70);
    }
}

fn shooting_lanes(
    marks: &[FreeThrowMark],
    c: VolleyballCourt,
    lines: &mut Vec<Ribbon>,
    arcs: &mut Vec<practice::Stencil>,
) {
    for &m in marks {
        // Rails and rebound-position ticks belong to a full-width shooting lane.
        if m.line_length_m < 3.5 {
            continue;
        }
        let half = m.line_length_m * 0.5;
        let back = -m.backboard_distance_m + LINE * 0.5;
        for s in [-1., 1.] {
            let mut stripe = |xa, za, xb, zb| {
                lines.push((
                    Rect::from_corners(m.world(xa, za), m.world(xb, zb)),
                    sport::PRACTICE,
                ))
            };
            stripe(s * half, back, s * (half - LINE), -LINE * 0.5);
            for distance in [0.75, 1.65, 2.55] {
                stripe(s * half, -distance, s * (half + 0.12), -distance + LINE);
            }
        }
    }
    let [a, b] = marks else { return };
    if a.forward != -b.forward {
        return;
    }
    let center = a.center.midpoint(b.center);
    let radius = 1.8_f32.min(a.center.distance(b.center) * 0.18);
    let ring = Rect::from_center_size(center, Vec2::splat(2. * radius));
    let half = Vec2::new(c.width, c.length) * 0.5;
    let play = Rect::from_corners(c.world(-half), c.world(half));
    if !play.contains(ring.min)
        || !play.contains(ring.max)
        || marks.iter().any(|m| !m.bounds().intersect(ring).is_empty())
    {
        return;
    }
    arcs.extend(
        [a.forward, b.forward].map(|f| practice::Stencil::half(center, f, radius, true, false)),
    );
    let across = a.forward.perp().abs();
    let half_span = across * (0.5 * play.size().dot(across));
    let mid = center + across * (play.center() - center).dot(across);
    let line = Rect::from_corners(
        mid - half_span - a.forward.abs() * LINE * 0.5,
        mid + half_span + a.forward.abs() * LINE * 0.5,
    );
    lines.push((line, sport::PRACTICE));
}

pub(in super::super) fn top(
    a: &mut Assembly,
    c: VolleyballCourt,
    size: Vec3,
    gym_use: GymUse,
    seed: u64,
    marks: &[FreeThrowMark],
) {
    let mut detail = stream(seed, u64::from_le_bytes(*b"HallLine"));
    let overlay = detail.random_bool(0.39);
    if gym_use == GymUse::Volleyball && !overlay {
        super::top(a, c, size, Some(marks));
        return;
    }
    let mut lines = Vec::new();
    let mut arcs: Vec<_> = marks.iter().copied().map(practice::Stencil::new).collect();
    match gym_use {
        GymUse::BasketballPractice => shooting_lanes(marks, c, &mut lines, &mut arcs),
        GymUse::Volleyball => {
            let w = c.width * 0.5;
            let l = c.length * 0.5;
            let mut primary = |x0, z0, x1, z1| {
                lines.push((
                    Rect::from_corners(c.world(Vec2::new(x0, z0)), c.world(Vec2::new(x1, z1))),
                    sport::LINE,
                ))
            };
            for s in [-1., 1.] {
                primary(s * w, -l, s * (w - LINE), l);
                for z in [l, c.attack_distance] {
                    primary(-w, s * z, w, s * (z - LINE));
                }
            }
            primary(-w, -LINE * 0.5, w, LINE * 0.5);
            badminton(c, sport::PRACTICE, &mut lines);
        }
        GymUse::Multipurpose => badminton(c, sport::LINE, &mut lines),
        GymUse::MatClass if overlay => badminton(c, sport::LINE, &mut lines),
        GymUse::MatClass => (),
    }
    let hall = Rect::from_center_size(Vec2::ZERO, size.xz());
    let mut xs = vec![hall.min.x, hall.max.x];
    for (r, _) in &lines {
        xs.extend([r.min.x, r.max.x]);
    }
    xs.sort_unstable_by(f32::total_cmp);
    xs.dedup();
    // Only split a slab along lines crossing it. Coalesce runs of the same
    // pigment before clipping arcs to keep large bare areas cheap.
    let mut active = Vec::new();
    let mut zs = Vec::new();
    for x in xs.windows(2) {
        let mid = (x[0] + x[1]) * 0.5;
        active.clear();
        active.extend(
            lines
                .iter()
                .filter(|(r, _)| r.min.x <= mid && mid < r.max.x),
        );
        zs.clear();
        zs.extend([hall.min.y, hall.max.y]);
        for (r, _) in &active {
            zs.extend([r.min.y, r.max.y]);
        }
        zs.sort_unstable_by(f32::total_cmp);
        zs.dedup();
        let mut first = zs[0];
        let mut finish = None;
        for (i, z) in zs.windows(2).enumerate() {
            let level = (z[0] + z[1]) * 0.5;
            let ink = active
                .iter()
                .find(|(r, _)| r.min.y <= level && level < r.max.y)
                .map(|(_, label)| *label);
            let mut emit = |start, end, label| {
                let cell = Rect::from_corners(Vec2::new(x[0], start), Vec2::new(x[1], end));
                if let Some(label) = label {
                    horizontal_quad(a.part(Surface::Paint, label), cell, 0.);
                } else {
                    practice::timber(a, cell, &arcs);
                }
            };
            if i > 0 && finish != ink {
                emit(first, z[0], finish);
                first = z[0];
            }
            finish = ink;
            if i + 2 == zs.len() {
                emit(first, z[1], finish);
            }
        }
    }
    if !lines.is_empty() || !arcs.is_empty() {
        seams::join(a);
    }
}
