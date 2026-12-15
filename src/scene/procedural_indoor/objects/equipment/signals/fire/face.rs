//! Wall products fitted to the reserved envelope. +Z faces into the room.
//! Internal relief shares a single pierced skin with the injection-molded case.
use super::*;
use crate::scene::procedural_indoor::objects::electrical::{self, Rect};
use serde::Serialize;

mod alarm;
mod station;

#[derive(Debug, Serialize)]
pub(crate) enum Face {
    Bell {
        radius: f32,
        shoulder: f32,
        hub: f32,
    },
    Case {
        inset: f32,
        shoulder: f32,
        legend: Vec2,
        offset: Vec2,
        equipment: Equipment,
    },
}

#[derive(Debug, Serialize)]
pub(crate) enum Equipment {
    Alarm {
        grille: Option<alarm::Grille>,
        lens: Option<alarm::Lens>,
    },
    Lever {
        opening: f32,
        grip: f32,
        paired_fasteners: bool,
    },
    Panel {
        rim: f32,
        mark: station::Mark,
        guard: Option<station::Guard>,
    },
}

pub(crate) fn sample(o: &IndoorObject, p: &FireProgram) -> Face {
    let r = &mut stream(o.seed, u64::from_le_bytes(*b"alarmfas"));
    let signal = o.kind == ObjectKind::FireAlarm;
    if signal && p.style == 3 {
        return Face::Bell {
            radius: r.random_range(0.405..0.498),
            shoulder: r.random_range(0.42..0.72),
            hub: r.random_range(0.18..0.39),
        };
    }
    let width = r.random_range(0.46..0.71);
    let slack = (0.77 - width) * 0.5;
    Face::Case {
        inset: r.random_range(0.017..0.047),
        shoulder: r.random_range(0.37..0.86),
        legend: Vec2::new(width, r.random_range(0.086..0.134)),
        offset: Vec2::new(r.random_range(-slack..slack), r.random_range(0.329..0.369)),
        equipment: if signal {
            alarm::sample(r, p)
        } else {
            station::sample(r, p)
        },
    }
}

struct Case<'a> {
    label: &'static str,
    finish: String,
    s: Vec3,
    center: Vec2,
    front: f32,
    p: &'a FireProgram,
}

impl Case<'_> {
    fn text(&self, a: &mut Assembly, word: lettering::Legend, size: Vec2, center: Vec3) {
        let ink = if self.p.finish == FINISH_BASE {
            Surface::Paper
        } else {
            Surface::Ink
        };
        word.stamp(a.part(ink, self.label), size, center);
    }

    fn recesses(&self, a: &mut Assembly, holes: &[Rect], depth: f32) {
        let back = self.front - depth;
        // Resolve each material batch once, including for split grilles.
        let skin = a.part(Surface::Plastic, &self.finish);
        for &hole in holes {
            electrical::edge(skin, hole, self.front, hole, back, true);
        }
        let lining = a.part(Surface::Ink, self.label);
        for &hole in holes {
            hole.face(lining, back);
        }
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &FireProgram) {
    let label = o.kind.class_name();
    let finish = format!("{label}#finish{}", p.finish);
    let s = o.size * p.body_fraction;
    let center = Vec2::Y * (o.size.y * 0.5);
    match sample(o, p) {
        Face::Bell {
            radius,
            shoulder,
            hub,
        } => {
            // The bell has a different rear datum in wall::mount_offset.
            let base = center.extend(-0.46 * o.size.z);
            let radius = radius * s.x.min(s.y);
            let tf =
                Transform::from_translation(base).with_rotation(Quat::from_rotation_x(PI * 0.5));
            a.part(Surface::Metal, &finish).lathe(
                &[
                    (0., 0.),
                    (0.74 * radius, 0.),
                    (0.74 * radius, 0.13 * s.z),
                    (radius, 0.16 * s.z),
                    (radius, 0.26 * s.z),
                    (0.92 * radius, shoulder * s.z),
                    (0.68 * radius, 0.79 * s.z),
                    (hub * radius, 0.87 * s.z),
                    (0., 0.87 * s.z),
                ],
                28,
                tf,
            );
            button(
                a.part(Surface::Chrome, label),
                base + Vec3::Z * (0.87 * s.z),
                radius * 0.11,
                s.z * 0.07,
            );
        }
        Face::Case {
            inset,
            shoulder,
            legend,
            offset,
            equipment,
        } => {
            let rear = -o.size.z * 0.5;
            let front = rear
                + s.z
                    * if o.kind == ObjectKind::FireAlarm {
                        0.80
                    } else {
                        0.76
                    };
            let case = Case {
                label,
                finish,
                s,
                center,
                front,
                p,
            };
            let mut holes = Vec::new();
            match equipment {
                Equipment::Alarm { grille, lens } => {
                    alarm::build(a, &case, grille, lens, &mut holes)
                }
                _ => station::build(a, &case, equipment, &mut holes),
            }
            shell(
                a.part(Surface::Plastic, &case.finish),
                &case,
                rear,
                inset,
                shoulder,
                &holes,
            );
            case.text(
                a,
                lettering::Legend::Fire,
                s.xy() * legend,
                (center + s.xy() * offset).extend(front),
            );
        }
    }
}

fn button(g: &mut Geometry, base: Vec3, r: f32, h: f32) {
    let tf = Transform::from_translation(base).with_rotation(Quat::from_rotation_x(PI * 0.5));
    g.lathe(
        &[
            (0., -0.25 * h),
            (r, -0.25 * h),
            (r, h * 0.6),
            (r * 0.68, h),
            (0., h),
        ],
        10,
        tf,
    );
}

// Flat side facets maintain hard creases. Split each end into a rectangle
// and two trapezoids so the face can share the electrical cutout routine.
fn shell(g: &mut Geometry, case: &Case, rear: f32, inset: f32, shoulder: f32, holes: &[Rect]) {
    let half = case.s.xy() * 0.5;
    let cut = case.s.xy() * (case.p.bevel * 0.46);
    let ring = |z, h: Vec2| {
        let lo = case.center - h;
        let hi = case.center + h;
        let x = Vec2::X * cut.x;
        let y = Vec2::Y * cut.y;
        let r = Vec2::new(hi.x, lo.y);
        let l = Vec2::new(lo.x, hi.y);
        [lo + x, r - x, r + y, hi - y, hi - x, l + x, l - y, lo + y].map(|v| v.extend(z))
    };
    let back = ring(rear, half);
    let waist = ring(rear + (case.front - rear) * shoulder, half);
    let front = ring(case.front, half - case.s.xy() * inset);
    for (bottom, top) in [(back, waist), (waist, front)] {
        for i in 0..8 {
            let j = (i + 1) % 8;
            let edge = bottom[j] - bottom[i];
            g.metric_quad([bottom[i], bottom[j], top[j], top[i]], edge.cross(Vec3::Z));
        }
    }
    for (r, n) in [(back, Vec3::NEG_Z), (front, Vec3::Z)] {
        g.metric_quad([r[1], r[2], r[3], r[4]], n);
        g.metric_quad([r[5], r[6], r[7], r[0]], n);
    }
    g.metric_quad([back[0], back[1], back[4], back[5]], Vec3::NEG_Z);
    let skin = Rect {
        lo: front[0].xy(),
        hi: front[4].xy(),
    };
    debug_assert!(holes
        .iter()
        .all(|h| h.lo.cmpgt(skin.lo).all() && h.hi.cmplt(skin.hi).all()));
    electrical::pierced(g, skin, case.front, holes);
}
