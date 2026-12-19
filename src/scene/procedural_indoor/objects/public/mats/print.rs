//! Marks belong to the contact surface itself. Split the cap between
//! two finishes, keeping the foam, hinge gaps and metric UVs intact.
use super::*;
use crate::scene::procedural_indoor::materials::mat_stock::ink::Ink;
mod panel;
use panel::Panel;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
enum Motif {
    Ends {
        pitch: f32,
        depth: f32,
        repeat: bool,
    },
    Axis {
        span: f32,
        stripe: f32,
        heel: bool,
    },
    Current {
        phase: f32,
        cycles: f32,
        ribbon: f32,
    },
    Tracks {
        offset: f32,
        gauge: f32,
        pair: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct Print {
    pub(crate) ink: Ink,
    motif: Motif,
    reverse: bool,
    paired_ends: bool,
    margin: f32,
}

impl Print {
    pub(crate) const VERSION: u32 = 516;

    pub(crate) fn for_mat(o: &IndoorObject, version: u32) -> Option<Self> {
        if version < Self::VERSION {
            return None;
        }
        // A studio can own several of one design. A visitor can bring
        // a plain mat to a patterned class and vice versa.
        let mut personal = stream(o.seed, u64::from_le_bytes(*b"MatOwner"));
        let lot = o.finish_seed.unwrap_or(o.seed);
        let own = stream(lot, u64::from_le_bytes(*b"OwnPrint")).random_range(0.28..0.89);
        let seed = if personal.random_bool(own) {
            o.seed
        } else {
            lot
        };
        let mut r = stream(seed, u64::from_le_bytes(*b"MatInlay"));
        let motif = match r.random_range(0..100) {
            0..=42 => return None,
            43..=57 => Motif::Ends {
                pitch: if r.random_bool(0.35) {
                    0.
                } else {
                    r.random_range(-0.22..0.22)
                },
                depth: r.random_range(0.05..0.24),
                repeat: r.random_bool(0.64),
            },
            58..=75 => Motif::Axis {
                span: r.random_range(0.18..0.48),
                stripe: r.random_range(0.021..0.058),
                heel: r.random_bool(0.78),
            },
            76..=87 => Motif::Current {
                phase: r.random_range(0.0..TAU),
                cycles: r.random_range(0.46..1.28),
                ribbon: r.random_range(0.12..0.31),
            },
            _ => Motif::Tracks {
                offset: r.random_range(-0.31..0.31),
                gauge: r.random_range(0.05..0.23),
                pair: r.random_bool(0.72),
            },
        };
        Some(Self {
            motif,
            ink: match r.random_range(0..10) {
                0..=4 => Ink::Chalk,
                5..=7 => Ink::Slate,
                _ => Ink::Pigment,
            },
            reverse: r.random(),
            paired_ends: r.random_bool(0.63),
            margin: r.random_range(0.018..0.094),
        })
    }

    pub(super) fn includes(self, i: usize, n: usize) -> bool {
        match self.motif {
            Motif::Axis { .. } => i == n / 2 || i == (n - 1) / 2,
            Motif::Ends { .. } => {
                (i == 0 && (!self.reverse || self.paired_ends))
                    || (i + 1 == n && (self.reverse || self.paired_ends))
            }
            _ => true,
        }
    }

    pub(super) fn cut(
        self,
        a: &mut Assembly,
        mat: PracticeMat,
        outline: [Vec2; 16],
        i: usize,
        y: f32,
        z: f32,
    ) {
        let mut panel = Panel::new(outline, self.margin, y, z);
        self.draw(&mut panel, i, mat.panels);
        let (base, label) = mat.facing.key();
        panel.emit(a.part(base, label), false);
        let slot = self.ink.slot(mat.facing);
        panel.emit(
            a.part(base, &format!("floormat#finish{slot}#uv_local")),
            true,
        );
    }

    // Rows run across the sheet. Each mask selects lanes in the band
    // ending at this row. Adjacent bands share every point of their cut.
    fn draw(self, p: &mut Panel, i: usize, count: usize) {
        match self.motif {
            Motif::Ends {
                pitch,
                depth,
                repeat,
            } => {
                let x = [-1., -0.62, -0.08, 0.08, 0.62, 1.];
                let level = |v: f32| x.map(|u| Vec2::new(u, v));
                let angle = |v: f32, side: f32| {
                    x.map(|u: f32| {
                        let skew = if self.paired_ends {
                            u.abs()
                        } else {
                            0.5 + 0.5 * u
                        };
                        Vec2::new(u, side * (v + pitch.max(0.) - skew * pitch))
                    })
                };
                let far = -0.93 + depth;
                p.row(level(-1.), 0);
                if i == 0 && (self.paired_ends || !self.reverse) {
                    p.row(angle(-0.93, 1.), 0);
                    p.row(angle(far, 1.), 0b11111);
                    if repeat {
                        p.row(angle(far + 0.092, 1.), 0);
                        p.row(angle(far + 0.16, 1.), 0b11111);
                    }
                }
                if i + 1 == count && (self.paired_ends || self.reverse) {
                    if repeat {
                        p.row(angle(far + 0.16, -1.), 0);
                        p.row(angle(far + 0.092, -1.), 0b11111);
                    }
                    p.row(angle(far, -1.), 0);
                    p.row(angle(-0.93, -1.), 0b11111);
                }
                p.row(level(1.), 0);
            }
            Motif::Axis { span, stripe, heel } => {
                // A centre keyline with a faceted lozenge and two hand
                // stations. The end marks need not be symmetrical.
                let mut bar = |z, c: f32, mask| p.horizontal(z, [-0.83, -c, c, 0.83], mask);
                let flip = self.reverse ^ (i % 2 == 1);
                let mid = if flip { 0.086 } else { -0.086 };
                for (v, h, m) in [
                    (-1., stripe, 0),
                    (-0.79, stripe, 0b00100),
                    (-0.735, stripe, if heel || flip { 0b01110 } else { 0b00100 }),
                    (mid - 0.22, stripe, 0b00100),
                    (mid, span, 0b00100),
                    (mid + 0.22, stripe, 0b00100),
                    (0.735, stripe, 0b00100),
                    (0.79, stripe, if heel || !flip { 0b01110 } else { 0b00100 }),
                    (1., stripe, 0b00100),
                ] {
                    bar(v, h, m);
                }
            }
            Motif::Current {
                phase,
                cycles,
                ribbon,
            } => {
                // One sweep along the whole mat. Folded panels meet at
                // the same lateral phase, with no repeat at each hinge.
                let steps = ((cycles * 17.).ceil() as usize).max(12).div_ceil(count);
                for j in 0..=steps {
                    let t = j as f32 / steps as f32;
                    let u = (i as f32 + t) / count as f32;
                    let x =
                        (phase + TAU * cycles * u).sin() * if self.reverse { -0.44 } else { 0.44 };
                    let start = x - ribbon;
                    p.horizontal(
                        2. * t - 1.,
                        [start - 0.126, start - 0.077, start, x + ribbon],
                        0b01010,
                    );
                }
            }
            Motif::Tracks {
                offset,
                gauge,
                pair,
            } => {
                let side = if self.reverse { -1. } else { 1. };
                for v in [-1., 1.] {
                    let x = side * offset;
                    p.horizontal(
                        v,
                        [x - 0.57, x - 0.57 + gauge, x + 0.57 - gauge, x + 0.57],
                        if pair {
                            0b01010
                        } else if self.reverse {
                            0b01000
                        } else {
                            0b00010
                        },
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
