//! End panels are prominent when a day pack or satchel goes into a narrow
//! compartment end first. Shape the same sewn skin used in the front view.
use super::*;
use shell::{N, ROWS};

pub(crate) const END_VERSION: u32 = 501;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    Plain,
    Pleat,
    Gusset,
    Sleeve,
    Reinforced,
}

pub(crate) struct EndCut {
    pub ends: [End; 2],
    pub boot: bool,
    span: usize,
    depth: f32,
    slope: f32,
}

impl EndCut {
    pub(crate) fn sample(o: &IndoorObject, p: &BagProgram, version: u32) -> Self {
        use End::*;
        if version < END_VERSION {
            return Self {
                ends: [Plain; 2],
                boot: false,
                span: 0,
                depth: 0.,
                slope: 0.,
            };
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"SideFold"));
        // A slim document case has an expanding side wall. Deep elastic
        // sleeves are more typical of soft travel bags and hiking packs.
        let main = match (p.style, r.random_range(0..100)) {
            (_, 0..16) => Plain,
            (Backpack, 16..78) | (Duffel, 16..49) | (Satchel, 16..27) => Sleeve,
            (Backpack, _) | (Duffel, 49..75) => Reinforced,
            (Tote | Satchel, 16..70) | (Briefcase, 16..52) => Pleat,
            (Briefcase | Satchel, 80..100) => Reinforced,
            _ => Gusset,
        };
        let mut ends = [main; 2];
        if main == Sleeve && r.random_bool(0.53) {
            ends[r.random_range(0..2)] = if r.random_bool(0.52) {
                Plain
            } else {
                Reinforced
            };
        }
        Self {
            ends,
            boot: r.random_bool(match p.style {
                Backpack | Duffel => 0.47,
                _ => 0.18,
            }),
            span: r.random_range(2..=3),
            depth: r.random_range(0.48..0.98),
            slope: r.random_range(-0.22..0.22),
        }
    }

    /// Bit i assigns the whole strip from station i to i+1 to the binding.
    /// Rotating the mask wraps a single gusset around the UV seam at +X.
    pub(super) fn sew(
        &self,
        cut: &Cut,
        points: &mut [[Vec3; N]; ROWS],
        trim: &mut [u32; ROWS - 1],
    ) {
        if self.boot {
            trim[0] = u32::MAX;
        }
        for (end, mid) in self.ends.into_iter().zip([0, N / 2]) {
            if end == End::Plain {
                continue;
            }
            let side = if mid == 0 { 1. } else { -1. };
            let span = self.span;
            let mask = ((1u32 << (span * 2)) - 1).rotate_left((mid + N - span) as u32);
            let rows = match end {
                End::Sleeve => 1..4,
                End::Pleat => 1..6,
                End::Gusset => 0..5,
                End::Reinforced => 0..2,
                End::Plain => unreachable!(),
            };
            for row in &mut trim[rows] {
                *row |= mask;
            }
            // Keep the base plane, the handle anchors and the back straps
            // fixed. The front insert starts at least three stations away.
            let room = cut.side_limit_m - cut.half_m.x;
            let fold = (cut.half_m.y * 0.32).min(0.021) * self.depth;
            let bulge = room.min(0.026) * self.depth;
            for column in 1..span * 2 {
                let k = (mid + N + column - span) % N;
                let t = column as f32 / span as f32 - 1.;
                let weight = 1. - t * t;
                match end {
                    End::Pleat => {
                        // The web folds inward along a central crease as
                        // the opening narrows. The folds die out at the foot.
                        if k == mid {
                            for (row, scale) in (2..=5).zip([0.24, 0.56, 1., 0.82]) {
                                points[row][k].x -= side * fold * scale;
                            }
                        }
                    }
                    End::Sleeve => {
                        // A full pocket draws in below a sloping elastic lip.
                        let pitch = points[5][k].y - points[4][k].y;
                        points[4][k].y += pitch * (self.slope * side * t - 0.30 * weight);
                        for (row, lift) in (2..=4).zip([0.67, 1., 0.31]) {
                            points[row][k].x += side * lift * bulge * weight;
                        }
                        points[5][k].x -= side * weight * fold * 0.38;
                    }
                    End::Gusset => {
                        for (row, lift) in (2..=4).zip([0.52, 0.92, 0.51]) {
                            points[row][k].x += side * lift * weight * bulge * 0.58;
                        }
                    }
                    End::Reinforced => {
                        let toe = points[3][k].y - points[2][k].y;
                        points[2][k].y += toe * (0.26 * weight + self.slope * t * side);
                        points[1][k].x += side * bulge * weight * 0.46;
                    }
                    End::Plain => unreachable!(),
                }
            }
        }
    }
}
