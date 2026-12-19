//! A shared set of metric stations for the bag, bindings and hardware.
use super::*;
pub(super) const N: usize = 32;
pub(super) const ROWS: usize = 8;

pub(super) struct Shell<'a> {
    cut: &'a Cut,
    pub(super) points: [[Vec3; N]; ROWS],
    along: [f32; N + 1],
    trim: [u32; ROWS - 1],
    bottom: usize,
    top: usize,
}

impl<'a> Shell<'a> {
    pub(super) fn new(c: &'a Cut, p: &BagProgram, ends: &EndCut) -> Self {
        let outline = housing_outline(p.roundness);
        let mut along = [0.; N + 1];
        for i in 0..N {
            along[i + 1] = along[i] + ((outline[(i + 1) % N] - outline[i]) * c.half_m).length();
        }
        let (bottom, top) = match c.panel {
            Panel::Flap => (if p.flap { 3 } else { 4 }, 6),
            Panel::Split => (1, 5),
            _ => (
                if p.flap { 1 } else { 2 },
                if p.pocket_height < 0.39 { 4 } else { 5 },
            ),
        };
        let knee = c.shoulder;
        let neck = if c.rigid { 0.98 } else { 0.84 };
        let width = if p.style == Tote { c.foot } else { 1. };
        let d = if c.rigid { 1. } else { 0.91 };
        let rings = [
            (0., c.foot, d * 0.87),
            (0.08, 0.25 * c.foot + 0.75 * width, 0.97),
            (0.17, width, 1.),
            (knee * 0.59, width.lerp(1., 0.55), 1.),
            (knee * 0.84, 1., 1.),
            (knee, 1., d),
            (
                knee.lerp(1., 0.70),
                c.top_width.lerp(1., neck * 0.67),
                c.top_depth.lerp(d, 0.46),
            ),
            (1., c.top_width, c.top_depth),
        ];
        let mut points = std::array::from_fn(|j| {
            let (y, x, z) = rings[j];
            std::array::from_fn(|i| {
                let half = c.half_m * outline[i];
                let mut pt = Vec3::new(half.x * x, y * c.height_m, half.y * z);
                let offset = i.abs_diff(c.center);
                // A curved lower seam stays strictly between adjacent rows.
                // Move the shared vertices so the change also shapes the body.
                if j == bottom && offset < c.span {
                    let u = offset as f32 / c.span as f32;
                    pt.y -= c.height_m * (y - rings[j - 1].0) * c.seam_curve * (1. - u * u);
                    if matches!(c.panel, Panel::Flap) {
                        pt.z += c.depth_m * (1. - u.powi(4));
                    }
                }
                if j > bottom && j < top && offset < c.span {
                    let t = (j - bottom) as f32 / (top - bottom) as f32;
                    let edge = offset as f32 / c.span as f32;
                    let lift = match c.panel {
                        Panel::Split => (PI * edge).sin(),
                        Panel::Flap => (1. - edge.powi(4)) * (1. - 0.56 * t),
                        Panel::Gusset => (1. - edge.powi(4)) * (0.7 + 0.3 * (t * PI).sin()),
                        Panel::Slip => 1. - edge * edge,
                    };
                    pt.z += c.depth_m * lift;
                }
                pt
            })
        });
        // Keep one material assignment per quad, even where pieces meet.
        const {
            assert!(N == u32::BITS as usize);
        }
        let mut trim = [0; ROWS - 1];
        trim[bottom..top].fill(((1 << (c.span * 2)) - 1) << (c.center - c.span));
        ends.sew(c, &mut points, &mut trim);
        Self {
            trim,
            cut: c,
            points,
            along,
            bottom,
            top,
        }
    }

    // The body and insert share exact boundary positions. Duplicate only the
    // UV seam, cap edges and material boundaries, even when both use one dye.
    fn patch(&self, g: &mut Geometry, insert: bool) {
        let mut previous = [0; N + 1];
        let mut distance = [0.; N + 1];
        let mut below = 0u64;
        for j in 0..ROWS {
            let mut current = [0; N + 1];
            let above = self
                .trim
                .get(j)
                .map_or(0, |&mask| u64::from(if insert { mask } else { !mask }));
            // Each quad needs both ends of its lower and upper edges. Use
            // bit 32 for the UV duplicate of column zero across the seam.
            let adjacent = below | above;
            let needed = adjacent | (adjacent << 1);
            for i in 0..=N {
                let k = i % N;
                let row = &self.points[j];
                let point = row[k];
                if j > 0 {
                    distance[i] += point.distance(self.points[j - 1][k]);
                }
                let bit = 1u64 << i;
                if needed & bit == 0 {
                    continue;
                }
                let across = row[(k + 1) % N] - row[(k + N - 1) % N];
                let up =
                    self.points[(j + 1).min(ROWS - 1)][k] - self.points[j.saturating_sub(1)][k];
                let normal = up.cross(across).normalize();
                let n = g.positions.len() as u32;
                current[i] = n;
                g.positions.push(point.to_array());
                g.normals.push(normal.to_array());
                g.uvs.push([self.along[i], distance[i]]);
                if (below << 1) & bit != 0 {
                    let a = previous[i - 1];
                    g.indices.extend([a, current[i - 1], n, a, n, previous[i]]);
                }
            }
            previous = current;
            below = above;
        }
    }

    pub(super) fn body(&self, g: &mut Geometry) {
        g.reserve_mesh((N + 1) * (ROWS + 2), 6 * N * ROWS);
        self.patch(g, false);
        for (j, sign) in [(0, -1.), (ROWS - 1, 1.)] {
            let start = g.positions.len() as u32;
            let center = Vec3::Y * self.points[j][0].y;
            for p in std::iter::once(center).chain(self.points[j]) {
                g.positions.push(p.to_array());
                g.normals.push((Vec3::Y * sign).to_array());
                g.uvs.push(p.xz().to_array());
            }
            for i in 0..N as u32 {
                let a = start + 1 + i;
                let b = start + 1 + (i + 1) % N as u32;
                g.indices.extend(if sign > 0. {
                    [start, b, a]
                } else {
                    [start, a, b]
                });
            }
        }
    }

    pub(super) fn insert(&self, g: &mut Geometry) {
        let quads = self
            .trim
            .iter()
            .map(|bits| bits.count_ones() as usize)
            .sum::<usize>();
        g.reserve_mesh(quads * 2 + 304, quads * 6 + 450);
        self.patch(g, true);
    }

    pub(super) fn closure(&self, g: &mut Geometry, p: &BagProgram) {
        let c = self.cut;
        let flap = matches!(c.panel, Panel::Flap);
        let row = &self.points[if flap { self.bottom } else { self.top }];
        let lo = c.center - c.span;
        let hi = c.center + c.span;
        let tape = &row[lo..=hi];
        let tabs = if c.rigid || matches!(c.panel, Panel::Split) || (flap && p.flap) {
            2
        } else {
            1
        };
        let main_zip = !flap && matches!(p.style, Backpack | Briefcase);
        g.reserve_mesh(
            if main_zip { 320 } else { 212 },
            if main_zip { 960 } else { 660 },
        );
        if main_zip {
            // Separate access to the main compartment, above the pocket.
            // Use the shoulder seam itself as the path, including at its ends.
            let shoulder = &self.points[6];
            g.tube(&shoulder[3..=13], 0.00175, 5);
            let i = [4, 12][c.tab];
            let start = shoulder[i];
            let end = start.lerp(self.points[5][i], 0.53) + Vec3::Z * 0.003;
            details::strap(g, &[start, end], 0.007, 0.003, Vec3::Z, true);
        }
        if flap {
            for k in [lo, hi] {
                let points = [
                    self.points[3][k],
                    self.points[4][k],
                    self.points[5][k],
                    self.points[6][k],
                ];
                g.tube(&points[self.bottom - 3..], 0.0015, 5);
            }
        }
        g.tube(tape, if flap { 0.0021 } else { 0.00135 }, 5);
        for i in 0..tabs {
            let k = if tabs == 2 {
                [c.center - 2, c.center + 2][i]
            } else if flap {
                c.center
            } else {
                [lo + 1, hi - 1][c.tab]
            };
            let pin = row[k];
            let width = if c.rigid || flap { 0.016 } else { 0.006 };
            let length = c.height_m.min(0.28) * 0.083;
            // A pull attached to the actual tape. Its lower end clears the
            // gusset even when the front is bulging at the next station.
            let down = if flap { self.bottom - 1 } else { self.top - 1 };
            let step = self.points[down][k] - pin;
            let nose = pin + Vec3::Z * 0.004;
            let end = nose + step * (length / (-step.y)).min(0.94) + Vec3::Z * 0.002;
            details::strap(
                g,
                &[nose + Vec3::Y * 0.001, end],
                width,
                0.003,
                Vec3::Z,
                true,
            );
            g.tube(&[pin, nose], 0.002, 6);
        }
    }
}
