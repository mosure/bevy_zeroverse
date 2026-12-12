//! Vertical felt baffles and timber battens. Each blade presents its flat
//! upper bearing surface to both carriers, regardless of the cut below.
use super::*;

pub(super) struct Bank {
    count: usize,
    length: f32,
    pitch: f32,
    thickness: f32,
    depth: f32,
    pair_offset: f32,
    end_setback: f32,
    edge: BladeEdge,
}

impl Bank {
    pub(super) fn new(
        f: &Frame,
        edge: BladeEdge,
        pair_offset: f32,
        end_setback: f32,
        depth_fraction: f32,
    ) -> Self {
        let count = (f.width / f.m.pitch_m).round().clamp(2., 28.) as usize;
        let pitch = f.width / count as f32;
        Self {
            count,
            length: f.length - 0.018,
            pitch,
            thickness: f.m.thickness_m.min(pitch * 0.32),
            depth: f.height * depth_fraction,
            pair_offset,
            end_setback,
            edge,
        }
    }

    pub(super) fn draw(&self, g: &mut Geometry, top: f32, camber: f32, taper: f32, phase: f32) {
        let segments = match self.edge {
            BladeEdge::Straight | BladeEdge::Raked => 1,
            BladeEdge::Faceted => 2,
            BladeEdge::Undulating => 8,
        };
        for i in 0..self.count {
            let row = i as f32 / (self.count - 1) as f32;
            let bank_phase = phase + row * std::f32::consts::PI * (1. + camber);
            let z = (i as f32 + 0.5 - self.count as f32 * 0.5
                + if i % 2 == 0 {
                    self.pair_offset
                } else {
                    -self.pair_offset
                })
                * self.pitch;
            let left = self.length * (-0.5 + self.end_setback * (0.5 + 0.5 * bank_phase.cos()));
            let right = self.length * (0.5 - self.end_setback * (0.5 + 0.5 * bank_phase.sin()));
            let depth = self.depth * (1. - (1. - taper) * (0.5 + 0.5 * bank_phase.sin()));
            let relief = (0.18 + 0.50 * camber) * depth;
            // The timber atlas runs along V. Offset the stock cut of each
            // member without distorting the grain or changing its physical scale.
            let stock_start = phase * 0.43 + i as f32 * 0.723;
            let mut distance = left + stock_start;
            let station = |j: usize| {
                let t = j as f32 / segments as f32;
                let cut = match self.edge {
                    BladeEdge::Straight => 0.,
                    BladeEdge::Raked => {
                        if phase < std::f32::consts::PI {
                            t
                        } else {
                            1. - t
                        }
                    }
                    BladeEdge::Faceted => {
                        if j == 1 {
                            0.
                        } else {
                            1.
                        }
                    }
                    BladeEdge::Undulating => {
                        0.5 + 0.5 * (bank_phase + t * std::f32::consts::TAU).cos()
                    }
                };
                // Move the ridge towards one end for asymmetric faceted cuts.
                let t = if self.edge == BladeEdge::Faceted && j == 1 {
                    0.32 + 0.36 * (0.5 + 0.5 * bank_phase.cos())
                } else {
                    t
                };
                let x = left + t * (right - left);
                let low = top - depth + relief * cut;
                let near = z - self.thickness * 0.5;
                let far = z + self.thickness * 0.5;
                [
                    Vec3::new(x, top, near),
                    Vec3::new(x, top, far),
                    Vec3::new(x, low, far),
                    Vec3::new(x, low, near),
                ]
            };
            let mut a = station(0);
            g.metric_quad(a, Vec3::NEG_X);
            for j in 1..=segments {
                let b = station(j);
                let upper = [a[1], b[1], b[0], a[0]];
                g.vertex_quad(upper, [Vec3::Y; 4], upper.map(|p| [p.z, p.x + stock_start]));
                // Grain / fabric follows the fixed run, including across ridges.
                for (p, n) in [
                    ([a[2], b[2], b[1], a[1]], Vec3::Z),
                    ([a[0], b[0], b[3], a[3]], Vec3::NEG_Z),
                ] {
                    g.vertex_quad(p, [n; 4], p.map(|v| [-v.y * n.z - z, v.x + stock_start]));
                }
                let run = b[3] - a[3];
                let next = distance + run.length();
                let n = Vec3::new(run.y, -run.x, 0.).normalize();
                g.vertex_quad(
                    [a[3], b[3], b[2], a[2]],
                    [n; 4],
                    [
                        [-a[3].z, distance],
                        [-b[3].z, next],
                        [-b[2].z, next],
                        [-a[2].z, distance],
                    ],
                );
                distance = next;
                a = b;
            }
            g.metric_quad(a, Vec3::X);
        }
    }
}
