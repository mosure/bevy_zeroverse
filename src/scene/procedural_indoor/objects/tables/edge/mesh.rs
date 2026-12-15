use super::{offset::Corner, *};

/// Cross-section in metres, from the level face down to the mounting plane.
#[derive(Clone, Copy)]
struct Ring {
    depth: f32,
    inset: f32,
}
impl Ring {
    fn point(self, c: &Corner) -> Vec2 {
        if self.depth == 0. {
            c.face
        } else {
            c.outer - c.miter * self.inset
        }
    }
}

/// Developed length follows the actual slope of each cut. A wrapped front
/// continues the face chart over the corner. A separate band follows the rim.
enum Chart {
    Band(Vec2),
    Timber(Vec2),
    Wrap(Mat2, Vec2),
}
impl Chart {
    fn uv(&self, c: &Corner, along: f32, down: f32) -> Vec2 {
        match self {
            Self::Timber(phase) => *phase + Vec2::new(-down, -along),
            Self::Band(phase) => *phase + Vec2::new(along, -down),
            Self::Wrap(rotation, phase) => *rotation * (c.face + c.miter * down) + *phase,
        }
    }
}

struct Strip<'a> {
    rim: &'a Perimeter,
    top: f32,
    chart: Chart,
    down: f32,
}
impl Strip<'_> {
    /// Split only at the texture seam and hard changes of section. Smooth
    /// normals along the curved outline remove faceted reflections.
    fn connect(&mut self, g: &mut Geometry, upper: Ring, lower: Ring, rounded: Option<[Vec2; 2]>) {
        let slope = Vec2::new(lower.depth - upper.depth, upper.inset - lower.inset);
        let length = slope.length();
        let normals = rounded.unwrap_or_else(|| [slope / length; 2]);
        let n = self.rim.corners.len();
        let base = g.positions.len() as u32;
        for (i, c) in self
            .rim
            .corners
            .iter()
            .chain(&self.rim.corners[..1])
            .enumerate()
        {
            let along = if i == n { self.rim.length } else { c.along };
            for (ring, normal, down) in [
                (upper, normals[0], self.down),
                (lower, normals[1], self.down + length),
            ] {
                let p = ring.point(c);
                g.positions.push([p.x, self.top - ring.depth, p.y]);
                g.normals
                    .push([c.normal.x * normal.x, normal.y, c.normal.y * normal.x]);
                g.uvs.push(self.chart.uv(c, along, down).to_array());
            }
            if i < n {
                let j = base + 2 * i as u32;
                g.indices.extend([j + 1, j, j + 2, j + 1, j + 2, j + 3]);
            }
        }
        self.down += length;
    }
}

impl TopStock {
    pub(in super::super) fn single_piece(
        &self,
        a: &mut Assembly,
        o: &IndoorObject,
        p: &TableProgram,
        outline: &[Vec2],
    ) {
        let mut rim = Perimeter::new(outline);
        let fit = WorktopProfile::fit(o, p, rim.limit);
        let mut ring = rim.face(fit.run_m);
        let thickness = p.top_thickness;
        let top = o.size.y;
        let label = o.kind.class_name();
        let mut band_rng = stream(o.seed, u64::from_le_bytes(*b"RimGrain"));
        let mut origin = || {
            Vec2::new(
                band_rng.random_range(0.0..2.4),
                band_rng.random_range(0.0..3.5),
            )
        };
        let across = TimberProgram::across(o);
        let (edge_surface, edge_label, chart, back, back_label, back_chart) = match self {
            Self::Timber(wood) => {
                let cuts = wood.fitted_cuts(o, &ring);
                rim.split(&cuts, across);
                let g = a.part(Surface::Wood, label);
                g.reserve_mesh(
                    rim.corners.len() + cuts.len() * 3,
                    3 * (rim.corners.len() + cuts.len() * 2),
                );
                for cut in cuts {
                    ring.clear();
                    ring.extend(rim.corners.iter().map(|c| c.face).filter(|v| {
                        let x = v.dot(across);
                        x >= cut.start && x <= cut.end
                    }));
                    let center = ring.iter().sum::<Vec2>() / ring.len() as f32;
                    cap(g, &ring, center, top, true, |v| cut.uv(v, across));
                }
                (
                    Surface::Wood,
                    label,
                    Chart::Timber(origin()),
                    Surface::WoodEdge,
                    label,
                    Chart::Timber(origin()),
                )
            }
            Self::Sheet { label: sheet, cut } => {
                let rotation = Mat2::from_angle(cut.heading_rad);
                let g = a.part(p.top_surface, sheet);
                cap(g, &ring, Vec2::ZERO, top, true, |v| {
                    rotation * v + cut.face_origin_m
                });
                let (surface, slot, chart) = match cut.edge {
                    SheetEdge::TimberLip => {
                        (Surface::Wood, label, Chart::Timber(cut.band_origin_m))
                    }
                    SheetEdge::BondedBand => (
                        p.top_surface,
                        sheet.as_ref(),
                        Chart::Band(cut.band_origin_m),
                    ),
                    _ => (
                        p.top_surface,
                        sheet.as_ref(),
                        Chart::Wrap(rotation, cut.face_origin_m),
                    ),
                };
                (
                    surface,
                    slot,
                    chart,
                    p.top_surface,
                    sheet.as_ref(),
                    Chart::Band(cut.band_origin_m),
                )
            }
        };
        let g = a.part(edge_surface, edge_label);
        let n = rim.corners.len();
        let eased = fit.shape == EdgeShape::Roundover;
        let bands = if eased { 4 } else { 3 };
        g.reserve_mesh(2 * (n + 1) * bands, 6 * n * bands);
        let mut strip = Strip {
            rim: &rim,
            top,
            chart,
            down: 0.,
        };
        let face = Ring {
            depth: 0.,
            inset: fit.run_m,
        };
        let side = Ring {
            depth: fit.rise_m,
            inset: 0.,
        };
        if eased {
            let mid = Vec2::splat(std::f32::consts::FRAC_1_SQRT_2);
            let corner = Ring {
                depth: fit.rise_m * (1. - mid.y),
                inset: fit.run_m * (1. - mid.x),
            };
            strip.connect(g, face, corner, Some([Vec2::Y, mid]));
            strip.connect(g, corner, side, Some([mid, Vec2::X]));
        } else {
            strip.connect(g, face, side, None);
        }
        let base = Ring {
            depth: thickness - fit.lower_rise_m,
            inset: 0.,
        };
        let joint = Ring {
            depth: thickness,
            inset: fit.lower_run_m,
        };
        strip.connect(g, side, base, None);
        strip.connect(g, base, joint, None);

        // The two stocks meet at one ring. Neither gets an internal cap.
        let g = a.part(back, back_label);
        g.reserve_mesh(5 * n + 5, 15 * n);
        let bottom = Ring {
            depth: thickness + 0.012,
            inset: joint.inset + fit.backing_bevel_m,
        };
        let lip = Ring {
            depth: bottom.depth - fit.backing_bevel_m,
            inset: joint.inset,
        };
        strip.chart = back_chart;
        strip.connect(g, joint, lip, None);
        strip.connect(g, lip, bottom, None);
        ring.clear();
        ring.extend(rim.corners.iter().map(|c| bottom.point(c)));
        let (rotation, offset) = match self {
            Self::Timber(_) => (Mat2::from_cols(across, across.perp()).transpose(), origin()),
            Self::Sheet { cut, .. } => (Mat2::from_angle(cut.heading_rad), cut.back_origin_m),
        };
        cap(g, &ring, Vec2::ZERO, top - bottom.depth, false, |v| {
            rotation * v + offset
        });
    }
}

/// Both caps use the same positions as the rim. All charts are horizontal
/// in object space, so a per-vertex transform and normal inverse are unnecessary.
fn cap(
    g: &mut Geometry,
    ring: &[Vec2],
    center: Vec2,
    y: f32,
    upper: bool,
    chart: impl Fn(Vec2) -> Vec2,
) {
    let normal = if upper { Vec3::Y } else { Vec3::NEG_Y }.to_array();
    let base = g.positions.len() as u32;
    let n = ring.len() as u32;
    g.reserve_mesh(ring.len() + 1, ring.len() * 3);
    for p in std::iter::once(&center).chain(ring) {
        g.positions.push([p.x, y, p.y]);
        g.normals.push(normal);
        g.uvs.push(chart(*p).to_array());
    }
    for i in 0..n {
        let a = base + 1 + i;
        let b = base + 1 + (i + 1) % n;
        g.indices
            .extend(if upper { [base, b, a] } else { [base, a, b] });
    }
}
