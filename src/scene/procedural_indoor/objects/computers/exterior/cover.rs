use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverStyle {
    Plain,
    AntennaWindow,
    FormedPanel,
    MakerPlate,
}

impl CoverStyle {
    pub(crate) fn sample(o: &IndoorObject, housing: &Housing) -> Self {
        let draw = crate::scene::procedural_indoor::domain::seed_unit(
            o.seed ^ u64::from_le_bytes(*b"LidStyle"),
        );
        match draw {
            v if v < 0.43 => Self::Plain,
            v if v < 0.71 => match housing.surface {
                Surface::Metal => Self::AntennaWindow,
                _ => Self::FormedPanel,
            },
            v if v < 0.86 => Self::MakerPlate,
            _ => Self::FormedPanel,
        }
    }

    pub(crate) fn finish(self, housing: &Housing, seed: u64) -> Option<(Surface, usize)> {
        let surface = match self {
            Self::AntennaWindow => Surface::Plastic,
            Self::MakerPlate => Surface::Metal,
            _ => return None,
        };
        Some((surface, housing.lid_trim_slot(surface, seed)))
    }
}

/// Measured at the mouth of a shallow cut. In this rear-skin chart the origin
/// is the lid centre, positive X is the operator's right and positive Y is down.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Inset {
    pub center_m: Vec2,
    pub size_m: Vec2,
    pub corner_m: f32,
    pub bevel_m: f32,
    pub depth_m: f32,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct RearCover {
    pub style: CoverStyle,
    pub inset: Option<Inset>,
}

impl RearCover {
    pub(in super::super) const PLAIN: Self = Self {
        style: CoverStyle::Plain,
        inset: None,
    };
    pub(super) fn fit(style: CoverStyle, o: &IndoorObject, p: &LaptopProgram, height: f32) -> Self {
        let lid = Vec2::new(o.size.x, height);
        let mut r = stream(o.seed, u64::from_le_bytes(*b"LidInset"));
        let (size, offset, corner, bevel, depth) = match style {
            CoverStyle::Plain => return Self::PLAIN,
            CoverStyle::AntennaWindow => (
                lid * Vec2::new(r.random_range(0.32..0.87), r.random_range(0.045..0.12)),
                Vec2::new(r.random_range(-0.50..0.50), -r.random_range(0.78..0.91)),
                r.random_range(0.0012..0.0065),
                r.random_range(0.00035..0.00095),
                r.random_range(0.00018..0.00050),
            ),
            CoverStyle::FormedPanel => (
                lid * Vec2::new(r.random_range(0.52..0.88), r.random_range(0.42..0.80)),
                Vec2::new(r.random_range(-0.24..0.24), r.random_range(-0.42..0.42)),
                r.random_range(0.004..0.020),
                r.random_range(0.0016..0.0050),
                r.random_range(0.00055..0.0018),
            ),
            CoverStyle::MakerPlate => {
                let width = r.random_range(0.013_f32..0.041).min(lid.x * 0.18);
                let size = Vec2::new(width, width / r.random_range(1.15..4.3));
                let offset = if r.random_bool(0.46) {
                    Vec2::new(r.random_range(-0.06..0.06), r.random_range(-0.22..0.22))
                } else {
                    Vec2::new(
                        if r.random_bool(0.5) { -1. } else { 1. } * r.random_range(0.56..0.84),
                        r.random_range(-0.79..0.79),
                    )
                };
                (
                    size.min(lid * 0.30),
                    offset,
                    r.random_range(0.0012..0.0058),
                    r.random_range(0.00035..0.00090),
                    r.random_range(0.00023..0.0007),
                )
            }
        };
        let half = size * 0.5;
        let radius = f32::min(corner, half.min_element() * 0.68);
        Self {
            style,
            inset: Some(Inset {
                center_m: (lid - size) * 0.5 * offset,
                size_m: size,
                corner_m: radius,
                bevel_m: f32::min(bevel, radius * 0.64),
                depth_m: f32::min(depth, p.lid_m * 0.23),
            }),
        }
    }

    /// Replace the rear cap with disjoint surfaces. The case grain uses one
    /// metric UV chart across the shoulder and all twelve sectors.
    pub(in super::super) fn build(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
        housing: &Housing,
        boundary: (&[Vec2; 12], f32),
        back_z: f32,
        tf: &Transform,
    ) {
        let (outline, scale) = boundary;
        let shell = a.part(housing.surface, &housing.case_label(o));
        let Some(inset) = self.inset else {
            shell.slab_cap(outline, scale, Vec2::ZERO, back_z, tf, |p| p);
            return;
        };
        let outer = outline.map(|p| p * scale);
        let half = inset.size_m * 0.5;
        let lip = palmrest::rounded_outline(half, inset.corner_m, inset.center_m);
        let base = palmrest::rounded_outline(
            half - inset.bevel_m,
            inset.corner_m - inset.bevel_m,
            inset.center_m,
        );
        let floor = back_z + inset.depth_m;
        for (outside, inside, top, bottom) in
            [(&outer, &lip, back_z, back_z), (&lip, &base, back_z, floor)]
        {
            for i in 0..outside.len() {
                let j = (i + 1) % outside.len();
                let chart = [outside[i], outside[j], inside[j], inside[i]];
                let points = std::array::from_fn(|k| {
                    let p = chart[k];
                    tf.transform_point(Vec3::new(p.x, if k < 2 { top } else { bottom }, p.y))
                });
                let normal = (points[1] - points[0])
                    .cross(points[2] - points[0])
                    .normalize();
                shell.vertex_quad(points, [normal; 4], chart.map(|p| p.to_array()));
            }
        }
        let stock = match self.style.finish(housing, o.seed) {
            Some((surface, slot)) => {
                a.part(surface, &format!("{}#finish{slot}", o.kind.class_name()))
            }
            None => shell,
        };
        stock.slab_cap(&base, 1., inset.center_m, floor, tf, |p| p);
    }
}
