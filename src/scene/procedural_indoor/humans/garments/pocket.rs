//! Sewn patch pockets in the rest-space chart of the fitted upper garment.
use super::super::{stream, HumanOutfit};
use super::{details::ClothPoint, GarmentCut, HumanAssembly, HumanSurface};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PocketShape {
    Square,
    Rounded,
    Pointed,
    Clipped,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PocketCut {
    pub shape: PocketShape,
    /// Drop from the rest chest landmark in metres.
    pub drop: f32,
    pub taper: f32,
    pub corner_fraction: f32,
    pub hem_fraction: f32,
    /// Slope of the opening in the rest-garment chart.
    pub tilt: f32,
    /// A second pocket on structured woven shirts.
    pub paired: bool,
}
impl PocketCut {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x504f434b45544355);
        Self {
            shape: match rng.random_range(0..100) {
                0..29 => PocketShape::Square,
                29..57 => PocketShape::Rounded,
                57..82 => PocketShape::Pointed,
                _ => PocketShape::Clipped,
            },
            drop: rng.random_range(0.015..0.069),
            taper: rng.random_range(0.83..1.),
            corner_fraction: rng.random_range(0.10..0.28),
            hem_fraction: rng.random_range(0.055..0.14),
            tilt: rng.random_range(-0.06..0.06),
            paired: rng.random_bool(0.36),
        }
    }
    pub(in crate::scene::procedural_indoor::humans) fn valid(self) -> bool {
        (0.0..=0.085).contains(&self.drop)
            && (0.75..=1.).contains(&self.taper)
            && (0.05..=0.35).contains(&self.corner_fraction)
            && (0.035..=0.18).contains(&self.hem_fraction)
            && (-0.09..=0.09).contains(&self.tilt)
    }
    pub(super) fn fit(
        self,
        cut: &GarmentCut,
        outfit: HumanOutfit,
        side: f32,
        offset: f32,
    ) -> [Option<FittedPocket>; 2] {
        let top = cut.chest - self.drop;
        let height = cut.program.pocket_height.min(top - cut.waist - 0.018);
        let mut inner = 0.014 + cut.program.placket_width * 0.5;
        if outfit.open_front() {
            inner = inner.max(cut.opening_half_width(top + 0.004) + 0.009);
        }
        if outfit == HumanOutfit::Blazer {
            // The lapel's outer edge slopes from the waist button to the chest notch.
            let t = ((top + 0.004 - cut.waist - 0.075)
                / (cut.chest - 0.025 - cut.waist - 0.075).max(0.01))
            .clamp(0., 1.);
            inner = inner.max(0.041 + 0.097 * t);
        }
        let outer = cut
            .fit
            .front_half_width(top)
            .min(cut.fit.front_half_width(top - height));
        let width = cut.program.pocket_width.min(outer - inner);
        if width < 0.043 || height < 0.045 {
            return [None; 2];
        }
        let half = width * 0.5;
        let centre = (offset.max(inner + half)).min(outer - half) * side;
        let pocket = FittedPocket {
            pattern: self,
            centre,
            half,
            top,
            height,
        };
        [
            Some(pocket),
            (self.paired && outfit == HumanOutfit::Shirt).then_some(FittedPocket {
                centre: -centre,
                ..pocket
            }),
        ]
    }
}

#[derive(Clone, Copy)]
pub(super) struct FittedPocket {
    pattern: PocketCut,
    centre: f32,
    half: f32,
    top: f32,
    height: f32,
}
impl FittedPocket {
    fn point(self, u: f32, row: usize) -> Vec2 {
        let p = self.pattern;
        let x = u.abs();
        let corner = match p.shape {
            PocketShape::Square => 0.,
            PocketShape::Pointed => x,
            PocketShape::Clipped => ((x - 0.5) * 2.).max(0.),
            PocketShape::Rounded => 1. - (1. - x.powi(4)).max(0.).sqrt(),
        };
        let base = self.top - self.height * (1. - p.corner_fraction * corner);
        let hem = self.top - self.height * p.hem_fraction;
        let v = (row as f32 / BODY_ROWS as f32).min(1.);
        let dx = u * self.half * p.taper.lerp(1., v);
        let y = if row > BODY_ROWS {
            self.top
        } else {
            base.lerp(hem, v)
        };
        Vec2::new(self.centre + dx, y + dx * p.tilt * self.centre.signum())
    }
    pub(super) fn append(
        self,
        project: impl Fn(Vec2) -> Option<ClothPoint>,
        mesh: &mut HumanAssembly,
    ) {
        // Stage the whole patch first. A missing support must never leave half a pocket.
        let mut verts = [[(ClothPoint::default(), Vec2::ZERO); COLS + 1]; BODY_ROWS + 2];
        for (j, row) in verts.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                let u = 2. * i as f32 / COLS as f32 - 1.;
                let xy = self.point(u, j);
                let Some(mut point) = project(xy) else { return };
                let ease = 0.0009 * (1. - u * u) * (j as f32 / BODY_ROWS as f32).min(1.);
                point.position += point.normal * ease;
                *v = (point, xy);
            }
        }
        // The turned hem meets the body at the same sampled row. Each triangle
        // belongs to one fabric, including under animation.
        for (surface, rows) in [
            (HumanSurface::Top, &verts[..=BODY_ROWS]),
            (HumanSurface::Seam, &verts[BODY_ROWS..]),
        ] {
            let g = mesh.part(surface);
            let base = g.positions.len() as u32;
            for &(p, xy) in rows.iter().flatten() {
                g.positions.push(p.position.to_array());
                g.normals.push(p.normal.to_array());
                g.uvs.push((xy * 0.4).to_array());
            }
            for (j, pair) in rows.windows(2).enumerate() {
                for i in 0..COLS {
                    let start = base + (j * (COLS + 1) + i) as u32;
                    let stride = (COLS + 1) as u32;
                    for (mut ids, a, b, c) in [
                        (
                            [start, start + 1, start + stride + 1],
                            pair[0][i],
                            pair[0][i + 1],
                            pair[1][i + 1],
                        ),
                        (
                            [start, start + stride + 1, start + stride],
                            pair[0][i],
                            pair[1][i + 1],
                            pair[1][i],
                        ),
                    ] {
                        let normal =
                            (b.0.position - a.0.position).cross(c.0.position - a.0.position);
                        if normal.dot(a.0.normal + b.0.normal + c.0.normal) < 0. {
                            ids.swap(1, 2);
                        }
                        g.indices.extend(ids);
                    }
                }
            }
            mesh.record_bindings(
                surface,
                base as usize,
                rows.iter().flatten().map(|(p, _)| p.binding),
            );
        }
    }
}
const COLS: usize = 8;
const BODY_ROWS: usize = 5;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_shirts_fit_the_chest_and_open_fronts_clear_the_lapel() {
        use super::super::{fit::TorsoFit, tests::test_cut};
        for span in [0.10, 0.15, 0.23] {
            let mut cut = test_cut();
            let samples: Vec<_> = (0..20)
                .flat_map(|i| {
                    [-span, 0., span].map(|x| Vec3::new(x, 0.95 + i as f32 * 0.03, -0.06))
                })
                .collect();
            cut.fit = TorsoFit::new(&samples.iter().collect::<Vec<_>>(), cut.waist, cut.chest);
            for seed in 0..24 {
                let pattern = PocketCut {
                    paired: true,
                    ..PocketCut::sample(seed)
                };
                for outfit in [
                    HumanOutfit::Shirt,
                    HumanOutfit::Tee,
                    HumanOutfit::Cardigan,
                    HumanOutfit::Blazer,
                ] {
                    let slots = pattern.fit(&cut, outfit, -1., 0.095);
                    assert_eq!(slots[1].is_some(), outfit == HumanOutfit::Shirt);
                    if outfit == HumanOutfit::Blazer && span == 0.10 {
                        assert!(slots[0].is_none());
                    }
                    for f in slots.into_iter().flatten() {
                        for j in 0..=BODY_ROWS + 1 {
                            for u in [-1., 1.] {
                                let p = f.point(u, j);
                                assert!(p.y > cut.waist + 0.012 && p.y < cut.chest);
                                assert!(p.x.abs() <= cut.fit.front_half_width(p.y) + 0.0001);
                                if outfit.open_front() {
                                    assert!(p.x.abs() > cut.opening_half_width(p.y));
                                }
                                if outfit == HumanOutfit::Blazer {
                                    let t = ((p.y - cut.waist - 0.075)
                                        / (cut.chest - 0.025 - cut.waist - 0.075))
                                        .clamp(0., 1.);
                                    assert!(p.x.abs() > 0.035 + 0.097 * t);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sewn_pockets_share_one_hem_edge_and_require_full_cloth_support() {
        for shape in [
            PocketShape::Square,
            PocketShape::Pointed,
            PocketShape::Rounded,
            PocketShape::Clipped,
        ] {
            let pocket = FittedPocket {
                pattern: PocketCut {
                    shape,
                    ..PocketCut::sample(7)
                },
                centre: 0.09,
                half: 0.052,
                top: 1.42,
                height: 0.09,
            };
            let mut mesh = HumanAssembly::default();
            let project = |v: Vec2| {
                Some(ClothPoint {
                    position: v.extend(-0.1),
                    normal: Vec3::NEG_Z,
                    binding: None,
                })
            };
            pocket.append(project, &mut mesh);
            let body = &mesh.parts[&HumanSurface::Top];
            let hem = &mesh.parts[&HumanSurface::Seam];
            assert_eq!(
                &body.positions[BODY_ROWS * (COLS + 1)..],
                &hem.positions[..=COLS]
            );
            let lower = pocket.point(1., 0).y
                - pocket.point(0., 0).y
                - pocket.half * pocket.pattern.taper * pocket.pattern.tilt;
            assert_eq!(lower > 0.002, shape != PocketShape::Square);
            for g in [body, hem] {
                for tri in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    assert!((b - a).cross(c - a).dot(Vec3::NEG_Z) > 1e-7);
                }
            }
            let mut missing = HumanAssembly::default();
            pocket.append(|v| (v.x < 0.13).then(|| project(v).unwrap()), &mut missing);
            assert!(missing.parts.is_empty());
        }
    }
}
