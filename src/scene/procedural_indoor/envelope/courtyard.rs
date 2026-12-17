//! Covered galleries and shorter wall-supported eaves around an open court.
//! The mesh, light meter and mounting
//! checks use the same metric hole, including the thickness of its reveal.
use super::{ColumnProfile, Pillar};
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    layout::{segment_hits_box, stream, IndoorLayout},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use rand::{
    seq::{IteratorRandom, SliceRandom},
    Rng,
};
use serde::{Deserialize, Serialize};

pub(crate) const TERRACE_VERSION: u32 = 418;
pub(crate) const LANDSCAPED_COURT_VERSION: u32 = 419;
pub(crate) const OPEN_EDGE_VERSION: u32 = 498;
mod posts;
mod site;
pub(crate) use site::room_size;
pub mod frontage;
pub(crate) mod ground;
mod overhead;
pub(crate) use overhead::{Overhead, Wing};
pub(crate) mod sail;
pub(super) mod windows;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CourtyardRoof {
    pub min: Vec2,
    pub max: Vec2,
    pub slab_m: f32,
    pub soffit: Surface,
    pub fascia: Surface,
}

pub(super) fn corners(lo: Vec2, hi: Vec2) -> [Vec2; 4] {
    [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)]
}

/// Each eligible side (or corner) should have the same chance, including
/// when the edge before it is open or a tree rules out a neighboring bay.
fn installation_order(r: &mut impl Rng) -> [usize; 4] {
    let mut order = [0, 1, 2, 3];
    order.shuffle(r);
    order
}

impl CourtyardRoof {
    pub(super) fn sample(seed: u64, size: Vec3, version: u32) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"OpenWalk"));
        let half = size.xz() * 0.5;
        // Each walk has its own depth. A deeper seating arcade can face a
        // narrow circulation canopy with the opening well off the room axes.
        let mut walk = || r.random_range(1.55..3.20);
        let min = -half + Vec2::new(walk(), walk());
        let max = half - Vec2::new(walk(), r.random_range(2.25..3.45));
        let mut roof = Self {
            min,
            max,
            slab_m: r.random_range(0.18..0.38),
            soffit: [Surface::Wood, Surface::Concrete, Surface::Paint][r.random_range(0..3)],
            fascia: [Surface::Metal, Surface::Concrete, Surface::WoodEdge][r.random_range(0..3)],
        };
        if version >= TERRACE_VERSION {
            let open = if version >= OPEN_EDGE_VERSION {
                site::open_edges(seed)
            } else {
                [false; 4]
            };
            let mut plan = stream(seed, u64::from_le_bytes(*b"CourtBay"));
            // Back, right, entrance and left in perimeter order. The entrance
            // always has a covered walk. A short eave can bear on its wall.
            let handed = plan.random_bool(0.5);
            let galleries = match plan.random_range(0..100) {
                0..19 => [false, false, true, false],
                19..42 => [false, handed, true, !handed],
                42..59 => [true, false, true, false],
                59..78 => {
                    let mut edges = [true; 4];
                    edges[[0, 1, 3][plan.random_range(0..3)]] = false;
                    edges
                }
                _ => [true; 4],
            };
            let galleries: [bool; 4] = std::array::from_fn(|i| galleries[i] && !open[i]);
            let dominant = (0..4)
                .filter(|&i| galleries[i])
                .choose(&mut plan)
                .expect("entrance gallery");
            let [back, right, front, left] = std::array::from_fn(|i| {
                let span = if i % 2 == 0 { size.z } else { size.x };
                if open[i] {
                    return 0.;
                }
                let depth = if !galleries[i] {
                    plan.random_range(0.86..1.37)
                } else if i == dominant {
                    plan.random_range(2.80..4.55_f32).min(span * 0.34)
                } else if i == 2 {
                    plan.random_range(2.30..3.48)
                } else {
                    plan.random_range(1.68..3.16)
                };
                // Leave at least a three metre clear court between opposite
                // walks, even on the short dimension of a narrow site.
                if version >= OPEN_EDGE_VERSION {
                    depth.min((span - 3.15) * 0.5)
                } else {
                    depth
                }
            });
            roof.min = -half + Vec2::new(left, back);
            roof.max = half - Vec2::new(right, front);
        }
        roof
    }

    /// Sides in mesh perimeter order, starting at the back wall.
    pub(crate) fn walk_depths(&self, size: Vec3) -> [f32; 4] {
        let half = size.xz() * 0.5;
        [
            self.min.y + half.y,
            half.x - self.max.x,
            half.y - self.max.y,
            self.min.x + half.x,
        ]
    }

    /// Zero walk depth means the sky opening reaches the lot line.
    /// This is exact in both the generated and archived f32 coordinates.
    pub(crate) fn open_edges(&self, size: Vec3) -> [bool; 4] {
        self.walk_depths(size).map(|d| d == 0.)
    }

    pub(crate) fn galleries(&self, size: Vec3) -> [bool; 4] {
        self.walk_depths(size).map(|depth| depth > 1.5)
    }

    pub fn open_area_m2(&self) -> f32 {
        (self.max - self.min).element_product()
    }

    pub(crate) fn contains(&self, p: Vec2) -> bool {
        p.cmpgt(self.min).all() && p.cmplt(self.max).all()
    }

    pub(crate) fn overlaps(&self, lo: Vec2, hi: Vec2) -> bool {
        lo.cmplt(self.max).all() && hi.cmpgt(self.min).all()
    }

    /// Uniform by supported area, including when the selected primary region
    /// clips a walk. Sampling a point inside the open sky wastes a rig trial.
    pub(crate) fn sample_mount(
        &self,
        lo: Vec2,
        hi: Vec2,
        radius: f32,
        rng: &mut impl Rng,
    ) -> Option<Vec2> {
        if lo.cmpge(hi).any() {
            return None;
        }
        let a = (self.min - Vec2::splat(radius)).clamp(lo, hi);
        let b = (self.max + Vec2::splat(radius)).clamp(lo, hi);
        let strips = [
            (lo, Vec2::new(a.x, hi.y)),
            (Vec2::new(b.x, lo.y), hi),
            (Vec2::new(a.x, lo.y), Vec2::new(b.x, a.y)),
            (Vec2::new(a.x, b.y), Vec2::new(b.x, hi.y)),
        ];
        let areas = strips.map(|(l, h)| (h - l).element_product());
        let total = areas.iter().sum::<f32>();
        if total <= 0. {
            return None;
        }
        let mut pick = rng.random_range(0.0..total);
        for ((l, h), area) in strips.into_iter().zip(areas) {
            if pick < area {
                return Some(Vec2::new(
                    rng.random_range(l.x..h.x),
                    rng.random_range(l.y..h.y),
                ));
            }
            pick -= area;
        }
        None
    }

    pub(super) fn supported_corners(&self, size: Vec3, posts: &[Pillar]) -> bool {
        let galleries = self.galleries(size);
        galleries[2]
            && corners(self.min, self.max)
                .into_iter()
                .enumerate()
                .all(|(i, corner)| {
                    if !galleries[i] && !galleries[(i + 3) % 4] {
                        return true;
                    }
                    posts.iter().any(|post| {
                        let mut out = (corner - self.min.midpoint(self.max)).signum();
                        // Terminal posts sit inside a parapet. An ordinary
                        // corner sits just outside the aperture along both axes.
                        out = Vec2::select(corner.abs().cmpeq(size.xz() * 0.5), -out, out);
                        let offset = (post.center - corner) * out;
                        offset.cmpge(Vec2::splat(post.radius)).all()
                            && offset.cmple(Vec2::splat(post.radius + 0.16)).all()
                    })
                })
    }

    pub(crate) fn supports_rail(&self, start: Vec2, end: Vec2, radius: f32) -> bool {
        let lo = self.min - Vec2::splat(radius);
        let hi = self.max + Vec2::splat(radius);
        !segment_hits_box(
            Vec3::new(start.x, 0., start.y),
            Vec3::new(end.x, 0., end.y),
            Vec3::new(lo.x, -1., lo.y),
            Vec3::new(hi.x, 1., hi.y),
        )
    }

    pub(super) fn columns(&self, seed: u64, size: Vec3, version: u32) -> Vec<Pillar> {
        let sections = (version >= OPEN_EDGE_VERSION).then(|| posts::Colonnade::sample(seed));
        let mut r = stream(seed, u64::from_le_bytes(*b"CourtCol"));
        let radius = r.random_range(0.14..0.26);
        let inset = Vec2::splat(radius + r.random_range(0.05..0.15));
        let half = size.xz() * 0.5;
        let clearance = Vec2::splat(radius + 0.135);
        let points = corners(
            (self.min - inset).max(-half + clearance),
            (self.max + inset).min(half - clearance),
        );
        let pitch = r.random_range(3.5..5.8);
        let mut out = Vec::with_capacity(16);
        let galleries = self.galleries(size);
        for (i, (a, b)) in super::polygon::edges(&points).enumerate() {
            let bays = (a.distance(b) / pitch).ceil() as usize;
            // The start post is shared with the preceding gallery. Retain its
            // terminal bearing even when the next side is cantilevered.
            let count = if galleries[i] {
                bays
            } else {
                usize::from(galleries[(i + 3) % 4])
            };
            for bay in 0..count {
                let (sides, profile) = match &sections {
                    Some(order) => order.at(i, bay),
                    None => (
                        32,
                        ColumnProfile::for_layout(seed, out.len(), IndoorLayout::Courtyard),
                    ),
                };
                out.push(Pillar {
                    center: a.lerp(b, bay as f32 / bays as f32),
                    radius,
                    sides,
                    profile: Some(profile),
                });
            }
        }
        out
    }

    pub(super) fn valid(&self, size: Vec3) -> bool {
        let half = size.xz() * 0.5;
        self.min.is_finite()
            && self.max.is_finite()
            && self.min.cmpge(-half).all()
            && self.max.cmple(half).all()
            && self.walk_depths(size).iter().all(|&v| v == 0. || v >= 0.85)
            && (self.max - self.min).cmpge(Vec2::splat(3.)).all()
            && (0.14..=0.45).contains(&self.slab_m)
            && matches!(
                self.soffit,
                Surface::Paint | Surface::Concrete | Surface::Wood
            )
            && matches!(
                self.fascia,
                Surface::Concrete | Surface::Metal | Surface::WoodEdge
            )
    }

    /// Floor fraction receiving a parallel daylight ray at the metering plane.
    /// Project both lips of the aperture and clip the footprint to the court.
    fn lit_fraction(&self, size: Vec3, light: Vec3, cover: Option<&Overhead>) -> f32 {
        if light.y <= 0. {
            return 0.;
        }
        let t = light.xz() / light.y;
        let lower = t * (size.y - 0.75);
        let upper = t * (size.y + self.slab_m - 0.75);
        let half = size.xz() * 0.5;
        let lo = (self.min - lower.min(upper)).max(-half);
        let hi = (self.max - lower.max(upper)).min(half);
        let area = (hi - lo).max(Vec2::ZERO).element_product();
        let shade = cover.map_or(0., |s| s.shadow_area(t, lo, hi));
        (area - shade).max(0.) / size.xz().element_product()
    }

    pub(crate) fn daylight_factors(&self, size: Vec3, sun: Vec3, cover: Option<&Overhead>) -> Vec2 {
        // Midpoint quadrature, uniform in cosine-weighted solid angle. This
        // meter runs during room setup; direct lighting uses the actual mesh.
        let mut sky = 0.;
        for i in 0..4 {
            let mu = ((i as f32 + 0.5) / 4.).sqrt();
            let horizontal = (1. - mu * mu).sqrt();
            for j in 0..12 {
                let dir = Vec2::from_angle((j as f32 + 0.5) * std::f32::consts::TAU / 12.);
                sky += self.lit_fraction(
                    size,
                    Vec3::new(dir.x * horizontal, mu, dir.y * horizontal),
                    cover,
                );
            }
        }
        Vec2::new(
            sky / 48.,
            self.lit_fraction(size, sun, cover) * sun.y.max(0.),
        )
    }

    /// Physical roof hit from inside the court, including grazing views of the
    /// aperture reveal. The scene's finite sky mesh closes the open directions.
    pub(super) fn ray_hit_before(
        &self,
        size: Vec3,
        origin: Vec3,
        ray: Vec3,
        limit: f32,
    ) -> Option<f32> {
        let top = size.y + self.slab_m;
        if (origin.y < size.y && ray.y <= 0.) || (origin.y > top && ray.y >= 0.) {
            return None;
        }
        let mut closest = limit;
        if ray.y.abs() > 1e-8 {
            for y in [size.y, top] {
                let t = (y - origin.y) / ray.y;
                if !(t > 1e-5 && t < closest) {
                    continue;
                }
                let at = (origin + ray * t).xz();
                if at.abs().cmple(size.xz() * 0.5).all() && !self.contains(at) {
                    closest = t;
                }
            }
        }
        for axis in 0..2 {
            let d = ray.xz()[axis];
            if d.abs() <= 1e-8 {
                continue;
            }
            for edge in [self.min[axis], self.max[axis]] {
                // The vertical reveal ends where the aperture runs out to
                // the parapet. Only the end caps of adjacent walks remain.
                let exposed = edge.abs() == 0.5 * size.xz()[axis];
                let t = (edge - origin.xz()[axis]) / d;
                if !(t > 1e-5 && t < closest) {
                    continue;
                }
                let at = origin + ray * t;
                if (size.y..=top).contains(&at.y)
                    && at.xz()[1 - axis].abs() <= 0.5 * size.xz()[1 - axis]
                    && (self.min[1 - axis]..=self.max[1 - axis]).contains(&at.xz()[1 - axis])
                        != exposed
                {
                    closest = t;
                }
            }
        }
        (closest < limit).then_some(closest)
    }

    pub(crate) fn build(&self, a: &mut Assembly, size: Vec3) {
        let outer = corners(-size.xz() * 0.5, size.xz() * 0.5);
        let inner = corners(self.min, self.max);
        let y = size.y;
        let top = y + self.slab_m;
        let open = self.open_edges(size);
        let at = |p: Vec2, h: f32| Vec3::new(p.x, h, p.y);
        for i in 0..4 {
            let j = (i + 1) % 4;
            let strip = [outer[i], outer[j], inner[j], inner[i]];
            if !open[i] {
                a.part(self.soffit, "ceiling")
                    .metric_quad(strip.map(|p| at(p, y)), Vec3::NEG_Y);
                a.part(Surface::Concrete, "ceiling")
                    .metric_quad(strip.map(|p| at(p, top)), Vec3::Y);
            }
            let tangent = outer[j] - outer[i];
            let normal = Vec3::new(tangent.y, 0., -tangent.x).normalize();
            let edge = |g: &mut Geometry, p, q, n| {
                g.metric_quad([at(p, y), at(q, y), at(q, top), at(p, top)], n);
            };
            let face = a.part(self.fascia, "ceiling");
            if open[i] {
                if outer[i] != inner[i] {
                    edge(face, outer[i], inner[i], normal);
                }
                if inner[j] != outer[j] {
                    edge(face, inner[j], outer[j], normal);
                }
            } else {
                edge(face, outer[i], outer[j], normal);
                edge(face, inner[i], inner[j], -normal);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::envelope::ray_triangle;

    #[test]
    fn courtyard_columns_bear_every_gallery_and_leave_short_eaves_clear() {
        let mut profiles = std::collections::BTreeSet::new();
        for seed in 0..160 {
            let size = Vec3::new(10.5 + (seed % 6) as f32, 3.5, 11.5 + (seed % 7) as f32);
            let legacy = CourtyardRoof::sample(seed, size, TERRACE_VERSION - 1);
            assert_eq!(legacy.galleries(size), [true; 4]);
            let roof = CourtyardRoof::sample(seed, size, TERRACE_VERSION);
            assert!(roof.valid(size));
            let galleries = roof.galleries(size);
            profiles.insert(galleries);
            let columns = roof.columns(seed, size, TERRACE_VERSION);
            assert!(roof.supported_corners(size, &columns));
            assert!(!roof.supported_corners(size, &[]));
            for (i, (a, b)) in
                super::super::polygon::edges(&corners(roof.min, roof.max)).enumerate()
            {
                let along = (b - a).normalize();
                let mut bearings: Vec<_> = columns
                    .iter()
                    .filter_map(|p| {
                        let dist = p.center - a;
                        (dist.perp_dot(along).abs() <= p.radius + 0.16).then(|| dist.dot(along))
                    })
                    .collect();
                bearings.sort_unstable_by(f32::total_cmp);
                if galleries[i] {
                    assert!(
                        bearings.len() >= 2
                            && bearings[0] < 0.
                            && bearings.last().unwrap() > &a.distance(b)
                    );
                    assert!(bearings.windows(2).all(|p| p[1] - p[0] <= 5.801));
                } else {
                    // Only an adjacent gallery's terminal corner may bear here.
                    assert!(bearings.iter().all(|d| *d < 0. || *d > a.distance(b)));
                }
            }
        }
        // Includes handed L plans and all three ways to omit one gallery.
        assert_eq!(profiles.len(), 8);
    }

    #[test]
    fn courtyard_mounts_sample_supported_area_in_clipped_regions() {
        let size = Vec3::new(12., 3.8, 14.);
        let roof = CourtyardRoof::sample(91, size, TERRACE_VERSION);
        let r = 0.12;
        let mut rng = stream(21, 19);
        assert!(roof.sample_mount(roof.min, roof.max, r, &mut rng).is_none());
        let lo = -size.xz() * 0.5 + Vec2::splat(0.3);
        let hi = Vec2::new(roof.max.x - 0.3, size.z * 0.5 - 0.3);
        let a = roof.min - Vec2::splat(r);
        let b = roof.max + Vec2::splat(r);
        let left_area = (a.x - lo.x) * (hi.y - lo.y);
        let roof_area = left_area + (hi.x - a.x) * (a.y - lo.y + hi.y - b.y);
        let mut left = 0;
        for _ in 0..8192 {
            let p = roof.sample_mount(lo, hi, r, &mut rng).unwrap();
            assert!(p.cmpge(lo).all() && p.cmplt(hi).all() && roof.supports_rail(p, p, r));
            left += usize::from(p.x < a.x);
        }
        assert!((left as f32 / 8192. - left_area / roof_area).abs() < 0.018);
    }

    #[test]
    fn courtyard_opening_reveal_and_daylight_agree_with_physical_mesh() {
        let size = Vec3::new(12., 3.85, 14.);
        for seed in 0..24 {
            let roof = CourtyardRoof::sample(seed, size, TERRACE_VERSION);
            assert!(roof.valid(size));
            let mut a = Assembly::default();
            roof.build(&mut a, size);
            let tris: Vec<_> = a
                .parts
                .values()
                .flat_map(|g| {
                    g.indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|t| t.map(|i| Vec3::from(g.positions[i as usize])))
                })
                .collect();
            assert_eq!(tris.len(), 32);
            let center = (roof.min + roof.max) * 0.5;
            let sky = Vec3::new(center.x, 1.52, center.y);
            let covered = sky.with_x(roof.max.x + 0.55);
            let lip = Vec3::new(roof.max.x, size.y + 0.5 * roof.slab_m, center.y);
            for (eye, ray) in [
                (sky, Vec3::Y),
                (covered, Vec3::Y),
                (sky, (lip - sky).normalize()),
                (covered.with_y(size.y + 2.), Vec3::NEG_Y),
                (lip.with_x(roof.max.x - 0.4), Vec3::X),
                (sky, Vec3::NEG_Y),
                (covered.with_y(size.y + 2.), Vec3::Y),
                (covered.with_y(size.y - 0.001), Vec3::X),
            ] {
                let mesh = tris
                    .iter()
                    .filter_map(|&t| ray_triangle(eye, ray, t))
                    .min_by(f32::total_cmp);
                let hit = roof.ray_hit_before(size, eye, ray, f32::INFINITY);
                assert_eq!(mesh.is_some(), hit.is_some());
                if let Some(d) = hit {
                    assert!((d - mesh.unwrap()).abs() < 2e-5);
                    assert_eq!(roof.ray_hit_before(size, eye, ray, d), None);
                    assert_eq!(roof.ray_hit_before(size, eye, ray, d.next_up()), Some(d));
                }
            }
            let factors = roof.daylight_factors(size, Vec3::Y, None);
            let open = roof.open_area_m2() / size.xz().element_product();
            assert!((factors.y - open).abs() < 2e-6);
            assert!(factors.x > 0. && factors.x < open);
            assert_eq!(
                roof.daylight_factors(size, Vec3::new(1., 0.01, 0.).normalize(), None)
                    .y,
                0.
            );
            assert_eq!(roof.daylight_factors(size, Vec3::NEG_Y, None).y, 0.);
        }
    }
}
