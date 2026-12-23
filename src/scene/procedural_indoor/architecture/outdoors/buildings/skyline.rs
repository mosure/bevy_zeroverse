//! Beyond the individual lots an upper floor can see the edge of the
//! finite street. Close it with a stepped row of shallow far facades.
//! Adjacent plots share a radial boundary. Only exposed returns are built.
use super::{
    bay::{Aperture, Face},
    *,
};
use crate::scene::procedural_indoor::plants::landscape::Habit;
use std::f32::consts::TAU;

mod balcony;
mod fronts;
mod gardens;
mod roofline;

struct Plot {
    start: Vec3,
    radius: f32,
    pitch: f32,
    levels: usize,
    top: f32,
    garden: bool,
    wall: Surface,
    body: String,
    seed: u64,
}

const BASE: f32 = ground::GRADE - 0.01;
const WALK: f32 = ground::GRADE + 0.10;

fn subdivision(
    scene: &IndoorManifest,
    district: &District,
    rng: &mut impl Rng,
) -> (f32, usize, u32) {
    let outer = district.elevation.outer_radius(scene);
    let phase = rng.random_range(0.0..TAU);
    let count = (TAU * outer / rng.random_range(6.6..11.2))
        .round()
        .clamp(14., 24.) as usize;
    let green = gardens::plots(scene.seed, count, district.building_fraction);
    (phase, count, green)
}

pub(in super::super) fn planted_fraction(scene: &IndoorManifest, district: &District) -> f32 {
    if district.elevation.street.is_none() {
        return 0.;
    }
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"FarBlock"));
    let (_, count, green) = subdivision(scene, district, &mut rng);
    green.count_ones() as f32 / count as f32
}

pub(in super::super) fn build(a: &mut Assembly, scene: &IndoorManifest, district: &District) {
    let site = district.elevation;
    let Some(eaves) = site.street else { return };
    let outer = site.outer_radius(scene);
    let inner = site.radius(scene);
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"FarBlock"));
    let (phase, count, green) = subdivision(scene, district, &mut rng);
    let angle = TAU / count as f32;
    let mut row: Vec<_> = (0..count)
        .map(|i| {
            let turn = phase + (i as f32 + rng.random_range(-0.12..0.12)) * angle;
            let mut r = stream(scene.seed, u64::from_le_bytes(*b"SkyBlock") + i as u64);
            let pitch = r.random_range(2.72_f32..3.56);
            let cap = ((site.rise + eaves) / pitch).floor() as usize;
            // Streets can taper down toward a low workshop or shopfront.
            // Let observers see over these roofs but keep the edge of the
            // finite landscape out of downward sightlines.
            let quantile = r.random::<f32>() + 0.45 * (0.5 - district.building_fraction);
            let step = if quantile < 0.43 {
                0
            } else if quantile < 0.86 {
                1
            } else {
                2
            };
            // A roof terrace across the street can sit near our finished
            // floor. Allow for a knee wall and coping on these low lots.
            // Share small height differences across the storeys so the
            // parapet never has to mask most of a missing floor.
            let floor = ((site.rise - 0.85) / pitch).ceil().max(1.) as usize;
            let levels = cap.saturating_sub(step).max(floor);
            let pitch = pitch.max((site.rise + 0.28) / levels as f32);
            let wall = [
                Surface::Concrete,
                Surface::Paint,
                Surface::Terracotta,
                Surface::WoodEdge,
            ][r.random_range(0..4)];
            let radius = outer - r.random_range(0.43..1.48);
            let top = (pitch * levels as f32).max(site.rise + 0.82) + r.random_range(0.11..0.38);
            let seed = r.random();
            Plot {
                start: Vec2::from_angle(turn).extend(0.).xzy(),
                radius,
                pitch,
                levels,
                top,
                garden: green & (1 << i) != 0,
                wall,
                body: cladding::facade(wall, seed),
                seed,
            }
        })
        .collect();
    // The centre of a chord is its closest point to the room. Size
    // the curb from the widest wedge, sharing its corners on all lots.
    let inset = (0..count)
        .map(|i| row[i].start.midpoint(row[(i + 1) % count].start).length())
        .fold(1_f32, f32::min);
    let curb = (inner + 0.04) / inset;
    for p in row.iter_mut().filter(|p| p.garden) {
        p.terrace(site, outer, curb);
    }
    for i in 0..count {
        let p = &row[i];
        let q = &row[(i + 1) % count];
        p.build(a, q.start, inner..outer, curb, district);
        p.join(a, q, outer);
    }
}

impl Plot {
    fn join(&self, a: &mut Assembly, q: &Self, outer: f32) {
        let axis = Vec3::Y.cross(-q.start);
        let side =
            |a: &mut Assembly, p: &Plot, normal: Vec3, r0: f32, r1: f32, y0: f32, y1: f32| {
                if r1 - r0 < 0.0001 || y1 - y0 < 0.0001 {
                    return;
                }
                let point = |r, y| q.start * r + Vec3::Y * (BASE + y);
                a.part(p.wall, &p.body).metric_quad(
                    [point(r0, y0), point(r1, y0), point(r1, y1), point(r0, y1)],
                    normal,
                );
            };
        let r = self.radius.max(q.radius);
        let (front, n) = if self.radius < q.radius {
            (self, axis)
        } else {
            (q, -axis)
        };
        side(a, front, n, front.radius, r, 0., front.top);
        let (higher, n) = if self.top > q.top {
            (self, axis)
        } else {
            (q, -axis)
        };
        side(a, higher, n, r, outer, self.top.min(q.top), higher.top);
    }

    fn build(
        &self,
        a: &mut Assembly,
        end: Vec3,
        band: std::ops::Range<f32>,
        walk: f32,
        district: &District,
    ) {
        let (inner, outer) = (band.start, band.end);
        let midpoint = self.start.midpoint(end);
        let face = Face {
            stitched: true,
            origin: midpoint * self.radius + Vec3::Y * BASE,
            axis: (end - self.start).normalize(),
            normal: -midpoint.normalize(),
        };
        let half = self.radius * 0.5 * self.start.distance(end);
        let base = [
            self.start * self.radius,
            end * self.radius,
            end * outer,
            self.start * outer,
        ]
        .map(|c| c.with_y(BASE));
        let roof = base.map(|c| c.with_y(BASE + self.top));
        let g = a.part(self.wall, &self.body);
        g.metric_quad(base, Vec3::NEG_Y);
        g.metric_quad([base[2], base[3], roof[3], roof[2]], -face.normal);
        let depth = midpoint.length() * (outer - self.radius);
        let headroom =
            district.elevation.rise + district.elevation.street.unwrap_or_default() - self.top;
        if self.garden {
            let soil = finish(Surface::Soil, "floor", self.seed);
            a.part(Surface::Soil, &soil).metric_quad(roof, Vec3::Y);
            self.plant(a, &face, half, depth, headroom);
        } else {
            g.metric_quad(roof, Vec3::Y);
            self.roofline(a, &face, half, depth, headroom);
        }
        let paving = midpoint.length() * (self.radius - walk);
        let tangent = half / (midpoint.length() * self.radius);
        let can_plant = if self.levels == 0 {
            a.part(self.wall, &self.body)
                .metric_quad([base[0], base[1], roof[1], roof[0]], face.normal);
            false
        } else {
            self.facade(a, &face, half, paving, tangent) && !self.garden
        };
        // A continuous curb follows the same plot boundaries. Terminate
        // the paving inside each facade, including the recessed door.
        let slab = |d: f32| [self.start, end].map(|p| (p * d).with_y(WALK));
        let [u, v] = slab(walk);
        let [l, r] = slab(self.radius + 0.26);
        let sidewalk = a.part(
            Surface::Concrete,
            &finish(Surface::Concrete, "floor", self.seed),
        );
        sidewalk.metric_quad([u, v, r, l], Vec3::Y);
        sidewalk.metric_quad([u, v, v.with_y(BASE), u.with_y(BASE)], face.normal);
        let free = midpoint.length() * self.radius - inner;
        let mut r = stream(self.seed, u64::from_le_bytes(*b"FarCrown"));
        if can_plant && paving > 1.85 && r.random::<f32>() > 0.48 * district.building_fraction {
            let habit = if r.random_bool(0.24) {
                Habit::Conifer
            } else if r.random_bool(0.61) {
                Habit::Vase
            } else {
                Habit::Spreading
            };
            let w = r.random_range(0.71_f32..1.14).min(paving - 1.12);
            let offset = (free * 0.5).min(paving - w * 0.5 - 0.052).max(1. + w * 0.5);
            let radius = (offset - 0.15).min(free - offset - 0.04);
            let height = (radius / habit.radius_ratio(&mut r)).min(district.elevation.rise + 4.7);
            // Bound the canopy against both radial plot lines, even for
            // a large off-centre tree in the narrowest wedge.
            let lateral = half - offset * tangent - radius / midpoint.length();
            let x = lateral.max(0.) * r.random_range(-0.99..0.99);
            let z = -offset;
            let h = r.random_range(0.21_f32..0.43);
            let stone = finish(Surface::Concrete, "other_structure", self.seed);
            face.block(
                a.part(Surface::Concrete, &stone),
                Vec3::new(x, WALK - BASE + 0.5 * h - 0.012, z),
                Vec3::new(w, h, w),
            );
            let soil = finish(Surface::Soil, "floor", self.seed);
            face.block(
                a.part(Surface::Soil, &soil),
                Vec3::new(x, WALK - BASE + h - 0.018, z),
                Vec3::new(w - 0.095, 0.051, w - 0.095),
            );
            let root = face.point(Vec2::new(x, WALK - BASE + h), z);
            streets::windbreak::canopy::build(a, root, habit, radius, height, &mut r);
        }
    }
}
