//! Planting and lot boundaries beyond courts and patios. Reserve whole
//! crowns, entrances and access walks before fitting a garden boundary.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::background, footprint::Footprint, plants::landscape::Habit,
};
mod boundary;
mod canopy;
#[cfg(test)]
mod tests;
mod vista;

const MAX_TREES: usize = 15;
const OUTWARD: [Vec2; 4] = [Vec2::NEG_Y, Vec2::X, Vec2::Y, Vec2::NEG_X];

#[derive(Default, Debug, PartialEq)]
pub(super) struct Plan {
    pub trees: Vec<Belt>,
    pub boundaries: Vec<boundary::Segment>,
}

struct Margin {
    reserved: Vec<Footprint>,
    facades: Vec<Footprint>,
    limit: f32,
}

impl Margin {
    fn clear(&self, area: Footprint) -> bool {
        self.reserved.iter().all(|p| !area.overlaps(*p, 0.68))
    }

    fn visible(&self, from: Vec2, to: Vec2) -> bool {
        let sight = Footprint::oriented(to, Vec2::ZERO, 0.);
        !self.facades.iter().any(|p| p.obstructs_view(from, sight))
    }
}

fn below_sky(center: Vec2, size: Vec2, yaw: f32, height: f32, limit: f32) -> bool {
    let corner = Vec2::from_angle(yaw).rotate(center).abs() + size * 0.5;
    corner.length_squared() + height * height < limit * limit
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Belt {
    center: Vec2,
    size: Vec2,
    yaw: f32,
    height: f32,
    pub count: usize,
    habit: Habit,
    seed: u64,
}

impl Belt {
    fn footprint(self) -> Footprint {
        Footprint::oriented(self.center, self.size, self.yaw)
    }

    pub fn build(self, a: &mut Assembly) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"TreeLine"));
        let along = Vec2::from_angle(-self.yaw);
        let across = along.perp();
        let at = |xz: Vec2, y| Vec3::new(xz.x, y, xz.y);
        // Single soil bed flush with the planted roots. Its sides start
        // below grade, whether the surrounding ground is soft or paved.
        let rise = r.random_range(0.09..0.19);
        let root_y = ground::GRADE + rise;
        a.part(Surface::Soil, "plant").cuboid(
            Vec3::new(self.size.x, rise + 0.01, self.size.y),
            0.,
            Transform::from_translation(at(self.center, root_y - 0.5 * (rise + 0.01)))
                .with_rotation(Quat::from_rotation_y(self.yaw)),
        );
        // Leave at least one metre between root centres even on a
        // compressed plot with overlapping mature crowns.
        let radius = (self.size.y * r.random_range(0.37..0.465))
            .min((self.size.x - (self.count - 1) as f32 * 1.8) * 0.5);
        let span = self.size.x - 2. * radius;
        let pitch = span / (self.count - 1) as f32;
        for i in 0..self.count {
            let x = ((i as f32 + r.random_range(-0.22..0.22)) * pitch).clamp(0., span);
            let z = r.random_range(-1.0..1.0) * (0.5 * self.size.y - radius);
            let root = self.center + along * (x - span * 0.5) + across * z;
            let h = (self.height - root_y) * r.random_range(0.72..1.);
            let spread = (self.habit.radius_ratio(&mut r) * h).min(radius);
            // Mesh detail for one stem must not move the next tree.
            let mut crown = stream(self.seed, u64::from_le_bytes(*b"BeltLeaf") + i as u64);
            canopy::build(a, at(root, root_y), self.habit, spread, h, &mut crown);
        }
    }
}

pub(super) fn plan(
    scene: &IndoorManifest,
    windows: &[WindowView],
    sites: &[Parcel],
    terraces: &[midground::Terrace],
    paths: &[access::Walk],
) -> Plan {
    if scene.generator_version < OPEN_EDGE_VERSION {
        return Plan::default();
    }
    let sides = scene
        .envelope
        .as_ref()
        .and_then(|e| e.courtyard)
        .map_or([false; 4], |roof| roof.open_edges(scene.room_size));
    let openings = sides.iter().filter(|&&s| s).count();
    if openings == 0 && (windows.is_empty() || !sites.iter().any(|p| matches!(p.kind, 2 | 3))) {
        return Plan::default();
    }
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"YardBelt"));
    let skip_trees = r.random_bool(if openings == 0 { 0.24 } else { 0.17 });
    let style = boundary::Style::sample(scene.seed);
    if skip_trees && style.is_none() {
        return Plan::default();
    }
    let district = District::sample(scene.seed);
    let mut reserved = ground::forecourts(scene, windows, &district);
    let half = scene.room_size.xz() * 0.5;
    reserved.push(Footprint::oriented(
        Vec2::Y * (scene.adjoining_space().max_depth() * 0.5),
        2. * (half + 0.65 + district.paving_width) + Vec2::Y * scene.adjoining_space().max_depth(),
        0.,
    ));
    reserved.extend(
        sites
            .iter()
            .map(|p| Footprint::oriented(p.center, p.size, p.yaw)),
    );
    reserved.extend(terraces.iter().map(midground::Terrace::footprint));
    reserved.extend(paths.iter().map(|w| w.span));
    let facades = sites
        .iter()
        .filter(|s| s.kind == 0)
        .map(|p| Footprint::oriented(p.center, p.size, p.yaw))
        .chain(terraces.iter().map(midground::Terrace::footprint))
        .collect::<Vec<_>>();
    let mut margin = Margin {
        reserved,
        facades,
        limit: 0.965 * background::radius(scene),
    };
    let trees = if skip_trees {
        Vec::new()
    } else if openings == 0 {
        vista::plan(scene.seed, sites, windows, &mut margin)
    } else {
        court(scene.seed, half, sides, openings, &mut margin, r)
    };
    let boundaries = style
        .map(|kind| kind.plan(scene.seed, sides, sites, windows, &mut margin))
        .unwrap_or_default();
    Plan { trees, boundaries }
}

fn court(
    seed: u64,
    half: Vec2,
    sides: [bool; 4],
    openings: usize,
    margin: &mut Margin,
    mut r: impl Rng,
) -> Vec<Belt> {
    let limit = margin.limit;
    let nursery = planting::collection(seed);
    let stock = Habit::sample(nursery, &mut r);
    let target = r.random_range(2..=(openings + 3).min(5));
    let mut budget = MAX_TREES;
    let mut rows = Vec::new();
    for _ in 0..96 {
        let side = (0..4)
            .filter(|&i| sides[i])
            .nth(r.random_range(0..openings))
            .unwrap();
        let direction = Vec2::from_angle(r.random_range(-0.97..0.97)).rotate(OUTWARD[side]);
        let size = Vec2::new(r.random_range(6.2..12.2), r.random_range(3.2..5.85));
        let habit = if r.random_bool(0.68) {
            stock
        } else {
            Habit::sample(nursery, &mut r)
        };
        let height = match habit {
            Habit::Conifer | Habit::Vase => r.random_range(5.3_f32..9.75),
            _ => r.random_range(3.85..7.5),
        };
        let distance = (limit * limit - height * height - 0.25 * size.x * size.x).sqrt()
            - 0.5 * size.y
            - r.random_range(0.2..4.5);
        let pitch = r.random_range(2.35..3.55);
        let row = Belt {
            center: direction * distance,
            size,
            yaw: direction.x.atan2(direction.y) + r.random_range(-0.37..0.37),
            height,
            count: ((size.x / pitch).round() as usize).clamp(2, budget.min(5)),
            habit,
            seed: r.random(),
        };
        let area = row.footprint();
        if below_sky(row.center, size, row.yaw, height, limit) && margin.clear(area) {
            // From the middle of a court a tower can hide a grove seen
            // clearly from either end of the public edge.
            let tangent = OUTWARD[side].perp();
            let end = tangent * (half.dot(tangent.abs()) * 0.76);
            if [Vec2::ZERO, end, -end]
                .iter()
                .all(|&at| !margin.visible(at, row.center))
            {
                continue;
            }
            margin.reserved.push(area);
            rows.push(row);
            budget -= row.count;
            if rows.len() == target || budget < 2 {
                break;
            }
        }
    }
    rows
}
