//! Keep low pots beside something that gives them a purpose. Preserve clusters,
//! tall freestanding specimens and the original choice if every edge is busy.
use super::*;
use crate::scene::procedural_indoor::envelope::polygon;

mod pockets;
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 562;

// The planting draw uses the preceding pot as its cluster anchor. When
// relocating a pair, favour the same wall and vary their relative setback.
#[derive(Clone, Copy)]
struct Anchor {
    original: Vec2,
    site: Vec2,
    axis: Vec2,
    radius: f32,
}

pub(super) fn settle(
    scene: &mut IndoorManifest,
    start: usize,
    aisles: &AisleReserve,
    structure: &PlacementStructure,
) {
    let mut previous = None;
    for i in start..scene.objects.len() {
        let pot = &scene.objects[i];
        previous = site(scene, pot, aisles, structure, previous);
        if let Some(anchor) = previous {
            let pos = anchor.site;
            scene.objects[i].position = Vec3::new(pos.x, scene.floor_height(pos), pos.y);
        }
    }
}

fn site(
    scene: &IndoorManifest,
    plant: &IndoorObject,
    aisles: &AisleReserve,
    structure: &PlacementStructure,
    previous: Option<Anchor>,
) -> Option<Anchor> {
    let shell = scene.envelope.as_ref()?;
    let mut r = stream(plant.seed, u64::from_le_bytes(*b"PotEdges"));
    let t = ((plant.size.y - 0.90) / 1.10).clamp(0., 1.);
    let radius = plant.size.xz().max_element() * 0.5;
    let pos = plant.position.xz();
    let previous = previous.filter(|p| p.original.distance(pos) < radius + p.radius + 0.65);
    // A tall focal plant can define an island or screen. A small pot
    // standing alone in the middle of an aisle is much less convincing.
    if previous.is_none() && r.random_bool(f64::from(0.023 + 0.52 * t)) {
        return None;
    }
    let reach = radius + r.random_range(0.58..0.88) + 0.20 * t;
    if shell
        .pillars
        .iter()
        .any(|p| pos.distance(p.center) < reach + p.radius)
        || shell
            .mezzanine
            .as_ref()
            .is_some_and(|m| pos.distance(pos.clamp(m.stair_min, m.stair_max)) < reach)
        || polygon::edges(&shell.footprint).any(|(a, b)| polygon::point_segment(pos, a, b) < reach)
        || scene.program.as_ref().is_some_and(|program| {
            program.partitions.iter().any(|wall| {
                wall.spans().into_iter().any(|(lo, hi)| {
                    hi > lo
                        && polygon::point_segment(
                            pos,
                            wall.position(lo, 0.).xz(),
                            wall.position(hi, 0.).xz(),
                        ) < reach
                })
            })
        })
        || beside_furnishing(scene, plant, reach)
    {
        return None;
    }
    // Use the drawn canopy's rotation for stand-off. Moving a plant never
    // redraws its species, pot, scale or orientation, or consumes the room RNG.
    let mut proposal = plant.clone();
    let min_gap = plant.wall_clearance(scene.generator_version) + 0.01;
    let perimeter = polygon::edges(&shell.footprint)
        .map(|(a, b)| a.distance(b))
        .sum::<f32>();
    let zone = |at| scene.program.as_ref().and_then(|p| p.containing_zone(at));
    let home = zone(pos);
    let mut fit = |(at, axis): (Vec2, Vec2)| {
        if zone(at) != home {
            return None;
        }
        proposal.position = Vec3::new(at.x, scene.floor_height(at), at.y);
        ((proposal.position.y - plant.position.y).abs() < 0.01
            && aisles.clear(&proposal)
            && scene.placement_clear_with_structure(&proposal, 0.06, false, structure))
        .then_some(Anchor {
            original: pos,
            site: at,
            axis,
            radius,
        })
    };
    let sign = if r.random_bool(0.5) { 1. } else { -1. };
    for trial in 0..7 {
        let gap = min_gap + r.random_range(0.0..0.22);
        let (at, axis) = if let Some(p) = previous.filter(|_| trial < 2) {
            let offset = (radius + p.radius + r.random_range(0.17..0.40))
                * if trial == 0 { sign } else { -sign };
            (
                p.site + p.axis * offset + p.axis.perp() * r.random_range(-0.12..0.23),
                p.axis,
            )
        } else if !shell.pillars.is_empty() && trial % 3 == 1 {
            let pillar = &shell.pillars[r.random_range(0..shell.pillars.len())];
            let outward = Vec2::from_angle(r.random_range(0.0..std::f32::consts::TAU));
            (
                pillar.center + outward * (radius + pillar.radius + gap),
                outward.perp(),
            )
        } else {
            let Some(target) = wall_site(&shell.footprint, perimeter, plant, gap, &mut r) else {
                continue;
            };
            target
        };
        if let Some(anchor) = fit((at, axis)) {
            return Some(anchor);
        }
    }
    // Perimeter draws can miss every recess in a furnished public room.
    pockets::nearby(scene, plant, &mut r)
        .into_iter()
        .flatten()
        .find_map(fit)
}

fn beside_furnishing(scene: &IndoorManifest, plant: &IndoorObject, reach: f32) -> bool {
    scene.objects.iter().any(|o| {
        if o.id == plant.id
            || !o.solid
            || o.neighbor
            || o.support.is_some()
            || o.size.y < 0.27
            || (plant.position.y - o.position.y).abs() > 0.45
        {
            return false;
        }
        // Retain a cluster around a taller centrepiece. Chains of small
        // pots alone should not gradually drift across a working floor.
        if o.kind == ObjectKind::Plant && (o.size.y < 1.12 || o.id > plant.id) {
            return false;
        }
        let local = Quat::from_rotation_y(-o.yaw) * (plant.position - o.position);
        let gap = (local.xz().abs() - o.size.xz() * 0.5).max(Vec2::ZERO);
        gap.length_squared() < reach * reach
    })
}

fn wall_site(
    footprint: &[Vec2],
    perimeter: f32,
    plant: &IndoorObject,
    gap: f32,
    r: &mut ChaCha8Rng,
) -> Option<(Vec2, Vec2)> {
    // Weight by wall length. A chamfered corner gets no extra votes.
    let mut target = r.random::<f32>() * perimeter;
    for (a, b) in polygon::edges(footprint) {
        let d = b - a;
        let length = d.length();
        if target >= length {
            target -= length;
            continue;
        }
        let axis = d / length;
        // Admission checks the world bounds of the rotated crown, including
        // the normal projection on oblique walls, against the same margin.
        let (lo, hi) = plant.bounds();
        let half = (hi - lo).xz() * 0.5;
        let across = half.dot(axis.perp().abs());
        // The building clearance is normal to the wall. A shallow chamfer
        // may still take a pot if the real corners pass the footprint gate.
        let min = half.dot(axis.abs()) + 0.10;
        if length <= 2. * min {
            return None;
        }
        // Remap the whole edge onto its useful length instead of clamping,
        // which would pile samples up on two repeated corner coordinates.
        let offset = min + (length - 2. * min) * (target / length);
        return Some((a + axis * offset + axis.perp() * (across + gap), axis));
    }
    None
}
