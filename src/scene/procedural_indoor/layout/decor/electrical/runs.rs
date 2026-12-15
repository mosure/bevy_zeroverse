//! A low service run follows usable wall length. Counter-height service follows
//! the available work surfaces, independent of how many edges form the room.
use super::*;
use crate::scene::procedural_indoor::layout::wall_runs::{courses, site, Run};
use crate::scene::procedural_indoor::{architecture::trim::TrimProgram, domain::metric_quantiles};
use rand::seq::SliceRandom;

const MAX_PLATES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Site {
    pub wall: usize,
    pub along: f32,
    pub worktop: Option<Station>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Station {
    pub support: usize,
    pub alternatives: [f32; 3],
}

pub(super) struct Plan {
    pub sites: Vec<Site>,
    pub outlet_center: f32,
    pub rise: f32,
    pub tolerance: f32,
    pub edge_gap: f32,
}

pub(super) fn plan(
    scene: &IndoorManifest,
    practice: &ElectricalProgram,
    walls: &[(Transform, f32)],
) -> Plan {
    let mut low = sampling::Domain::Electrical.rng(scene.seed);
    let mut high = sampling::Domain::WorktopPower.rng(scene.seed);
    let tolerance = low.random_range(0.004..0.021);
    // Allow a shared course just above deep skirting/heaters instead of losing
    // every low plate when the room's nominal height is inside the trim.
    let base = TrimProgram::for_scene(scene)
        .and_then(|t| t.base.as_ref().map(|s| s.height_m + t.joint_m))
        .unwrap_or(0.);
    let clearance = low.random_range(0.04..0.12);
    let outlet_center = practice
        .outlet_height
        .max(base + clearance + practice.plate_height * 0.5);
    let limit = MAX_PLATES - practice.switches;
    let mut sites = Vec::with_capacity(limit);
    let rise = high.random_range(0.13..0.25);
    let edge_gap = metric_quantiles(&mut high, [0.14, 0.28, 0.44, 0.57, 0.82]);
    stations(
        scene,
        walls,
        practice.worktop_probability,
        limit,
        &mut sites,
        &mut high,
    );
    let runs = courses(
        scene,
        walls,
        outlet_center,
        practice.plate_height * 0.5 + tolerance,
        low.random_range(0.16..0.28),
    );
    distribute(&runs, &mut sites, limit, &mut low);
    Plan {
        sites,
        outlet_center,
        rise,
        tolerance,
        edge_gap,
    }
}

fn stations(
    scene: &IndoorManifest,
    walls: &[(Transform, f32)],
    probability: f32,
    limit: usize,
    sites: &mut Vec<Site>,
    high: &mut ChaCha8Rng,
) {
    let p = f64::from(probability);
    let spacing = high.random_range(0.85..1.65);
    let mut anchors = worktops(scene, walls);
    anchors.shuffle(high);
    for (run, support) in anchors {
        if sites.len() == limit {
            break;
        }
        let host = &scene.objects[support];
        // Shared convenience, work surfaces and supported appliances can each
        // justify service, but all three share at most one plate per station.
        let task = matches!(
            host.kind,
            ObjectKind::Desk | ObjectKind::KitchenCounter | ObjectKind::ServiceCounter
        );
        let powered = scene.objects.iter().any(|o| {
            o.support == Some(host.id)
                && matches!(
                    o.kind,
                    ObjectKind::Laptop
                        | ObjectKind::Monitor
                        | ObjectKind::PcTower
                        | ObjectKind::PowerStrip
                        | ObjectKind::Printer
                        | ObjectKind::DeskLamp
                        | ObjectKind::CoffeeMaker
                        | ObjectKind::Kettle
                        | ObjectKind::Microwave
                        | ObjectKind::CoffeeGrinder
                        | ObjectKind::HotFoodWell
                )
        });
        let slots = ((run.length / spacing).ceil() as usize).clamp(1, limit);
        let width = run.length / slots as f32;
        for i in 0..slots.min(limit - sites.len()) {
            if !(high.random_bool(p)
                || task && high.random_bool(p)
                || powered && high.random_bool(p))
            {
                continue;
            }
            // Competing positions *within* one station. Try each at most once
            // when a desk turns away from the wall or equipment blocks a spot.
            let mut xs: [f32; 4] = std::array::from_fn(|j| {
                run.start + width * (i as f32 + (j as f32 + high.random::<f32>()) * 0.25)
            });
            xs.shuffle(high);
            let [along, a, b, c] = xs;
            sites.push(Site {
                wall: run.wall,
                along,
                worktop: Some(Station {
                    support,
                    alternatives: [a, b, c],
                }),
            });
        }
    }
}

// Sample metres of wall, not wall IDs. A wrapped random phase avoids
// privileging the first edge. Jitter spans tidy runs through irregular retrofits.
fn distribute(runs: &[Run], sites: &mut Vec<Site>, limit: usize, rng: &mut ChaCha8Rng) {
    let length: f32 = runs.iter().map(|r| r.length).sum();
    if length <= 0. || sites.len() >= limit {
        return;
    }
    let pitch = metric_quantiles(rng, [1.40, 2.05, 2.65, 3.50, 5.30]);
    let n = ((length / pitch + rng.random::<f32>()) as usize).clamp(1, limit - sites.len());
    let step = length / n as f32;
    let phase = rng.random_range(0.0..length);
    let jitter = rng.random_range(0.09..0.46);

    for i in 0..n {
        let x = (phase + (i as f32 + rng.random_range(-jitter..jitter)) * step).rem_euclid(length);
        let (wall, along) = site(runs, x);
        sites.push(Site {
            wall,
            along,
            worktop: None,
        });
    }
}

// Project the two rotated half-axes once per support. A point-to-footprint
// distance check at the selected site removes the empty wedge of a rotated top.
fn worktops(scene: &IndoorManifest, walls: &[(Transform, f32)]) -> Vec<(Run, usize)> {
    let mut anchors = Vec::new();
    for (support, o) in scene.objects.iter().enumerate().filter(|(_, o)| {
        matches!(
            o.kind,
            ObjectKind::Desk
                | ObjectKind::KitchenCounter
                | ObjectKind::ServiceCounter
                | ObjectKind::Cabinet
        ) && o.support.is_none()
            && !o.neighbor
    }) {
        let top = o.position.y + o.size.y - scene.floor_height(o.position.xz());
        if !(0.55..1.4).contains(&top) {
            continue;
        }
        let rotation = o.transform().rotation;
        let x = rotation * Vec3::X * (0.5 * o.size.x);
        let z = rotation * Vec3::Z * (0.5 * o.size.z);
        for (wall, &(frame, span)) in walls.iter().enumerate() {
            let inverse = frame.rotation.inverse();
            let center = inverse * (o.position - frame.translation);
            let half = (inverse * x).abs() + (inverse * z).abs();
            let depth = center.z - half.z;
            let start = (center.x - half.x + 0.08).max(-span * 0.5 + 0.18);
            let end = (center.x + half.x - 0.08).min(span * 0.5 - 0.18);
            if (-0.02..0.45).contains(&depth) && end - start > 0.08 {
                anchors.push((
                    Run {
                        wall,
                        start,
                        length: end - start,
                    },
                    support,
                ));
            }
        }
    }
    anchors
}

#[cfg(test)]
mod tests;
