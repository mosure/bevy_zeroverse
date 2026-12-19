//! Shared perimeter frames and candidate centre intervals for wall installations.
//! These only guide sampling. Final admission checks the real local floor, trim,
//! three-dimensional openings, equipment and all previously admitted objects.
use super::*;
use crate::scene::procedural_indoor::architecture::facade::FacadeSide;

pub(super) fn installation_walls(scene: &IndoorManifest) -> Vec<(Transform, f32)> {
    if let Some(e) = &scene.envelope {
        e.walls
            .iter()
            .map(|w| {
                let a = e.footprint[w.edge];
                let b = e.footprint[(w.edge + 1) % e.footprint.len()];
                (e.wall_transform(w.edge), a.distance(b))
            })
            .collect()
    } else {
        FacadeSide::ALL
            .into_iter()
            .map(|s| (s.transform(scene.room_size), s.span(scene.room_size)))
            .collect()
    }
}

pub(super) struct Run {
    pub wall: usize,
    pub start: f32,
    pub length: f32,
}

/// Take mounting space out of a run before sampling a picture width.
/// The band can include extra depth for foliage or the panel's sight line.
/// Project *both* axes of a world box onto the wall, including bevelled walls.
pub(super) fn vacant(
    scene: &IndoorManifest,
    walls: &[(Transform, f32)],
    structure: &[(Vec3, Vec3)],
    bottom: f32,
    height: f32,
    depth: f32,
    width: f32,
) -> Vec<Run> {
    let openings = courses(scene, walls, bottom + height * 0.5, height * 0.5, 0.19);
    let in_band = |&(a, b): &(Vec3, Vec3)| a.y < bottom + height + 0.09 && b.y > bottom - 0.09;
    let bounds = structure
        .iter()
        .copied()
        .chain(scene.objects.iter().map(IndoorObject::bounds))
        .filter(in_band)
        .map(|(a, b)| ((a + b) * 0.5, (b - a) * 0.5))
        .collect::<Vec<_>>();
    let mut free = Vec::new();
    let mut cuts = Vec::new();
    let mut current = None;
    for span in openings.into_iter().filter(|s| s.length >= width) {
        let wall = span.wall;
        if current != Some(wall) {
            let tf = walls[wall].0;
            let x = tf.rotation * Vec3::X;
            let z = tf.rotation * Vec3::Z;
            current = Some(wall);
            cuts.clear();
            for &(p, h) in &bounds {
                let delta = p - tf.translation;
                let inset = z.dot(delta);
                let extent = z.abs().dot(h);
                if inset - extent < depth && inset + extent > -0.07 {
                    let center = x.dot(delta);
                    let half = x.abs().dot(h) + 0.13;
                    cuts.push((center - half, center + half));
                }
            }
            cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        let mut start = span.start;
        let end = start + span.length;
        for &(left, right) in &cuts {
            if left >= end {
                break;
            }
            if left - start >= width {
                free.push(Run {
                    wall,
                    start,
                    length: left - start,
                });
            }
            start = start.max(right);
        }
        if end - start >= width {
            free.push(Run {
                wall,
                start,
                length: end - start,
            });
        }
    }
    free
}

/// Shared final admission for a large mounted work, indoors or under a canopy.
/// The projected intervals are a guide. Check the actual backing, aperture
/// heights, trim and the assembled object's world envelope before committing.
pub(super) fn clear(
    scene: &IndoorManifest,
    structure: &[(Vec3, Vec3)],
    object: &IndoorObject,
) -> bool {
    let (lo, hi) = object.bounds();
    // A new proposal has the next unused ID. When sizing an existing
    // work, exclude only the reservation it is replacing.
    scene.wall_attachment_clear(object)
        && !scene.blocked_front(object)
        && !structure
            .iter()
            .copied()
            .chain(
                scene
                    .objects
                    .iter()
                    .filter(|o| o.id != object.id)
                    .map(IndoorObject::bounds),
            )
            .any(|(a, b)| {
                lo.cmplt(b + Vec3::splat(0.08)).all() && hi.cmpgt(a - Vec3::splat(0.08)).all()
            })
}

/// Margin is measured from each wall end and aperture to the proposed centre.
/// The entire vertical band must be free at the nominal mounting elevation.
pub(super) fn courses(
    scene: &IndoorManifest,
    walls: &[(Transform, f32)],
    center: f32,
    half: f32,
    margin: f32,
) -> Vec<Run> {
    let mut runs = Vec::with_capacity(walls.len());
    let mut cuts = Vec::new();
    for (wall, &(_, span)) in walls.iter().enumerate() {
        let end = span * 0.5 - margin;
        if end <= 0. {
            continue;
        }
        cuts.clear();
        if let Some(e) = &scene.envelope {
            for (lo, hi) in e.walls[wall].aperture_bounds() {
                if lo.y < center + half + 0.05 && hi.y > center - half - 0.05 {
                    cuts.push((lo.x - margin, hi.x + margin));
                }
            }
        }
        cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut start = -end;
        for &(left, right) in &cuts {
            if start < left.min(end) {
                runs.push(Run {
                    wall,
                    start,
                    length: left.min(end) - start,
                });
            }
            start = start.max(right);
        }
        if start < end {
            runs.push(Run {
                wall,
                start,
                length: end - start,
            });
        }
    }
    runs
}

/// Map one continuous distance onto the usable wall runs. Absorb any
/// floating-point residual in the last run rather than retrying the draw.
pub(super) fn site(runs: &[Run], x: f32) -> (usize, f32) {
    let (i, along) = locate(runs, x);
    (runs[i].wall, along)
}

/// Like site but retain the index of the particular uninterrupted span.
pub(super) fn locate(runs: &[Run], mut x: f32) -> (usize, f32) {
    for (i, run) in runs.iter().enumerate() {
        if x < run.length {
            return (i, run.start + x);
        }
        x -= run.length;
    }
    let last = runs.last().expect("positive available wall length");
    (runs.len() - 1, last.start + last.length)
}
