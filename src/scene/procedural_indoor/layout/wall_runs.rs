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
pub(super) fn site(runs: &[Run], mut x: f32) -> (usize, f32) {
    for run in runs {
        if x < run.length {
            return (run.wall, run.start + x);
        }
        x -= run.length;
    }
    let last = runs.last().expect("positive available wall length");
    (last.wall, last.start + last.length)
}
