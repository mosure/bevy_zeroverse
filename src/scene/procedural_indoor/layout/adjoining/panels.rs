//! A fitted run of full-height boards below a dado line. The plan is
//! derived from the building, independent of furnishing, poses and cameras.
use super::super::{stream, IndoorManifest};
use crate::scene::procedural_indoor::{
    envelope::lining::{LiningStock, WallLining},
    materials::variants,
};
use bevy::prelude::Vec2;
use rand::Rng;

// Bound the additional joinery in a long concourse. A module needs one
// panel and three narrow strips for its joint, before window cuts.
const MAX_BOARDS: usize = 36;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct AdjoiningPanels {
    pub edge: usize,
    pub return_edge: Option<usize>,
    pub board: WallLining,
}

impl AdjoiningPanels {
    pub(crate) const VERSION: u32 = 543;

    pub(crate) fn sample(scene: &IndoorManifest, outline: &[Vec2]) -> Option<Self> {
        if scene.generator_version < Self::VERSION {
            return None;
        }
        let elevation = scene.adjoining_elevation.as_ref()?;
        let shell = scene.envelope.as_ref()?;
        let mut placement = stream(scene.seed, u64::from_le_bytes(*b"BayPanel"));
        if !placement.random_bool(0.49) {
            return None;
        }

        // Sometimes keep the stock the installer used on the other side.
        // A different cut changes the joints, never the pitch or the height.
        let mut stock = stream(scene.seed, u64::from_le_bytes(*b"BayStock"));
        let repeat = shell
            .walls
            .iter()
            .filter_map(|wall| wall.lining)
            .find(|s| s.courses.is_none() && !s.stock.is_masonry())
            .filter(|_| stock.random_bool(0.64));
        let mut board = repeat.unwrap_or_else(|| {
            use LiningStock::*;
            let (surface, height, width, joint, depth) = match stock.random_range(0..10) {
                0..=3 => (Veneer, 0.76..1.61, 0.34..1.22, 0.004..0.013, 0.002..0.007),
                4..=6 => (
                    CeramicSlab,
                    0.70..1.86,
                    0.46..1.48,
                    0.003..0.009,
                    0.0015..0.004,
                ),
                _ => (
                    AcousticFabric,
                    1.11..2.19,
                    0.41..1.32,
                    0.005..0.017,
                    0.003..0.009,
                ),
            };
            WallLining {
                stock: surface,
                height_m: stock.random_range(height),
                module_width_m: stock.random_range(width),
                phase: 0.,
                joint_width_m: stock.random_range(joint),
                joint_depth_m: stock.random_range(depth),
                finish_slot: stock.random_range(0..variants::COUNT),
                courses: None,
            }
        });
        board.phase = stock.random();

        // Count clear frontage, including the area under a high sill.
        // Do not select the wall straight across from the doorway by default.
        let mut weight = 0.;
        let mut chosen = None;
        let cost = |edge: usize| {
            let p = outline[edge];
            let q = outline[(edge + 1) % outline.len()];
            let width = p.distance(q);
            let height = board.installed_height(scene.ceiling_height(p), scene.ceiling_height(q));
            let area = width * height;
            let glazed: f32 = elevation
                .windows
                .as_ref()
                .filter(|w| w.edge == edge)
                .into_iter()
                .flat_map(|w| &w.facade.openings)
                .map(|o| (o.max.x - o.min.x) * (o.max.y.min(height) - o.min.y).max(0.))
                .sum();
            let free = area - glazed;
            let count = (width / board.module_width_m).ceil() as usize + 1;
            (width >= 1.14 && free >= 1.05 && free >= 0.42 * area && count <= MAX_BOARDS)
                .then_some((count, free.sqrt()))
        };
        for edge in 1..outline.len() {
            let Some((n, score)) = cost(edge) else {
                continue;
            };
            weight += score;
            if placement.random_range(0.0..weight) < score {
                chosen = Some((edge, n));
            }
        }
        let (edge, n) = chosen?;
        let return_edge = if placement.random_bool(0.39) {
            let mut sides = [edge - 1, edge + 1];
            if placement.random() {
                sides.reverse();
            }
            sides.into_iter().find(|&k| {
                k > 0 && k < outline.len() && cost(k).is_some_and(|(m, _)| n + m <= MAX_BOARDS)
            })
        } else {
            None
        };
        Some(Self {
            edge,
            return_edge,
            board,
        })
    }

    pub(crate) fn at(self, edge: usize, outline: &[Vec2]) -> Option<WallLining> {
        if edge == self.edge {
            return Some(self.board);
        }
        if Some(edge) != self.return_edge {
            return None;
        }
        // Chart coordinates start at each wall's midpoint. Unfold the corner
        // so the offcut continues with the correct width on the return.
        let width = |i: usize| outline[i].distance(outline[(i + 1) % outline.len()]);
        let delta = (width(self.edge) + width(edge)) * if edge > self.edge { -0.5 } else { 0.5 };
        let phase = (self.board.phase + delta / self.board.module_width_m).rem_euclid(1.);
        Some(WallLining {
            phase,
            ..self.board
        })
    }
}
