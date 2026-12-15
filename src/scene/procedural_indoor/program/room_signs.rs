//! Fixed suite identification. The captured program owns the printed number,
//! its destination and its mounting face, even as the adjacent door moves.
use super::{hallway, IndoorLayout, IndoorManifest, IndoorProgram, Partition};
use crate::scene::procedural_indoor::{materials::Surface, objects::Assembly};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

mod fit;
#[cfg(test)]
mod tests;

pub(crate) const VERSION: u32 = 359;
pub(crate) const CAPACITY: usize = 8; // Four frontage bays per side of a hall.
pub(crate) const SLOT: usize = 2216;
const FACE: &str = "room_sign#finish2216#uv_local";
const LABEL: &str = "room_sign";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mount {
    Wall,
    Glass,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoomSign {
    /// Index of the suite's doorway in the program's partitions.
    pub partition: usize,
    /// Index of the room identified by the number in the program's zones.
    pub zone: usize,
    pub number: u16,
    pub mount: Mount,
    /// Point on the actual wall or glass face, in room-local metres.
    pub contact: Vec3,
    /// Points towards the reader in the corridor.
    pub normal: Vec3,
    /// Width, height and thickness in metres, in the plaque's local axes.
    pub size: Vec3,
}

pub(crate) fn install(scene: &mut IndoorManifest) {
    if scene.layout == IndoorLayout::Hallway && scene.generator_version >= VERSION {
        let signs = fit::sample(scene);
        if let Some(p) = &mut scene.program {
            p.room_signs = signs;
        }
    }
}

/// A two-by-four print sheet. A six-pixel gutter keeps smaller mips independent.
pub(crate) fn print_rect(tile: usize) -> [u32; 4] {
    [
        128 * (tile as u32 % 2) + 6,
        64 * (tile as u32 / 2) + 6,
        116,
        52,
    ]
}

impl RoomSign {
    pub(crate) fn build(&self, a: &mut Assembly, tile: usize) {
        let right = Vec3::Y.cross(self.normal);
        let half = self.size.truncate() * 0.5;
        let bevel = (self.size.z * 0.22).min(0.002);
        let ring = |half: Vec2, z: f32| {
            [
                Vec2::new(-1., -1.),
                Vec2::new(1., -1.),
                Vec2::ONE,
                Vec2::new(-1., 1.),
            ]
            .map(|q| self.contact + right * half.x * q.x + Vec3::Y * half.y * q.y + self.normal * z)
        };
        // Seat the opaque adhesive/back plate 0.4 mm into its backing. The
        // underside seen through clear glazing has its own distinct plane.
        let back = ring(half, -0.0004);
        let shoulder = ring(half, self.size.z - bevel);
        let face = ring(half - Vec2::splat(bevel), self.size.z);
        let edge = a.part(
            match self.mount {
                Mount::Wall => Surface::Metal,
                Mount::Glass => Surface::Plastic,
            },
            LABEL,
        );
        edge.metric_quad(back, -self.normal);
        for (i, out) in [-Vec3::Y, right, Vec3::Y, -right].into_iter().enumerate() {
            let j = (i + 1) % 4;
            edge.metric_quad([back[i], back[j], shoulder[j], shoulder[i]], out);
            edge.metric_quad(
                [shoulder[i], shoulder[j], face[j], face[i]],
                out + self.normal,
            );
        }
        let [x, y, w, h] = print_rect(tile);
        let uv =
            [[x, y + h], [x + w, y + h], [x + w, y], [x, y]].map(|q| q.map(|n| n as f32 / 256.));
        a.part(Surface::PrintedPaper, FACE)
            .vertex_quad(face, [self.normal; 4], uv);
    }
}

pub(super) fn validate(program: &IndoorProgram, scene: &IndoorManifest) -> Result<(), String> {
    if program.room_signs.len() > CAPACITY
        || scene.layout != IndoorLayout::Hallway
        || scene.generator_version < VERSION
        || program
            .zones
            .first()
            .is_none_or(|h| h.activity != IndoorLayout::Hallway)
    {
        return Err("invalid suite sign program".into());
    }
    for (i, s) in program.room_signs.iter().enumerate() {
        if !fit::valid(program, scene, s)
            || program.room_signs[..i]
                .iter()
                .any(|p| p.number == s.number || p.zone == s.zone || p.partition == s.partition)
        {
            return Err(format!(
                "invalid mounting, destination or room number for sign {}",
                s.number
            ));
        }
    }
    Ok(())
}
