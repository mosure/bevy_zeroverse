//! A flush replacement installation terminating at the boundaries of an enclosed bay.
use crate::scene::procedural_indoor::{
    layout::{stream, IndoorManifest, ObjectKind},
    materials::Surface,
    objects::public::workbench::Bench,
    program::{topology::RoomTopology, IndoorProgram},
};
use bevy::math::Affine2;
use bevy::prelude::*;
use rand::{seq::IteratorRandom, Rng};
use serde::{Deserialize, Serialize};

/// Resolve wear at the actual installed benches. Upper decks have a separate
/// surface. Decorative supported stock in another room cannot change this slab.
pub(crate) fn finish_workshop_floors(scene: &mut IndoorManifest) {
    if scene.floor_style != 1 || scene.generator_version < 433 {
        return;
    }
    let Some(program) = scene.program.as_ref() else {
        return;
    };
    let Some(shell) = scene.envelope.as_ref() else {
        return;
    };
    let mut demand = [0_u8; 16]; // bounded by IndoorProgram::validate
    for o in scene.objects.iter().filter(|o| !o.neighbor) {
        let (bench, heavy) = match o.kind {
            ObjectKind::Workbench => (o, Bench::sample(o).vise.is_some()),
            ObjectKind::TimberOffcut => {
                let Some(b) = o
                    .support
                    .and_then(|i| scene.objects.get(i))
                    .filter(|b| b.kind == ObjectKind::Workbench && !b.neighbor)
                else {
                    continue;
                };
                (b, true)
            }
            _ => continue,
        };
        let at = bench.position.xz();
        if (shell.floor_height(at) - bench.position.y).abs() > 0.035 {
            continue;
        }
        if let Some(zone) = program
            .zones
            .iter()
            .position(|z| at.cmpge(z.min).all() && at.cmplt(z.max).all())
        {
            demand[zone] = demand[zone].max(if heavy { 2 } else { 1 });
        }
    }
    let program = scene.program.as_mut().unwrap();
    program.workshop_floor_zones.clear();
    for (zone, level) in demand.into_iter().enumerate().filter(|(_, l)| *l > 0) {
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"ShopWear") ^ zone as u64);
        if rng.random_bool(if level == 2 { 0.90 } else { 0.35 }) {
            if let Some(refit) = program.floor_refit.as_mut().filter(|f| f.zone == zone) {
                refit.surface = Surface::Concrete;
            } else {
                program.workshop_floor_zones.push(zone);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorRefit {
    pub zone: usize,
    pub surface: Surface,
    pub heading_radians: f32,
    pub origin_m: Vec2,
}

impl FloorRefit {
    pub(crate) const LABEL: &'static str = "floor#refit";

    pub(crate) fn sample(scene: &IndoorManifest) -> Option<Self> {
        let program = scene.program.as_ref()?;
        let shell = scene.envelope.as_ref()?;
        if program.zones.len() < 2
            || program.partitions.is_empty()
            || !shell.floor_patches.is_empty()
            || shell.courtyard.is_some()
        {
            return None;
        }
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"NewFloor"));
        if !rng.random_bool(0.52) {
            return None;
        }
        let topology = scene.room_topology();
        let zone = (0..program.zones.len())
            .filter(|&i| {
                Self::enclosed_zone(&topology, i)
                    && program.zones[i].activity
                        != crate::scene::procedural_indoor::layout::IndoorLayout::Hallway
            })
            .choose(&mut rng)?;
        let surface = if rng.random_bool(0.55) {
            Surface::Concrete
        } else {
            Surface::Floor
        };
        let room = &program.zones[zone];
        let origin_m = (room.min + room.max) * 0.5
            + Vec2::new(rng.random_range(-0.8..0.8), rng.random_range(-0.8..0.8));
        Some(Self {
            zone,
            surface,
            origin_m,
            heading_radians: room.orientation + rng.random_range(-0.12..0.12),
        })
    }

    fn enclosed_zone(topology: &RoomTopology, zone: usize) -> bool {
        topology.portals.iter().any(|p| p.regions.contains(&zone))
            && !topology
                .open_connections
                .iter()
                .any(|p| p.regions.contains(&zone))
    }

    pub(crate) fn enclosed(self, topology: &RoomTopology) -> bool {
        Self::enclosed_zone(topology, self.zone)
    }

    pub(crate) fn valid(self, program: &IndoorProgram) -> bool {
        self.zone < program.zones.len()
            && matches!(self.surface, Surface::Concrete | Surface::Floor)
            && self.heading_radians.is_finite()
            && self.origin_m.is_finite()
    }

    pub(crate) fn mapping(self) -> Affine2 {
        Affine2::from_angle(self.heading_radians)
            * Affine2::from_translation(Vec2::new(-self.origin_m.x, self.origin_m.y))
    }
}
