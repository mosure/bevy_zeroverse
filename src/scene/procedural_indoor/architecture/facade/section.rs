//! Keep the shortened ends of recorded installations. Fitted stock meets
//! the adjoining member across its cut face, including in a hinged sash.
use super::{Facade, FITTED_SECTIONS};
use crate::scene::procedural_indoor::geometry::{
    stock::{CutSection, GrainAxis, TimberCuts},
    Geometry,
};
use bevy::prelude::*;

#[derive(Clone, Copy)]
pub(super) enum Run {
    Post,
    Rail,
}

pub(super) const MILLED: u32 = 537;

impl Run {
    fn grain(self) -> GrainAxis {
        match self {
            Self::Post => GrainAxis::Y,
            Self::Rail => GrainAxis::X,
        }
    }
}

pub(super) struct Joint {
    butt: bool,
    charts: Option<TimberCuts>,
}

impl Joint {
    pub(super) fn for_version(version: u32, f: &Facade) -> Self {
        let charts = f.joinery.as_ref().filter(|_| version >= 530).map(|j| {
            TimberCuts::new(
                j.identity,
                u64::from_le_bytes(*b"WinStock") ^ (f.side as u64),
            )
        });
        Self {
            butt: version >= FITTED_SECTIONS,
            charts,
        }
    }

    pub(super) fn frame(
        &mut self,
        mesh: &mut Geometry,
        run: Run,
        size: Vec3,
        tf: Transform,
        bead: Option<Vec2>,
    ) {
        const EASE: f32 = 0.0025;
        if bead.is_some() {
            let origin = self.charts.as_mut().map_or(Vec2::ZERO, TimberCuts::origin);
            CutSection {
                grain: run.grain(),
                radius: EASE,
            }
            .extrude(mesh, size, tf, origin, bead);
        } else {
            let end = match run {
                Run::Post => 0.,
                Run::Rail => 0.002,
            };
            self.cut(mesh, run, size, tf, EASE, end);
        }
    }

    pub(super) fn cut(
        &mut self,
        mesh: &mut Geometry,
        run: Run,
        mut size: Vec3,
        tf: Transform,
        radius: f32,
        legacy_allowance: f32,
    ) {
        if !self.butt {
            match run {
                Run::Post => size.y -= legacy_allowance,
                Run::Rail => size.x -= legacy_allowance,
            }
            if size.min_element() > 0.0001 {
                mesh.cuboid(size, radius, tf);
            }
            return;
        }
        if size.min_element() <= 0.0001 {
            return;
        }
        let grain = run.grain();
        let origin = self.charts.as_mut().map_or(Vec2::ZERO, TimberCuts::origin);
        CutSection { grain, radius }.build(mesh, size, tf, origin);
    }
}

#[cfg(test)]
mod tests;
