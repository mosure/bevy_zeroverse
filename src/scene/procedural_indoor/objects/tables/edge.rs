//! A single finished skin for a one-piece worktop and its backing.
//! The placement outline stays at the widest part of the edge.
use super::{top::TopStock, *};
mod mesh;
mod offset;
use offset::Perimeter;

pub(super) const INTRODUCED: u32 = 475;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeShape {
    Chamfer,
    Roundover,
    Undercut,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct WorktopProfile {
    pub shape: EdgeShape,
    /// Horizontal width lost from the level face, measured normal to each edge.
    pub run_m: f32,
    pub rise_m: f32,
    pub lower_run_m: f32,
    pub lower_rise_m: f32,
    pub backing_bevel_m: f32,
}

pub(super) fn single(o: &IndoorObject, p: &TableProgram) -> bool {
    !matches!(o.variant, SHARED_ROW_VARIANT | BOARDROOM_VARIANT)
        && p.classroom.is_none()
        && p.garden.is_none()
        && dining_linen(o).is_none()
}

/// The sample uses the same physical constraints as the installed mesh.
/// Joined leaves and specialty stock have separate edge programs.
pub fn worktop_profile(o: &IndoorObject, p: &TableProgram) -> Option<WorktopProfile> {
    if !matches!(
        o.kind,
        ObjectKind::Table | ObjectKind::Desk | ObjectKind::CoffeeTable | ObjectKind::SideTable
    ) || !single(o, p)
    {
        return None;
    }
    let outline = outline::sample(o.size.xz() * 0.5, p);
    let limit = Perimeter::new(&outline).limit;
    Some(WorktopProfile::fit(o, p, limit))
}

impl WorktopProfile {
    fn fit(o: &IndoorObject, p: &TableProgram, limit: f32) -> Self {
        let mut rng = stream(product_seed(o), u64::from_le_bytes(*b"RimStock"));
        let roll = rng.random::<f32>();
        let (round, undercut) = match p.top_surface {
            Surface::Wood => (0.46, 0.30),
            Surface::Plastic => (0.52, 0.13),
            _ => (0.21, 0.22),
        };
        let shape = if roll < round {
            EdgeShape::Roundover
        } else if roll < round + undercut {
            EdgeShape::Undercut
        } else {
            EdgeShape::Chamfer
        };
        let (upper, lower) = match shape {
            EdgeShape::Chamfer => (0.34..0.95, 0.001..0.004),
            EdgeShape::Roundover => (0.55..1.0, 0.0015..0.005),
            EdgeShape::Undercut => (0.18..0.46, 0.006..0.010),
        };
        let run_m = (p.edge_bevel * rng.random_range(upper))
            .min(limit)
            .min(0.4 * p.top_thickness);
        let rise_m = if shape == EdgeShape::Roundover {
            run_m
        } else {
            run_m * rng.random_range(0.65..1.28)
        };
        let lower_run_m = f32::min(rng.random_range(lower), 0.78 * limit);
        let lower_rise_m = if shape == EdgeShape::Undercut {
            p.top_thickness * rng.random_range(0.32..0.66)
        } else {
            lower_run_m * rng.random_range(0.66..1.15)
        };
        Self {
            shape,
            run_m,
            rise_m: rise_m.min(0.4 * p.top_thickness),
            lower_run_m,
            lower_rise_m: lower_rise_m.min(p.top_thickness - rise_m - 0.002),
            backing_bevel_m: f32::min(rng.random_range(0.001..0.0035), limit - lower_run_m),
        }
    }
}

#[cfg(test)]
mod tests;
