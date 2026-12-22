//! The occupied floor is the metric datum for cameras, people and furniture.
//! Build the whole neighborhood in street coordinates, then place it once.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::construction::EXTERIOR_APRON_Y, layout::IndoorLayout,
};

pub(crate) const VERSION: u32 = 559;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Elevation {
    pub storeys: u8,
    pub rise: f32,
    /// Space reserved above the occupied floor for distant buildings.
    /// None leaves distant views to the individual parcels and tree belts.
    pub street: Option<f32>,
    /// Shared across the plots on this street. Independent Bernoulli
    /// trials at a fixed rate put PV in almost every neighbourhood.
    pub solar_fraction: f32,
}

impl Elevation {
    pub fn sample(scene: &IndoorManifest, building_fraction: f32) -> Self {
        let Some(e) = &scene.envelope else {
            return Self::default();
        };
        if scene.generator_version < VERSION
            || scene.layout == IndoorLayout::Courtyard
            || e.courtyard.is_some()
            || e.walls.iter().any(|w| w.open_frontage.is_some())
            || !(e.walls.iter().any(|w| w.aperture_bounds().next().is_some())
                || scene
                    .adjoining_elevation
                    .as_ref()
                    .is_some_and(|a| a.windows.is_some()))
        {
            return Self::default();
        }
        // Street access is common for retail. Offices and circulation spaces
        // recur on many floors. Keep both possibilities in every closed use.
        use IndoorLayout::*;
        let weight = match scene.layout {
            Conference | OpenOffice | Coworking | ElevatorLanding | StairHall => 0.54,
            Workshop | Cafe | Restaurant | GroceryStore | ClothingStore | Showroom | Laundromat
            | Gymnasium => 0.14,
            _ => 0.34,
        };
        let density = building_fraction - 0.56;
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"ElevLot1"));
        if r.random::<f32>() < weight + 0.31 * density {
            let choice = r.random::<f32>() + 0.18 * density;
            let storeys = if choice < 0.50 {
                1
            } else if choice < 0.88 {
                2
            } else {
                3
            };
            let rise = r.random_range(2.83_f32..3.85) * f32::from(storeys);
            Self {
                storeys,
                rise,
                street: Some(4.85),
                solar_fraction: 0.41 * r.random_range(-0.24_f32..1.).max(0.).powi(2),
            }
        } else {
            // A street across the way is also possible at ground level.
            // Preserve open campuses, particularly in greener districts.
            let mut edge = stream(scene.seed, u64::from_le_bytes(*b"FarShops"));
            Self {
                street: (edge.random::<f32>() < 0.27 * building_fraction)
                    .then(|| edge.random_range(6.15..9.85)),
                ..Self::default()
            }
        }
    }

    // The mesh is an inscribed sphere. At a lower grade the available
    // footprint shrinks, even though there is more room above the eaves.
    pub fn outer_radius(self, scene: &IndoorManifest) -> f32 {
        let sky = super::super::background::radius(scene) * 0.965;
        let Some(eaves) = self.street else { return sky };
        (sky * sky - (self.rise + 0.30).max(eaves + 0.45).powi(2))
            .max(0.)
            .sqrt()
    }

    pub fn radius(self, scene: &IndoorManifest) -> f32 {
        self.outer_radius(scene) - if self.street.is_some() { 3.4 } else { 0. }
    }

    pub fn place(self, a: &mut Assembly, foundation: Vec<[Vec3; 2]>) {
        if self.storeys == 0 {
            return;
        }
        for g in a.parts.values_mut() {
            for p in &mut g.positions {
                p[1] -= self.rise;
            }
        }
        // The landscape owns the exact contact edges, including every
        // stepped return of the adjoining room. The apron owns their top.
        let label = super::super::super::materials::exterior::ground::Cover::Slab.label("floor");
        let base = a.part(Surface::Concrete, &label);
        for [a, b] in foundation {
            let top = |p: Vec3| p.with_y(EXTERIOR_APRON_Y);
            let bottom = |p: Vec3| p.with_y(p.y - self.rise);
            base.metric_quad([bottom(a), bottom(b), top(b), top(a)], Vec3::Y.cross(b - a));
        }
    }
}

#[cfg(test)]
mod tests;
