//! Reversible changes to emitted RGB on the calibrated scene timeline.
use super::super::{
    architecture,
    layout::{IndoorManifest, ObjectKind},
    materials::{self, screens, variants},
    photometry,
    preparation::SceneGeometry,
};
use super::*;
mod playback;
pub(super) use playback::install;
pub(crate) use playback::AppearancePlayback;

const LIGHT_CONTROLS_VERSION: u32 = 336;
const LAMP_SWITCH_PROBABILITY: f64 = 0.57;
const CIRCUIT_SWITCH_PROBABILITY: f64 = 0.39;

fn circuit_seeds(lighting_seed: u64, version: u32) -> impl Iterator<Item = u64> {
    const DOMAIN: u64 = u64::from_le_bytes(*b"Circuit0");
    // Draw one key per circuit from the room's lighting stream. XORing the
    // circuit index into the room seed swapped schedules between adjacent rooms.
    let mut rng = (version >= LIGHT_CONTROLS_VERSION).then(|| stream(lighting_seed, DOMAIN));
    (0_u64..).map(move |index| match &mut rng {
        Some(rng) => rng.random(),
        None => lighting_seed ^ DOMAIN ^ index,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AppearanceTimeline {
    pub screens: Vec<ScreenChange>,
    pub lights: Vec<LightChange>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenChange {
    pub object_id: usize,
    /// Normalized instant when the next page becomes visible on every camera.
    pub at: f32,
    pub initial_content_seed: u64,
    pub next_page_seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightSource {
    Object(usize),
    /// Index in the room's ceiling fixture installation.
    Ceiling(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightChange {
    pub source: LightSource,
    pub curve: DimmerCurve,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DimmerCurve {
    /// Start and finish of the first change, in normalized scene time. Equal
    /// endpoints describe a switch that takes effect exactly at that instant.
    pub interval: [f32; 2],
    /// Multiplier of the calibrated luminance and flux after the first change.
    pub end_multiplier: f32,
    /// A powered fixture can be switched on during the clip.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub starts_off: bool,
    /// Optional second change back to the initial power, following a hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_interval: Option<[f32; 2]>,
}

impl DimmerCurve {
    pub fn initial_multiplier(self) -> f32 {
        if self.starts_off {
            0.
        } else {
            1.
        }
    }

    pub fn multiplier_at(self, progress: f32) -> f32 {
        fn phase(progress: f32, [begin, end]: [f32; 2]) -> f32 {
            if begin == end {
                return f32::from(progress >= begin);
            }
            ((progress - begin) / (end - begin)).clamp(0., 1.)
        }
        let t = match self.restore_interval {
            Some(restore) if progress >= restore[0] => 1. - phase(progress, restore),
            _ => phase(progress, self.interval),
        };
        let initial = self.initial_multiplier();
        initial + (self.end_multiplier - initial) * t * t * (3. - 2. * t)
    }

    fn sample(seed: u64, fraction: f32, version: u32, switch_probability: f64) -> Option<Self> {
        let mut rng = stream(seed, u64::from_le_bytes(*b"LightDim"));
        if rng.random::<f32>() >= fraction {
            return None;
        }
        let start = rng.random_range(0.08..0.69);
        let duration = rng.random_range(0.08..0.29);
        let end_multiplier = if rng.random_bool(0.68) {
            rng.random_range(0.12..0.78)
        } else {
            rng.random_range(1.10..1.40)
        };
        let mut curve = Self {
            interval: [start, start + duration],
            end_multiplier,
            starts_off: false,
            restore_interval: None,
        };
        if version < LIGHT_CONTROLS_VERSION {
            return Some(curve);
        }
        // Selection and the original dimmer levels are independent of the control type.
        let mut control = stream(seed, u64::from_le_bytes(*b"LightCtl"));
        let switch = control.random_bool(switch_probability);
        if switch {
            curve.starts_off = control.random_bool(0.5);
            curve.end_multiplier = f32::from(curve.starts_off);
            curve.interval[1] = start;
        }
        if control.random_bool(0.36) {
            let onset = control.random_range(0.06..0.40);
            let stop = if switch { onset } else { onset + duration };
            let back = control.random_range(stop + 0.075..0.80);
            let finish = if switch {
                back
            } else {
                back + control.random_range(0.07..0.19)
            };
            curve.interval = [onset, stop];
            curve.restore_interval = Some([back, finish]);
        }
        Some(curve)
    }
}

impl LightSource {
    pub fn dimmer(self, scene: &IndoorManifest) -> Option<DimmerCurve> {
        let lights = &scene.indoor_motion.as_ref()?.appearance.lights;
        lights
            .binary_search_by_key(&self, |l| l.source)
            .ok()
            .map(|i| lights[i].curve)
    }

    /// Shared probes are static across the exposure sequence. Bake the flux
    /// present throughout the sweep; direct illumination follows the live curve.
    pub(crate) fn baked_multiplier(self, scene: &IndoorManifest) -> f32 {
        self.dimmer(scene)
            .map_or(1., |c| c.end_multiplier.min(c.initial_multiplier()))
    }
}

pub(crate) fn display(kind: ObjectKind) -> Option<(Surface, screens::DisplayKind)> {
    use screens::DisplayKind;
    Some(match kind {
        ObjectKind::Laptop | ObjectKind::Monitor => (Surface::Screen, DisplayKind::Desktop),
        ObjectKind::Phone => (Surface::PhoneScreen, DisplayKind::Phone),
        ObjectKind::Display => (Surface::Television, DisplayKind::Television),
        _ => return None,
    })
}

impl ScreenChange {
    fn sample(
        scene: &IndoorManifest,
        obj: &super::super::layout::IndoorObject,
        assembly: &Assembly,
        fraction: f32,
    ) -> Option<Self> {
        let (surface, kind) = display(obj.kind)?;
        let mut rng = stream(obj.seed, u64::from_le_bytes(*b"PageTurn"));
        if rng.random::<f32>() >= fraction {
            return None;
        }
        let ((_, label), _) = assembly
            .parts
            .iter()
            .find(|((s, _), g)| *s == surface && !g.indices.is_empty())?;
        let stock = scene.material_seed();
        let slot = materials::finish_slot(surface, label)
            .filter(|&s| scene.program.is_some() && materials::registered_finish(surface, s));
        let initial_content_seed =
            slot.map_or(stock, |s| variants::content_seed(stock, surface, s));
        (!screens::parameters_for(initial_content_seed, kind).dormant).then(|| Self {
            object_id: obj.id,
            at: rng.random_range(0.16..0.85),
            initial_content_seed,
            next_page_seed: rng.random(),
        })
    }
}

impl AppearanceTimeline {
    pub fn is_empty(&self) -> bool {
        self.lights.is_empty() && self.screens.is_empty()
    }

    pub(super) fn sample(
        scene: &IndoorManifest,
        geometry: &SceneGeometry,
        policy: &IndoorMotionConfig,
    ) -> Self {
        let mut timeline = Self::default();
        if scene.generator_version < super::TEMPORAL_PROGRAM_VERSION
            || (policy.screen_change_fraction == 0. && policy.light_change_fraction == 0.)
        {
            return timeline;
        }
        for (obj, assembly) in scene.objects.iter().zip(&geometry.objects) {
            if policy.screen_change_fraction > 0. {
                if let Some(change) =
                    ScreenChange::sample(scene, obj, assembly, policy.screen_change_fraction)
                {
                    timeline.screens.push(change);
                }
            }
            if policy.light_change_fraction > 0.
                && photometry::is_lamp_at(obj.kind, scene.generator_version)
                && photometry::lamp(scene, obj).lumens > 0.
            {
                if let Some(curve) = DimmerCurve::sample(
                    obj.seed ^ photometry::lighting_seed(scene).rotate_left(21),
                    policy.light_change_fraction,
                    scene.generator_version,
                    LAMP_SWITCH_PROBABILITY,
                ) {
                    timeline.lights.push(LightChange {
                        source: LightSource::Object(obj.id),
                        curve,
                    });
                }
            }
        }
        if policy.light_change_fraction > 0. {
            let positions = architecture::fixture_positions(scene);
            let seed = photometry::lighting_seed(scene);
            // Reuse the actual installation wiring, including switches for joined rooms.
            let wiring = scene
                .domain()
                .and_then(|d| d.photometry.ceiling_circuits.as_ref());
            let circuit_count = wiring.map_or(2, |w| w.circuits.len());
            let circuits: Vec<_> = circuit_seeds(seed, scene.generator_version)
                .take(circuit_count)
                .map(|key| {
                    DimmerCurve::sample(
                        key,
                        policy.light_change_fraction,
                        scene.generator_version,
                        CIRCUIT_SWITCH_PROBABILITY,
                    )
                })
                .collect();
            for (i, p, _, _) in architecture::powered_ceiling_fixtures(scene, &positions) {
                let circuit = wiring.map_or_else(
                    || Some(usize::from(p.z > scene.room_size.z * 0.5)),
                    |w| w.mount_circuits.get(i).copied(),
                );
                if let Some(curve) = circuit.and_then(|id| circuits.get(id)).copied().flatten() {
                    timeline.lights.push(LightChange {
                        source: LightSource::Ceiling(i),
                        curve,
                    });
                }
            }
        }
        timeline
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod capture_test;
