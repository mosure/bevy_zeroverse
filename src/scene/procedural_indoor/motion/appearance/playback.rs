use super::*;
use crate::camera::{update_camera_trajectory, Playback};

/// One component per active room. The material handle is private to the animated
/// screen or aperture and remains valid while an annotation replaces its mesh material.
#[derive(Component, Default)]
pub(crate) struct AppearancePlayback {
    screens: Vec<Screen>,
    apertures: Vec<Aperture>,
}
struct Screen {
    change: ScreenChange,
    material: Handle<StandardMaterial>,
    pages: [Handle<Image>; 3],
    showing: usize,
}
struct Aperture {
    source: DimmedLight,
    material: Handle<StandardMaterial>,
    emission: LinearRgba,
}

#[derive(Component)]
pub(crate) struct DimmedLight {
    curve: DimmerCurve,
    rest: f32,
    last: f32,
}
impl DimmedLight {
    fn new(curve: DimmerCurve, rest: f32) -> Self {
        Self {
            curve,
            rest,
            last: curve.initial_multiplier(),
        }
    }
    fn change(&mut self, t: f32) -> Option<f32> {
        let factor = self.curve.multiplier_at(t);
        if factor == self.last {
            return None;
        }
        self.last = factor;
        Some(self.rest * factor)
    }
}

impl LightSource {
    /// Initialize the physical light before its very first extraction, including
    /// for a prefetched room whose switch starts open.
    pub(crate) fn bind_light(
        self,
        scene: &IndoorManifest,
        power: &mut f32,
    ) -> Option<(DimmedLight, Visibility)> {
        let dimmer = DimmedLight::new(self.dimmer(scene)?, *power);
        *power *= dimmer.last;
        Some((dimmer, light_visibility(*power)))
    }
}

fn scaled_emission(c: LinearRgba, gain: f32) -> LinearRgba {
    LinearRgba::new(c.red * gain, c.green * gain, c.blue * gain, c.alpha)
}

// This visibility belongs only to the analytic light entity. The physical
// fixture mesh remains present in RGB, silhouettes and every geometry target.
fn light_visibility(power: f32) -> Visibility {
    if power == 0. {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    }
}

impl AppearancePlayback {
    pub(crate) fn screen(
        &mut self,
        change: ScreenChange,
        material: Handle<StandardMaterial>,
        pages: [Handle<Image>; 3],
    ) {
        self.screens.push(Screen {
            change,
            material,
            pages,
            showing: 0,
        });
    }
    pub(crate) fn aperture(
        &mut self,
        curve: DimmerCurve,
        material: Handle<StandardMaterial>,
        aperture: &mut StandardMaterial,
    ) {
        let emission = aperture.emissive;
        if curve.starts_off {
            aperture.emissive = scaled_emission(emission, 0.);
        }
        self.apertures.push(Aperture {
            source: DimmedLight::new(curve, 1.),
            material,
            emission,
        });
    }
}
pub(crate) fn install(app: &mut App) {
    app.add_systems(
        Update,
        (
            materials.run_if(any_with_component::<AppearancePlayback>),
            lights.run_if(any_with_component::<DimmedLight>),
        )
            .after(update_camera_trajectory),
    );
}
fn materials(
    playback: Res<Playback>,
    mut assets: ResMut<Assets<StandardMaterial>>,
    mut rooms: Query<&mut AppearancePlayback>,
) {
    let time = playback.trajectory_progress();
    for mut room in &mut rooms {
        for screen in &mut room.screens {
            let page = screen.change.page_index_at(time);
            if page == screen.showing {
                continue;
            }
            let Some(mut mat) = assets.get_mut(&screen.material) else {
                continue;
            };
            mat.emissive_texture = Some(screen.pages[page].clone());
            screen.showing = page;
        }
        for aperture in &mut room.apertures {
            let gain = aperture.source.curve.multiplier_at(time);
            if gain == aperture.source.last {
                continue;
            }
            let Some(mut material) = assets.get_mut(&aperture.material) else {
                continue;
            };
            material.emissive = scaled_emission(aperture.emission, gain);
            aperture.source.last = gain;
        }
    }
}
fn lights(
    playback: Res<Playback>,
    mut lights: Query<(
        &mut DimmedLight,
        &mut Visibility,
        Option<&mut PointLight>,
        Option<&mut SpotLight>,
    )>,
) {
    let t = playback.trajectory_progress();
    for (mut dimmer, mut visibility, point, spot) in &mut lights {
        let was_off = dimmer.last == 0.;
        if let Some(power) = dimmer.change(t) {
            if was_off != (power == 0.) {
                *visibility = light_visibility(power);
            }
            if let Some(mut light) = point {
                light.intensity = power;
            }
            if let Some(mut light) = spot {
                light.intensity = power;
            }
        }
    }
}
