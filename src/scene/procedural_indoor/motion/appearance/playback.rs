use super::*;
use crate::{
    app::KioskPlayback,
    camera::{update_camera_trajectory, Playback},
};

/// A hard switch on a whole circuit can look like a dropped lighting pass
/// when the kiosk retraces a short clip. Ease just those edges, symmetrically
/// in either direction. The stored curve and capture clock stay untouched.
fn preview_gain(curve: DimmerCurve, t: f32) -> f32 {
    let [start, end] = curve.interval;
    if start != end || curve.restore_interval.is_some_and(|[a, b]| a != b) {
        return curve.multiplier_at(t);
    }
    // A full fade takes about one second at the fastest part of the tour.
    // Overlap the two responses for short pulses. Shrinking the fade to fit
    // the pulse makes a whole circuit blink again at low frame rates.
    let back = curve.restore_interval.map(|[back, _]| back);
    let radius = 0.1_f32.min(start).min(1. - back.unwrap_or(start));
    if radius <= 0. {
        return curve.multiplier_at(t);
    }
    let edge = |at: f32| {
        let x = ((t - at) / (2. * radius) + 0.5).clamp(0., 1.);
        x * x * (3. - 2. * x)
    };
    let weight = edge(start) - back.map_or(0., edge);
    let initial = curve.initial_multiplier();
    initial + (curve.end_multiplier - initial) * weight
}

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
    fn gain(&self, t: f32, fade_switches: bool) -> f32 {
        if fade_switches {
            preview_gain(self.curve, t)
        } else {
            self.curve.multiplier_at(t)
        }
    }
    fn change(&mut self, t: f32, fade_switches: bool) -> Option<f32> {
        let factor = self.gain(t, fade_switches);
        if factor == self.last {
            return None;
        }
        self.last = factor;
        Some(self.rest * factor)
    }
}

#[test]
fn short_switches_keep_their_integrated_power_and_have_no_single_frame_flash() {
    // The shortest generated pulse, near the fastest part of a ping-pong.
    let pulse = DimmerCurve {
        interval: [0.4, 0.4],
        starts_off: true,
        end_multiplier: 1.,
        restore_interval: Some([0.475, 0.475]),
    };
    let at = |t| preview_gain(pulse, t);
    assert_eq!((at(0.), at(1.)), (0., 0.));
    let mut integral = 0.;
    for i in 0..1000 {
        let t = i as f32 / 1000.;
        let v = at(t);
        assert!((0.0..=1.0).contains(&v));
        assert!((v - at(t + 0.04)).abs() <= 0.3);
        assert!((v - at(0.875 - t)).abs() < 1e-5);
        integral += v / 1000.;
    }
    assert!((integral - 0.075).abs() < 1e-5);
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
    kiosk: Option<Res<KioskPlayback>>,
    mut assets: ResMut<Assets<StandardMaterial>>,
    mut rooms: Query<&mut AppearancePlayback>,
) {
    let time = playback.trajectory_progress();
    let fade = kiosk.is_some_and(|k| k.fade_light_switches);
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
            let gain = aperture.source.gain(time, fade);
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
    kiosk: Option<Res<KioskPlayback>>,
    mut lights: Query<(
        &mut DimmedLight,
        &mut Visibility,
        Option<&mut PointLight>,
        Option<&mut SpotLight>,
    )>,
) {
    let t = playback.trajectory_progress();
    let fade = kiosk.is_some_and(|k| k.fade_light_switches);
    for (mut dimmer, mut visibility, point, spot) in &mut lights {
        let was_off = dimmer.last == 0.;
        if let Some(power) = dimmer.change(t, fade) {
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
