//! A fixed incident-light reading for the whole rig. Looking at rendered
//! pixels here would let a passing person, a painted wall or a turn towards
//! a window change the appearance of the same surface between observations.
use super::*;
use crate::scene::procedural_indoor::{photometry::lighting_seed, IndoorQuality};
use bevy::color::Xyza;

// Bevy 0.20's global color grading parameterizes the white point relative to D65.
const D65: Vec2 = Vec2::new(0.31272, 0.32903);

fn unit_y(rgb: Vec3) -> Vec3 {
    let y = rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    if y > 0. && y.is_finite() && rgb.min_element() >= 0. {
        rgb / y
    } else {
        Vec3::ONE
    }
}

fn reading(rgb: Vec3, strength: f32) -> Vec2 {
    if !rgb.is_finite() || rgb.min_element() < 0. || rgb.max_element() <= 0. {
        return Vec2::ZERO;
    }
    let rgb = rgb / rgb.max_element();
    let xyz = Xyza::from(LinearRgba::rgb(rgb.x, rgb.y, rgb.z));
    let xy = Vec2::new(xyz.x, xyz.y) / (xyz.x + xyz.y + xyz.z);
    // Bound the adaptation as one vector so extreme lamp colors retain
    // their hue. Do not amplify roundoff around the neutral white point.
    let shift = ((xy - D65) * strength).clamp_length_max(0.105);
    if shift.length_squared() < 1e-8 {
        return Vec2::ZERO;
    }
    Vec2::new(-shift.x, shift.y)
}

impl IndoorManifest {
    /// Bevy temperature and tint offsets for automatic display output only.
    /// Meter the same fixtures and apertures as the room EV calculation.
    pub(crate) fn auto_white_balance(&self, quality: IndoorQuality, electric: Vec3) -> Vec2 {
        if self.generator_version < 495 {
            return Vec2::ZERO;
        }
        let Some(p) = self.domain().map(|d| &d.photometry) else {
            return Vec2::ZERO;
        };
        let Some(meter) = p.meter else {
            return Vec2::ZERO;
        };
        let mut incident = meter.electric_lux * unit_y(electric)
            + meter.diffuse_daylight_lux * unit_y(p.sky_radiance);
        if quality.shadows() && meter.direct_daylight_lux > 0. {
            let sun = architecture::sun_color(self).to_linear();
            // A sun patch occupies a small fraction of the interior and can
            // be much brighter than the background used as a neutral reference.
            incident +=
                0.4 * meter.direct_daylight_lux * unit_y(Vec3::new(sun.red, sun.green, sun.blue));
        }
        // A dedicated lighting stream preserves the sampled rig, poses and
        // material recipes. Retain a tail of less adapted, strongly lit rooms.
        let mut rng = stream(lighting_seed(self), 0x574849544542414c);
        let strength = if rng.random_bool(0.12) {
            rng.random_range(0.12..0.45)
        } else {
            rng.random_range(0.5..0.86)
        };
        reading(incident, strength)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    use bevy::render::view::{ColorGrading, ColorGradingUniform};

    #[test]
    fn adaptation_pulls_both_warm_and_cool_toward_neutral_with_bounded_gain() {
        for rgb in [Vec3::ZERO, Vec3::ONE, Vec3::NAN, Vec3::splat(1e10)] {
            assert_eq!(reading(rgb, 0.85), Vec2::ZERO);
        }
        for (warm, color) in [
            (true, Vec3::new(1., 0.38, 0.06)),
            (true, Vec3::new(1., 0.72, 0.48)),
            (false, Vec3::new(0.52, 0.72, 1.)),
        ] {
            let sample = reading(color, 0.68);
            assert_eq!(sample.x < 0., warm);
            assert!(sample.abs_diff_eq(reading(color * 1000., 0.68), 1e-6));
            let mut grade = ColorGrading::default();
            grade.global.temperature = sample.x;
            grade.global.tint = sample.y;
            let balance = ColorGradingUniform::from(grade).balance;
            let corrected = balance * color;
            let cast = |rgb: Vec3| (rgb.x / rgb.z).log2();
            assert_eq!(cast(corrected).is_sign_positive(), warm);
            assert!(cast(corrected).abs() < cast(color).abs() * 0.74);
            assert!(corrected.min_element() > 0.);
        }
        for rgb in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1., 0.05, 0.)] {
            assert!(reading(rgb, 1.).length() < 0.106);
        }
    }

    #[test]
    fn installation_excludes_adjoining_lights_and_is_independent_of_rig_and_clock() {
        let mut seen_electric = false;
        let mut seen_daylight = false;
        for seed in [90105, 90107, 90111, 90116, 90120] {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 2, 0.)
                    .unwrap();
            let mut world = World::new();
            let root = world.spawn_empty().id();
            let measured = architecture::spawn_metered_lights(
                &scene,
                IndoorQuality::Auto,
                root,
                &mut world.commands(),
            );
            world.flush();
            let mounts = architecture::fixture_positions(&scene);
            let primary = architecture::primary_fixture_count(&scene, &mounts);
            let mut expected = Vec3::ZERO;
            for (name, spot) in world.query::<(&Name, &SpotLight)>().iter(&world) {
                let Some(index) = name.strip_prefix("indoor_luminaire_") else {
                    continue;
                };
                if index.parse::<usize>().unwrap() >= primary {
                    continue;
                }
                let rgb = spot.color.to_linear();
                let integral = 1. - spot.inner_angle.cos()
                    + (spot.inner_angle.cos() - spot.outer_angle.cos()) / 3.;
                expected +=
                    Vec3::new(rgb.red, rgb.green, rgb.blue) * (spot.intensity * integral / 2.);
            }
            assert!(measured.distance(expected) <= expected.length() * 1e-5 + 1e-4);
            let offsets = scene.auto_white_balance(IndoorQuality::Auto, measured);
            let portable = scene.auto_white_balance(IndoorQuality::Portable, measured);
            assert!(offsets.is_finite() && offsets.length() <= 0.10501);
            seen_electric |= measured.length() > 0. && offsets.length() > 0.01;
            seen_daylight |= offsets.distance(portable) > 0.001;
            scene.cameras.clear();
            assert_eq!(
                offsets,
                scene.auto_white_balance(IndoorQuality::Auto, measured)
            );
            scene.generator_version = 494;
            assert_eq!(
                Vec2::ZERO,
                scene.auto_white_balance(IndoorQuality::Auto, measured)
            );
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mut legacy = World::new();
                let root = legacy.spawn_empty().id();
                architecture::spawn_lights(
                    &scene,
                    IndoorQuality::Auto,
                    root,
                    &mut legacy.commands(),
                );
                legacy.flush();
                assert_eq!(
                    legacy
                        .query::<&DirectionalLight>()
                        .single(&legacy)
                        .unwrap()
                        .soft_shadow_size,
                    Some(4.)
                );
            }
        }
        assert!(seen_daylight && seen_electric);
    }
}
