//! Overhead spotlights have a large footprint at table and floor height.
//! A bias sized for walls can lift the shadow receiver above a cup's foot.

const ORIGINAL: f32 = 0.015;
// Bevy passes this positive f32 through to the clustered light unchanged.
// Reserve the adjacent value for generated ceiling spots. This preserves a
// usable bias (within one nanometre) even without the shader integration.
const CEILING: f32 = ORIGINAL.next_up();
const FLOOR: f32 = 0.05;
const SLOPE: f32 = 3.5;

pub(in crate::scene::procedural_indoor) fn ceiling_bias(generator_version: u32) -> f32 {
    if generator_version >= 500 {
        CEILING
    } else {
        ORIGINAL
    }
}

/// For unit vectors F (reversed lamp axis), N (geometric normal) and Y (up),
/// sin(angle(F,N)) <= |F-Y| + |N-Y| <= 2 sqrt((1-F.y) + (1-N.y)).
/// Bevy's Gaussian PCF reaches at most three texels per axis on a plane.
/// Its normal offset already includes 1.8 * sqrt(2) texels, so a scale
/// growing at 3.5 (> 2 * 3 / 1.8) covers that slope until we reach stock
/// bias. Leave a small margin at zero tilt and leave wider filters alone.
pub(super) fn shader(source: &str) -> String {
    let pattern = "    let offset_position =
        -surface_to_light
        + ((*light).shadow_depth_bias * normalize(surface_to_light))
        + (surface_normal.xyz * (*light).shadow_normal_bias) * distance_to_light;";
    assert_eq!(
        source.matches(pattern).count(),
        1,
        "requalify Bevy spot shadow offset"
    );
    let code = format!(
        r#"    var bias_scale = 1.0;
    @if(SHADOW_FILTER_METHOD_GAUSSIAN || SHADOW_FILTER_METHOD_HARDWARE_2X2) {{
        if (bitcast<u32>((*light).shadow_depth_bias) == {}u && (*light).soft_shadow_size == 0.) {{
            let tilt = sqrt(max(0., (1. - fwd.y) + (1. - surface_normal.y)));
            bias_scale = min(1., {FLOOR} + {SLOPE} * tilt);
        }}
    }}
    let offset_position =
        -surface_to_light
        + (((*light).shadow_depth_bias * bias_scale) * normalize(surface_to_light))
        + (surface_normal.xyz * ((*light).shadow_normal_bias * bias_scale)) * distance_to_light;"#,
        CEILING.to_bits()
    );
    source.replace(pattern, &code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::*;

    #[test]
    fn legacy_spots_keep_their_metric_bias() {
        let old = ceiling_bias(499);
        let new = ceiling_bias(500);
        assert_eq!(old, 0.015);
        assert!(new > old && new - old < 1e-9);
        assert_eq!(new, ceiling_bias(501));
        assert_ne!(new, SpotLight::default().shadow_depth_bias);
    }

    #[test]
    fn flat_receivers_keep_contact_and_slopes_cover_the_gaussian_footprint() {
        let full = SpotLight::DEFAULT_SHADOW_NORMAL_BIAS;
        let scale =
            |f: Vec3, n: Vec3| (FLOOR + SLOPE * ((1. - f.y) + (1. - n.y)).max(0.).sqrt()).min(1.);
        assert!(scale(Vec3::Y, Vec3::Y) * full < 0.1);
        assert_eq!(scale(Vec3::Y, Vec3::X), 1.);
        assert_eq!(scale(Vec3::Y, Vec3::NEG_Y), 1.);
        let tilted = |degrees: i32| Quat::from_rotation_x((degrees as f32).to_radians()) * Vec3::Y;
        for lamp in 0..=90 {
            for surface in -90..=90 {
                let (f, n) = (tilted(lamp), tilted(surface));
                let required = 3. * f.cross(n).length();
                assert!(scale(f, n) * full >= required.min(full));
            }
        }
    }
}
