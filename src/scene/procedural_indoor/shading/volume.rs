//! Keep Bevy's diffuse environment fallback for the parts of the world
//! beyond the baked probe grid. A volume can be present on a view yet
//! contribute nothing to an exterior fragment. Test its accumulated weight,
//! never its radiance (a covered black sample is valid).

const NAME: &str = "fn irradiance_volume_light(";
const COVERED: &str = "irradiance_volume_with_coverage";

/// Expose the existing weight in the fourth lane of the lookup. Leave the
/// original signature available to other shaders, including custom materials.
pub(super) fn sampler(source: &str) -> String {
    let start = source
        .find(NAME)
        .expect("requalify Bevy irradiance sampler");
    let end = super::block_end(source, start);
    let body = &source[start..end];
    let head = ") -> vec3<f32> {";
    let tail = "return total_irradiance;";
    let (parameters, implementation) = body.split_once(head).expect("irradiance signature");
    assert_eq!(implementation.matches(tail).count(), 1);
    let args = &parameters[NAME.len()..];
    let result = implementation.replace(tail, "return vec4<f32>(total_irradiance, total_weight);");
    format!(
        "{prefix}{parameters}{head}
    return {COVERED}(world_position, N, clusterable_object_index_ranges).xyz;
}}
@if(IRRADIANCE_VOLUMES_ARE_USABLE)
fn {COVERED}({args}) -> vec4<f32> {{{result}{rest}",
        prefix = &source[..start],
        rest = &source[end..],
    )
}

/// Only change the volume branch. Lightmaps, environment BRDF, occlusion
/// and specular fallbacks stay in their usual order.
pub(super) fn lighting(source: &str) -> String {
    let start = source
        .find("@if(IRRADIANCE_VOLUME)\n")
        .expect("requalify Bevy irradiance block");
    let end = super::block_end(source, start);
    let mut block = source[start..end].to_string();
    for (from, to) in [
        (
            "irradiance_volume::irradiance_volume_light(",
            "irradiance_volume::irradiance_volume_with_coverage(",
        ),
        (
            "irradiance_volume_light * diffuse_color",
            "irradiance_volume_light.xyz * diffuse_color",
        ),
        (
            "found_diffuse_indirect = true;",
            "found_diffuse_indirect = irradiance_volume_light.w != 0.0;",
        ),
    ] {
        assert_eq!(block.matches(from).count(), 1, "requalify PBR volume call");
        block = block.replace(from, to);
    }
    format!("{}{}{}", &source[..start], block, &source[end..])
}
