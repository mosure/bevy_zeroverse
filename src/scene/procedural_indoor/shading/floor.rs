//! Reuse the packed occlusion that Bevy already reads with roughness.
//! UV-B selects the alternate sampler at pipeline specialization time. Mesh
//! tags distinguish our installation from third-party UV-B occlusion maps.
use super::super::materials::flooring::patina::TAG;

pub(super) fn shader(source: &str) -> String {
    const START: &str = "@if(VERTEX_UVS)\n        if ((flags & pbr_types::STANDARD_MATERIAL_FLAGS_METALLIC_ROUGHNESS_TEXTURE_BIT)";
    const PACKED: &str = "perceptual_roughness *= metallic_roughness.g;";
    const OCCLUSION: &str = "@else\n            diffuse_occlusion *= textureSampleBias(texture, sampler_, coords, bias.mip_bias).r;";
    for marker in [START, PACKED, OCCLUSION] {
        assert_eq!(
            source.matches(marker).count(),
            1,
            "requalify floor finish after Bevy upgrade"
        );
    }
    let enabled =
        "@if(STANDARD_MATERIAL_OCCLUSION_UV_B && VERTEX_UVS_A && !MESHLET_MESH_MATERIAL_PASS)";
    let response = include_str!("floor.wesl").replace("ZV_FLOOR_TAG", &format!("{TAG}u"));
    source
        .replace(
            START,
            &format!("{enabled} var floor_occlusion = 1.0;\n{START}"),
        )
        .replace(
            PACKED,
            &format!("{PACKED}\n                {enabled} floor_occlusion = metallic_roughness.r;"),
        )
        .replace(OCCLUSION, &format!("{response}\n            {OCCLUSION}"))
}
