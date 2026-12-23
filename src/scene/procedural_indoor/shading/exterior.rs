//! The scene-wide fallback cubemap is traced from *inside* the room.
//! Outdoors, it can light a whole neighbourhood like the work surface
//! of a bright office at night. Limit that indirect contribution at the
//! existing occlusion step. Keep the sun, lights and emission independent.
use super::super::{architecture::outdoors, layout::IndoorManifest};
use bevy::mesh::MeshTag;

// ZVE, then an eight-bit linear weight. Separate from the directional sky.
const EXTERIOR: u32 = 0x5a56_4500;

pub(in super::super) fn daylight(scene: &IndoorManifest) -> Option<MeshTag> {
    if scene.generator_version < outdoors::ELEVATION_VERSION {
        return None;
    }
    let p = &scene.domain()?.photometry;
    // An approximate irradiance budget, not another cubemap. Leave some
    // street spill and blend into the normal fallback under brighter skies.
    let weight = indirect_fraction(p.diffuse_sky_lux(), scene.target_lux);
    let code = (255. * weight).round() as u32;
    (code < 255).then(|| MeshTag::new(EXTERIOR | code))
}

fn indirect_fraction(sky_lux: f32, room_lux: f32) -> f32 {
    let ambient = sky_lux + 6.;
    let bounce = 0.24 * room_lux;
    (ambient / (ambient + bounce) * (1. + sky_lux / 480.)).clamp(0.035, 1.)
}

pub(super) fn shader(source: &str) -> String {
    const MARK: &str = "pbr_input.diffuse_occlusion = diffuse_occlusion;";
    assert_eq!(source.matches(MARK).count(), 1, "requalify PBR occlusion");
    source.replace(
        MARK,
        &format!(
            r#"@if(!MESHLET_MESH_MATERIAL_PASS) {{
            let exterior_tag = mesh[in.instance_index].tag;
            if ((exterior_tag & 0xffffff00u) == {EXTERIOR}u) {{
                let exterior_weight = f32(exterior_tag & 255u) / 255.0;
                diffuse_occlusion *= exterior_weight;
                specular_occlusion *= exterior_weight;
            }}
        }}
        {MARK}"#
        ),
    )
}

#[test]
fn only_dim_exteriors_limit_the_room_probe() {
    use super::super::{architecture::background::SKY_TAG, layout::IndoorLayout};
    let mut room =
        IndoorManifest::generate_with_humans(7652819, IndoorLayout::LectureHall, 0.65, 0, 0.)
            .unwrap();
    room.generator_version = outdoors::ELEVATION_VERSION;
    let tag = daylight(&room).unwrap();
    assert_eq!(tag.value & 0xffffff00, EXTERIOR);
    assert_ne!(tag.value & 0xffffff00, SKY_TAG.value & 0xffffff00);
    assert!((8..32).contains(&(tag.value & 255)));
    room.generator_version -= 1;
    assert_eq!(daylight(&room), None);
    for electric in [1., 60., 250., 600., 1200.] {
        let weights =
            [0., 0.1, 10., 50., 200., 600., 5_000.].map(|x| indirect_fraction(x, electric));
        assert!(weights.windows(2).all(|a| a[0] <= a[1]));
        assert!(weights[0] > 0.);
        assert_eq!(weights[6], 1.);
    }
}
