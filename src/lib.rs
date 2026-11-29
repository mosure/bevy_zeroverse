#![recursion_limit = "256"]

use bevy::prelude::*;

pub mod app;
pub mod asset;
pub mod camera;
pub use bevy_zeroverse_capture::calibration;
/// Core renderer package provenance for capture handshakes.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub mod headless;
pub mod io;
pub mod manifold;
pub mod material;
pub mod mesh;
pub mod ovoxel_mesh;
// pub mod plucker;
pub mod annotation;
pub use annotation::ovoxel;
pub mod human_motion;
pub mod primitive;
pub mod procedural_human;
pub mod provenance;
pub mod render;
pub mod sample;
pub mod scene;

#[cfg(not(target_family = "wasm"))]
pub mod util;

/// Pixel/annotation contract identity. Dependency versions are pinned in Cargo.toml.
/// Geometry grammar version is independent; renderer upgrades invalidate capture resume.
pub const CAPTURE_ENGINE_IDENTITY: &str = "capture-v391;phone_rear_module=1;monitor_height_fit=1;chair_back_frame=1;camera_formats=1;rgb_artifact_eligibility=1;rgb_gizmos=1;sensor_optics=1;generated_rejection=1;ssaa=3;capacity=2;primary_region=3;indoor_motion=19;calibration=2;fisheye=5;co_visibility=1;bevy=0.20.0;burn=0.22.1;burn_human=0.6.0;bevy_burn_human=0.7.0;burn_human_motion=0.2.0;burn_ardy=0.2.0;burn_llama=0.2.0;burn_human_inference=0.2.0;ardy_motion=13;static_pose=12;pose_annotations=2;surface_flow=2;indoor=59;public_programs=63;kitchens=25;doors=9;multiview=32;camera_motion=2;ceiling_camera=9;lens_distribution=3;ovoxel=3;glass=8;hair=9;wardrobe=7;footwear=3;bounds=4;morphology=7;face=6;position=3;tabletop=40;finishes=63;seating=28;activity=4;playback=2;exterior=15;envelope=30;furnishings=47;botany=13;visual_content=13;equipment=87;palette=4;photometry=31;irradiance_domain=1;transport_sampler=4;sun_shadow=2;material_compute=7;semantic=22;ceiling=12;floor_details=13;window_treatments=8;window_sashes=2";

pub struct BevyZeroversePlugin;

impl Plugin for BevyZeroversePlugin {
    fn build(&self, app: &mut App) {
        info!("initializing BevyZeroversePlugin...");

        app.add_plugins((
            asset::ZeroverseAssetPlugin,
            camera::ZeroverseCameraPlugin,
            material::ZeroverseMaterialPlugin,
            mesh::ZeroverseMeshPlugin,
            procedural_human::ZeroverseBurnHumanPlugin,
            primitive::ZeroversePrimitivePlugin,
            render::RenderPlugin,
            annotation::obb::ZeroverseObbPlugin,
            annotation::pose::ZeroversePosePlugin,
            scene::ZeroverseScenePlugin,
            human_motion::HumanMotionPlugin,
            ovoxel::OvoxelPlugin,
        ));

        #[cfg(feature = "plucker")]
        app.add_plugins(plucker::PluckerPlugin);
    }
}
