#![recursion_limit = "256"]

use bevy::prelude::*;

pub mod app;
pub mod asset;
pub mod camera;
pub use bevy_zeroverse_capture::{calibration, temporal};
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
pub const CAPTURE_ENGINE_IDENTITY: &str = "capture-v475;world_first_rig=1;temporal_clip=1;metric_motion=1;dynamic_activity=1;room_attendance=2;towel_folds=1;storage_cartons=1;dynamic_scene=1;procedural_human_motion=17;bin_contents=1;video_bars=2;acoustic_grille_filter=1;stair_treads=1;dining_menus=1;gym_programs=1;posted_print=1;library_returns=1;extinguishers=1;chilled_stock=1;room_signs=1;entry_mat=1;laptop_enclosure=1;phone_rear_module=1;monitor_height_fit=1;chair_back_frame=1;camera_formats=1;rgb_artifact_eligibility=1;rgb_gizmos=1;sensor_optics=5;generated_rejection=1;ssaa=3;capacity=2;primary_region=4;indoor_motion=21;calibration=2;fisheye=5;co_visibility=1;bevy=0.20.0;burn=0.22.1;burn_human=0.6.0;bevy_burn_human=0.7.0;burn_human_motion=0.2.0;burn_ardy=0.2.0;burn_llama=0.2.0;burn_human_inference=0.2.0;ardy_motion=14;static_pose=16;pose_annotations=2;surface_flow=2;indoor=60;public_programs=72;kitchens=25;doors=12;multiview=37;camera_motion=2;camera_framing=2;ceiling_camera=9;lens_distribution=3;ovoxel=3;glass=8;hair=27;wardrobe=14;footwear=4;bounds=4;morphology=9;face=15;position=3;tabletop=40;finishes=65;seating=29;activity=5;playback=2;exterior=19;envelope=39;furnishings=47;botany=14;visual_content=13;equipment=90;palette=4;photometry=35;irradiance_domain=1;transport_sampler=4;sun_shadow=2;material_compute=7;semantic=27;ceiling=15;floor_details=17;window_treatments=8;window_sashes=2";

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
