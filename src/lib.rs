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
pub const CAPTURE_ENGINE_IDENTITY: &str = "capture-v618;cup_storage=1;tack_margin=1;dish_sets=1;wall_ribs=2;clock_siting=1;wall_paint=1;dining_chairs=1;dining_visits=1;plant_edges=1;mixed_dining=1;floor_patina=1;social_seating=1;sofa_places=1;break_areas=1;stock_print=3;sink_traps=1;group_recovery=1;covered_entrances=1;aisle_sightline=1;person_peer_recovery=1;speaker_focus=1;adjoining_light=1;standing_view=1;waiting_arms=1;walk_heading=1;cycle_grip=1;seated_sleeve_fit=1;cycle_reach=1;relaxed_arms=1;padded_palms=1;seated_thigh_clearance=1;adjoining_finishes=1;seated_sightline=1;reading_armrest=1;seated_sleeve_sweep=1;seated_lap_sleeve=1;sharp_reflections=1;milled_frames=1;peer_standoff=1;seated_knee_arc=1;glazing_profile=1;divider_bearing=1;suite_print=1;peer_resolution=1;arch_sections=1;glazing_joints=1;frontage_visibility=1;portal_peer=1;divider_film=1;fitted_frontage=1;suite_joinery=1;door_panels=1;sliding_grip=1;entrance_fittings=1;pressed_glass=1;desk_posture=1;seated_bays=1;operator_inputs=1;mat_prints=1;trim_dye=1;school_supplies=1;seat_clearance=2;collar_drape=1;cut_stems=1;working_floor=1;chair_slats=1;office_reach=1;leaf_windows=1;flask_contours=1;shared_worktops=1;study_bays=1;tropical_crowns=1;linen_dyes=1;drink_vessels=1;orm_diffuse=1;locker_storage=1;shelf_stock=2;service_power=1;wall_frontage=1;seat_belongings=1;dining_service=1;wall_art=1;living_walls=1;furnishing_dye=1;terrace=1;sky_filter=2;sky_probe=1;solid_plaster=1;local_bloom=1;steel_web=1;room_balance=1;gaussian_sun=1;compact_pastry=1;screen_attention=1;table_gaze=1;palm_pose=2;desk_gestures=1;portrait_fit=3;kitchen_ends=1;pastry_access=1;hood_fit=1;beverage_service=1;shelf_prices=1;service_fronts=1;grocery_fronts=1;peer_context=1;lift_banks=1;entry_approach=1;outlet_shell=1;book_binding=2;paper_notes=1;woody_crowns=1;vessel_section=1;bottle_mould=1;belongings=1;world_first_rig=1;temporal_clip=1;metric_motion=1;dynamic_activity=1;room_attendance=3;towel_folds=1;storage_cartons=2;dynamic_scene=1;procedural_human_motion=30;bin_contents=1;video_bars=2;acoustic_grille_filter=1;stair_treads=1;dining_menus=1;gym_programs=1;posted_print=2;library_returns=1;extinguishers=1;chilled_stock=1;room_signs=1;entry_mat=1;laptop_enclosure=1;phone_rear_module=1;monitor_height_fit=2;chair_back_frame=1;camera_formats=1;rgb_artifact_eligibility=1;rgb_gizmos=1;sensor_optics=6;generated_rejection=1;ssaa=3;capacity=2;primary_region=4;indoor_motion=21;calibration=2;fisheye=5;co_visibility=1;bevy=0.20.0;burn=0.22.1;burn_human=0.6.0;bevy_burn_human=0.7.0;burn_human_motion=0.2.0;burn_ardy=0.2.0;burn_llama=0.2.0;burn_human_inference=0.2.0;ardy_motion=14;static_pose=20;pose_annotations=2;surface_flow=2;indoor=60;public_programs=77;kitchens=25;doors=13;multiview=39;camera_motion=2;camera_framing=4;ceiling_camera=9;lens_distribution=3;ovoxel=3;glass=8;hair=33;wardrobe=21;footwear=5;bounds=4;morphology=9;face=21;position=3;tabletop=45;finishes=65;seating=36;activity=5;playback=2;exterior=21;envelope=43;furnishings=52;botany=19;visual_content=13;equipment=98;palette=4;photometry=37;irradiance_domain=1;transport_sampler=5;sun_shadow=2;material_compute=7;semantic=27;ceiling=17;floor_details=19;window_treatments=9;window_sashes=2";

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
