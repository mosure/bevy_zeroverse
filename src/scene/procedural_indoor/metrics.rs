//! Reproducible, resolution-aware dataset distribution exports, independent of a GPU.
mod cameras;
mod content;
mod envelope;
mod exterior;
mod regularity;
use super::layout::{IndoorLayout, IndoorManifest, ObjectKind, SupportPlane, GENERATOR_VERSION};
use bevy::prelude::*;
use bevy_zeroverse_capture::INDOOR_METRICS_SCHEMA_VERSION;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const GRID: usize = 24;
const KINDS: [ObjectKind; ObjectKind::ALL.len()] = ObjectKind::ALL;

#[derive(Serialize)]
pub struct NumericDistribution {
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub standard_deviation: f64,
    pub percentiles_05_25_50_75_95: [f64; 5],
    pub bin_edges: Vec<f64>,
    pub bin_counts: Vec<usize>,
}
impl NumericDistribution {
    pub(super) fn from_values(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        let count = values.len();
        assert!(count > 0);
        let min = values[0];
        let max = values[count - 1];
        let mean = values.iter().sum::<f64>() / count as f64;
        let standard_deviation =
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count as f64).sqrt();
        let percentiles_05_25_50_75_95 = [0.05, 0.25, 0.5, 0.75, 0.95]
            .map(|q| values[((count - 1) as f64 * q).round() as usize]);
        let span = (max - min).max(1e-6);
        let bin_edges = (0..=20).map(|i| min + span * i as f64 / 20.0).collect();
        let mut bin_counts = vec![0; 20];
        for v in values {
            bin_counts[(((v - min) / span * 20.0) as usize).min(19)] += 1;
        }
        Self {
            count,
            min,
            max,
            mean,
            standard_deviation,
            percentiles_05_25_50_75_95,
            bin_edges,
            bin_counts,
        }
    }
}

#[derive(Serialize)]
pub struct CoverageReport {
    #[serde(default)]
    pub clutter: super::items::distribution::ClutterSettings,
    pub camera_settings: super::cameras::CameraSettings,
    pub appearance: Option<super::appearance::AppearanceSettings>,
    pub camera_overlap_policy: &'static str,
    pub camera_group_geometry_policy: &'static str,
    pub schema_version: u32,
    pub generator_version: u32,
    pub scenes: usize,
    pub image_size: [u32; 2],
    pub density: f32,
    pub human_density: f32,
    pub coordinate_convention: &'static str,
    pub count_policy: &'static str,
    pub regularity_policy: &'static str,
    pub heatmap_policy: &'static str,
    pub heatmap_grid_size: usize,
    /// Scene-normalized count distributions include zero for absent object kinds.
    pub object_counts_per_scene: BTreeMap<String, BTreeMap<usize, usize>>,
    pub object_counts_by_layout: BTreeMap<String, BTreeMap<usize, usize>>,
    pub categories: BTreeMap<String, BTreeMap<String, usize>>,
    pub numeric: BTreeMap<String, NumericDistribution>,
    pub joint_histograms: BTreeMap<String, Vec<usize>>,
    pub joint_histogram_policy: &'static str,
    pub occupancy_signature_estimate: f64,
    pub occupancy_signature_policy: &'static str,
    pub placement_heatmaps: BTreeMap<String, Vec<usize>>,
    /// First seed observed for each layout x lighting x floor x furniture stratum.
    pub stratified_seeds: BTreeMap<String, u64>,
}

pub fn stratum(scene: &IndoorManifest) -> String {
    format!(
        "{:?}/{:?}/floor{}/furniture{}/{:?}/{}/lights{}/sun{}/electric{}",
        scene.layout,
        scene.lighting,
        scene.floor_style,
        scene.furniture_style,
        scene.architecture_style,
        scene
            .program
            .as_ref()
            .map_or(format!("{:?}", scene.floor_plan), |p| format!(
                "zones{}",
                p.zones.len()
            )),
        scene
            .program
            .as_ref()
            .map_or(
                scene.lighting_design as u32,
                |p| (p.fixture_size.x / p.fixture_size.y).floor() as u8 as u32
            ),
        (super::architecture::sun_illuminance(scene).max(0.1).log10() + 1.0).floor() as u32,
        scene.target_lux.max(1.0).log10().floor() as u32
    )
}

/// Deterministic category-balanced selection; small budgets must not select only
/// the alphabetically first layout or lighting mood.
pub fn select_strata(strata: &BTreeMap<String, u64>, budget: usize) -> Vec<u64> {
    let mut remaining: Vec<_> = strata.iter().collect();
    let mut counts = BTreeMap::<(usize, String), usize>::new();
    let mut selected = Vec::new();
    while !remaining.is_empty() && selected.len() < budget {
        let score = |key: &str| {
            key.split('/')
                .enumerate()
                .map(|(i, value)| {
                    [3.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 3.0, 3.0]
                        .get(i)
                        .copied()
                        .unwrap_or(1.0)
                        / (1 + counts.get(&(i, value.to_owned())).copied().unwrap_or(0)) as f64
                })
                .sum::<f64>()
        };
        let index = (0..remaining.len())
            .max_by(|&a, &b| {
                score(remaining[a].0)
                    .total_cmp(&score(remaining[b].0))
                    .then_with(|| remaining[b].1.cmp(remaining[a].1))
            })
            .unwrap();
        let (key, seed) = remaining.remove(index);
        for (i, value) in key.split('/').enumerate() {
            *counts.entry((i, value.to_owned())).or_default() += 1;
        }
        selected.push(*seed);
    }
    selected
}

#[allow(clippy::too_many_arguments)]
pub fn export_metrics(
    first_seed: u64,
    seeds: usize,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
) -> Result<CoverageReport, String> {
    export_metrics_with_humans(
        first_seed, seeds, cameras, density, layout, width, height, directory, 0.25,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_metrics_with_humans(
    first_seed: u64,
    seeds: usize,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
) -> Result<CoverageReport, String> {
    export_metrics_with_camera_settings(
        first_seed,
        seeds,
        cameras,
        density,
        layout,
        width,
        height,
        directory,
        human_density,
        &default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_metrics_with_camera_settings(
    first_seed: u64,
    seeds: usize,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
    camera_settings: &super::cameras::CameraSettings,
) -> Result<CoverageReport, String> {
    export_metrics_with_factors(
        first_seed,
        seeds,
        cameras,
        density,
        layout,
        width,
        height,
        directory,
        human_density,
        camera_settings,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_metrics_with_factors(
    first_seed: u64,
    seeds: usize,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
    camera_settings: &super::cameras::CameraSettings,
    appearance: Option<&super::appearance::AppearanceSettings>,
) -> Result<CoverageReport, String> {
    export_metrics_with_clutter(
        first_seed,
        seeds,
        cameras,
        density,
        layout,
        width,
        height,
        directory,
        human_density,
        camera_settings,
        appearance,
        &Default::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_metrics_with_clutter(
    first_seed: u64,
    seeds: usize,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
    camera_settings: &super::cameras::CameraSettings,
    appearance: Option<&super::appearance::AppearanceSettings>,
    clutter: &super::items::distribution::ClutterSettings,
) -> Result<CoverageReport, String> {
    export_metrics_for_seeds(
        (0..seeds).map(|i| first_seed.wrapping_add(i as u64)),
        cameras,
        density,
        layout,
        width,
        height,
        directory,
        human_density,
        camera_settings,
        appearance,
        clutter,
    )
}

/// Audit the exact captured seed sequence, including repeated evaluation rooms.
#[allow(clippy::too_many_arguments)]
pub fn export_metrics_for_seeds(
    seeds: impl ExactSizeIterator<Item = u64>,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
    camera_settings: &super::cameras::CameraSettings,
    appearance: Option<&super::appearance::AppearanceSettings>,
    clutter: &super::items::distribution::ClutterSettings,
) -> Result<CoverageReport, String> {
    camera_settings.validate()?;
    clutter.validate()?;
    if seeds.len() == 0
        || cameras == 0
        || cameras > 256
        || width == 0
        || height == 0
        || !density.is_finite()
        || !(0.0..=1.0).contains(&density)
        || !human_density.is_finite()
        || !(0.0..=1.0).contains(&human_density)
    {
        return Err("metrics require a nonempty audit, 1..=256 cameras, positive image dimensions and density in [0, 1]".into());
    }
    export_inner(
        seeds,
        cameras,
        density,
        layout,
        width,
        height,
        directory,
        human_density,
        camera_settings,
        appearance,
        clutter,
    )
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn export_inner(
    seeds: impl ExactSizeIterator<Item = u64>,
    cameras: usize,
    density: f32,
    layout: IndoorLayout,
    width: u32,
    height: u32,
    directory: &Path,
    human_density: f32,
    camera_settings: &super::cameras::CameraSettings,
    appearance: Option<&super::appearance::AppearanceSettings>,
    clutter: &super::items::distribution::ClutterSettings,
) -> Result<CoverageReport, Box<dyn std::error::Error>> {
    fs::create_dir_all(directory)?;
    let mut architecture = BufWriter::new(fs::File::create(directory.join("architecture.jsonl"))?);
    let mut windows = BufWriter::new(fs::File::create(directory.join("windows.csv"))?);
    exterior::header(&mut windows)?;
    let mut humans = BufWriter::new(fs::File::create(directory.join("humans.csv"))?);
    writeln!(
        humans,
        "seed,id,chair,neighbor,pose,outfit,stature_m,build,skin_tone,hairstyle,glasses,x_m,y_m,z_m,yaw_radians"
    )?;
    let mut objects = BufWriter::new(fs::File::create(directory.join("objects.csv"))?);
    let mut camera_rows = BufWriter::new(fs::File::create(directory.join("cameras.csv"))?);
    let mut overlaps = BufWriter::new(fs::File::create(directory.join("camera_overlap.csv"))?);
    let mut paths = BufWriter::new(fs::File::create(directory.join("camera_paths.csv"))?);
    writeln!(paths, "seed,camera,time,x_m,y_m,z_m,roll_deg")?;
    let mut groups = BufWriter::new(fs::File::create(directory.join("camera_groups.csv"))?);
    writeln!(
        groups,
        "seed,min_pairwise_baseline_m,min_reference_baseline_m,max_reference_baseline_m,min_horizontal_spread,min_relative_motion"
    )?;
    writeln!(
        overlaps,
        "seed,reference,camera,time,reference_to_view,view_to_reference,baseline_m,mean_triangulation_degrees"
    )?;
    let mut scenes = BufWriter::new(fs::File::create(directory.join("scenes.csv"))?);
    writeln!(
        objects,
        "seed,layout,id,kind,neighbor,support,x_m,y_m,z_m,width_m,height_m,depth_m,yaw_radians,variant,u,v,support_plane"
    )?;
    writeln!(
        camera_rows,
        "seed,layout,camera,start_x_m,start_y_m,start_z_m,end_x_m,end_y_m,end_z_m,target_x_m,target_y_m,target_z_m,vertical_fov_deg,horizontal_fov_deg,fx_pixels,fy_pixels,cx_pixels,cy_pixels,near_m,far_m,path_length_m,yaw_deg,pitch_deg,lens_model"
    )?;
    writeln!(
        scenes,
        "seed,layout,density,lighting,palette,floor,furniture,ceiling,width_m,height_m,depth_m,main_instances,neighbor_instances,main_chairs,rejected_placements,direct_sun_lux,diffuse_sky_lux"
    )?;
    let mut report = CoverageReport {
        schema_version: INDOOR_METRICS_SCHEMA_VERSION,
        camera_settings: camera_settings.clone(),
        appearance: appearance.cloned(),
        clutter: *clutter,
        camera_overlap_policy: "Proxy first-surface pixel overlap at normalized times 0,.25,.5,.75,1. Reference policy exports camera-zero edges; connected policy exports all pairs and requires a stable connected graph. Full capture aspect ratio, 13x9 rays/view. Glass is annotation-opaque. Not a rendered-pixel guarantee.",
        camera_group_geometry_policy: "Worst geometry over 33 synchronized times including both endpoints. All-pair minimum Euclidean separation and maximum reference baseline, metres. Horizontal spread is minor/major standard deviation for 3+ views. Relative motion is RMS displacement difference with starts removed, normalized by the larger RMS travel, over all moving pairs. Static pairs and groups with fewer than 3 views omit inapplicable scores. These are sampled constraints, not a continuous-time proof.",
        generator_version: GENERATOR_VERSION,
        scenes: seeds.len(),
        image_size: [width, height],
        density,
        human_density,
        coordinate_convention: "Unaugmented room coordinates, metres; +Y up. Main room normalized u=x/width+0.5, v=z/depth+0.5. Neighbor uses its own 3.2m depth. CSV camera coordinates are local; rendered capture.json contains augmented world extrinsics. Pixel centers use (width/2,height/2), square pixels.",
        count_policy: "Every object kind includes zero-count scenes. main/ and neighbor/ are separate; by-layout distributions have that layout's scene count as denominator.",
        regularity_policy: regularity::POLICY,
        heatmap_policy: "Object centers (not projected visibility or footprint). Row-major v then u; +Z downward. Camera paths contribute 33 equally spaced samples including endpoints per camera. Neighbor centers use the available depth at their own X coordinate. Main rooms use the primary envelope dimensions. No failed scenes are silently dropped.",
        heatmap_grid_size: GRID,
        object_counts_per_scene: BTreeMap::new(),
        object_counts_by_layout: BTreeMap::new(),
        categories: BTreeMap::new(),
        numeric: BTreeMap::new(),
        joint_histograms: BTreeMap::new(),
        joint_histogram_policy: "16x16 row-major histograms: zones_vs_main_chairs uses X zone count [1,9), Y chairs [0,64); wood_roughness_vs_repeat uses X roughness [0,1), Y repeat metres [0,2). Clamped endpoints. sun_log10_vs_electric_log10 uses X log10 solar lux [-1,5], Y log10 electric target lux [0,3]; room_area_vs_clutter uses X room area [0,300] m2, Y clutter prior [0,1]. Inspect correlations as well as marginals.",
        occupancy_signature_estimate: 0.0,
        occupancy_signature_policy: "Counts up to 512 distinct 64-bit fingerprints exactly, then uses 4096 HyperLogLog registers with about 1.63 percent relative standard error. Each fingerprint covers a 12x12 grid of object categories and 10 cm partition geometry. It ignores random seeds, textures and colours. This diagnostic measures spatial variety only.",
        placement_heatmaps: BTreeMap::new(),
        stratified_seeds: BTreeMap::new(),
    };
    let mut signatures = super::program_coverage::OccupancySketch::default();
    let mut numeric = super::metrics_sort::NumericCollector::new(directory)?;
    for seed in seeds {
        let mut scene = IndoorManifest::generate_with_clutter(
            seed,
            layout,
            density,
            0,
            human_density,
            *clutter,
        )?;
        if let Some(settings) = appearance {
            scene.apply_appearance(settings.clone())?;
        }
        scene.resample_cameras(
            cameras,
            camera_settings.clone(),
            width as f32 / height as f32,
        )?;
        super::validation::validate_layout(&scene)?;
        cameras::record(&scene, &mut numeric, &mut paths, &mut groups)?;
        signatures.insert(&scene);
        exterior::record(&scene, &mut report, &mut numeric, &mut windows)?;
        content::record_scene(&scene, &mut numeric, &mut report.categories)?;
        regularity::record(&scene, &mut numeric)?;
        envelope::record(&scene, &mut report, &mut numeric, &mut architecture)?;
        let fixtures = super::architecture::fixture_positions(&scene);
        numeric.push("ceiling_lights_per_scene", fixtures.len() as f64)?;
        if let Some(program) = &scene.program {
            if let Some(d) = &program.domain {
                if let Some(kelvin) = d.photometry.diffuse_sky_kelvin {
                    numeric.push("diffuse_sky_kelvin", f64::from(kelvin))?;
                }
                numeric.push("direct_sun_kelvin", f64::from(d.photometry.sun_kelvin))?;
                if let Some(sky) = d.photometry.sky_distribution {
                    numeric.push("sky_beam_transmission", f64::from(sky.beam_transmission))?;
                    numeric.push("sky_haze", f64::from(sky.haze))?;
                    numeric.push("sky_cloud_frequency", f64::from(sky.cloud_frequency))?;
                    if scene.generator_version >= super::sky::clouds::FIRST_VERSION {
                        let weather = super::sky::clouds::Weather::for_scene(sky, &scene);
                        numeric.push("sky_map_side_texels", weather.size as f64)?;
                        numeric.push(
                            "sky_high_cirrus_present",
                            f64::from(u8::from(weather.upper.is_some())),
                        )?;
                        let layer = weather.lower;
                        *report
                            .categories
                            .entry("sky_cloud_form".into())
                            .or_default()
                            .entry(format!("{:?}", layer.form))
                            .or_default() += 1;
                        numeric.push("sky_cloud_cover_prior", f64::from(layer.cover))?;
                        if layer.cover > 0. {
                            numeric.push("sky_cloud_stretch_ratio", f64::from(layer.stretch))?;
                        }
                    }
                }
                if let Some(meter) = d.photometry.meter {
                    for (key, value) in [
                        ("exposure_meter_electric_lux", meter.electric_lux),
                        (
                            "exposure_meter_direct_daylight_lux",
                            meter.direct_daylight_lux,
                        ),
                        (
                            "exposure_meter_diffuse_daylight_lux",
                            meter.diffuse_daylight_lux,
                        ),
                        ("exposure_meter_bias_ev", meter.bias_ev),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                }
                if let Some(wiring) = &d.photometry.ceiling_circuits {
                    let mut mounts = vec![0; wiring.circuits.len()];
                    for &bank in &wiring.mount_circuits {
                        mounts[bank] += 1;
                    }
                    numeric.push("ceiling_circuits_per_scene", mounts.len() as f64)?;
                    for (circuit, count) in wiring.circuits.iter().zip(mounts) {
                        numeric.push("fixtures_per_ceiling_circuit", count as f64)?;
                        numeric.push("ceiling_circuit_dimmer", f64::from(circuit.dimmer))?;
                    }
                }
                for (key, value) in [
                    ("exposure_ev100", d.photometry.ev100),
                    ("diffuse_sky_lux", d.photometry.diffuse_sky_lux()),
                    (
                        "sky_radiance_mean",
                        d.photometry.sky_radiance.element_sum() / 3.0,
                    ),
                    ("fixture_active_fraction", d.photometry.active_fraction),
                    ("fixture_circuit_contrast", d.photometry.circuit_contrast),
                    ("fixture_gradient_x", d.photometry.fixture_gradient.x),
                    ("fixture_gradient_z", d.photometry.fixture_gradient.y),
                    (
                        "fixture_temperature_gradient_kelvin",
                        d.photometry.temperature_gradient,
                    ),
                    ("facade_pier_fraction", d.facade_pier_fraction),
                    ("blind_coverage", d.blind_coverage),
                    ("blind_tilt_radians", d.blind_tilt),
                    ("ceiling_relief_m", d.ceiling_relief),
                    ("clutter_prior", d.clutter),
                    ("service_density", d.service_density),
                    ("furnishing_disorder", d.disorder),
                ] {
                    numeric.push(key, value as f64)?;
                }
                joint_histogram(
                    &mut report,
                    "sun_log10_vs_diffuse_sky_log10",
                    (scene.daylight_lux.max(0.1).log10() + 1.0) / 6.0,
                    (d.photometry.diffuse_sky_lux().max(0.1).log10() + 1.0) / 6.0,
                );
                joint_histogram(
                    &mut report,
                    "sun_log10_vs_electric_log10",
                    (scene.daylight_lux.log10() + 1.0) / 6.0,
                    scene.target_lux.log10() / 3.0,
                );
                joint_histogram(
                    &mut report,
                    "room_area_vs_clutter",
                    scene.room_size.x * scene.room_size.z / 300.0,
                    d.clutter,
                );
            }
            numeric.push("program_zone_count", program.zones.len() as f64)?;
            for zone in &program.zones {
                if let Some(mix) = &zone.composition {
                    for (name, weight) in ["work", "meeting", "social", "learning"]
                        .into_iter()
                        .zip(mix.weights)
                    {
                        numeric.push(&format!("activity_weight_{name}"), weight as f64)?;
                    }
                    numeric.push("activity_group_scale", mix.group_scale as f64)?;
                    numeric.push("activity_storage_bias", mix.storage_bias as f64)?;
                }
            }
            numeric.push("program_partition_count", program.partitions.len() as f64)?;
            if scene.layout == IndoorLayout::Hallway {
                numeric.push("hallway_room_sign_count", program.room_signs.len() as f64)?;
                for sign in &program.room_signs {
                    *report
                        .categories
                        .entry("room_sign_mount".into())
                        .or_default()
                        .entry(format!("{:?}", sign.mount))
                        .or_default() += 1;
                    numeric.push("room_sign_width_m", f64::from(sign.size.x))?;
                    numeric.push("room_sign_height_m", f64::from(sign.size.y))?;
                }
            }
            numeric.push("fixture_spacing_x_m", program.light_spacing.x as f64)?;
            numeric.push("fixture_spacing_z_m", program.light_spacing.y as f64)?;
            numeric.push("fixture_drop_m", program.light_drop as f64)?;
            for surface in [
                super::materials::Surface::Glass,
                super::materials::Surface::GlassInterior,
            ] {
                let recipe =
                    super::materials::glass::GlassRecipe::sample(scene.material_seed(), surface);
                for (key, value) in [
                    ("roughness", recipe.roughness),
                    ("ior", recipe.ior),
                    ("attenuation_distance_m", recipe.attenuation_distance_m),
                ] {
                    numeric.push(&format!("glazing_{surface:?}_{key}"), value as f64)?;
                }
            }
            if let Some(f) = &program
                .finishes
                .as_ref()
                .filter(|_| scene.envelope.is_none())
            {
                numeric.push("ceiling_pitch_x_m", f.ceiling_pitch.x as f64)?;
                numeric.push("ceiling_pitch_z_m", f.ceiling_pitch.y as f64)?;
                numeric.push("wall_panel_pitch_m", f.panel_pitch as f64)?;
                if scene.architecture_style == super::layout::ArchitectureStyle::Classic
                    && !scene.exterior.as_ref().is_some_and(|e| {
                        e.facade(super::architecture::facade::FacadeSide::Rear)
                            .is_some()
                    })
                {
                    if let Some(n) = &f.niche {
                        for (key, value) in [
                            (
                                "niche_width_m",
                                (scene.room_size.x * n.width_fraction).clamp(0.8, 3.6),
                            ),
                            ("niche_bottom_m", scene.room_size.y * n.bottom_fraction),
                            ("niche_height_m", scene.room_size.y * n.height_fraction),
                            ("niche_depth_m", n.depth_m),
                            ("niche_position_fraction", n.position_fraction),
                            ("niche_shelf_pitch_m", n.shelf_pitch_m),
                        ] {
                            numeric.push(key, value as f64)?;
                        }
                    }
                }
            }
            let mut powered = 0_usize;
            for (i, &p) in fixtures.iter().enumerate() {
                let (_, lumens) = super::architecture::fixture_photometry_at(&scene, i, &fixtures);
                powered += usize::from(lumens > 0.);
                let (inner, outer) = super::architecture::fixtures::beam_angles(&scene, i, p);
                numeric.push("fixture_lumens", lumens as f64)?;
                numeric.push("fixture_inner_angle", inner as f64)?;
                numeric.push("fixture_outer_angle", outer as f64)?;
            }
            numeric.push("powered_ceiling_lights_per_scene", powered as f64)?;
            numeric.push(
                "unpowered_ceiling_lights_per_scene",
                (fixtures.len() - powered) as f64,
            )?;
            for zone in &program.zones {
                if let Some(f) = &zone.furnishing {
                    for (key, value) in [
                        ("workstation_stagger", f.stagger),
                        ("workstation_curvature", f.curvature),
                        ("workstation_fan_radians", f.fan_radians),
                        ("workstation_jitter_m", f.jitter),
                        ("workstation_occupancy_gradient_x", f.occupancy_gradient.x),
                        ("workstation_occupancy_gradient_z", f.occupancy_gradient.y),
                        ("workstation_opposing_probability", f.opposing_probability),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                    if let Some(b) = f.banks {
                        numeric.push("workstation_bank_turn_radians", b.turn_radians as f64)?;
                        if let Some(gap) = b.back_gap_m {
                            numeric.push("workstation_bank_requested_back_gap_m", gap as f64)?;
                        }
                    }
                }
                let size = zone.max - zone.min;
                for (name, value) in [
                    ("zone_area_m2", size.x * size.y),
                    ("zone_aspect", size.x / size.y),
                    ("zone_orientation_radians", zone.orientation),
                    ("zone_aisle_m", zone.aisle),
                    ("zone_desk_width_m", zone.desk_width),
                    ("zone_occupancy", zone.occupancy),
                ] {
                    numeric.push(name, value as f64)?;
                }
            }
            let mut has_panes = false;
            for partition in &program.partitions {
                match partition.access {
                    super::program::PartitionAccess::Solid => (),
                    super::program::PartitionAccess::Doorway => {
                        numeric.push("partition_door_width_m", partition.door_width as f64)?
                    }
                    super::program::PartitionAccess::OpenPassage => numeric.push(
                        "partition_open_passage_width_m",
                        partition.door_width as f64,
                    )?,
                }
                for (name, value) in [
                    ("partition_glazing_fraction", partition.glazing_fraction),
                    ("partition_thickness_m", partition.thickness),
                    ("partition_mullion_pitch_m", partition.mullion_pitch),
                ] {
                    numeric.push(name, value as f64)?;
                }
                if let Some(arch) = partition.fitted_arch(&scene) {
                    numeric.push("partition_arch_clear_span_m", f64::from(arch.clear_span()))?;
                    numeric.push("partition_arch_clear_rise_m", f64::from(arch.clear_rise()))?;
                    let lining = if let Some((material, projection)) = arch.trim() {
                        numeric.push("partition_arch_trim_projection_m", f64::from(projection))?;
                        format!("{material:?}")
                    } else {
                        "Unlined".into()
                    };
                    *report
                        .categories
                        .entry("partition_arch_lining".into())
                        .or_default()
                        .entry(lining)
                        .or_default() += 1;
                }
                for pane in partition.fitted_panes(&scene) {
                    has_panes = true;
                    numeric.push("partition_pane_width_m", f64::from(pane.width()))?;
                    numeric.push("partition_pane_height_m", f64::from(pane.height()))?;
                }
                if let Some(f) = partition.transom_fraction {
                    numeric.push("partition_transom_fraction", f as f64)?;
                }
                numeric.push(
                    "partition_door_overlight",
                    f64::from(partition.door_overlight.is_some()),
                )?;
                if let Some(light) = partition.door_overlight {
                    numeric.push("door_overlight_panes", light.division.panes() as f64)?;
                    numeric.push(
                        "door_overlight_frame_height_m",
                        (light.top_m - light.bottom_m) as f64,
                    )?;
                }
            }
            if has_panes {
                let film =
                    super::architecture::interior_glazing::InteriorGlazing::for_scene(&scene)
                        .and_then(|g| g.divider_film);
                let treatment = film.map_or("Unpatterned", |f| f.name());
                *report
                    .categories
                    .entry("partition_glass_finish".into())
                    .or_default()
                    .entry(treatment.into())
                    .or_default() += 1;
                if let Some(film) = film {
                    numeric.push("partition_film_lower_m", f64::from(film.band_m.x))?;
                    numeric.push("partition_film_upper_m", f64::from(film.band_m.y))?;
                }
            }
            for material in &program.materials {
                content::record_material(material, &mut numeric, &mut report.categories)?;
                if let Some(l) = &material.layers {
                    for (key, value) in [
                        ("stripe_strength", l.stripe_strength),
                        ("vein_strength", l.vein_strength),
                        ("fleck_strength", l.fleck_strength),
                    ] {
                        numeric.push(
                            &format!("material_{:?}_{key}", material.surface),
                            value as f64,
                        )?;
                    }
                }
                for (parameter, value) in [
                    ("roughness", material.roughness),
                    ("repeat_m", material.period_m),
                    ("relief_m", material.relief_m),
                    ("contrast", material.contrast),
                    ("grain_frequency", material.grain_frequency),
                    ("weathering", material.weathering),
                ] {
                    numeric.push(
                        &format!("material_{:?}_{parameter}", material.surface),
                        value as f64,
                    )?;
                }
            }
            let chairs = scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Chair && !o.neighbor)
                .count();
            joint_histogram(
                &mut report,
                "zones_vs_main_chairs",
                (program.zones.len() as f32 - 1.0) / 8.0,
                chairs as f32 / 64.0,
            );
            let wood = &program.materials[super::materials::Surface::Wood as usize];
            joint_histogram(
                &mut report,
                "wood_roughness_vs_repeat",
                wood.roughness,
                wood.period_m / 2.0,
            );
        }
        let layout_name = format!("{:?}", scene.layout);
        for (category, value) in [
            ("layout", layout_name.clone()),
            ("lighting", format!("{:?}", scene.lighting)),
            ("palette", scene.palette.to_string()),
            ("floor", scene.floor_style.to_string()),
            ("furniture", scene.furniture_style.to_string()),
            ("ceiling", scene.ceiling_style.to_string()),
            ("architecture", format!("{:?}", scene.architecture_style)),
            ("floor_plan", format!("{:?}", scene.floor_plan)),
            (
                "furnishing_quarter_turn",
                scene.furnishing_quarter_turn.to_string(),
            ),
            ("lighting_design", scene.lighting_design.to_string()),
            (
                "blinds",
                scene
                    .envelope
                    .as_ref()
                    .map_or_else(
                        || {
                            scene.exterior.as_ref().map_or(scene.blinds, |e| {
                                e.facades.iter().any(|f| {
                                    f.shade != super::architecture::facade::Shade::None
                                        && f.openings.iter().any(|o| f.shade_coverage_at(o) >= 0.02)
                                })
                            })
                        },
                        |e| {
                            e.walls.iter().filter_map(|w| w.facade.as_ref()).any(|f| {
                                f.shade != super::architecture::facade::Shade::None
                                    && f.openings.iter().any(|o| f.shade_coverage_at(o) >= 0.02)
                            })
                        },
                    )
                    .to_string(),
            ),
            (
                "window_bays",
                scene
                    .envelope
                    .as_ref()
                    .map_or_else(
                        || {
                            scene
                                .exterior
                                .as_ref()
                                .map_or(scene.window_bays as usize, |e| {
                                    e.facades.iter().map(|f| f.openings.len()).sum()
                                })
                        },
                        |e| {
                            e.walls
                                .iter()
                                .filter_map(|w| w.facade.as_ref())
                                .map(|f| f.openings.len())
                                .sum::<usize>()
                        },
                    )
                    .to_string(),
            ),
        ] {
            if scene.program.is_some()
                && matches!(
                    category,
                    "palette" | "floor_plan" | "furnishing_quarter_turn" | "lighting_design"
                )
            {
                continue;
            }
            *report
                .categories
                .entry(category.into())
                .or_default()
                .entry(value)
                .or_default() += 1;
        }
        report
            .stratified_seeds
            .entry(stratum(&scene))
            .or_insert(scene.seed);
        let count = |kind, neighbor| {
            scene
                .objects
                .iter()
                .filter(|o| o.kind == kind && o.neighbor == neighbor)
                .count()
        };
        for kind in KINDS {
            for neighbor in [false, true] {
                let key = format!("{}/{kind:?}", if neighbor { "neighbor" } else { "main" });
                let n = count(kind, neighbor);
                *report
                    .object_counts_per_scene
                    .entry(key.clone())
                    .or_default()
                    .entry(n)
                    .or_default() += 1;
                *report
                    .object_counts_by_layout
                    .entry(format!("{layout_name}/{key}"))
                    .or_default()
                    .entry(n)
                    .or_default() += 1;
            }
        }
        let main_count = scene.objects.iter().filter(|o| !o.neighbor).count();
        let greenery = super::layout::botany::BotanyProgram::sample(scene.seed);
        let palette = super::materials::program::PaletteProgram::sample(scene.material_seed());
        for (key, value) in [
            ("greenery_abundance", greenery.abundance),
            ("greenery_window_affinity", greenery.window_affinity),
            ("greenery_clustering", greenery.clustering),
            ("greenery_tabletop_fraction", greenery.tabletop_fraction),
            ("palette_hue_degrees", palette.hue),
            ("palette_harmony_degrees", palette.harmony_angle),
            ("wall_pigment_strength", palette.pigment_strength),
            ("wall_lightness", palette.wall_lightness),
            ("ceiling_lightness", palette.ceiling_lightness),
            ("furnishing_lightness", palette.furnishing_lightness),
            ("furnishing_saturation", palette.furnishing_saturation),
        ] {
            numeric.push(key, value as f64)?;
        }
        for plant in scene.objects.iter().filter(|o| o.kind == ObjectKind::Plant) {
            let p = super::plants::Growth::sample(plant.seed);
            if scene.generator_version >= super::plants::woody::FITTED
                && matches!(plant.variant % super::plants::SPECIES, 0 | 6 | 12 | 13)
            {
                let habit = super::plants::woody::Habit::sample(plant, &p);
                let species = super::plants::species_name(plant.variant);
                numeric.push(
                    &format!("plant_{species}_tallest_shoot_fraction"),
                    habit.tallest.into(),
                )?;
                let lower = if matches!(plant.variant % super::plants::SPECIES, 0 | 12) {
                    "first_node_fraction"
                } else {
                    "lowest_shoot_tip_fraction"
                };
                numeric.push(&format!("plant_{species}_{lower}"), habit.lower.into())?;
            }
            if scene.generator_version >= super::plants::CANOPY_VERSION {
                use super::plants::upright::{Bamboo, Sword};
                match plant.variant % super::plants::SPECIES {
                    2 => {
                        let habit = Sword::sample(plant.seed, &p);
                        numeric.push("plant_snake_plant_crowns", habit.crowns as f64)?;
                        numeric.push("plant_snake_plant_blades", habit.blades as f64)?;
                    }
                    10 => {
                        let habit = Bamboo::sample(plant.seed, &p);
                        numeric.push("plant_bamboo_culms", habit.culms as f64)?;
                        numeric.push("plant_bamboo_nominal_nodes_per_culm", habit.nodes as f64)?;
                    }
                    _ => {}
                }
            }
            if scene.generator_version >= super::plants::pinnate::INTRODUCED {
                if let Some(habit) = super::plants::pinnate::Habit::sample(plant, &p) {
                    let prefix = super::plants::species_name(plant.variant);
                    for (key, value) in [
                        ("crowns", habit.crowns as f64),
                        ("fronds", habit.fronds as f64),
                        (
                            "leading_crown_height_fraction",
                            f64::from(habit.crown_elevation),
                        ),
                        ("rank_stagger_in_pitches", f64::from(habit.rank_stagger)),
                    ] {
                        numeric.push(&format!("plant_{prefix}_{key}"), value)?;
                    }
                }
            }
            if plant.variant % super::plants::SPECIES == 3
                && scene.generator_version >= super::plants::SPLIT_LEAF_VERSION
            {
                let canopy = super::plants::split_leaf_stats(plant.seed, &p);
                for (key, count) in [
                    ("plant_split_leaf_blades", canopy.leaves),
                    ("plant_split_leaf_intact_blades", canopy.intact_leaves),
                    ("plant_split_leaf_marginal_clefts", canopy.marginal_clefts),
                    ("plant_split_leaf_closed_windows", canopy.closed_windows),
                ] {
                    numeric.push(key, f64::from(count))?;
                }
            }
            if plant.variant % super::plants::SPECIES == 5 {
                let cane = super::plants::CaneHabit::sample(plant.seed);
                for (key, value) in [
                    ("plant_cane_leaf_half_width_over_reach", cane.width_fraction),
                    (
                        "plant_cane_leaf_arch_control_over_reach",
                        cane.arch_fraction,
                    ),
                    ("plant_cane_leaf_twist_limit_radians", cane.twist_radians),
                ] {
                    numeric.push(key, value as f64)?;
                }
            }
            let pot = super::plants::PotProfile::sample(plant.seed);
            let (pot_radius, pot_height) = pot.dimensions(plant, &p);
            if scene.generator_version >= super::plants::pots::FORMED {
                let v = super::plants::pots::Vessel::fit(
                    plant.seed,
                    &pot,
                    p.pot_taper,
                    pot_radius,
                    pot_height,
                );
                for (key, value) in [
                    ("planter_section", format!("{:?}", v.body)),
                    ("planter_edge", format!("{:?}", v.rim)),
                ] {
                    *report
                        .categories
                        .entry(key.into())
                        .or_default()
                        .entry(value)
                        .or_default() += 1;
                }
                numeric.push("planter_contact_radius_m", f64::from(v.contact_radius_m))?;
                numeric.push("planter_applied_flute_depth", f64::from(v.relief))?;
                if let Some(tray) = v.tray {
                    *report
                        .categories
                        .entry("planter_tray_outline".into())
                        .or_default()
                        .entry(
                            if tray.independent_round {
                                "IndependentRound"
                            } else {
                                "Matched"
                            }
                            .into(),
                        )
                        .or_default() += 1;
                    numeric.push("planter_tray_radius_m", f64::from(tray.radius_m))?;
                    numeric.push(
                        "planter_tray_rise_m",
                        f64::from(tray.height_m - tray.seat_m),
                    )?;
                }
            }
            if scene.generator_version >= super::plants::soil::INTRODUCED {
                let mix = super::plants::soil::stats(plant, &pot, pot_radius, pot_height);
                *report
                    .categories
                    .entry("plant_potting_medium".into())
                    .or_default()
                    .entry(format!("{:?}", mix.medium))
                    .or_default() += 1;
                for (key, value) in [
                    ("plant_coarse_grains", mix.coarse_grains as f64),
                    (
                        "plant_nominal_grain_diameter_m",
                        mix.nominal_grain_diameter_m as f64,
                    ),
                    (
                        "plant_coarse_grain_ellipse_fraction",
                        mix.coarse_footprint_fraction as f64,
                    ),
                ] {
                    numeric.push(key, value)?;
                }
            }
            let support = plant
                .support
                .and_then(|id| scene.objects.iter().find(|o| o.id == id));
            *report
                .categories
                .entry("plant_support".into())
                .or_default()
                .entry(support.map_or_else(|| "floor".into(), |o| o.kind.class_name().into()))
                .or_default() += 1;
            *report
                .categories
                .entry("plant_pot_saucer".into())
                .or_default()
                .entry(pot.saucer.to_string())
                .or_default() += 1;
            *report
                .categories
                .entry("plant_growth_habit".into())
                .or_default()
                .entry(super::plants::species_name(plant.variant).into())
                .or_default() += 1;
            *report
                .categories
                .entry("plant_pot_sides".into())
                .or_default()
                .entry(pot.sides.to_string())
                .or_default() += 1;
            for (key, value) in [
                ("plant_pot_height_m", pot_height),
                ("plant_pot_radius_m", pot_radius),
                (
                    "plant_pot_height_to_diameter",
                    pot_height / (2. * pot_radius),
                ),
                ("plant_support_height_m", plant.position.y),
                ("plant_pot_taper", p.pot_taper),
                ("plant_leaf_density", p.density),
                ("plant_maturity", p.maturity),
                ("plant_phyllotaxis_radians", p.phyllotaxis),
                ("plant_leaf_aspect", p.leaf_aspect),
                ("plant_crown_skew", p.crown_skew),
                ("plant_leaf_droop", p.droop),
                ("plant_branching", p.branching),
                ("plant_crown_spread", p.crown_spread),
                ("plant_leaf_curl", p.leaf_curl),
                ("plant_leaf_tip_exponent", p.leaf_tip_exponent),
                ("plant_pot_shoulder_fraction", pot.shoulder_height_fraction),
                ("plant_pot_pedestal_fraction", pot.pedestal_fraction),
            ] {
                numeric.push(key, value as f64)?;
            }
        }
        writeln!(
            scenes,
            "{},{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            scene.seed,
            layout_name,
            density,
            scene.lighting,
            scene.palette,
            scene.floor_style,
            scene.furniture_style,
            scene.ceiling_style,
            scene.room_size.x,
            scene.room_size.y,
            scene.room_size.z,
            main_count,
            scene.objects.len() - main_count,
            count(ObjectKind::Chair, false),
            scene.rejected_placements,
            scene.daylight_lux,
            scene
                .domain()
                .map(|d| d.photometry.diffuse_sky_lux().to_string())
                .unwrap_or_default()
        )?;
        for (name, value) in [
            (
                "room_area_m2",
                scene
                    .envelope
                    .as_ref()
                    .map_or(scene.room_size.x * scene.room_size.z, |e| {
                        super::envelope::polygon::area(&e.footprint)
                    }),
            ),
            ("room_aspect_ratio", scene.room_size.x / scene.room_size.z),
            ("room_width_m", scene.room_size.x),
            ("room_depth_m", scene.room_size.z),
            ("room_height_m", scene.room_size.y),
            ("sun_elevation_radians", scene.sun_elevation),
            ("sun_azimuth_radians", scene.sun_azimuth),
            ("light_kelvin", scene.light_kelvin),
            ("target_illuminance_lux", scene.target_lux),
            (
                "sun_illuminance_lux",
                super::architecture::sun_illuminance(&scene),
            ),
            ("main_instances", main_count as f32),
            ("main_chairs", count(ObjectKind::Chair, false) as f32),
            ("rejected_placements", scene.rejected_placements as f32),
        ] {
            numeric.push(name, value as f64)?;
        }
        for neighbor in [false, true] {
            let n = scene
                .humans
                .iter()
                .filter(|h| h.neighbor == neighbor)
                .count();
            let key = format!("{}/Person", if neighbor { "neighbor" } else { "main" });
            *report
                .object_counts_per_scene
                .entry(key.clone())
                .or_default()
                .entry(n)
                .or_default() += 1;
            *report
                .object_counts_by_layout
                .entry(format!("{layout_name}/{key}"))
                .or_default()
                .entry(n)
                .or_default() += 1;
        }
        numeric.push("people_per_scene", scene.humans.len() as f64)?;
        numeric.push(
            "camera_primary_room_fraction",
            scene
                .cameras
                .iter()
                .filter(|c| scene.in_primary_room(c.start, 0.0))
                .count() as f64
                / scene.cameras.len().max(1) as f64,
        )?;
        let mut shelf_loads = BTreeMap::<usize, usize>::new();
        let support_planes: Vec<_> = scene
            .objects
            .iter()
            .map(|o| {
                let plane = scene.support_plane(o);
                if let (Some(SupportPlane::LowerShelf), Some(id)) = (plane, o.support) {
                    *shelf_loads.entry(id).or_default() += 1;
                    let category = if scene.objects[id].kind == ObjectKind::Locker {
                        "locker_shelf_item"
                    } else {
                        "table_lower_shelf_item"
                    };
                    *report
                        .categories
                        .entry(category.into())
                        .or_default()
                        .entry(format!("{:?}", o.kind))
                        .or_default() += 1;
                }
                plane
            })
            .collect();
        regularity::record_tabletops(&scene, &support_planes, &mut numeric)?;
        for object in &scene.objects {
            content::record_object(&scene, object, &mut report.categories, &mut numeric)?;
            if scene.generator_version
                >= super::objects::public::education::changing::STORAGE_VERSION
                && !object.neighbor
                && object.kind == ObjectKind::Locker
            {
                numeric.push(
                    "locker_shelf_items",
                    shelf_loads.get(&object.id).copied().unwrap_or_default() as f64,
                )?;
            }
            if !object.neighbor && object.kind.is_surface() {
                let p = super::items::parameters(&scene, object);
                *report
                    .categories
                    .entry("surface_task".into())
                    .or_default()
                    .entry(p.dominant_task().into())
                    .or_default() += 1;
                for (task, weight) in super::items::TASKS.into_iter().zip(p.task_weights) {
                    numeric.push(&format!("surface_task_weight_{task}"), weight as f64)?;
                }
                numeric.push(
                    "surface_catalog_room_coherence",
                    p.catalog.room_coherence as f64,
                )?;
                for (task, name) in super::items::TASKS.iter().enumerate() {
                    numeric.push(
                        &format!("surface_item_prior_entropy_{name}"),
                        p.catalog.entropy(task) as f64,
                    )?;
                    for (index, kind) in super::items::catalog::CATALOG[task].iter().enumerate() {
                        numeric.push(
                            &format!("surface_item_prior_{name}_{kind:?}"),
                            p.catalog.probabilities[task][index] as f64,
                        )?;
                    }
                }
                for (key, value) in [
                    ("surface_occupancy", p.occupancy),
                    ("surface_clustering", p.clustering),
                    ("surface_alignment", p.alignment),
                    ("surface_rotation", p.rotation),
                ] {
                    numeric.push(key, value as f64)?;
                }
            }
            if object.kind == ObjectKind::Cabinet && !object.neighbor {
                let p = super::objects::storage::parameters(object);
                *report
                    .categories
                    .entry("storage_front".into())
                    .or_default()
                    .entry(
                        [
                            "hinged",
                            "drawers",
                            "mixed",
                            "open_bays",
                            "sliding",
                            "slatted",
                        ][p.front as usize]
                            .into(),
                    )
                    .or_default() += 1;
                *report
                    .categories
                    .entry("storage_handle".into())
                    .or_default()
                    .entry(p.handle.to_string())
                    .or_default() += 1;
                *report
                    .categories
                    .entry("storage_front_handle".into())
                    .or_default()
                    .entry(format!("{}/{}", p.front, p.handle))
                    .or_default() += 1;
                if p.front == 3 {
                    numeric.push("storage_open_fraction", p.open_fraction as f64)?;
                }
            }
            if matches!(
                object.kind,
                ObjectKind::MobileCart
                    | ObjectKind::DrawerUnit
                    | ObjectKind::Bench
                    | ObjectKind::Ottoman
                    | ObjectKind::RoomDivider
            ) {
                if object.kind == ObjectKind::Ottoman {
                    let p = super::objects::services::ottoman::parameters(object);
                    numeric.push("service_roundness", p.roundness as f64)?;
                    numeric.push("ottoman_crown", p.crown as f64)?;
                    numeric.push("ottoman_base_height_m", p.base_height as f64)?;
                    numeric.push("ottoman_cap_fraction", p.cap_fraction as f64)?;
                }
                if object.kind == ObjectKind::Bench {
                    let p = super::objects::services::bench::parameters(object);
                    numeric.push("bench_seat_height_m", p.seat_height as f64)?;
                    numeric.push("bench_seat_thickness_m", p.seat_thickness as f64)?;
                    if !p.slats {
                        numeric.push("service_roundness", p.roundness as f64)?;
                    }
                }
                if object.kind == ObjectKind::RoomDivider {
                    let p = super::objects::services::divider::parameters(object);
                    numeric.push(
                        "service_panel_fraction",
                        ((p.top - p.bottom) / object.size.y) as f64,
                    )?;
                    numeric.push("divider_panel_count", p.weights.len() as f64)?;
                    numeric.push("divider_stand_span_fraction", p.stand_span as f64)?;
                }
                if object.kind == ObjectKind::MobileCart {
                    let p = super::objects::services::cart::parameters(object);
                    numeric.push("cart_shelf_count", p.shelf_tops.len() as f64)?;
                    for gap in p.shelf_tops.windows(2) {
                        numeric.push(
                            "cart_shelf_clearance_m",
                            (gap[1] - gap[0] - p.thickness) as f64,
                        )?;
                    }
                }
                *report
                    .categories
                    .entry("service_structure".into())
                    .or_default()
                    .entry(super::objects::services::construction(object))
                    .or_default() += 1;
            }
            if object.kind == ObjectKind::Sofa
                || object.kind == ObjectKind::Chair && object.variant == 8
            {
                let p = super::objects::seating::parameters_at(object, scene.generator_version);
                for (name, value) in [
                    ("sofa_cushion_m", p.cushion),
                    ("sofa_seat_height_m", p.seat_height),
                    ("sofa_arm_width_m", p.arm_width),
                    ("sofa_leg_height_m", p.leg_height),
                    ("sofa_arm_rise_m", p.arm_rise_m),
                    ("sofa_arm_crown", p.arm_crown),
                    ("sofa_arm_roundness", p.arm_roundness),
                    ("sofa_cushion_gap_m", p.cushion_gap_m),
                ] {
                    numeric.push(name, value as f64)?;
                }
                numeric.push("upholstery_cushion_crown", p.cushion_crown as f64)?;
                numeric.push("upholstery_cushion_dish_m", p.cushion_dish_m as f64)?;
                numeric.push("upholstery_seam_radius_m", p.seam_radius_m as f64)?;
                let widths = super::objects::seating::module_widths_for(object, &p);
                for &width in &widths {
                    numeric.push("sofa_module_width_m", f64::from(width))?;
                }
                let frame =
                    super::objects::seating::foundation::Foundation::new(object, &p, &widths);
                numeric.push("sofa_frame_sections", frame.sections.len() as f64)?;
                numeric.push("sofa_frame_floor_glides", frame.glide_count() as f64)?;
                for section in &frame.sections {
                    numeric.push(
                        "sofa_frame_section_width_m",
                        f64::from(section.right - section.left),
                    )?;
                    numeric.push(
                        "sofa_frame_section_depth_m",
                        f64::from(section.back - section.front),
                    )?;
                }
                for (key, value) in [
                    ("sofa_frame_type", format!("{:?}", frame.base)),
                    ("sofa_frame_stock", format!("{:?}", frame.stock)),
                ] {
                    *report
                        .categories
                        .entry(key.into())
                        .or_default()
                        .entry(value)
                        .or_default() += 1;
                }
                if p.pillows && object.size.x > 1.2 {
                    numeric.push("sofa_pillow_maximum_width_m", p.pillow_width_m as f64)?;
                    numeric.push("sofa_pillow_roll_radians", p.pillow_roll as f64)?;
                }
                for (key, value) in [
                    (
                        "sofa_configuration",
                        if p.chaise {
                            if p.left_return {
                                "left_return"
                            } else {
                                "right_return"
                            }
                            .to_owned()
                        } else {
                            format!("{}-seat", p.modules)
                        },
                    ),
                    ("sofa_upholstery", format!("{:?}", p.upholstery)),
                    ("sofa_arm_structure", p.arm_style.to_string()),
                    ("sofa_base_structure", p.base_style.to_string()),
                    ("sofa_back_structure", p.back_style.to_string()),
                    ("sofa_seat_structure", p.seat_style.to_string()),
                    ("seating_recliner", p.recliner.to_string()),
                ] {
                    *report
                        .categories
                        .entry(key.into())
                        .or_default()
                        .entry(value)
                        .or_default() += 1;
                }
                if p.recliner {
                    numeric.push("recliner_extension", p.recliner_extension as f64)?;
                } else if p.arm_style == 2 {
                    numeric.push("sofa_arm_sweep_m", p.arm_sweep_m as f64)?;
                }
            }
            if object.kind == ObjectKind::Plant {
                let p = super::plants::PotProfile::sample(object.seed);
                for (name, value) in [
                    ("planter_belly", p.belly),
                    ("planter_neck", p.neck),
                    ("planter_wall_fraction", p.wall_fraction),
                    ("planter_flute_depth", p.flute_depth),
                    ("planter_flute_count", p.flute_count as f32),
                    ("planter_lip_fraction", p.lip_height_fraction),
                    ("planter_saucer_radius_fraction", p.saucer_radius),
                    ("planter_base_rounding", p.base_rounding),
                ] {
                    numeric.push(name, value as f64)?;
                }
            }
            if let Some(meal) =
                super::objects::kitchen::serving_for_object(object, scene.generator_version)
            {
                *report
                    .categories
                    .entry("dining_serving".into())
                    .or_default()
                    .entry(format!("{meal:?}"))
                    .or_default() += 1;
                if meal == super::objects::kitchen::Serving::Soup
                    && scene.generator_version >= super::materials::broth::INTRODUCED
                {
                    let dish = super::objects::kitchen::dishware::object_parameters(
                        object,
                        scene.generator_version,
                    );
                    let soup = super::objects::kitchen::Soup::sample(object, &dish);
                    *report
                        .categories
                        .entry("dining_soup_recipe".into())
                        .or_default()
                        .entry(format!("{:?}", soup.recipe))
                        .or_default() += 1;
                    numeric.push("dining_soup_garnish_count", soup.piece_count() as f64)?;
                    numeric.push("dining_soup_fill_height_m", f64::from(soup.fill_height_m))?;
                }
            }
            if let Some(garden) =
                super::objects::tables::garden::GardenFurniture::for_object(object)
            {
                *report
                    .categories
                    .entry("garden_dining_base".into())
                    .or_default()
                    .entry(format!("{:?}", garden.base))
                    .or_default() += 1;
                numeric.push("garden_dining_drainage_gap_m", f64::from(garden.gap_m))?;
                numeric.push("garden_dining_slat_count", garden.slats as f64)?;
                if object.kind == ObjectKind::Table {
                    numeric.push("table_length_m", f64::from(object.size.x))?;
                    numeric.push("table_width_m", f64::from(object.size.z))?;
                    numeric.push("table_top_thickness_m", f64::from(garden.thickness_m))?;
                    *report
                        .categories
                        .entry("table_top_surface".into())
                        .or_default()
                        .entry(format!("{:?}", garden.deck))
                        .or_default() += 1;
                }
            } else if object.kind.has_table_outline() {
                let p = super::objects::tables::parameters(object);
                let linen = super::objects::tables::dining_linen(object);
                if let Some(cloth) = linen {
                    let reverse =
                        cloth.table_slot(object, scene.generator_version) != cloth.weave.slot();
                    for (key, label) in [
                        ("table_linen_weave", format!("{:?}", cloth.weave)),
                        (
                            "table_linen_dye",
                            if reverse { "reverse" } else { "house" }.to_owned(),
                        ),
                    ] {
                        *report
                            .categories
                            .entry(key.into())
                            .or_default()
                            .entry(label)
                            .or_default() += 1;
                    }
                    numeric.push("table_linen_max_drop_m", cloth.max_drop_m.into())?;
                } else if p.top_surface == super::materials::Surface::Wood {
                    let wood = super::objects::tables::TimberProgram::sample(
                        super::objects::tables::product_seed(object),
                    );
                    *report
                        .categories
                        .entry("table_timber_stock".into())
                        .or_default()
                        .entry(format!("{:?}", wood.stock))
                        .or_default() += 1;
                    if let Some(pitch) = wood.pitch_m {
                        numeric.push("table_timber_nominal_strip_width_m", f64::from(pitch))?;
                    }
                } else if scene.generator_version
                    >= super::objects::tables::REGISTERED_SHEET_VERSION
                {
                    if let Some(cut) = super::objects::tables::sheet_cut(object, &p) {
                        *report
                            .categories
                            .entry("table_sheet_edge".into())
                            .or_default()
                            .entry(format!("{:?}", cut.edge))
                            .or_default() += 1;
                        numeric.push(
                            "table_sheet_heading_deg",
                            f64::from(cut.heading_rad.to_degrees()),
                        )?;
                        numeric.push("table_sheet_origin_u_m", f64::from(cut.face_origin_m.x))?;
                        numeric.push("table_sheet_origin_v_m", f64::from(cut.face_origin_m.y))?;
                    }
                }
                let bays = super::objects::tables::bay_count(object, &p);
                let shelf = p.lounge_shelf(object, scene.generator_version);
                let compact_frame = shelf.is_none() && bays == 0;
                if let Some(shelf) = shelf {
                    numeric.push(
                        "table_lower_shelf_items",
                        shelf_loads.get(&object.id).copied().unwrap_or(0) as f64,
                    )?;
                    numeric.push("table_lower_shelf_height_m", shelf.top_y_m.into())?;
                    numeric.push("table_lower_shelf_width_m", shelf.width_m.into())?;
                    numeric.push(
                        "table_shelf_post_width_m",
                        (2.0 * shelf.post_half_width_m).into(),
                    )?;
                    numeric.push("table_shelf_rail_height_m", shelf.rail_height_m.into())?;
                    numeric.push("table_lower_shelf_length_m", shelf.length_m.into())?;
                    if shelf.boards > 1 {
                        numeric.push("table_shelf_slat_count", shelf.boards as f64)?;
                        numeric.push("table_shelf_slat_gap_m", shelf.gap_m.into())?;
                    }
                }
                if object.variant == super::objects::tables::SHARED_ROW_VARIANT {
                    let (pitch, leaves) =
                        super::objects::tables::row_stock_dimensions(object, &p, bays);
                    numeric.push("shared_row_station_spacing_m", f64::from(pitch))?;
                    numeric.push("shared_row_worktop_leaves", leaves as f64)?;
                }
                *report
                    .categories
                    .entry("table_support".into())
                    .or_default()
                    .entry(if let Some(shelf) = shelf {
                        format!("lower_shelf_{}", shelf.deck.name())
                    } else if p.workstation.is_some() {
                        "workstation_columns".to_owned()
                    } else if object.variant == super::objects::tables::SHARED_ROW_VARIANT {
                        format!("shared_row_bay_{}", p.bay_style)
                    } else if bays > 0 {
                        format!("conference_bay_{}", p.bay_style)
                    } else {
                        p.support.to_string()
                    })
                    .or_default() += 1;
                for (key, value) in [
                    (
                        "table_top_thickness_m",
                        linen.map_or(p.top_thickness, |cloth| cloth.core_thickness(&p)),
                    ),
                    ("table_outline_exponent", p.outline_exponent),
                    ("table_taper", p.taper),
                    ("table_capsule_blend", p.capsule_blend),
                    ("table_polygon_blend", p.polygon_blend),
                    ("table_boat_blend", p.boat_blend),
                    ("table_length_m", object.size.x.max(object.size.z)),
                    ("table_width_m", object.size.x.min(object.size.z)),
                ] {
                    numeric.push(key, value as f64)?;
                }
                if let Some(desk) = &p.workstation {
                    if let Some(fit) = desk.installation(object, scene.generator_version) {
                        numeric.push("desk_column_depth_m", fit.column_depth_m.into())?;
                        numeric.push("desk_column_stages", fit.stages.into())?;
                        numeric.push("desk_glide_height_m", fit.glide_height_m.into())?;
                        numeric.push("desk_foot_height_m", fit.foot_height_m.into())?;
                        if fit.panel_gap_m > 0. {
                            numeric.push("desk_panel_gap_m", fit.panel_gap_m.into())?;
                        }
                    }
                    numeric.push("desk_column_width_m", desk.post_width_m as f64)?;
                    numeric.push(
                        "desk_foot_length_m",
                        (desk.foot_fraction * object.size.z) as f64,
                    )?;
                    if let Some(panel) = &desk.modesty {
                        numeric.push("desk_modesty_panel_drop_m", panel.drop_m as f64)?;
                    }
                } else if shelf.is_none() {
                    numeric.push("table_leg_radius_m", p.leg_radius as f64)?;
                    numeric.push("table_leg_rake_m", p.leg_rake as f64)?;
                    numeric.push("table_leg_inset_m", p.leg_inset as f64)?;
                }
                if p.boat_blend > 0. {
                    numeric.push("table_boat_end_width", p.boat_end_width as f64)?;
                    numeric.push("table_boat_shoulder", p.boat_shoulder as f64)?;
                }
                if bays > 0 {
                    numeric.push("table_support_bays", bays as f64)?;
                    numeric.push("table_support_span_pitch_m", p.span_pitch as f64)?;
                    numeric.push("table_end_overhang_m", p.end_overhang as f64)?;
                    numeric.push("table_beam_depth_m", p.beam_depth as f64)?;
                    numeric.push("table_bay_width_fraction", p.bay_width as f64)?;
                    numeric.push("table_bay_rake_m", p.bay_rake as f64)?;
                }
                if p.polygon_blend > 0. {
                    numeric.push("table_polygon_sides", p.polygon_sides as f64)?;
                    numeric.push("table_polygon_rounding", p.polygon_rounding as f64)?;
                    numeric.push("table_polygon_phase_rad", p.polygon_phase as f64)?;
                }
                if (compact_frame && p.support == 9) || (bays > 0 && p.bay_style == 5) {
                    numeric.push("table_pedestal_waist", p.pedestal_waist as f64)?;
                    numeric.push("table_pedestal_shoulder", p.pedestal_shoulder as f64)?;
                    numeric.push("table_pedestal_facets", p.pedestal_facets as f64)?;
                }
                if compact_frame && matches!(p.support, 2 | 7) {
                    numeric.push("table_pedestal_radius_fraction", p.pedestal_radius as f64)?;
                    numeric.push(
                        "table_pedestal_base_radius_fraction",
                        p.pedestal_base_radius as f64,
                    )?;
                }
                if compact_frame && p.support == 2 {
                    numeric.push("table_pedestal_base_aspect", p.pedestal_base_aspect as f64)?;
                }
                if compact_frame && p.support < 2 {
                    numeric.push("table_leg_taper", p.leg_taper as f64)?;
                    numeric.push("table_leg_aspect", p.leg_aspect as f64)?;
                }
                if compact_frame && (p.support == 3 || p.support == 7) {
                    numeric.push("table_frame_bend_m", p.frame_bend_m as f64)?;
                }
                if compact_frame && p.support == 6 {
                    numeric.push("table_trestle_spread", p.trestle_spread as f64)?;
                }
                if compact_frame && p.support == 7 {
                    numeric.push("table_spider_sweep", p.spider_sweep as f64)?;
                }
                *report
                    .categories
                    .entry("table_top_surface".into())
                    .or_default()
                    .entry(format!(
                        "{:?}",
                        linen.map_or(p.top_surface, |_| super::materials::Surface::Fabric)
                    ))
                    .or_default() += 1;
            }
            let (category, family) = match object.kind {
                ObjectKind::Chair => ("chair_family", object.variant),
                ObjectKind::Laptop => (
                    "laptop_family",
                    object.variant & super::objects::computers::FAMILY_MASK,
                ),
                _ => continue,
            };
            *report
                .categories
                .entry(category.into())
                .or_default()
                .entry(family.to_string())
                .or_default() += 1;
            if object.kind == ObjectKind::Laptop {
                let p = super::objects::computers::parameters(object);
                for (name, value) in [
                    ("laptop_aspect", p.aspect_ratio),
                    ("laptop_chassis_m", p.chassis_m),
                    ("laptop_bezel_m", p.bezel_m),
                    ("laptop_keyboard_fraction", p.keyboard_fraction),
                    ("laptop_lid_m", p.lid_m),
                    ("laptop_corner_m", p.corner_m),
                ] {
                    numeric.push(name, value as f64)?;
                }
                numeric.push("laptop_lid_angle_radians", p.hinge_radians as f64)?;
                if let Some(e) = p.enclosure(object, scene.generator_version) {
                    for (key, value) in [
                        ("laptop_rear_cover", format!("{:?}", e.rear_cover.style)),
                        ("laptop_hinge", format!("{:?}", e.hinge.style)),
                    ] {
                        *report
                            .categories
                            .entry(key.into())
                            .or_default()
                            .entry(value)
                            .or_default() += 1;
                    }
                    numeric.push("laptop_hinge_radius_m", e.hinge.radius_m as f64)?;
                }
                if let Some(face) = p.lid_face(object, scene.generator_version) {
                    for (name, value) in [
                        ("laptop_side_bezel_m", face.side_bezel_m),
                        ("laptop_top_bezel_m", face.top_bezel_m),
                        ("laptop_chin_m", face.chin_m),
                        ("laptop_screen_recess_m", face.screen_recess_m),
                        ("laptop_active_width_m", face.active_size_m.x),
                        ("laptop_active_height_m", face.active_size_m.y),
                    ] {
                        numeric.push(name, value as f64)?;
                    }
                    for (key, value) in [
                        ("laptop_bezel_construction", format!("{:?}", face.bezel)),
                        (
                            "laptop_camera_window",
                            face.camera
                                .map_or_else(|| "Absent".into(), |c| format!("{:?}", c.window)),
                        ),
                    ] {
                        *report
                            .categories
                            .entry(key.into())
                            .or_default()
                            .entry(value)
                            .or_default() += 1;
                    }
                }
                if scene.generator_version >= super::objects::computers::speakers::INTRODUCED {
                    let speakers = p.speaker_bank(object, scene.generator_version);
                    let layout = speakers
                        .as_ref()
                        .map_or("NoDeckGrille".to_owned(), |s| format!("{:?}", s.layout));
                    *report
                        .categories
                        .entry("laptop_grille_layout".into())
                        .or_default()
                        .entry(layout)
                        .or_default() += 1;
                    if let Some(bank) = speakers {
                        numeric.push("laptop_grille_recess_m", bank.recess_m as f64)?;
                        for opening in bank.openings() {
                            numeric.push(
                                "laptop_grille_length_m",
                                opening.size_xz_m.max_element() as f64,
                            )?;
                            numeric.push(
                                "laptop_grille_width_m",
                                opening.size_xz_m.min_element() as f64,
                            )?;
                        }
                    }
                }
                if let Some(bank) = p.io_bank(object) {
                    let dock = bank.ports[0].center_m;
                    let side = if dock.x < 0. { "left" } else { "right" };
                    *report
                        .categories
                        .entry("laptop_charge_side".into())
                        .or_default()
                        .entry(side.into())
                        .or_default() += 1;
                    numeric.push("laptop_fitted_socket_count", bank.ports.len() as f64)?;
                }
            } else {
                let yaw = (object.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                numeric.push("chair_yaw_radians", yaw as f64)?;
                // Stool/armchair geometry has its own program; do not report
                // unused office-back parameters as realized scene diversity.
                if matches!(object.variant, 6 | 7) {
                    let p = super::objects::chairs::stool::parameters_at(
                        object,
                        scene.generator_version,
                    );
                    let support = p.support_at(object, scene.generator_version);
                    for (key, value) in [
                        ("stool_seat_height_m", p.seat_height_m),
                        (
                            "stool_seat_to_rail_drop_m",
                            p.seat_height_m - support.rail_top_m,
                        ),
                        ("stool_footrest_depth_m", support.rail_depth_m),
                        ("stool_seat_aspect", p.seat_aspect),
                        ("stool_seat_roundness", p.seat_roundness),
                        ("stool_padding_m", p.padding_m),
                        ("stool_footrest_height_m", p.footrest_height_m),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                    *report
                        .categories
                        .entry("stool_base".into())
                        .or_default()
                        .entry(p.base.to_string())
                        .or_default() += 1;
                }
                if object.variant >= super::objects::chairs::FAMILIES
                    || matches!(object.variant, 6..=8)
                {
                    continue;
                }
                let p = super::objects::chairs::parameters_at(object, scene.generator_version);
                if let Some(stock) = p.underframe(object, scene.generator_version) {
                    content::record_underframe(stock, &mut numeric, &mut report.categories)?;
                }
                if let Some(stock) = p.swivel_pedestal(object, scene.generator_version) {
                    content::record_swivel(&stock, &mut numeric, &mut report.categories)?;
                }
                if let Some(stock) = p.caster_stock(object, scene.generator_version) {
                    content::record_chair_casters(stock, &mut report.categories);
                }
                if let Some(seat) = p.formed_seat {
                    *report
                        .categories
                        .entry("chair_formed_seat_table_order".into())
                        .or_default()
                        .entry(seat.table_order.to_string())
                        .or_default() += 1;
                    for (key, value) in [
                        ("chair_formed_seat_center_thickness_m", seat.gauge_m),
                        ("chair_formed_seat_side_rise_m", seat.side_rise_m),
                        ("chair_formed_seat_rear_rise_m", seat.rear_rise_m),
                        ("chair_formed_seat_nose_drop_m", seat.nose_drop_m),
                        ("chair_formed_seat_width_taper", seat.width_taper),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                } else {
                    for (key, value) in [
                        ("chair_seat_crown", p.seat_crown),
                        ("chair_seat_dish_m", p.seat_dish_m),
                        ("chair_seat_roundness", p.seat_roundness),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                }
                for (key, value) in [
                    ("chair_base_structure", p.base_style),
                    ("chair_seat_structure", p.seat_style),
                    ("chair_back_structure", p.back_construction),
                ] {
                    *report
                        .categories
                        .entry(key.into())
                        .or_default()
                        .entry(value.to_string())
                        .or_default() += 1;
                }
                if p.headrest {
                    *report
                        .categories
                        .entry("chair_headrest_structure".into())
                        .or_default()
                        .entry(p.headrest_style.to_string())
                        .or_default() += 1;
                }
                if matches!(object.variant, 0 | 1 | 5 | 9) {
                    *report
                        .categories
                        .entry("chair_casters".into())
                        .or_default()
                        .entry(p.casters.to_string())
                        .or_default() += 1;
                }
                if let Some(mount) = p.back_mount(object, scene.generator_version) {
                    *report
                        .categories
                        .entry("chair_back_mount".into())
                        .or_default()
                        .entry(mount.style.name().into())
                        .or_default() += 1;
                    for (key, value) in [
                        ("chair_back_mount_stock_width_m", mount.width_m),
                        ("chair_back_mount_section_depth_m", mount.section_depth_m),
                        (
                            "chair_back_mount_nominal_bend_radius_m",
                            mount.bend_radius_m,
                        ),
                    ] {
                        numeric.push(key, f64::from(value))?;
                    }
                }
                if p.back_construction >= 2 {
                    numeric.push("chair_back_waist", p.back_waist as f64)?;
                    numeric.push("chair_crest_rounding", p.crest_rounding as f64)?;
                }
                if p.armrests {
                    numeric.push("chair_arm_pad_width_m", p.arm_pad_width_m as f64)?;
                    if let Some(pad) = p.arm_pad(object, scene.generator_version) {
                        *report
                            .categories
                            .entry("chair_arm_pad_stock".into())
                            .or_default()
                            .entry(pad.stock.name().into())
                            .or_default() += 1;
                        for (key, value) in [
                            ("chair_arm_pad_gauge_m", pad.gauge_m),
                            ("chair_arm_pad_front_taper", pad.front_taper),
                            ("chair_arm_pad_rear_taper", pad.rear_taper),
                            ("chair_arm_pad_lateral_sweep_m", pad.sweep_m),
                            ("chair_arm_pad_fore_aft_offset_m", pad.offset_z_m),
                        ] {
                            numeric.push(key, f64::from(value))?;
                        }
                    } else {
                        numeric.push("chair_arm_pad_roundness", f64::from(p.arm_pad_roundness))?;
                    }
                    *report
                        .categories
                        .entry("chair_arm_support".into())
                        .or_default()
                        .entry(p.arm_support.to_string())
                        .or_default() += 1;
                }
                if p.headrest {
                    for (key, value) in [
                        ("chair_headrest_width_fraction", p.headrest_width_fraction),
                        ("chair_headrest_height_m", p.headrest_height_m),
                        ("chair_headrest_curvature_m", p.headrest_curvature_m),
                    ] {
                        numeric.push(key, value as f64)?;
                    }
                }
                *report
                    .categories
                    .entry("chair_headrest".into())
                    .or_default()
                    .entry(p.headrest.to_string())
                    .or_default() += 1;
                for (name, value) in [
                    ("chair_curvature_m", p.curvature),
                    ("chair_taper", p.taper),
                    ("chair_shell_m", p.shell_thickness),
                    ("chair_recline_radians", p.recline),
                    ("chair_arm_height_m", p.arm_height),
                    ("chair_lumbar_m", p.lumbar),
                    ("chair_shoulder_flare", p.shoulder_flare),
                    ("chair_seat_width_fraction", p.seat_width_fraction),
                    ("chair_seat_depth_fraction", p.seat_depth_fraction),
                    ("chair_back_width_fraction", p.back_width_fraction),
                    ("chair_leg_splay", p.leg_splay),
                    ("chair_base_radius_fraction", p.base_radius_fraction),
                ] {
                    numeric.push(name, value as f64)?;
                }
                if let Some(stock) = p.runner_stock(object, scene.generator_version) {
                    use super::objects::chairs::RunnerSection;
                    let section = match stock.section {
                        RunnerSection::RoundTube => "round_tube",
                        RunnerSection::BentPlywood => "bent_plywood",
                    };
                    *report
                        .categories
                        .entry("chair_runner_section".into())
                        .or_default()
                        .entry(section.into())
                        .or_default() += 1;
                    for (key, value) in [
                        ("chair_runner_width_m", stock.width_m),
                        ("chair_runner_thickness_m", stock.thickness_m),
                        ("chair_runner_nominal_bend_radius_m", stock.bend_radius_m),
                        (
                            "chair_runner_front_rake_depth_fraction",
                            stock.floor_front_fraction - stock.mount_front_fraction,
                        ),
                    ] {
                        numeric.push(key, f64::from(value))?;
                    }
                } else if scene.generator_version < super::objects::chairs::RUNNER_VERSION
                    && object.variant % super::objects::chairs::FAMILIES == 2
                {
                    numeric.push("chair_frame_bend_m", p.frame_bend_m as f64)?;
                }
                if let Some(stock) = p.tension_back(object, scene.generator_version) {
                    use super::objects::chairs::{TensionInfill, WebbingDirection};
                    numeric.push(
                        "chair_tension_rail_diameter_m",
                        f64::from(2. * stock.rail_radius_m),
                    )?;
                    let construction = match stock.infill {
                        TensionInfill::OpenCord => {
                            numeric.push("chair_mesh_pitch_m", p.mesh_pitch_m as f64)?;
                            "open_cord"
                        }
                        TensionInfill::WovenSling { gauge_m, ease_m } => {
                            numeric.push("chair_sling_gauge_m", gauge_m as f64)?;
                            numeric.push("chair_sling_ease_m", ease_m as f64)?;
                            "woven_sling"
                        }
                        TensionInfill::Webbing {
                            direction,
                            nominal_pitch_m,
                            fill_fraction,
                            ..
                        } => {
                            numeric
                                .push("chair_webbing_nominal_pitch_m", nominal_pitch_m as f64)?;
                            numeric.push("chair_webbing_fill_fraction", fill_fraction as f64)?;
                            match direction {
                                WebbingDirection::Horizontal => "horizontal_webbing",
                                WebbingDirection::Vertical => "vertical_webbing",
                            }
                        }
                    };
                    *report
                        .categories
                        .entry("chair_tension_back".into())
                        .or_default()
                        .entry(construction.into())
                        .or_default() += 1;
                }
            }
        }
        for human in &scene.humans {
            let shape = super::humans::morphology::phenotype(human);
            for (name, value) in [
                ("human_anny_gender_anchor", shape.gender),
                ("human_anny_age_anchor", shape.age),
                ("human_anny_muscle_anchor", shape.muscle),
                ("human_anny_weight_anchor", shape.weight),
                ("human_anny_height_anchor", shape.height),
                ("human_anny_proportions_anchor", shape.proportions),
                ("human_shoulder_span_m", human.shoulder_width as f64),
            ] {
                numeric.push(name, value)?;
            }
            if let Some(p) = &human.pose_program {
                if let Some(hands) = p.free_hands.filter(|_| p.exercise.is_none()) {
                    for (i, hand) in hands.into_iter().enumerate() {
                        if !human.worktop_contact.as_ref().is_some_and(|c| c.palms[i]) {
                            numeric.push("human_free_thumb_opposition", hand.opposition.into())?;
                            numeric.push("human_free_finger_spread_rad", hand.spread_rad.into())?;
                        }
                    }
                }
                numeric.push(
                    "human_hand_fixation_selected",
                    f64::from(u8::from(p.hand_fixation.is_some())),
                )?;
                if human.pose.seated() {
                    numeric.push(
                        "human_page_fixation_selected",
                        f64::from(u8::from(p.page_target_m().is_some())),
                    )?;
                    numeric.push(
                        "human_lesson_fixation_selected",
                        f64::from(u8::from(
                            p.study_target_m.is_some() && p.page_target_m().is_none(),
                        )),
                    )?;
                }
                if let Some(f) = p.hand_fixation {
                    numeric.push("human_hand_fixation_engagement", f.engagement.into())?;
                    numeric.push(
                        "human_hand_fixation_right_weight",
                        f.right_hand_weight.into(),
                    )?;
                }
                if let Some(e) = p.expression {
                    numeric.push("human_expression_smile", e.smile.into())?;
                    numeric.push("human_expression_asymmetry", e.asymmetry.into())?;
                    numeric.push("human_expression_lip_press", e.lip_press.into())?;
                    if let Some(action) = e.eyes {
                        numeric.push("human_eye_opening", action.opening.into())?;
                        numeric.push("human_brow_inner_lift_rest_m", action.inner_lift_m.into())?;
                        numeric.push("human_brow_outer_lift_rest_m", action.outer_lift_m.into())?;
                        numeric.push("human_eye_side_emphasis", action.emphasis.into())?;
                    }
                }
                let scale = human.stature / 1.75;
                let [upper, forearm] = p.limb_proportions.arm_lengths(scale);
                let [thigh, shin] = p.limb_proportions.leg_lengths(scale);
                for (name, value) in [
                    ("human_upper_arm_m", upper),
                    ("human_forearm_m", forearm),
                    ("human_thigh_m", thigh),
                    ("human_shin_m", shin),
                    ("pose_lean_x", p.lean.x),
                    ("pose_lean_z", p.lean.y),
                    ("pose_twist", p.torso_twist),
                    ("pose_stance_m", p.stance),
                    ("pose_stride_m", p.stride),
                    ("pose_phase", p.phase),
                ] {
                    numeric.push(name, value as f64)?;
                }
                for i in 0..2 {
                    for (name, value) in [
                        ("pose_arm_reach", p.arm_reach[i]),
                        ("pose_arm_elevation", p.arm_elevation[i]),
                        ("pose_arm_sweep", p.arm_sweep[i]),
                    ] {
                        numeric.push(name, value as f64)?;
                    }
                }
            }
            if let Some(a) = &human.appearance {
                use super::humans::hair::{HairStyle, HairTie};
                if let Some(style) = HairStyle::from_id(human.hairstyle) {
                    if let Some(cut) = a.hair_program.loc_cut.filter(|_| style == HairStyle::Locs) {
                        numeric.push("human_loc_diameter_rest_m", cut.diameter_m.into())?;
                        numeric.push(
                            "human_loc_nape_length_rest_m",
                            cut.nape_length_m(a.hair_program.drop_m).into(),
                        )?;
                        numeric.push("human_loc_layering", cut.layering.into())?;
                        numeric.push("human_loc_tip_diameters", cut.tip_diameters.into())?;
                    }
                    if let Some(cut) = a
                        .hair_program
                        .tie
                        .and_then(|tie| tie.bun)
                        .filter(|_| style == HairStyle::Bun)
                    {
                        use super::humans::hair::BunShape;
                        let shape = match cut.shape {
                            BunShape::Wound { turns } => {
                                numeric.push("human_bun_turns", turns.into())?;
                                "wound"
                            }
                            BunShape::Folded { crossover } => {
                                numeric.push("human_bun_crossover_fraction", crossover.into())?;
                                "folded"
                            }
                        };
                        *report
                            .categories
                            .entry("human_bun_shape".into())
                            .or_default()
                            .entry(shape.into())
                            .or_default() += 1;
                        numeric.push("human_bun_fullness", cut.fullness.into())?;
                        numeric.push("human_bun_aspect", cut.aspect.into())?;
                    }
                    let wears_fringe = a.hair_program.wears_fringe(style);
                    if wears_fringe {
                        if let Some(lay) = a.hair_program.fringe_lay {
                            numeric.push("human_fringe_sweep_head_widths", lay.sweep.into())?;
                            numeric.push("human_fringe_opening_head_widths", lay.opening.into())?;
                        }
                        if let Some(graduation) = a.hair_program.fringe_graduation {
                            numeric.push("human_fringe_tip_graduation", graduation.into())?;
                        }
                        if let Some(hem) = a.hair_program.fringe_hem {
                            numeric.push("human_fringe_section_fullness", hem.fullness.into())?;
                            numeric
                                .push("human_fringe_end_width_fraction", hem.end_width.into())?;
                            numeric.push("human_fringe_arch", hem.arch.into())?;
                            numeric.push("human_fringe_loft_rest_m", hem.loft_m.into())?;
                        }
                    }
                    numeric.push("human_worn_fringe", f64::from(u8::from(wears_fringe)))?;
                    if let Some(comb) = a.hair_program.tie.and_then(|t| t.combing) {
                        numeric.push("human_gather_sections", comb.sections.into())?;
                        numeric.push("human_gather_relief_m", comb.relief_m.into())?;
                        numeric.push("human_gather_part_end", comb.part_end.into())?;
                    } else if let Some(angle) = a.hair_program.comb_heading(style) {
                        numeric.push("human_scalp_comb_heading_rad", angle.into())?;
                    }
                }
                if let Some(suspension) = a.garment.front_suspension {
                    numeric.push("human_top_front_suspension", suspension.into())?;
                }
                if let Some(collar) = a.garment.collar {
                    use super::humans::garments::ShirtCollar;
                    *report
                        .categories
                        .entry("human_shirt_collar".into())
                        .or_default()
                        .entry(collar.name().into())
                        .or_default() += 1;
                    match collar {
                        ShirtCollar::TurnDown { fall_m, roll_m, .. } => {
                            numeric.push("human_collar_fall_rest_m", fall_m.into())?;
                            numeric.push("human_collar_roll_rest_m", roll_m.into())?;
                        }
                        ShirtCollar::Band { height_m } => {
                            numeric.push("human_collar_band_rest_m", height_m.into())?
                        }
                    }
                }
                let waist = match a.garment.tuck {
                    None => "untucked",
                    Some(tuck) => {
                        numeric.push("human_tuck_rise_rest_m", tuck.rise_m.into())?;
                        if tuck.front_offset_m.is_some() {
                            "front_tuck"
                        } else {
                            "full_tuck"
                        }
                    }
                };
                *report
                    .categories
                    .entry("human_shirt_waist".into())
                    .or_default()
                    .entry(waist.into())
                    .or_default() += 1;
                if let Some(wear) = a.garment.legwear {
                    *report
                        .categories
                        .entry("human_lower_garment".into())
                        .or_default()
                        .entry(wear.cut.label().into())
                        .or_default() += 1;
                    numeric.push("human_turnup_width_rest_m", wear.turnup_m.into())?;
                    if let Some(socks) = wear.socks {
                        numeric.push("human_sock_shin_fraction", socks.shin_fraction.into())?;
                    }
                }
                use super::humans::garments::PanelCut;
                let panels = if let Some(panel) = a.garment.upper_panels {
                    numeric.push("human_panel_dye_contrast", panel.dye_contrast.into())?;
                    match panel.cut {
                        PanelCut::Raglan {
                            underarm_fraction,
                            neck_fraction,
                        } => {
                            numeric
                                .push("human_raglan_underarm_fraction", underarm_fraction.into())?;
                            numeric.push("human_raglan_neck_fraction", neck_fraction.into())?;
                            "raglan"
                        }
                        PanelCut::Yoke {
                            height_fraction,
                            pitch,
                        } => {
                            numeric.push("human_yoke_height_fraction", height_fraction.into())?;
                            numeric.push("human_yoke_pitch", pitch.into())?;
                            "yoke"
                        }
                        PanelCut::ChestBand {
                            height_fraction,
                            width_m,
                            pitch,
                        } => {
                            numeric
                                .push("human_chest_band_height_fraction", height_fraction.into())?;
                            numeric.push("human_chest_band_width_rest_m", width_m.into())?;
                            numeric.push("human_chest_band_pitch", pitch.into())?;
                            "chest_band"
                        }
                    }
                } else {
                    "none"
                };
                *report
                    .categories
                    .entry("human_upper_panels".into())
                    .or_default()
                    .entry(panels.into())
                    .or_default() += 1;
                if let Some(cut) = a.hair_program.coil_profile.filter(|_| {
                    matches!(
                        HairStyle::from_id(human.hairstyle),
                        Some(HairStyle::Afro | HairStyle::TightCurls)
                    )
                }) {
                    numeric.push("human_coil_temple_taper", cut.temple_taper.into())?;
                    numeric.push("human_coil_definition", cut.definition.into())?;
                    if let Some(groups) = a.hair_program.coil_groups {
                        numeric
                            .push("human_coil_turn_radius_rest_m", groups.turn_radius_m.into())?;
                        numeric
                            .push("human_coil_groups_per_rest_m2", groups.groups_per_m2.into())?;
                        numeric.push("human_coil_crown_bias", groups.crown_bias.into())?;
                        numeric.push("human_coil_side_bias", groups.side_bias.into())?;
                    }
                }
                if let Some(sections) = a
                    .hair_program
                    .front_sections
                    .filter(|_| HairStyle::from_id(human.hairstyle).is_some_and(HairStyle::loose))
                {
                    numeric.push("human_hair_front_sections_left", sections[0].into())?;
                    numeric.push("human_hair_front_sections_right", sections[1].into())?;
                }
                if let (Some(cut), Some(style)) = (
                    a.hair_program.scalp_cut,
                    HairStyle::from_id(human.hairstyle),
                ) {
                    if style != HairStyle::Bald {
                        numeric.push(
                            "human_hair_temple_recession_rest_m",
                            cut.temple_recession_m.into(),
                        )?;
                        numeric
                            .push("human_hair_part_width_rest_m", cut.part_width(style).into())?;
                    }
                    if style == HairStyle::Buzz {
                        numeric.push("human_clipper_length_rest_m", cut.clip_length_m.into())?;
                        numeric.push("human_buzz_fibre_coverage", cut.buzz_coverage().into())?;
                    }
                    if let Some(taper) = a.hair_program.worn_clipper(style) {
                        numeric.push("human_clipper_rise_head_radii", taper.rise.into())?;
                        numeric.push("human_clipper_blend_head_radii", taper.blend.into())?;
                        numeric
                            .push("human_clipper_nape_drop_head_radii", taper.nape_drop.into())?;
                        numeric.push(
                            "human_clipper_edge_guard_fraction",
                            taper.edge_fraction.into(),
                        )?;
                    }
                }
                if let Some(temple) = HairStyle::from_id(human.hairstyle)
                    .and_then(|style| a.hair_program.worn_temple_cut(style))
                {
                    numeric.push(
                        "human_sideburn_drop_ear_heights",
                        temple.sideburn_drop.into(),
                    )?;
                    numeric.push(
                        "human_sideburn_width_rest_m",
                        temple.sideburn_width_m.into(),
                    )?;
                    numeric.push("human_ear_rim_gap_rest_m", temple.rim_gap_m.into())?;
                }
                if let Some(HairTie {
                    braid: Some(pattern),
                    braid_pitch_m,
                    ..
                }) = a.hair_program.tie.filter(|_| {
                    matches!(
                        HairStyle::from_id(human.hairstyle),
                        Some(HairStyle::Braid | HairStyle::TwinBraids)
                    )
                }) {
                    numeric.push(
                        "human_braid_nominal_half_pitch_rest_m",
                        braid_pitch_m.into(),
                    )?;
                    numeric.push(
                        "human_braid_nominal_loose_end_rest_m",
                        pattern.loose_end_m.into(),
                    )?;
                    numeric.push("human_braid_fullness", pattern.fullness.into())?;
                    if human.hairstyle == HairStyle::TwinBraids as u8 {
                        numeric
                            .push("human_braid_left_area_fraction", pattern.left_share.into())?;
                    }
                }
                if let Some(frame) = a.face.eyewear.filter(|_| human.glasses) {
                    use super::humans::eyewear::Rim;
                    let rim = match frame.rim {
                        Rim::Full => "full",
                        Rim::Upper => "upper",
                        Rim::DrillMounted => "drill_mounted",
                    };
                    *report
                        .categories
                        .entry("worn_spectacle_rim".into())
                        .or_default()
                        .entry(rim.into())
                        .or_default() += 1;
                    for (name, value) in [
                        ("worn_spectacle_bridge_width_rest_m", frame.bridge_width_m),
                        ("worn_spectacle_lens_height_rest_m", frame.lens_height_m),
                        ("worn_spectacle_tilt_slope", frame.tilt),
                        ("worn_spectacle_wrap_slope", frame.wrap),
                        ("worn_spectacle_rim_radius_rest_m", frame.rim_radius_m),
                        ("worn_spectacle_lens_opacity", frame.lens_opacity),
                        ("worn_spectacle_frame_roughness", frame.frame_roughness),
                    ] {
                        numeric.push(name, value.into())?;
                    }
                }
                if let Some(groom) = a.face.groom.filter(|_| a.face.stubble > 0.) {
                    *report
                        .categories
                        .entry("human_facial_hair_style".into())
                        .or_default()
                        .entry(format!("{:?}", groom.style).to_lowercase())
                        .or_default() += 1;
                    numeric.push("human_facial_hair_mouth_span", groom.mouth_span.into())?;
                }
                if let Some(pocket) = a.garment.pocket_cut.filter(|_| a.garment.pocket) {
                    *report
                        .categories
                        .entry("human_planned_pocket_shape".into())
                        .or_default()
                        .entry(format!("{:?}", pocket.shape).to_lowercase())
                        .or_default() += 1;
                    numeric.push("human_planned_pocket_drop_rest_m", pocket.drop.into())?;
                }
                if let Some(c) = &a.face.complexion {
                    for (name, v) in [
                        ("human_skin_warmth", c.warmth),
                        ("human_skin_flush", c.flush),
                        ("human_lip_moisture", c.lip_moisture),
                    ] {
                        numeric.push(name, f64::from(v))?;
                    }
                    if let Some(p) = c.pigment {
                        if let Some([upper, lower]) = p.lid_margins {
                            numeric.push("human_upper_lid_root_coverage", upper.into())?;
                            numeric.push("human_lower_lid_root_coverage", lower.into())?;
                        }
                        if let Some(lips) = p.lips {
                            numeric
                                .push("human_lip_border_softness", lips.border_softness.into())?;
                            numeric.push("human_lip_upper_shade", lips.upper_shade.into())?;
                            numeric.push("human_lip_lower_flush", lips.lower_flush.into())?;
                        }
                        if let Some(f) = p.finish {
                            for (name, value) in [
                                ("human_skin_mottling", f.mottling),
                                ("human_skin_spot_density", f.spot_density),
                                ("human_facial_film_strength", f.film_strength),
                                ("human_facial_film_roughness", f.film_roughness),
                            ] {
                                numeric.push(name, value.into())?;
                            }
                        }
                        for (name, value) in [
                            ("human_cheek_flush", p.cheek_flush),
                            ("human_nose_flush", p.nose_flush),
                            ("human_under_eye_pigment", p.under_eye),
                            ("human_freckle_density", p.freckles),
                            ("human_brow_density", p.brow_density),
                            ("human_cheek_pigment_height_rest_m", p.cheek_height_m),
                        ] {
                            numeric.push(name, value.into())?;
                        }
                    }
                }
                if let Some(tension) = a.garment.panel_tension {
                    numeric.push("human_cloth_panel_tension", tension.into())?;
                }
                if let Some(fall) = a.garment.front_fall {
                    numeric.push("human_cloth_front_fall", fall.into())?;
                }
                if let Some(front) = a.garment.outer_front {
                    for (name, value) in [
                        ("human_coat_break_fraction", front.break_fraction),
                        ("human_coat_break_half_gap_m", front.break_half_gap_m),
                        ("human_coat_hem_half_gap_m", front.hem_half_gap_m),
                        ("human_coat_collar_half_gap_m", front.collar_half_gap_m),
                    ] {
                        numeric.push(name, value.into())?;
                    }
                    if human.outfit == super::humans::HumanOutfit::Blazer {
                        numeric.push("human_lapel_width_m", front.lapel_width_m.into())?;
                        numeric.push("human_lapel_notch_m", front.notch_m.into())?;
                    }
                    numeric.push(
                        "human_plain_underlayer",
                        f64::from(u8::from(front.plain_underlayer)),
                    )?;
                }
                if let Some(f) = a.form {
                    if let Some(o) = f.orbits {
                        for (name, value) in [
                            ("human_eye_spacing_offset_rest_m", o.spacing_offset_m),
                            ("human_outer_corner_tilt_rad", o.outer_corner_tilt_rad),
                            ("human_lid_tilt_asymmetry_rad", o.tilt_asymmetry_rad),
                            ("human_upper_lid_fullness_rest_m", o.upper_fullness_m),
                            ("human_lower_lid_fullness_rest_m", o.lower_fullness_m),
                        ] {
                            numeric.push(name, value.into())?;
                        }
                    }
                    if let Some(p) = f.profile {
                        for (name, value) in [
                            ("human_nose_bridge_relief_rest_m", p.bridge_relief_m),
                            ("human_nose_tip_lift_rest_m", p.tip_lift_m),
                            ("human_nostril_depth_offset_rest_m", p.nostril_depth_m),
                            ("human_ear_flare_rest_m", p.ear_flare_m),
                            ("human_earlobe_drop_rest_m", p.earlobe_drop_m),
                            ("human_ear_asymmetry_rest_m", p.ear_asymmetry_m),
                        ] {
                            numeric.push(name, value.into())?;
                        }
                    }
                    if let Some(lips) = f.lips {
                        numeric.push("human_upper_lip_height_scale", lips.upper_scale.into())?;
                        numeric.push("human_lower_lip_height_scale", lips.lower_scale.into())?;
                        numeric.push("human_lip_projection_rest_m", lips.projection_m.into())?;
                    }
                    if let Some(lower) = f.lower_face {
                        numeric.push(
                            "human_nose_half_width_offset_rest_m",
                            lower.nose_half_width_m.into(),
                        )?;
                        numeric.push(
                            "human_mouth_half_width_offset_rest_m",
                            lower.mouth_half_width_m.into(),
                        )?;
                        numeric.push(
                            "human_chin_projection_offset_rest_m",
                            lower.chin_projection_m.into(),
                        )?;
                    }
                    for (name, value) in [
                        ("human_jaw_width_offset_m", f.jaw_width),
                        ("human_cheek_projection_m", f.cheek_projection),
                        ("human_nose_projection_m", f.nose_projection),
                        ("human_mouth_corner_lift_m", f.mouth_corner_lift),
                        ("human_waist_width_offset_m", f.waist_width),
                        ("human_abdomen_projection_m", f.abdomen_projection),
                        ("human_upper_lid_angle_rad", f.lid_angles[0]),
                        ("human_lower_lid_angle_rad", f.lid_angles[1]),
                    ] {
                        numeric.push(name, value.into())?;
                    }
                }
                if let Some(hem) = a.garment.hem {
                    numeric.push("human_top_front_drop_m", hem.front_drop_m.into())?;
                    numeric.push("human_top_back_drop_m", hem.back_drop_m.into())?;
                    numeric.push(
                        "human_shirt_lap_allowance_rest_m",
                        hem.lap_allowance_m.into(),
                    )?;
                }
                if let Some(shape) = a.garment.neckline_shape {
                    *report
                        .categories
                        .entry("human_neckline_shape".into())
                        .or_default()
                        .entry(format!("{shape:?}").to_lowercase())
                        .or_default() += 1;
                }
                if let Some(width) = a.garment.binding_width_m {
                    numeric.push("human_cuff_neck_binding_m", width.into())?;
                }
                if let Some(width) = a.garment.stitch_width_m {
                    numeric.push("human_flat_stitch_width_m", width.into())?;
                }
                if let Some(depth) = a.garment.facing_depth_m {
                    numeric.push("human_garment_facing_depth_m", depth.into())?;
                }
                if let Some(slack) = a.garment.waist_slack_m {
                    numeric.push("human_garment_waist_slack_m", slack.into())?;
                }
                if let Some(width) = a.garment.neck_binding_width_m {
                    numeric.push("human_neck_rib_rest_m", width.into())?;
                }
                if let Some(s) = a.garment.sleeves {
                    numeric.push("human_sleeve_stagger_rest_m", s.stagger_m.into())?;
                    numeric.push("human_sleeve_turnup_rest_m", s.turnup_m.into())?;
                }
                if let Some(c) = &a.footwear.construction {
                    numeric.push("human_shoe_toe_spring_rest_m", f64::from(c.toe_spring))?;
                    numeric.push("human_shoe_medial_bias", f64::from(c.toe_bias))?;
                }
                if let Some(f) = &a.layers {
                    numeric.push("human_trouser_weave_scale", f64::from(f.weave_scale[0]))?;
                }
                for (name, value) in [
                    ("human_melanin", a.melanin),
                    ("human_skin_roughness", a.skin_roughness),
                    ("human_garment_ease_m", a.garment_ease),
                    ("human_fold_amplitude_m", a.fold_amplitude),
                    ("human_sleeve_coverage", a.sleeve_coverage),
                    ("human_hem_fraction", a.hem_fraction),
                    ("human_weave_scale", a.weave_scale),
                    ("human_weave_rotation_radians", a.weave_rotation),
                    ("human_hair_length_m", a.hair_length),
                    ("human_hair_part", a.hair_part),
                    ("human_hair_curl", a.hair_curl),
                    ("human_hair_volume", a.hair_volume),
                    ("human_hairline_raise_m", a.hairline_raise),
                    ("human_hair_grey", a.hair_grey),
                    ("human_hair_drop_m", a.hair_program.drop_m),
                    ("human_hair_layers", a.hair_program.layers),
                    ("human_hair_spread", a.hair_program.spread),
                    ("human_hair_sweep", a.hair_program.sweep),
                    ("human_hair_wave_length_m", a.hair_program.wave_length_m),
                    ("human_hair_curl_radius_m", a.hair_program.curl_radius_m),
                    ("human_hair_clump_width_m", a.hair_program.clump_width_m),
                    ("human_hair_bangs", a.hair_program.bangs),
                    ("human_hair_tie_height", a.hair_program.tie_height),
                    ("human_hair_flyaways", a.hair_program.flyaways),
                    ("human_neckline_depth_m", a.garment.neckline_depth),
                    ("human_neckline_width_m", a.garment.neckline_width),
                    ("human_neckline_roundness", a.garment.neckline_roundness),
                    ("human_torso_drape", a.garment.drape),
                    ("human_trouser_coverage", a.garment.trouser_coverage),
                    ("human_trouser_ease_m", a.garment.trouser_ease),
                    ("human_leg_straightness", a.garment.leg_straightness),
                    ("human_hem_width", a.garment.hem_width),
                    ("human_shoe_sole_height_m", a.footwear.sole_height),
                    ("human_shoe_toe_room_m", a.footwear.toe_room),
                    ("human_shoe_toe_roundness", a.footwear.toe_roundness),
                    ("human_shoe_collar_raise_m", a.footwear.collar_raise),
                    ("human_shoe_heel_width", a.footwear.heel_width),
                    ("human_shoe_vamp", a.footwear.vamp),
                    ("human_shoe_laces", a.footwear.laces as f32),
                    ("human_shoe_leather", a.footwear.leather),
                    ("human_collar_width_m", a.garment.collar_width),
                    ("human_brow_arch_m", a.face.brow_arch),
                    ("human_brow_width_m", a.face.brow_width),
                    ("human_stubble", a.face.stubble),
                    ("human_eyewear_metallic", a.face.frame_metallic),
                ] {
                    numeric.push(name, value as f64)?;
                }
            }
            for (name, value) in [
                ("human_stature_m", human.stature),
                ("human_build", human.build),
                ("human_head_yaw_radians", human.head_yaw),
            ] {
                numeric.push(name, value as f64)?;
            }
            let scalp = if let Some(c) = human.worn_scalp_coverage() {
                numeric.push("human_scalp_feather_chart_units", c.feather.into())?;
                if let Some(t) = c.thinning {
                    numeric.push("human_scalp_spread_chart_units", t.spread.into())?;
                    if c.front_depth > 0. {
                        numeric.push("human_temple_shift_chart_units", t.temple_shift.into())?;
                    }
                }
                if c.front_depth > 0. {
                    numeric.push("human_scalp_front_depth_chart_units", c.front_depth.into())?;
                }
                if c.crown_radius > 0. {
                    numeric.push(
                        "human_scalp_crown_radius_chart_units",
                        c.crown_radius.into(),
                    )?;
                }
                if c.front_depth == 0. {
                    "crown"
                } else if c.crown_radius == 0. {
                    "frontal"
                } else {
                    "frontal_and_crown"
                }
            } else if human.hairstyle == super::humans::hair::HairStyle::Bald as u8 {
                "bare"
            } else {
                "full_cut"
            };
            for (name, value) in [
                ("human_scalp_coverage", scalp.to_string()),
                ("human_pose", format!("{:?}", human.pose)),
                ("human_outfit", format!("{:?}", human.outfit)),
                ("human_skin_tone", human.skin_tone.to_string()),
                ("human_hairstyle", human.hairstyle.to_string()),
                (
                    "human_hair_style",
                    format!(
                        "{:?}",
                        super::humans::hair::HairStyle::from_id(human.hairstyle).unwrap()
                    ),
                ),
            ] {
                *report
                    .categories
                    .entry(name.into())
                    .or_default()
                    .entry(value)
                    .or_default() += 1;
            }
            heat(
                &mut report,
                if human.neighbor {
                    "neighbor/Person"
                } else {
                    "main/Person"
                },
                human.position.x / scene.room_size.x + 0.5,
                if human.neighbor {
                    (human.position.z - scene.room_size.z * 0.5)
                        / scene
                            .adjoining_space()
                            .depth_over(human.position.x, human.position.x)
                } else {
                    human.position.z / scene.room_size.z + 0.5
                },
            );
            writeln!(
                humans,
                "{},{},{},{},{:?},{:?},{},{},{},{},{},{},{},{},{}",
                scene.seed,
                human.id,
                human.chair.map(|id| id.to_string()).unwrap_or_default(),
                human.neighbor,
                human.pose,
                human.outfit,
                human.stature,
                human.build,
                human.skin_tone,
                human.hairstyle,
                human.glasses,
                human.position.x,
                human.position.y,
                human.position.z,
                human.yaw
            )?;
        }
        for object in &scene.objects {
            let u = object.position.x / scene.room_size.x + 0.5;
            let v = if object.neighbor {
                (object.position.z - scene.room_size.z * 0.5)
                    / scene
                        .adjoining_space()
                        .depth_over(object.position.x, object.position.x)
            } else {
                object.position.z / scene.room_size.z + 0.5
            };
            heat(
                &mut report,
                &format!(
                    "{}/{:?}",
                    if object.neighbor { "neighbor" } else { "main" },
                    object.kind
                ),
                u,
                v,
            );
            writeln!(
                objects,
                "{},{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                scene.seed,
                layout_name,
                object.id,
                object.kind,
                object.neighbor,
                object.support.map(|x| x.to_string()).unwrap_or_default(),
                object.position.x,
                object.position.y,
                object.position.z,
                object.size.x,
                object.size.y,
                object.size.z,
                object.yaw,
                object.variant,
                u,
                v,
                support_planes[object.id]
                    .map(SupportPlane::as_str)
                    .unwrap_or_default()
            )?;
        }
        for pair in scene.camera_overlap() {
            for s in pair.samples {
                writeln!(
                    overlaps,
                    "{},{},{},{},{},{},{},{}",
                    scene.seed,
                    pair.reference,
                    pair.camera,
                    s.time,
                    s.reference_to_view,
                    s.view_to_reference,
                    s.baseline_m,
                    s.mean_triangulation_degrees
                )?;
                for (name, value) in [
                    (
                        "camera_overlap_bidirectional_min",
                        s.reference_to_view.min(s.view_to_reference),
                    ),
                    ("camera_reference_baseline_m", s.baseline_m),
                    (
                        "camera_mean_triangulation_degrees",
                        s.mean_triangulation_degrees,
                    ),
                ] {
                    numeric.push(name, value as f64)?;
                }
            }
        }
        for (i, camera) in scene.cameras.iter().enumerate() {
            let [fx, fy, cx, cy, hfov, vfov] = cameras::optics(camera, width, height)?;
            let nominal_fov = if camera.fisheye.is_some() {
                vfov
            } else {
                camera.fov_degrees
            };
            let direction = camera.transform_at(0.).rotation * Vec3::NEG_Z;
            let yaw = direction.x.atan2(-direction.z).to_degrees();
            let pitch = direction.y.clamp(-1., 1.).asin().to_degrees();
            let length = camera.path_length();
            if let Some(m) = &camera.motion {
                numeric.push(
                    "camera_target_motion_m",
                    m.target_end.distance(camera.target) as f64,
                )?;
                numeric.push(
                    "camera_curve_bend_m",
                    camera
                        .transform_at(0.5)
                        .translation
                        .distance(camera.start.lerp(camera.end, 0.5)) as f64,
                )?;
            }
            writeln!(
                camera_rows,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},0.1,50,{},{},{},{}",
                scene.seed,
                layout_name,
                i,
                camera.start.x,
                camera.start.y,
                camera.start.z,
                camera.end.x,
                camera.end.y,
                camera.end.z,
                camera.target.x,
                camera.target.y,
                camera.target.z,
                nominal_fov,
                hfov,
                fx,
                fy,
                cx,
                cy,
                length,
                yaw,
                pitch,
                if camera.fisheye.is_some() {
                    "angular_fisheye4"
                } else {
                    "pinhole"
                }
            )?;
            for (name, value) in [
                ("vertical_fov_degrees", nominal_fov),
                ("angular_vertical_fov_degrees", vfov),
                ("horizontal_fov_degrees", hfov),
                ("fx_pixels", fx),
                ("fy_pixels", fy),
                ("cx_pixels", cx),
                ("cy_pixels", cy),
                ("near_m", 0.1),
                ("far_m", 50.0),
                ("camera_height_m", camera.start.y),
                (
                    "camera_eye_height_m",
                    camera.start.y - scene.floor_height(camera.start.xz()),
                ),
                (
                    "camera_start_boundary_clearance_m",
                    (scene.room_size.x * 0.5 - camera.start.x.abs())
                        .min(scene.room_size.z * 0.5 - camera.start.z.abs()),
                ),
                ("trajectory_length_m", length),
                (
                    "camera_motion_probability",
                    scene.camera_settings.motion_fraction,
                ),
                (
                    "camera_motion_selected",
                    u8::from(scene.camera_settings.camera_moves(scene.seed, i)) as f32,
                ),
                (
                    "camera_motion_active",
                    u8::from(
                        length > 1e-6
                            || camera.transform_at(0.).rotation != camera.transform_at(1.).rotation,
                    ) as f32,
                ),
                ("camera_yaw_degrees", yaw),
                ("camera_pitch_degrees", pitch),
                ("target_distance_m", camera.start.distance(camera.target)),
            ] {
                numeric.push(name, value as f64)?;
            }
            for (name, position) in [("camera_start", camera.start), ("camera_end", camera.end)] {
                heat(
                    &mut report,
                    name,
                    position.x / scene.room_size.x + 0.5,
                    position.z / scene.room_size.z + 0.5,
                );
            }
            for step in 0..=32 {
                let position = camera.transform_at(step as f32 / 32.0).translation;
                heat(
                    &mut report,
                    "camera_path",
                    position.x / scene.room_size.x + 0.5,
                    position.z / scene.room_size.z + 0.5,
                );
            }
        }
    }
    report.occupancy_signature_estimate = signatures.estimate();
    report.numeric = numeric.finish()?;
    windows.flush()?;
    humans.flush()?;
    objects.flush()?;
    camera_rows.flush()?;
    overlaps.flush()?;
    paths.flush()?;
    groups.flush()?;
    scenes.flush()?;
    fs::write(
        directory.join("metrics.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    write_svg(&report, directory)?;
    Ok(report)
}

fn heat(report: &mut CoverageReport, key: &str, u: f32, v: f32) {
    let x = ((u * GRID as f32).floor() as usize).min(GRID - 1);
    let y = ((v * GRID as f32).floor() as usize).min(GRID - 1);
    report
        .placement_heatmaps
        .entry(key.into())
        .or_insert_with(|| vec![0; GRID * GRID])[y * GRID + x] += 1;
}

fn write_svg(report: &CoverageReport, directory: &Path) -> std::io::Result<()> {
    let keys = [
        "main/Chair",
        "main/Desk",
        "main/Plant",
        "main/Person",
        "neighbor/Person",
        "main/TrashCan",
        "camera_start",
        "camera_end",
        "camera_path",
    ];
    let mut svg = String::from(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1080\" height=\"1140\" viewBox=\"0 0 1080 1140\"><rect width=\"1080\" height=\"1140\" fill=\"white\"/><g font-family=\"sans-serif\" fill=\"#182433\"><text x=\"30\" y=\"30\" font-size=\"21\">Indoor placement and camera coverage</text><text x=\"30\" y=\"54\" font-size=\"13\">Room-normalized centers; +X right, +Z down. Each panel uses its own linear count scale.</text>",
    );
    for (i, key) in keys.iter().enumerate() {
        let x0 = 35 + (i % 3) * 355;
        let y0 = 105 + (i / 3) * 350;
        let values = report
            .placement_heatmaps
            .get(*key)
            .cloned()
            .unwrap_or_else(|| vec![0; GRID * GRID]);
        let max = values.iter().copied().max().unwrap_or(0).max(1);
        svg.push_str(&format!(
            "<text x=\"{x0}\" y=\"{}\" font-size=\"17\">{key}</text>",
            y0 - 15
        ));
        for (j, &value) in values.iter().enumerate() {
            let intensity = (value as f32 / max as f32 * 220.0) as u8;
            svg.push_str(&format!("<rect x=\"{}\" y=\"{}\" width=\"12\" height=\"12\" fill=\"rgb({},{},{})\"><title>{value} samples</title></rect>", x0 + (j % GRID) * 12, y0 + (j / GRID) * 12, 245 - intensity, 249 - intensity / 2, 255 - intensity / 5));
        }
        svg.push_str(&format!("<rect x=\"{x0}\" y=\"{y0}\" width=\"288\" height=\"288\" fill=\"none\" stroke=\"#536777\"/><text x=\"{x0}\" y=\"{}\" font-size=\"12\">0 to {max} samples/bin; total {}</text>", y0 + 308, values.iter().sum::<usize>()));
    }
    svg.push_str("</g></svg>");
    fs::write(directory.join("placement_heatmaps.svg"), svg)
}

fn joint_histogram(report: &mut CoverageReport, name: &str, x: f32, y: f32) {
    let bins = report
        .joint_histograms
        .entry(name.into())
        .or_insert_with(|| vec![0; 256]);
    bins[(y * 16.0).clamp(0.0, 15.0) as usize * 16 + (x * 16.0).clamp(0.0, 15.0) as usize] += 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_metrics_report_the_clear_opening_after_trim() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            7200007,
            1,
            1,
            0.65,
            IndoorLayout::Mixed,
            256,
            256,
            directory.path(),
            0.45,
        )
        .unwrap();
        let span = &report.numeric["partition_arch_clear_span_m"];
        let rise = &report.numeric["partition_arch_clear_rise_m"];
        assert_eq!(span.count, 1);
        assert_eq!(rise.count, 1);
        let scene =
            IndoorManifest::generate_with_humans(7200007, IndoorLayout::Mixed, 0.65, 0, 0.45)
                .unwrap();
        let w = scene
            .program
            .as_ref()
            .unwrap()
            .partitions
            .iter()
            .find(|w| w.arch_rise > 0.)
            .unwrap();
        let stock = (f64::from(w.door_width) - span.min) * 0.5;
        assert_eq!(
            report.categories["partition_arch_lining"]
                .values()
                .sum::<usize>(),
            1
        );
        assert!((0.007..=0.021).contains(&stock));
        assert!((f64::from(w.arch_rise) - rise.min - stock).abs() < 1e-6);
        assert!((0.005..=0.017).contains(&report.numeric["partition_arch_trim_projection_m"].min));
    }

    #[test]
    fn partition_metrics_count_installed_panes_after_joinery() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            7202844,
            1,
            1,
            0.65,
            IndoorLayout::Hallway,
            256,
            256,
            directory.path(),
            0.,
        )
        .unwrap();
        let widths = &report.numeric["partition_pane_width_m"];
        let heights = &report.numeric["partition_pane_height_m"];
        assert_eq!(widths.count, heights.count);
        assert_eq!(
            report.categories["partition_glass_finish"]
                .values()
                .copied()
                .sum::<usize>(),
            1
        );
        assert!(widths.count > report.numeric["partition_mullion_pitch_m"].count);
        assert!(widths.min > 0.1 && widths.max > 2. * widths.min);
        assert!(heights.min > 0.1 && heights.max > 2. * heights.min);
    }

    #[test]
    fn door_metrics_count_fitted_fields_and_optional_entrance_fittings() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            7200140,
            1,
            1,
            0.65,
            IndoorLayout::Mixed,
            256,
            256,
            directory.path(),
            0.,
        )
        .unwrap();
        // One sliding leaf with a pair of raised fields.
        assert_eq!(report.categories["entrance_fittings"]["Neither"], 1);
        assert_eq!(report.categories["door_panel_profile"]["Raised"], 1);
        let fields = &report.numeric["door_fields_per_leaf"];
        assert_eq!(fields.count, 1);
        assert_eq!(fields.mean, 2.);
        let gap = &report.numeric["door_sliding_grip_clearance_m"];
        assert_eq!(gap.count, 1);
        assert!((0.022..0.060).contains(&gap.mean));
    }

    #[test]
    fn dining_metrics_count_the_visible_cloth_and_its_dye_lot() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            55100,
            6,
            1,
            0.65,
            IndoorLayout::Restaurant,
            256,
            256,
            directory.path(),
            0.,
        )
        .unwrap();
        let count = report.categories["table_top_surface"]["Fabric"];
        assert!(count >= 2);
        for key in ["table_linen_weave", "table_linen_dye"] {
            assert_eq!(report.categories[key].values().sum::<usize>(), count);
        }
        let drop = &report.numeric["table_linen_max_drop_m"];
        assert_eq!(drop.count, count);
        assert!((0.064..0.191).contains(&drop.mean));
    }

    #[test]
    fn locker_and_table_decks_have_separate_counts_and_the_same_contact_convention() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            910,
            6,
            1,
            0.65,
            IndoorLayout::LockerRoom,
            256,
            256,
            directory.path(),
            0.45,
        )
        .unwrap();
        let csv = fs::read_to_string(directory.path().join("objects.csv")).unwrap();
        let mut banks = BTreeMap::new();
        let mut tables = 0;
        for row in csv.lines().skip(1) {
            let f: Vec<_> = row.split(',').collect();
            if f[3] == "Locker" && f[4] == "false" {
                banks.insert((f[0], f[2]), 0_usize);
            }
            if f[16] == "lower_shelf" {
                if let Some(count) = banks.get_mut(&(f[0], f[5])) {
                    *count += 1;
                } else {
                    tables += 1;
                }
            }
        }
        let total = banks.values().sum::<usize>();
        assert!(total > 0 && banks.values().any(|&n| n == 0));
        let n = &report.numeric["locker_shelf_items"];
        assert_eq!(n.count, banks.len());
        assert!((n.mean * n.count as f64 - total as f64).abs() < 1e-6);
        let count = |key: &str| {
            report
                .categories
                .get(key)
                .map_or(0, |c| c.values().sum::<usize>())
        };
        assert_eq!(count("locker_shelf_item"), total);
        assert_eq!(count("table_lower_shelf_item"), tables);
        let stowed = report.categories["locker_shelf_item"]["Bag"];
        assert!(stowed > 0);
        assert_eq!(
            report.categories["bag_placement_source"]["locker_shelf"],
            stowed
        );
        assert_eq!(
            report.categories["bag_initial_placement"]["in_locker"],
            stowed
        );
        assert_eq!(count("bag_initial_placement"), count("bag_style"));
        assert_eq!(count("bag_placement_source"), count("bag_style"));
        assert_eq!(count("bag_reinforced_base"), count("bag_panel"));
        assert_eq!(count("bag_end"), 2 * count("bag_panel"));
    }

    #[test]
    fn avatar_metrics_count_people_and_only_worn_features() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            543,
            3,
            1,
            0.65,
            IndoorLayout::Coworking,
            256,
            256,
            directory.path(),
            0.85,
        )
        .unwrap();
        let people: usize = ["main/Person", "neighbor/Person"]
            .into_iter()
            .flat_map(|region| &report.object_counts_per_scene[region])
            .map(|(cast, rooms)| cast * rooms)
            .sum();
        let waist = &report.categories["human_shirt_waist"];
        assert!(people >= 4);
        assert_eq!(waist.values().sum::<usize>(), people);
        assert_eq!(
            report.numeric["human_shirt_lap_allowance_rest_m"].count,
            people
        );
        assert_eq!(report.numeric["human_lip_projection_rest_m"].count, people);
        let count = |key: &str| report.numeric.get(key).map_or(0, |d| d.count);
        let scalp = &report.categories["human_scalp_coverage"];
        let people_in = |key: &str| scalp.get(key).copied().unwrap_or(0);
        assert_eq!(scalp.values().sum::<usize>(), people);
        let both = people_in("frontal_and_crown");
        assert_eq!(
            count("human_scalp_front_depth_chart_units"),
            both + people_in("frontal")
        );
        assert_eq!(
            count("human_scalp_crown_radius_chart_units"),
            both + people_in("crown")
        );
        assert_eq!(
            count("human_scalp_feather_chart_units"),
            people - people_in("bare") - people_in("full_cut")
        );
        assert_eq!(
            count("human_scalp_spread_chart_units"),
            count("human_scalp_feather_chart_units")
        );
        assert_eq!(
            count("human_temple_shift_chart_units"),
            count("human_scalp_front_depth_chart_units")
        );
        assert_eq!(
            count("human_tuck_rise_rest_m"),
            people - waist.get("untucked").copied().unwrap_or(0)
        );
        for name in [
            "human_lip_border_softness",
            "human_upper_lid_root_coverage",
            "human_lower_lid_root_coverage",
            "human_lip_upper_shade",
            "human_lip_lower_flush",
            "human_eye_spacing_offset_rest_m",
            "human_outer_corner_tilt_rad",
            "human_lid_tilt_asymmetry_rad",
            "human_upper_lid_fullness_rest_m",
            "human_lower_lid_fullness_rest_m",
            "human_nose_bridge_relief_rest_m",
            "human_nose_tip_lift_rest_m",
            "human_nostril_depth_offset_rest_m",
            "human_ear_flare_rest_m",
            "human_earlobe_drop_rest_m",
            "human_ear_asymmetry_rest_m",
        ] {
            assert_eq!(count(name), people);
        }
        let collars = &report.categories["human_shirt_collar"];
        let worn_collars = collars.values().sum::<usize>();
        assert!(worn_collars > 0 && worn_collars < people);
        assert_eq!(
            count("human_collar_band_rest_m"),
            collars.get("band").copied().unwrap_or(0)
        );
        assert_eq!(
            count("human_collar_roll_rest_m") + count("human_collar_band_rest_m"),
            worn_collars
        );
        let worn = &report.numeric["human_worn_fringe"];
        assert_eq!(worn.count, people);
        let fringes = (worn.mean * people as f64).round() as usize;
        assert!(fringes > 0 && fringes < people);
        for key in [
            "human_fringe_sweep_head_widths",
            "human_fringe_opening_head_widths",
            "human_fringe_section_fullness",
            "human_fringe_end_width_fraction",
            "human_fringe_arch",
            "human_fringe_loft_rest_m",
        ] {
            assert_eq!(count(key), fringes, "{key}");
        }
        let styles = &report.categories["human_hair_style"];
        let short_cuts: usize = ["Buzz", "SidePart", "Swept", "Pixie", "TightCurls"]
            .iter()
            .map(|&name| styles.get(name).copied().unwrap_or(0))
            .sum();
        for key in [
            "human_sideburn_drop_ear_heights",
            "human_sideburn_width_rest_m",
            "human_ear_rim_gap_rest_m",
        ] {
            assert_eq!(count(key), short_cuts, "{key}");
        }
        let twins = styles.get("TwinBraids").copied().unwrap_or_default();
        let locs = styles.get("Locs").copied().unwrap_or_default();
        for key in [
            "human_loc_diameter_rest_m",
            "human_loc_nape_length_rest_m",
            "human_loc_layering",
            "human_loc_tip_diameters",
        ] {
            assert_eq!(count(key), locs, "{key}");
        }
        let buns = styles.get("Bun").copied().unwrap_or_default();
        assert_eq!(count("human_bun_fullness"), buns);
        assert_eq!(count("human_bun_aspect"), buns);
        assert_eq!(
            count("human_bun_turns") + count("human_bun_crossover_fraction"),
            buns
        );
        let all_braids = twins + styles.get("Braid").copied().unwrap_or_default();
        assert_eq!(count("human_braid_fullness"), all_braids);
        assert_eq!(count("human_braid_nominal_half_pitch_rest_m"), all_braids);
        assert_eq!(count("human_braid_nominal_loose_end_rest_m"), all_braids);
        assert_eq!(count("human_braid_left_area_fraction"), twins);
    }
    #[test]
    fn display_dimensions_and_glass_fits_count_each_installed_unit_once() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            42002,
            2,
            1,
            0.65,
            IndoorLayout::OpenOffice,
            448,
            448,
            directory.path(),
            0.25,
        )
        .unwrap();
        let installed: usize = [
            "main/Monitor",
            "main/Display",
            "neighbor/Monitor",
            "neighbor/Display",
        ]
        .into_iter()
        .flat_map(|key| &report.object_counts_per_scene[key])
        .map(|(count, rooms)| count * rooms)
        .sum();
        assert!(installed > 0);
        for name in [
            "display_aspect",
            "display_bezel_m",
            "display_panel_m",
            "display_glass_offset_m",
        ] {
            assert_eq!(report.numeric[name].count, installed, "{name}");
        }
        for key in [
            "display_glass_fit",
            "display_case_finish_process",
            "display_case_tone",
        ] {
            assert_eq!(
                report.categories[key].values().sum::<usize>(),
                installed,
                "{key}"
            );
        }
        let timber = report.categories["display_case_finish_process"]
            .get("timber")
            .copied()
            .unwrap_or(0);
        assert_eq!(
            report.numeric["display_case_nominal_roughness"].count,
            installed - timber
        );
    }

    #[test]
    fn laptop_construction_metrics_count_products_and_exclude_installation_flags() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            159,
            1,
            1,
            0.65,
            IndoorLayout::Conference,
            256,
            256,
            directory.path(),
            0.,
        )
        .unwrap();
        let installed: usize = ["main/Laptop", "neighbor/Laptop"]
            .into_iter()
            .flat_map(|k| &report.object_counts_per_scene[k])
            .map(|(n, rooms)| n * rooms)
            .sum();
        assert!(installed >= 4);
        for key in ["laptop_family", "laptop_rear_cover", "laptop_hinge"] {
            assert_eq!(
                report.categories[key].values().sum::<usize>(),
                installed,
                "{key}"
            );
        }
        assert!(
            report.categories["laptop_family"]
                .keys()
                .all(|v| v.parse::<u32>().unwrap()
                    < super::super::objects::computers::LAPTOP_FAMILIES)
        );
        assert_eq!(report.numeric["laptop_hinge_radius_m"].count, installed);
    }

    #[test]
    fn chair_construction_metrics_exclude_other_seating_programs() {
        let directory = tempfile::tempdir().unwrap();
        let report = export_metrics_with_humans(
            0,
            2,
            1,
            0.6,
            IndoorLayout::LectureHall,
            256,
            256,
            directory.path(),
            0.,
        )
        .unwrap();
        let mut expected = 0;
        let mut audience = 0;
        for seed in 0..2 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.6, 0, 0.)
                    .unwrap();
            for o in scene.objects.iter().filter(|o| o.kind == ObjectKind::Chair) {
                audience += usize::from(o.variant >= 10);
                expected += usize::from(o.variant < 10 && !matches!(o.variant, 6..=8));
            }
        }
        assert!(audience > 0);
        for key in [
            "chair_base_structure",
            "chair_seat_structure",
            "chair_back_structure",
        ] {
            let actual = report
                .categories
                .get(key)
                .map(|v| v.values().sum::<usize>())
                .unwrap_or(0);
            assert_eq!(actual, expected, "{key}");
        }
    }

    #[test]
    fn small_render_budget_covers_layout_and_style_categories() {
        let mut cells = BTreeMap::new();
        let mut seed = 0;
        for layout in 0..4 {
            for lighting in 0..3 {
                for floor in 0..3 {
                    for furniture in 0..3 {
                        for architecture in 0..4 {
                            cells.insert(format!("layout{layout}/light{lighting}/floor{floor}/furniture{furniture}/architecture{architecture}"), seed);
                            seed += 1;
                        }
                    }
                }
            }
        }
        let selected = select_strata(&cells, 4);
        assert_eq!(selected.len(), 4);
        for (dimension, categories) in [(0, 4), (1, 3), (2, 3), (3, 3), (4, 4)] {
            let seen: std::collections::BTreeSet<_> = cells
                .iter()
                .filter(|(_, seed)| selected.contains(seed))
                .map(|(key, _)| key.split('/').nth(dimension).unwrap())
                .collect();
            assert_eq!(seen.len(), categories);
        }
        assert_eq!(select_strata(&cells, usize::MAX).len(), 432);
    }
    #[test]
    fn summaries_preserve_counts_and_constant_intrinsics() {
        let d = NumericDistribution::from_values(vec![50.0; 4]);
        assert_eq!(d.count, 4);
        assert_eq!(d.mean, 50.0);
        assert_eq!(d.standard_deviation, 0.0);
        assert_eq!(d.bin_counts.iter().sum::<usize>(), 4);
        let d = NumericDistribution::from_values(vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(d.percentiles_05_25_50_75_95, [0.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
