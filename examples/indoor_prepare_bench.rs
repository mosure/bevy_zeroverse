//! CPU-only preparation diagnostic. These are not rendered rooms/second.
//! Builds native geometry, PBR maps, transport and GPU-bake inputs.
//! Use --plan-only to inspect fitted geometry and camera admission before baking.
#[path = "support/room_options.rs"]
mod room_options;

use anyhow::{ensure, Result};
use bevy::prelude::*;
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    sample::failure::CaptureError,
    scene::procedural_indoor::{
        gi::IndoorGiSettings,
        layout::IndoorManifest,
        preparation::{plan_indoor, prepare_indoor, StagedAssets},
    },
};
use clap::Parser;
use std::{fs, num::NonZeroUsize, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    room: room_options::RoomOptions,
    /// Override the preset's camera count (one in kiosk, otherwise three).
    #[arg(long, alias = "num-cameras")]
    cameras: Option<NonZeroUsize>,
    #[arg(long, default_value_t = 32)]
    rooms: usize,
    #[arg(long, default_value_t = 4)]
    concurrent: usize,
    /// Diagnostic worker-budget override; production defaults are unchanged.
    #[arg(long)]
    preparation_threads: Option<usize>,
    #[arg(long, default_value_t = 400)]
    seed: u64,
    /// Measure specific room IDs in order, for example --seeds 762,1067.
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["rooms", "seed"])]
    seeds: Vec<u64>,
    /// Use the viewer's kiosk preset. Full preparation also waits for CPU lighting.
    #[arg(long)]
    kiosk: bool,
    /// Inspect rig placement and record per-seed rejections without preparing assets.
    #[arg(long, conflicts_with_all = ["cpu_materials", "lighting_workers"])]
    plan_only: bool,
    /// Test this sensor width and height in pixels instead of the preset size.
    #[arg(long, requires = "height", value_parser = clap::value_parser!(u32).range(1..))]
    width: Option<u32>,
    #[arg(long, requires = "width", value_parser = clap::value_parser!(u32).range(1..))]
    height: Option<u32>,
    /// Optional limit for the kiosk lighting pool, independent of preparation threads.
    #[arg(long, requires = "kiosk")]
    lighting_workers: Option<NonZeroUsize>,
    /// Separate warm-up rooms immediately preceding the measured seed range.
    #[arg(long, default_value_t = 4)]
    warmup_rooms: usize,
    /// Diagnostic CPU-map oracle. Default prepares production GPU material recipes.
    #[arg(long)]
    cpu_materials: bool,
    /// Hash the manifest and rig with --plan-only or include meshes and maps with --cpu-materials.
    #[arg(long)]
    fingerprints: bool,
    #[arg(long)]
    output: PathBuf,
    /// Optional project asset root for a custom AnnyBody reference.
    #[arg(long)]
    asset_root: Option<PathBuf>,
}

impl Args {
    fn count(&self) -> usize {
        if self.seeds.is_empty() {
            self.rooms
        } else {
            self.seeds.len()
        }
    }

    fn seed_at(&self, index: usize) -> u64 {
        self.seeds
            .get(index)
            .copied()
            .unwrap_or_else(|| self.seed + index as u64)
    }

    fn warmup(&self) -> impl Iterator<Item = u64> + '_ {
        (1..)
            .map(|n| self.seed_at(0).wrapping_sub(n))
            .filter(|seed| !self.seeds.contains(seed))
            .take(self.warmup_rooms)
    }

    fn settings(&self) -> (BevyZeroverseConfig, IndoorGiSettings) {
        let mut gi = IndoorGiSettings::default();
        let mut config = if self.kiosk {
            gi.gpu = false;
            if let Some(workers) = self.lighting_workers {
                gi.bake.workers = workers.get();
            }
            BevyZeroverseConfig::kiosk_preset()
        } else {
            BevyZeroverseConfig {
                scene_type: bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor,
                headless: true,
                width: 512.,
                height: 512.,
                num_cameras: 3,
                ..default()
            }
        };
        if let (Some(width), Some(height)) = (self.width, self.height) {
            config.width = width as f32;
            config.height = height as f32;
        }
        if let Some(cameras) = self.cameras {
            config.num_cameras = cameras.get();
        }
        config.indoor_gpu_materials = !self.cpu_materials;
        (self.room.apply(config), gi)
    }
}

fn hash(parts: impl IntoIterator<Item = impl AsRef<[u8]>>) -> String {
    let mut h = 0xcbf29ce484222325_u64;
    for part in parts {
        for &b in part.as_ref() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

fn plan_fingerprints(room: &IndoorManifest) -> Result<serde_json::Value> {
    // Keep the serialized camera list separate. The manifest includes
    // proposal counters which can change even when every pose is identical.
    Ok(serde_json::json!({
        "algorithm": "fnv1a64; diagnostic, not cryptographic",
        "manifest": hash([serde_json::to_vec(room)?]),
        "cameras": hash([serde_json::to_vec(&room.cameras)?]),
    }))
}

fn measure(
    seed: u64,
    plan_only: bool,
    fingerprints: bool,
    config: &BevyZeroverseConfig,
    gi: IndoorGiSettings,
) -> Result<serde_json::Value> {
    let started = Instant::now();
    let settings = bevy_zeroverse::scene::ZeroverseSceneSettings {
        num_cameras: config.num_cameras,
        rotation_augmentation: config.rotation_augmentation,
        ..default()
    };
    if plan_only {
        return match bevy::tasks::block_on(plan_indoor(seed, config, &settings, gi)) {
            Ok(plan) => {
                let room = plan.manifest();
                let mut record = serde_json::json!({
                    "seed": seed, "accepted": true, "planning_seconds": plan.planning_seconds(),
                    "cameras_seconds": plan.cameras_seconds(), "layout": room.layout,
                    "objects": room.objects.len(), "humans": room.humans.len(),
                    "camera_diagnostics": room.camera_diagnostics,
                });
                if fingerprints {
                    record["fingerprints"] = plan_fingerprints(room)?;
                }
                Ok(record)
            }
            Err(CaptureError::Rejected { rejection, .. }) => Ok(serde_json::json!({
                "seed": seed, "accepted": false, "planning_seconds": started.elapsed().as_secs_f64(),
                "rejection": rejection,
            })),
            Err(error) => Err(anyhow::Error::msg(error.to_string())),
        };
    }
    let mut images = Assets::<Image>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let mut meshes = Assets::<Mesh>::default();
    let mut prepared = bevy::tasks::block_on(prepare_indoor(
        seed,
        config,
        &settings,
        gi,
        StagedAssets::new(&images),
        StagedAssets::new(&materials),
        StagedAssets::new(&meshes),
    ))
    .map_err(anyhow::Error::msg)?;
    let seconds = started.elapsed().as_secs_f64();
    let lighting = if config.kiosk {
        let task = prepared
            .cpu_bake
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing kiosk CPU bake for seed {seed}"))?;
        let data = bevy::tasks::block_on(task);
        let wait_seconds = started.elapsed().as_secs_f64() - seconds;
        Some(serde_json::json!({
            "wait_seconds": wait_seconds,
            "statistics": data.statistics,
            "volume_fnv1a64": hash([bytemuck::cast_slice::<_,u8>(&data.values)]),
        }))
    } else {
        None
    };
    let timings = prepared.timings;
    let manifest = prepared.manifest;
    prepared.images.commit(&mut images);
    prepared.meshes.commit(&mut meshes);
    prepared.materials.commit(&mut materials);
    let mut digest = serde_json::Value::Null;
    if fingerprints {
        let mut mesh_hashes: Vec<_> = meshes
            .iter()
            .map(|(_, mesh)| {
                let attributes = mesh.attributes().map(|(_, values)| values.get_bytes());
                // The diagnostic format canonicalizes every index to u32.
                let widened;
                let indices: &[u32] = match mesh.indices() {
                    Some(bevy::mesh::Indices::U32(indices)) => indices,
                    Some(bevy::mesh::Indices::U16(indices)) => {
                        widened = indices.iter().copied().map(u32::from).collect::<Vec<_>>();
                        &widened
                    }
                    None => &[],
                };
                hash(attributes.chain([bytemuck::cast_slice(indices)]))
            })
            .collect();
        let mut image_hashes: Vec<_> = images
            .iter()
            .map(|(_, image)| {
                hash([
                    format!("{:?}", image.texture_descriptor).as_bytes(),
                    image.data.as_deref().unwrap_or_default(),
                ])
            })
            .collect();
        mesh_hashes.sort();
        image_hashes.sort();
        digest = plan_fingerprints(&manifest)?;
        digest["meshes"] = mesh_hashes.into();
        digest["images"] = image_hashes.into();
    }
    Ok(
        serde_json::json!({"seed":seed,"preparation_seconds":seconds,"timings":timings,
        "cpu_lighting":lighting,
        "mesh_count":meshes.len(),"vertices":meshes.iter().map(|(_,m)|m.count_vertices()).sum::<usize>(),
        "image_count":images.len(),"image_bytes":images.iter().filter_map(|(_,i)|i.data.as_ref()).map(Vec::len).sum::<usize>(),
        "material_count":materials.len(),"objects":manifest.objects.len(),"humans":manifest.humans.len(),"fingerprints":digest}),
    )
}
fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(threads) = args.preparation_threads {
        bevy_zeroverse::scene::procedural_indoor::preparation::configure_preparation_threads(
            threads,
        )
        .map_err(anyhow::Error::msg)?;
    }
    ensure!(
        !args.fingerprints || args.plan_only || args.cpu_materials,
        "fingerprints require --plan-only or --cpu-materials"
    );
    ensure!(args.warmup_rooms <= 64, "warmup_rooms must be <= 64");
    let (config, gi) = args.settings();
    config
        .validate_render_config()
        .map_err(anyhow::Error::msg)?;
    let rooms = args.count();
    ensure!(
        rooms > 0 && (1..=8).contains(&args.concurrent),
        "rooms must be positive, concurrency in 1..=8"
    );
    ensure!(
        !args.seeds.is_empty() || args.seed.checked_add((rooms - 1) as u64).is_some(),
        "seed overflow"
    );
    ensure!(!args.output.exists(), "output already exists");
    let asset_root = args
        .asset_root
        .clone()
        .unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    bevy_zeroverse::headless::setup_globals(Some(asset_root.canonicalize()?.display().to_string()));
    // No measured seed is used to warm caches. Keep cold-start latency visible.
    let warmup_start = Instant::now();
    for seed in args.warmup() {
        measure(seed, args.plan_only, false, &config, gi)?;
    }
    let warmup_seconds = warmup_start.elapsed().as_secs_f64();
    let start = Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    // Bounded dynamic workers avoid a batch barrier behind one unusually slow
    // room. Geometry/material/transport jobs share the bounded production pool.
    let batches = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..args.concurrent.min(rooms))
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, serde_json::Value)>> {
                    let mut rows = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= rooms {
                            break;
                        }
                        rows.push((
                            i,
                            measure(
                                args.seed_at(i),
                                args.plan_only,
                                args.fingerprints,
                                &config,
                                gi,
                            )?,
                        ));
                    }
                    Ok(rows)
                })
            })
            .collect();
        jobs.into_iter()
            .map(|job| job.join().expect("preparation worker panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    let mut records: Vec<_> = batches.into_iter().flatten().collect();
    records.sort_by_key(|(i, _)| *i);
    let records: Vec<_> = records.into_iter().map(|(_, row)| row).collect();
    let seconds = start.elapsed().as_secs_f64();
    let mut report = serde_json::json!({"schema_version":2,"build_provenance":bevy_zeroverse::provenance::capture_provenance(),
        "warmup_rooms":args.warmup_rooms,"warmup_seconds":warmup_seconds,"gpu_material_recipes":!args.cpu_materials,
        "config":config, "lighting_settings":gi,
        "scope":if args.kiosk { "CPU kiosk preparation including lighting, excluding GPU upload and rendering" }
                else { "CPU preparation only; no GPU rendering/upload or tensor transfer; not rendered rooms/s" },
        "rooms":rooms,"concurrent":args.concurrent,"preparation_threads":args.preparation_threads,"seed":args.seed_at(0),"seeds":args.seeds,"quality":"Auto/full native",
        "available_parallelism":std::thread::available_parallelism().map_or(1, |n| n.get()),
        "human_density":config.indoor_human_density,"cameras":config.num_cameras,"camera_aspect":config.width/config.height,
        "fingerprints_enabled":args.fingerprints,"seconds":seconds,
        "prepared_rooms_per_second":(!args.fingerprints).then_some(rooms as f64/seconds)});
    if args.plan_only {
        let rejected = records
            .iter()
            .filter(|row| row["accepted"] == false)
            .count();
        report["scope"] = "Fitted room and camera planning only".into();
        report["gpu_material_recipes"] = serde_json::Value::Null;
        report["prepared_rooms_per_second"] = serde_json::Value::Null;
        report["plans_per_second"] = (!args.fingerprints)
            .then_some(rooms as f64 / seconds)
            .into();
        report["rejected_rooms"] = rejected.into();
        println!(
            "{} accepted, {rejected} rejected out of {rooms} planned rooms",
            rooms - rejected
        );
    }
    report["records"] = serde_json::Value::Array(records);
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, serde_json::to_vec_pretty(&report)?)?;
    if !args.fingerprints && !args.plan_only {
        println!(
            "{:.3} CPU-prepared rooms/s (no rendering)",
            rooms as f64 / seconds
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_selection_preserves_order_and_excludes_all_measured_warmups() {
        let args = Args::parse_from([
            "bench",
            "--output",
            "out.json",
            "--seeds",
            "1,0,762,1067",
            "--kiosk",
            "--lighting-workers",
            "2",
        ]);
        assert_eq!(args.count(), 4);
        assert_eq!(args.seed_at(2), 762);
        assert_eq!(args.warmup().next(), Some(u64::MAX));
        let (config, gi) = args.settings();
        assert!(config.kiosk && config.dynamic_scene && !config.headless);
        assert_eq!(config.num_cameras, 1);
        assert!(!gi.gpu);
        assert_eq!(gi.bake.workers, 2);
    }

    #[test]
    fn planning_uses_the_requested_sensor_and_excludes_asset_work() {
        let base = ["bench", "--output", "out.json", "--kiosk", "--plan-only"];
        let args = Args::parse_from(
            base.into_iter()
                .chain(["--width", "320", "--height", "240"]),
        );
        let (config, _) = args.settings();
        assert_eq!((config.width, config.height), (320., 240.));
        assert!(config.kiosk && args.plan_only);
        for extra in [
            &["--width", "320"][..],
            &["--height", "240"],
            &["--width", "0", "--height", "240"],
            &["--lighting-workers", "2"],
            &["--cpu-materials"],
        ] {
            assert!(Args::try_parse_from(base.into_iter().chain(extra.iter().copied())).is_err());
        }
    }

    #[test]
    fn planning_fingerprints_distinguish_pose_changes_from_search_cost() {
        let args = Args::parse_from([
            "bench",
            "--output",
            "out.json",
            "--plan-only",
            "--fingerprints",
        ]);
        assert!(args.plan_only && args.fingerprints && !args.cpu_materials);
        let mut room = IndoorManifest::generate(17, Default::default(), 0.65, 1).unwrap();
        let first = plan_fingerprints(&room).unwrap();
        room.camera_diagnostics.reference_proposals += 1;
        let retried = plan_fingerprints(&room).unwrap();
        assert_ne!(first["manifest"], retried["manifest"]);
        assert_eq!(first["cameras"], retried["cameras"]);
        room.cameras[0].start.x += 0.01;
        assert_ne!(
            first["cameras"],
            plan_fingerprints(&room).unwrap()["cameras"]
        );
    }

    #[test]
    fn plan_and_capture_share_room_controls_and_validation() {
        let parse = |args: &[&str]| {
            Args::parse_from(
                ["bench", "--plan-only", "--output", "out.json"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .settings()
            .0
        };
        let camera = r#"{"principal_point_jitter":[0.1,0.1]}"#;
        let config = parse(&[
            "--layout",
            "coworking",
            "--density",
            "0.85",
            "--human-density",
            "0.7",
            "--cameras",
            "4",
            "--indoor-camera",
            camera,
            "--dynamic-scene",
        ]);
        assert_eq!(
            config.scene_type,
            bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor
        );
        assert_eq!(
            config.indoor_layout,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Coworking
        );
        assert_eq!(config.indoor_density, 0.85);
        assert_eq!(config.indoor_human_density, 0.7);
        assert!(config.dynamic_scene);
        assert_eq!(config.num_cameras, 4);
        assert_eq!(config.indoor_camera.as_deref(), Some(camera));
        config.validate_render_config().unwrap();
        for bad in [
            ["--cameras", "257"],
            ["--density", "NaN"],
            ["--human-density", "1.4"],
            ["--indoor-camera", "bad JSON"],
        ] {
            assert!(parse(&bad).validate_render_config().is_err());
        }
    }

    #[test]
    fn ordinary_preparation_keeps_the_three_view_gpu_recipe_budget() {
        let args = Args::parse_from(["bench", "--output", "out.json"]);
        let (config, gi) = args.settings();
        assert!(config.headless && config.indoor_gpu_materials && gi.gpu);
        assert_eq!(config.num_cameras, 3);
        assert_eq!(args.seed_at(31), 431);
        for extra in [
            ["--seeds", "42", "--seed", "12"],
            ["--seeds", "42", "--rooms", "4"],
            ["--lighting-workers", "2", "--rooms", "1"],
        ] {
            assert!(Args::try_parse_from(
                ["bench", "--output", "out.json"].into_iter().chain(extra)
            )
            .is_err());
        }
    }
}
