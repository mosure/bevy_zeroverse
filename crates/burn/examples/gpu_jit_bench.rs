//! Matched full-quality CPU transport versus same-device GPU transport.
use anyhow::{Result, ensure};
use bevy_zeroverse::{app::BevyZeroverseConfig, render::RenderMode, scene::ZeroverseSceneType};
use bevy_zeroverse_burn::{LiveDataset, LiveDatasetConfig, gpu::GpuLiveDataset};
use burn::tensor::{DType, Device, Tensor, TensorData};
use clap::Parser;
use std::time::Instant;
#[path = "gpu_jit_bench/transport.rs"]
mod transport;
#[derive(Parser)]
struct Args {
    #[arg(long, value_enum, default_value_t = bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Mixed)]
    layout: bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout,
    /// Isolate RGB transport/consumption on one captured room; excludes rendering.
    #[arg(long, conflicts_with = "cuda")]
    transport_only: bool,
    #[arg(long)]
    gpu: bool,
    #[arg(long)]
    indoor_appearance: Option<String>,
    /// The same human-motion policy accepted by the viewer and capture worker.
    #[arg(long)]
    human_motion: Option<String>,
    #[arg(long, default_value_t = 0.25)]
    human_density: f32,
    #[arg(long, default_value_t=1, value_parser=clap::value_parser!(u32).range(1..=64))]
    steps: u32,
    #[arg(long, default_value_t=512, value_parser=clap::value_parser!(u32).range(16..=4096))]
    side: u32,
    /// Native Vulkan/CUDA external-memory transport (requires cuda_interop).
    #[arg(long, conflicts_with = "gpu")]
    cuda: bool,
    #[arg(long, default_value_t = 64)]
    scenes: usize,
    #[arg(long, default_value_t = 8)]
    warmup: usize,
    #[arg(long, default_value_t = 400)]
    seed: u64,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: args.layout,
        indoor_appearance: args.indoor_appearance.clone(),
        indoor_seed: Some(args.seed),
        width: args.side as f32,
        height: args.side as f32,
        num_cameras: 3,
        playback_steps: args.steps,
        playback_step: if args.steps == 1 {
            BevyZeroverseConfig::default().playback_step
        } else {
            1. / args.steps as f32
        },
        indoor_human_density: args.human_density,
        human_motion: args.human_motion.clone(),
        depth_format: bevy_zeroverse::render::depth::DepthFormat::Linear,
        render_modes: vec![
            RenderMode::Color,
            RenderMode::Depth,
            RenderMode::Normal,
            RenderMode::Position,
            RenderMode::Semantic,
        ],
        ..Default::default()
    };
    if args.transport_only {
        return transport::run(&args, config);
    }
    let mut times = Vec::new();
    let mut capture_times = Vec::new();
    let mut consumer_times = Vec::new();
    let mut producer_timings = Vec::new();
    let mut fast_actors = 0usize;
    if args.gpu || args.cuda {
        let mut dataset = if args.cuda {
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            {
                GpuLiveDataset::new_cuda(config)?
            }
            #[cfg(not(all(feature = "cuda_interop", target_os = "linux")))]
            {
                anyhow::bail!("--cuda requires the cuda_interop feature on Linux")
            }
        } else {
            GpuLiveDataset::new(config)?
        };
        for index in 0..args.scenes + args.warmup {
            let start = Instant::now();
            let sample = dataset.next_sample()?;
            ensure!(
                sample.metadata.indoor.as_ref().map(|m| m.seed) == Some(args.seed + index as u64),
                "GPU stream did not capture the requested consecutive seed"
            );
            if index >= args.warmup {
                fast_actors += sample.metadata.indoor.as_ref().map_or(0, admitted_people);
            }
            let capture_time = start.elapsed().as_secs_f64();
            let consumer_start = Instant::now();
            for view in sample.views {
                let mean: f32 = view.color.unwrap().mul_scalar(1.01).mean().into_scalar();
                ensure!(mean.is_finite(), "non-finite GPU RGB");
            }
            if index >= args.warmup {
                producer_timings.push(dataset.last_capture_timings().unwrap().clone());
                times.push(start.elapsed().as_secs_f64());
                capture_times.push(capture_time);
                consumer_times.push(consumer_start.elapsed().as_secs_f64());
            }
        }
    } else {
        let dataset = LiveDataset::new(LiveDatasetConfig {
            zeroverse_config: BevyZeroverseConfig {
                headless: true,
                image_copiers: true,
                editor: false,
                keybinds: false,
                press_esc_close: false,
                ..config
            },
            num_samples: args.scenes + args.warmup,
            ..Default::default()
        });
        let device = Device::wgpu_options().init()?;
        for index in 0..args.scenes + args.warmup {
            let start = Instant::now();
            let sample = dataset.next_sample()?;
            ensure!(
                sample.indoor.as_ref().map(|m| m.seed) == Some(args.seed + index as u64),
                "CPU stream did not capture the requested consecutive seed"
            );
            if index >= args.warmup {
                fast_actors += sample.indoor.as_ref().map_or(0, admitted_people);
            }
            let capture_time = start.elapsed().as_secs_f64();
            let consumer_start = Instant::now();
            for view in sample.views {
                let tensor = Tensor::<3>::from_data(
                    TensorData::from_bytes_vec(
                        view.color,
                        [args.side as usize, args.side as usize, 4],
                        DType::F32,
                    ),
                    &device,
                );
                let _: f32 = tensor.mul_scalar(1.01).mean().into_scalar();
            }
            if index >= args.warmup {
                times.push(start.elapsed().as_secs_f64());
                capture_times.push(capture_time);
                consumer_times.push(consumer_start.elapsed().as_secs_f64());
            }
        }
        // LiveDataset shares a process-owned background app. Join it before
        // process teardown, which otherwise races Vulkan work and destruction.
        bevy_zeroverse::headless::shutdown_app()
            .map_err(|_| anyhow::anyhow!("CPU capture renderer panicked during shutdown"))?;
    }
    let total = times.iter().sum::<f64>();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "layout": args.layout,
            "build_provenance": bevy_zeroverse::provenance::capture_provenance(),
            "gpu_transport": args.gpu || args.cuda,
            "transport": if args.cuda { "vulkan_cuda" } else if args.gpu { "wgpu" } else { "cpu" },
            "scenes": args.scenes,
            "warmup": args.warmup,
            "seed": args.seed,
            "views": 3,
            "timesteps": args.steps,
            "width": args.side,
            "height": args.side,
            "human_density": args.human_density,
            "human_motion": args.human_motion,
            "admitted_procedural_people": fast_actors,
            "quality": "auto, full native shadows and diffuse GI",
            "seconds": total,
            "rooms_per_second": args.scenes as f64 / total,
            "target_views_per_second": args.scenes as f64 * 3. * f64::from(args.steps) / total,
            "scene_seconds": times,
            "capture_seconds": capture_times,
            "consumer_seconds": consumer_times,
            "producer_timings": producer_timings,
        }))?
    );
    Ok(())
}

fn admitted_people(
    scene: &bevy_zeroverse::scene::procedural_indoor::layout::IndoorManifest,
) -> usize {
    scene.fast_human_motion.as_ref().map_or(0, |m| {
        m.actors.len()
            + scene
                .supported_activities
                .iter()
                .filter(|a| m.selected.contains(&a.actor_id))
                .count()
    })
}
