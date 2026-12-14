//! One bounded arm of the selective RGB parity/throughput fixture.
//! The optional file oracle explicitly reads back *after* timing. Normal
//! dispatch, import and camera selection never touch host pixels.
#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("Linux CUDA IPC required");
}
#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    fixture::run()
}
#[cfg(target_os = "linux")]
mod fixture {
    use anyhow::{Context, Result, ensure};
    use bevy_zeroverse::{
        app::OvoxelMode,
        render::{RenderMode, glass::AnnotationGlass},
        sample::failure::{CaptureError, SceneRejectionKind},
        scene::procedural_indoor::IndoorQuality,
    };
    use bevy_zeroverse_burn::{
        generator::{
            GenConfig,
            admission::{CaptureControl, CaptureRequest, RejectionPolicy},
        },
        gpu::{
            CaptureRuntimeOptions, CaptureSpec, GpuSample,
            ipc::{CudaCaptureReceiver, CudaLane},
        },
    };
    use bevy_zeroverse_capture::{formats::CameraExtent, request::CameraRows};
    use clap::{Parser, ValueEnum};
    use serde_json::json;
    use std::{
        fs,
        os::unix::net::UnixListener,
        path::{Path, PathBuf},
        process::{Child, Command},
        sync::Arc,
        time::{Duration, Instant},
    };
    const SEED: u64 = 903770003;
    const ORIGIN: u64 = 850000000;
    const BANK: [(u32, u32); 16] = [
        (512, 512),
        (768, 512),
        (768, 512),
        (512, 256),
        (512, 512),
        (512, 768),
        (512, 512),
        (256, 256),
        (1280, 720),
        (768, 512),
        (512, 768),
        (1280, 720),
        (512, 256),
        (1024, 1024),
        (256, 256),
        (512, 512),
    ];
    #[derive(Debug, Clone, Copy, ValueEnum)]
    enum Arm {
        Omitted,
        Full,
        Constant,
        Varying,
        Single,
        Switch,
        /// Change the emitted count between successive leases of the same lane.
        Reuse,
    }
    impl Arm {
        fn rows(self, index: usize) -> Option<CameraRows> {
            let a = vec![0, 1, 2, 3, 4, 6];
            let b = vec![0, 3];
            match self {
                Self::Omitted => None,
                Self::Full => Some(vec![(0..16).collect(); 8]),
                Self::Constant => Some(vec![a; 8]),
                Self::Varying => Some(
                    (0..8)
                        .map(|i| if i % 3 == 0 { a.clone() } else { b.clone() })
                        .collect(),
                ),
                Self::Reuse => [Self::Varying, Self::Omitted, Self::Single][index % 3].rows(index),
                Self::Single => Some(vec![vec![3]; 8]),
                Self::Switch => Some((0..8).map(|i| vec![i, i + 8]).collect()),
            }
        }
    }

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        worker: PathBuf,
        #[arg(long, value_enum)]
        arm: Arm,
        /// Different sequences of the same room, matched between arms.
        #[arg(long, default_value_t = 3)]
        clips: usize,
        /// Only for explicit parity tests. Writes lossless sRGB float32 planes.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Exercise a known rejection immediately before the matched series.
        #[arg(long)]
        reject: Option<u64>,
    }
    struct Worker(Child);
    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    fn policy() -> Result<CaptureSpec> {
        // The supervisor registers the largest *actual* bank for its assigned
        // requests. Here they share the same bank. Reserving sixteen simultaneous
        // maxima from the format distribution would need a 4 GiB allocation.
        let mut camera: serde_json::Value =
            serde_json::from_str(include_str!("gpu_selective_rgb/camera.json"))?;
        camera["formats"] = serde_json::to_value(
            bevy_zeroverse_capture::formats::CameraFormatPolicy::PerCamera {
                extents: BANK
                    .map(|(width, height)| CameraExtent { width, height })
                    .to_vec(),
            },
        )?;
        let temporal = json!({
            "start": "uniform_valid", "interval_ms": {"uniform": [1000./30., 125.]}
        });
        let appearance = json!({
            "exposure_ev100_offset": 0.0, "illumination_scale": 1.0, "material_detail": 1.0,
            "sensor": {"probability": 0.65}
        });
        let cfg = GenConfig {
            seed: Some(ORIGIN),
            width: 512,
            height: 512,
            cameras: 16,
            playback_steps: 8,
            playback_step: 0.,
            temporal_clip: Some(serde_json::from_value(temporal)?),
            indoor_camera: Some(camera.to_string()),
            indoor_appearance: Some(appearance.to_string()),
            indoor_quality: IndoorQuality::Auto,
            ssaa_factor: 0,
            indoor_gi_rays: 256,
            indoor_density: 0.65,
            indoor_human_density: 0.25,
            human_motion: Some(json!({"engine":"procedural","fraction":0.5}).to_string()),
            dynamic_scene: true,
            indoor_motion: Some("{}".into()),
            render_modes: vec![RenderMode::Color],
            annotation_glass: AnnotationGlass::Through,
            ov_mode: OvoxelMode::Disabled,
            ..GenConfig::indoor("", 4)
        };
        CaptureSpec::from_gen(&cfg)
    }

    fn dump(base: &Path, i: usize, sample: &GpuSample) -> Result<()> {
        let path = base.join(i.to_string());
        fs::create_dir_all(&path)?;
        fs::write(
            path.join("metadata.json"),
            serde_json::to_vec(&sample.metadata)?,
        )?;
        for v in &sample.views {
            let rgb = v.color.clone().context("missing RGB")?;
            let pixels: Vec<f32> = rgb.into_data().try_to_vec()?;
            ensure!(pixels.iter().all(|v| v.is_finite()), "nonfinite RGB");
            fs::write(
                path.join(format!("{}-{}.rgb", v.timestep, v.camera)),
                bytemuck::cast_slice(&pixels),
            )?;
        }
        Ok(())
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!((1..=8).contains(&args.clips), "expected one to eight clips");
        let policy = policy()?;
        let spec = policy.clone().resolve()?;
        let runtime = CaptureRuntimeOptions {
            capture_timeout: Duration::from_secs(180),
            max_capture_bytes: 5 << 30,
            max_imported_bytes: 5 << 30,
            preparation_depth: 3,
            preparation_threads: Some(2),
            asset_root: Some(std::env::current_dir()?),
            ..Default::default()
        };
        let temp = tempfile::tempdir()?;
        let config = temp.path().join("policy.json");
        let options = temp.path().join("runtime.json");
        let socket = temp.path().join("lane.sock");
        fs::write(&config, serde_json::to_vec(&policy)?)?;
        fs::write(&options, serde_json::to_vec(&runtime)?)?;
        let listener = UnixListener::bind(&socket)?;
        listener.set_nonblocking(true)?;
        let mut worker = Worker(
            Command::new(args.worker)
                .arg("--config")
                .arg(config)
                .arg("--runtime")
                .arg(options)
                .arg("--connect")
                .arg(socket)
                .spawn()?,
        );
        let start = Instant::now();
        let connection = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    ensure!(
                        start.elapsed() < Duration::from_secs(120)
                            && worker.0.try_wait()?.is_none(),
                        "worker startup failed"
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(e.into()),
            }
        };
        let control = Arc::new(CaptureControl::default().with_rejection_policy(
            RejectionPolicy::Continue {
                kinds: vec![SceneRejectionKind::CameraPlacement],
                max_total: 1,
                max_consecutive: 1,
            },
        )?);
        let count = args.clips + usize::from(args.reject.is_some());
        control.grant_through(count as u64);
        let device = burn::tensor::Device::cuda(0);
        let mut receiver = CudaCaptureReceiver::attach(
            device.clone(),
            spec,
            vec![CudaLane {
                lane: 0,
                connection,
            }],
            runtime,
            control.clone(),
        )?;
        let requests: Vec<_> = (0..count)
            .map(|i| {
                let rejection = i == 0 && args.reject.is_some();
                let sequence = (SEED - ORIGIN) as usize + i - usize::from(args.reject.is_some());
                let mut request = CaptureRequest::new(
                    sequence,
                    if rejection {
                        args.reject.unwrap()
                    } else {
                        SEED
                    },
                );
                request.output_cameras_by_timestep = args
                    .arm
                    .rows(i.saturating_sub(usize::from(args.reject.is_some())));
                request.camera_extents = Some(
                    BANK.map(|(width, height)| CameraExtent { width, height })
                        .to_vec(),
                );
                request.rgb_artifact_eligible_cameras_by_timestep =
                    Some(vec![vec![1, 2, 4, 6, 7, 8, 10, 12]; 8]);
                request
            })
            .collect();
        let mut retained = None;
        for (i, request) in requests.iter().enumerate() {
            let rejection = i == 0 && args.reject.is_some();
            let sequence = request.sequence;
            let expected: Vec<_> = request
                .output_cameras_by_timestep
                .clone()
                .unwrap_or_else(|| vec![(0..16).collect(); 8])
                .into_iter()
                .enumerate()
                .flat_map(|(t, row)| row.into_iter().map(move |id| (t, id)))
                .collect();
            let start = Instant::now();
            receiver.plan_requests(0, &requests[i..count.min(i + 5)])?;
            ensure!(receiver.try_admit(0, request.clone())?, "backpressure");
            let done = receiver
                .receive_timeout(Duration::from_secs(190))?
                .context("timeout")?;
            ensure!(
                done.request.sequence == sequence
                    && done.request.seed == request.seed
                    && done.request.camera_extents == request.camera_extents
                    && done.request.rgb_artifact_eligible_cameras_by_timestep
                        == request.rgb_artifact_eligible_cameras_by_timestep
                    && done.request.output_cameras_by_timestep
                        == request
                            .output_cameras_by_timestep
                            .clone()
                            .filter(|rows| rows.iter().any(|r| r.len() != BANK.len())),
                "wrong completion"
            );
            if rejection {
                let err = done.result.err().context("expected a rejection")?;
                let Some(CaptureError::Rejected {
                    rejection,
                    retired: true,
                }) = err.downcast_ref()
                else {
                    return Err(err);
                };
                println!("{}", json!({"rejected":rejection}));
                continue;
            }
            let sample = done.result?;
            device.sync()?;
            let elapsed = start.elapsed().as_secs_f64();
            let times = done.timings.context("missing timings")?;
            ensure!(
                times.views == expected.len() && times.render_work.camera_frames == 8,
                "unexpected camera draw count"
            );
            let import = times
                .cuda_import
                .as_ref()
                .context("missing import timings")?;
            let bytes = expected
                .iter()
                .map(|&(_, id)| {
                    let (w, h) = BANK[id];
                    u64::from(w * h) * 16
                })
                .sum::<u64>();
            ensure!(
                import.copied_bytes == bytes && import.copied_views == expected.len(),
                "wrong import"
            );
            ensure!(
                sample.metadata.views.len() == 128
                    && sample.metadata.view_dim == 16
                    && sample.views.len() == expected.len(),
                "wrong rig or output size"
            );
            for (&(t, id), view) in expected.iter().zip(&sample.views) {
                let (w, h) = BANK[id];
                let rgb = view.color.as_ref().context("missing plane")?;
                ensure!(
                    (view.timestep, view.camera) == (t, id)
                        && rgb.dims() == [h as usize, w as usize, 3]
                        && rgb.device() == device,
                    "incorrect plane"
                );
            }
            println!(
                "{}",
                json!({"arm":format!("{:?}",args.arm),"sequence":sequence,"seconds":elapsed,"capture":times,"registered_bytes":receiver.registered_bytes()})
            );
            if let Some(dir) = &args.dump {
                dump(dir, sequence, &sample)?;
                if retained.is_none() {
                    let v = &sample.views[0];
                    retained = Some((
                        v.color.clone().unwrap(),
                        dir.join(sequence.to_string())
                            .join(format!("0-{}.rgb", v.camera)),
                    ));
                }
            }
        }
        ensure!(
            control.snapshot().completed == count as u64
                && receiver.shutdown(Duration::from_secs(10)),
            "completion accounting or shutdown"
        );
        if let Some((tensor, path)) = retained {
            let pixels: Vec<f32> = tensor.into_data().try_to_vec()?;
            ensure!(
                bytemuck::cast_slice::<_, u8>(&pixels) == fs::read(path)?,
                "retained view changed after reuse"
            );
        }
        Ok(())
    }
}
