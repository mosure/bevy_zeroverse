//! Check the public worker loop without starting a GPU or changing the parent environment.
use bevy_zeroverse::{
    io::channels,
    sample::{Sample, View},
};
use bevy_zeroverse_burn::{
    chunk::ColorCodec,
    generator::{GenConfig, WriteMode, run_chunk_generation},
};
use std::{sync::mpsc, thread, time::Duration};

#[test]
fn a_failed_worker_stops_an_open_ended_run() {
    if std::env::var_os("ZEROVERSE_STOP_WORKER_CASE").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_failed_worker_stops_an_open_ended_run",
                "--nocapture",
            ])
            .env("ZEROVERSE_STOP_WORKER_CASE", "1")
            .env("BEVY_ZEROVERSE_FAKE_APP", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    channels::init_channels();
    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("000000");
    std::fs::write(&existing, b"existing").unwrap();
    let config = GenConfig {
        output: dir.path().into(),
        samples: 0,
        workers: 2,
        chunk_size: 1,
        width: 4,
        height: 4,
        playback_steps: 1,
        write_mode: WriteMode::Fs,
        color_codec: ColorCodec::Raw,
        timeout_secs: 2,
        ..GenConfig::default()
    };
    let (done, finished) = mpsc::channel();
    let worker = thread::spawn(move || done.send(run_chunk_generation(config)).unwrap());
    let mut requests = 0;
    let before = std::time::Instant::now();
    let result = loop {
        if let Ok(result) = finished.try_recv() {
            break result;
        }
        assert!(
            before.elapsed() < Duration::from_secs(10),
            "generator did not stop"
        );
        if channels::app_frame_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_millis(20))
            .is_ok()
        {
            requests += 1;
            if requests >= 16 {
                // Break a runaway peer on older versions so this regression fails promptly.
                channels::report_capture_failure("test safety limit".into());
                continue;
            }
            channels::sample_sender()
                .send(Sample {
                    view_dim: 1,
                    views: vec![View {
                        color: bytemuck::cast_slice(&[0.3f32; 64]).to_vec(),
                        ..Default::default()
                    }],
                    ..Default::default()
                })
                .unwrap();
        }
    };
    worker.join().unwrap();
    assert_eq!(std::fs::read(&existing).unwrap(), b"existing");
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        requests < 16,
        "writer failed but its peer kept capturing ({requests} requests): {error}"
    );
    assert!(error.contains("refusing to overwrite"), "{error}");
}
