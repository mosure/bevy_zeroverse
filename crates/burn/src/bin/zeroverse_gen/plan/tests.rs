use super::*;
use bevy_zeroverse::sample::{Sample, View};
use bevy_zeroverse_burn::{chunk::save_chunk_with_codec, compression::Compression};
use clap::Parser;
use std::fs;
use tempfile::tempdir;

fn indoor() -> Cli {
    Cli::parse_from([
        "zeroverse_gen",
        "--scene-type",
        "procedural-indoor",
        "--samples",
        "2",
        "--output",
        "unused",
        "--ov-mode",
        "disabled",
        "--cameras",
        "1",
        "--max-scenes-per-process",
        "1",
        "--width",
        "16",
        "--height",
        "16",
    ])
}

#[test]
fn a_stall_limit_requires_an_external_supervisor() {
    let root = tempdir().unwrap();
    let mut cli = indoor();
    cli.output = root.path().join("samples");
    cli.per_process = false;
    cli.max_scenes_per_process = None;
    cli.worker_stall_secs = 10;
    assert!(
        prepare_generation_metadata(&mut cli)
            .unwrap_err()
            .to_string()
            .contains("--worker-stall-secs")
    );
    assert!(!cli.output.exists());
}

#[test]
fn invalid_ranges_do_not_reserve_the_output_directory() {
    let root = tempdir().unwrap();
    let mut cli = indoor();
    cli.output = root.path().join("samples");
    cli.samples = 0;
    assert!(
        prepare_generation_metadata(&mut cli)
            .unwrap_err()
            .to_string()
            .contains("--per-process")
    );
    assert!(!cli.output.exists());
    cli.samples = 2;
    cli.chunk_offset = usize::MAX - 1;
    assert!(prepare_generation_metadata(&mut cli).is_err());
    assert!(!cli.output.exists());
    cli.chunk_offset = 0;
    let plan = prepare_generation_metadata(&mut cli).unwrap();
    assert_eq!(plan.jobs.unwrap().count(), 2);
    assert!(cli.output.join("generation_config.json").is_file());
}

#[test]
fn a_second_launcher_cannot_replace_the_admitted_contract() {
    let root = tempdir().unwrap();
    let mut cli = indoor();
    cli.output = root.path().to_owned();
    cli.seed = Some(42);
    let plan = prepare_generation_metadata(&mut cli).unwrap();
    let path = cli.output.join("generation_config.json");
    let original = fs::read(&path).unwrap();
    // Simulate a competitor that observed a missing contract before we committed.
    let mut competitor = plan.config;
    competitor.seed = Some(43);
    assert!(publish_contract(&cli, &competitor, None, None).is_err());
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
}

#[test]
fn resumed_range_must_fit_the_ledger_before_dispatching_any_child() {
    let dir = tempdir().unwrap();
    let mut cli = indoor();
    cli.output = dir.path().join("output");
    let path = dir.path().join("requests.json");
    fs::write(
        &path,
        r#"[{"sequence":0,"seed":50},{"sequence":1,"seed":82},{"sequence":2,"seed":61}]"#,
    )
    .unwrap();
    cli.capture_requests = Some(path);
    prepare_generation_metadata(&mut cli).unwrap();
    let sample = Sample {
        views: vec![View {
            color: vec![0; 16 * 16 * 16],
            ..Default::default()
        }],
        view_dim: 1,
        ..Default::default()
    };
    save_chunk_with_codec(
        &[sample.clone(), sample],
        &cli.output,
        0,
        Compression::None,
        16,
        16,
        false,
        ColorCodec::Raw,
    )
    .unwrap();
    cli.resume = true;
    let error = prepare_generation_metadata(&mut cli).unwrap_err();
    assert!(error.to_string().contains("global sample index"), "{error}");
    cli.samples = 1;
    let plan = prepare_generation_metadata(&mut cli).unwrap();
    assert_eq!(
        (plan.config.sample_offset, plan.config.chunk_offset),
        (2, 1)
    );
    let job = plan.jobs.unwrap().next().unwrap();
    assert_eq!(
        (job.sample_offset, job.samples, job.chunk_offset),
        (2, 1, 1)
    );
    assert_eq!(plan.config.scene_config().indoor_seed, Some(61));
}
