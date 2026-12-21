//! Own the child processes, journal and loopback progress channel for a finite job.
use super::{
    Cli,
    process_pool::{WorkerJobs, run_pool},
    worker,
};
use anyhow::{Context, Result};
use bevy_zeroverse_burn::{
    progress::{ProgressAggregator, ProgressMessage},
    tui::{ProgressSource, UiConfig, spawn_tui},
};
use std::{
    io::{BufWriter, Write},
    net::UdpSocket,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub(super) fn run(
    cli: &Cli,
    jobs: WorkerJobs,
    process_cap: usize,
    mut ui_config: UiConfig,
    enable_ui: bool,
    ui_refresh: Duration,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    let base_seed = cli.seed.unwrap_or_else(rand::random);
    ui_config.planned_chunks = Some(jobs.total_chunks());

    std::fs::create_dir_all(&cli.output)?;
    let mut lifecycle = BufWriter::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(cli.output.join("worker_lifecycle.jsonl"))?,
    );
    let run_id = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );

    let mut progress_listener = None;
    let mut progress_addr = None;
    let aggregator = if enable_ui || cli.worker_stall_secs > 0 {
        Some(Arc::new(ProgressAggregator::new()))
    } else {
        None
    };
    if let Some(aggregator) = aggregator.clone() {
        let socket = UdpSocket::bind("127.0.0.1:0").context("bind progress socket")?;
        socket
            .set_nonblocking(true)
            .context("configure progress socket")?;
        let addr = socket.local_addr().context("progress socket addr")?;
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_progress_listener(socket, aggregator, stop.clone());
        progress_listener = Some((stop, handle));
        progress_addr = Some(addr);
    }

    let mut tui_handle = None;
    if enable_ui && let Some(aggregator) = aggregator.clone() {
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_tui(
            ui_config,
            ProgressSource::Aggregator(aggregator),
            stop.clone(),
            ui_refresh,
        );
        tui_handle = Some((stop, handle));
    }

    let limit = Duration::from_secs(cli.worker_stall_secs);
    let stalled = std::cell::Cell::new(None);
    let result = run_pool(
        jobs,
        cli.workers.min(cli.samples),
        |worker_idx, job| {
            let mut cmd = worker::command(&exe, cli, worker_idx, job, base_seed, progress_addr)?;
            cmd.spawn().context("starting generator child")
        },
        |event| {
            if let Some(aggregator) = &aggregator {
                match event.event {
                    "started" => aggregator.start_job(
                        event.worker_id,
                        event.job.job_id,
                        event.job.samples,
                        event.job.chunks,
                    ),
                    "completed" => aggregator.finish_job(event.worker_id, event.job.job_id),
                    _ => {}
                }
            }
            let mut record = serde_json::to_value(&event)?;
            record["schema_version"] = serde_json::json!(1);
            record["run_id"] = serde_json::json!(run_id);
            if event.event == "cancelled" && stalled.get() == Some(event.pid) {
                record["reason"] = serde_json::json!("worker_stalled");
                record["worker_stall_secs"] = serde_json::json!(cli.worker_stall_secs);
            }
            record["parent_pid"] = serde_json::json!(std::process::id());
            record["max_scenes_per_process"] = serde_json::json!(process_cap);
            record["unix_millis"] =
                serde_json::json!(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis());
            serde_json::to_writer(&mut lifecycle, &record)?;
            writeln!(lifecycle)?;
            lifecycle.flush()?;
            Ok(())
        },
        |id, job, pid| {
            if limit.is_zero() {
                return Ok(());
            }
            let progress = aggregator
                .as_ref()
                .and_then(|reports| reports.job_progress(id, job.job_id))
                .context("no progress slot for running worker")?;
            if progress.idle >= limit {
                stalled.set(Some(pid));
                anyhow::bail!(
                    "worker {id} (pid {pid}) job {} stalled for {:.1}s at {}/{} samples and {}/{} chunks (sample range {}..{})",
                    job.job_id,
                    progress.idle.as_secs_f64(),
                    progress.samples,
                    job.samples,
                    progress.chunks,
                    job.chunks,
                    job.sample_offset,
                    job.sample_offset + job.samples
                );
            }
            Ok(())
        },
    );

    if let Some((stop, handle)) = progress_listener {
        stop.store(true, Ordering::Release);
        handle.thread().unpark();
        let _ = handle.join();
    }
    if let Some((stop, handle)) = tui_handle {
        stop.store(true, Ordering::Release);
        handle.thread().unpark();
        let _ = handle.join();
    }

    result
}

fn spawn_progress_listener(
    socket: UdpSocket,
    aggregator: Arc<ProgressAggregator>,
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut buf = vec![0u8; 2048];
        while !stop.load(Ordering::Acquire) {
            match socket.recv_from(&mut buf) {
                Ok((len, _addr)) => {
                    if let Ok(message) = serde_json::from_slice::<ProgressMessage>(&buf[..len]) {
                        aggregator.apply_message(message);
                    }
                }
                Err(_) => thread::park_timeout(Duration::from_millis(50)),
            }
        }
    })
}
