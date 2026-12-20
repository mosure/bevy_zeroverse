//! Process-wide bounded pool shared by rooms and their nested asset jobs.
use crate::sample::failure::CaptureError;
use std::sync::{Mutex, OnceLock};
static POOL: OnceLock<bevy::tasks::TaskPool> = OnceLock::new();
static THREADS: Mutex<(Option<usize>, bool)> = Mutex::new((None, false));

/// Set a process-wide CPU preparation budget before the first indoor job.
/// Optional for multi-process applications; the default is at most eight,
/// shared by scene preparation and transport-tree construction.
/// Repeating the active budget is harmless; changing an initialized pool fails.
/// Wasm uses cooperative preparation and does not expose this native control.
pub fn configure_preparation_threads(threads: usize) -> Result<(), &'static str> {
    if !(1..=64).contains(&threads) {
        return Err("preparation threads must be in 1..=64");
    }
    let mut configured = THREADS.lock().unwrap();
    if configured.1 && configured.0 != Some(threads) {
        return Err("preparation pool already initialized; configure before generation");
    }
    configured.0 = Some(threads);
    Ok(())
}

pub(crate) fn pool() -> &'static bevy::tasks::TaskPool {
    POOL.get_or_init(|| {
        let mut configured = THREADS.lock().unwrap();
        let threads = *configured.0.get_or_insert_with(|| {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        });
        configured.1 = true;
        bevy::tasks::TaskPoolBuilder::new()
            .num_threads(threads)
            .thread_name("indoor-prepare".into())
            .build()
    })
}

/// Only the owned room future is discarded on unwind. No ECS world, render
/// state or borrowed asset store can be left partially updated. A panic is
/// an operational error, never a sampled rejection that capture can retire.
pub(super) async fn prepare<T>(
    seed: u64,
    task: impl std::future::Future<Output = Result<T, CaptureError>>,
) -> Result<T, CaptureError> {
    use bevy::tasks::futures_lite::FutureExt;
    std::panic::AssertUnwindSafe(task)
        .catch_unwind()
        .await
        .map_err(|payload| failure(seed, "preparation", payload))?
}

pub(in crate::scene::procedural_indoor) fn failure(
    seed: u64,
    stage: &str,
    payload: Box<dyn std::any::Any + Send>,
) -> CaptureError {
    let detail = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic payload");
    CaptureError::Failed(format!(
        "indoor {stage} worker panicked for seed {seed}: {detail}"
    ))
}

#[cfg(test)]
mod tests {
    #[cfg(panic = "unwind")]
    #[test]
    fn worker_unwind_after_yield_is_fatal_for_capture_and_releases_the_job() {
        use super::*;
        use bevy::tasks::{block_on, futures_lite::future::yield_now};
        let job = pool().spawn(prepare::<()>(71, async {
            yield_now().await;
            panic!("injected worker fault");
        }));
        let error = block_on(job).unwrap_err();
        assert!(matches!(error, CaptureError::Failed(detail)
            if detail.contains("seed 71") && detail.contains("injected worker fault")));
        let next = pool().spawn(prepare(72, async { Ok(72) }));
        assert_eq!(block_on(next), Ok(72));
    }

    #[test]
    fn budget_rejects_unbounded_or_empty_pools() {
        assert!(super::configure_preparation_threads(0).is_err());
        assert!(super::configure_preparation_threads(65).is_err());
    }
}
