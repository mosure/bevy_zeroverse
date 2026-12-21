//! The signaled runner has one request stream and one response stream per
//! process. A caller timing out does not cancel the renderer's current frame.
use super::{AppFrameRequest, CaptureTelemetry};
use crate::sample::{failure::CaptureError, Sample};
use parking_lot::Mutex;
use std::{
    fmt,
    sync::{
        mpsc::{Receiver, RecvTimeoutError},
        TryLockError,
    },
    time::{Duration, Instant},
};

#[derive(Debug)]
pub enum RequestError {
    /// The renderer may still be completing this or a previous request.
    Timeout {
        previous: bool,
    },
    Capture(CaptureError),
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout { previous: false } => f.write_str("capture timed out"),
            Self::Timeout { previous: true } => {
                f.write_str("timed out waiting for previous capture, no new request sent")
            }
            Self::Capture(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RequestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capture(error) => Some(error),
            Self::Timeout { .. } => None,
        }
    }
}

fn failed(message: impl Into<String>) -> RequestError {
    RequestError::Capture(CaptureError::Failed(message.into()))
}

type Reply = (Sample, Option<CaptureTelemetry>);

// Hold this timed lock across send and receive. The flag outlives individual
// Rust and Python clients, including one that stopped waiting for a reply.
static OUTSTANDING: Mutex<bool> = Mutex::new(false);

/// Called only between a stopped runner and its replacement, while the
/// renderer registration is exclusively held. A stop can race either side
/// of a capture, leaving a queued request, a late reply or no reply at all.
pub(crate) fn reset_stopped_renderer() -> anyhow::Result<()> {
    let mut outstanding = OUTSTANDING
        .try_lock()
        .ok_or_else(|| anyhow::anyhow!("previous capture transaction is still in use"))?;
    let samples = super::sample_receiver()
        .expect("channels initialized")
        .try_lock()
        .map_err(|_| anyhow::anyhow!("previous capture receiver is still in use"))?;
    let requests = super::app_frame_receiver()
        .expect("channels initialized")
        .try_lock()
        .map_err(|_| anyhow::anyhow!("previous request receiver is still in use"))?;
    requests.try_iter().for_each(drop);
    samples.try_iter().for_each(drop);
    super::take_capture_error();
    super::take_capture_telemetry();
    *outstanding = false;
    Ok(())
}

/// Request one frame from the process-owned headless runner. Always use this
/// entry point for a managed stream. Mixing raw channel operations with these
/// transactions would let an unrelated receiver consume an outstanding reply.
///
/// One timeout covers waiting for another caller, draining an earlier
/// timed-out reply (including its error or telemetry) and receiving this
/// capture. Expiring in the queue never signals a new frame.
pub fn request_sample(request: AppFrameRequest, timeout: Duration) -> Result<Reply, RequestError> {
    let started = Instant::now();
    let mut outstanding = match OUTSTANDING.try_lock() {
        // Preserve a zero-timeout poll when the stream is idle.
        Some(guard) => guard,
        None => OUTSTANDING
            .try_lock_for(timeout)
            .filter(|_| started.elapsed() < timeout)
            .ok_or(RequestError::Timeout { previous: true })?,
    };
    let receiver = super::sample_receiver()
        .ok_or_else(|| failed("sample receiver not initialized"))?
        .try_lock()
        .map_err(|error| match error {
            TryLockError::Poisoned(_) => failed("sample receiver lock poisoned"),
            TryLockError::WouldBlock => failed("sample receiver in use outside a managed capture"),
        })?;
    if *outstanding {
        // Only a terminal result (sample or capture failure) discharges
        // the old request. Transport failures still belong to the caller.
        let _ = receive(&receiver, &mut outstanding, started, timeout, true)?;
        if started.elapsed() >= timeout {
            return Err(RequestError::Timeout { previous: true });
        }
    }
    if crate::headless::renderer_stopped() {
        return Err(failed("renderer stopped before capture"));
    }
    let seed = request.indoor_seed;
    super::app_frame_sender()
        .send(request)
        .map_err(|_| failed("failed to signal zeroverse app for next sample"))?;
    *outstanding = true;
    check_identity(
        seed,
        receive(&receiver, &mut outstanding, started, timeout, false)?,
    )
}

fn check_identity(
    requested: Option<u64>,
    result: Result<Reply, CaptureError>,
) -> Result<Reply, RequestError> {
    // Only a rejection for this exact request can advance the caller's
    // sequence. A mismatched retirement is a fatal integrity failure.
    if let (Some(expected), Err(CaptureError::Rejected { rejection, .. })) = (requested, &result) {
        if rejection.seed != expected {
            return Err(failed(format!(
                "capture identity mismatch for seed {expected}, rejected {}",
                rejection.seed
            )));
        }
    }
    let (sample, telemetry) = result.map_err(RequestError::Capture)?;
    let actual = sample.indoor.as_ref().map(|room| room.seed);
    if requested.is_some_and(|seed| actual != Some(seed))
        || telemetry.as_ref().is_some_and(|t| t.seed != actual)
    {
        return Err(failed(format!(
            "capture identity mismatch, requested {requested:?}, received {actual:?}, telemetry {:?}",
            telemetry.as_ref().map(|t| t.seed)
        )));
    }
    Ok((sample, telemetry))
}

fn receive(
    receiver: &Receiver<Sample>,
    outstanding: &mut bool,
    started: Instant,
    timeout: Duration,
    previous: bool,
) -> Result<Result<Reply, CaptureError>, RequestError> {
    loop {
        // Observe exit before checking either stream, so a final reply sent
        // just before shutdown still wins over the shutdown diagnostic.
        let stopped = crate::headless::renderer_stopped();
        if let Some(error) = super::take_capture_error() {
            *outstanding = false;
            super::take_capture_telemetry();
            return Ok(Err(error));
        }
        // Errors arrive separately. Poll for them even on long GPU waits,
        // while respecting short user timeouts and the remaining budget.
        let remaining = timeout.saturating_sub(started.elapsed());
        let wait = if stopped {
            Duration::ZERO
        } else {
            remaining.min(Duration::from_millis(25))
        };
        match receiver.recv_timeout(wait) {
            Ok(sample) => {
                *outstanding = false;
                return Ok(Ok((sample, super::take_capture_telemetry())));
            }
            Err(RecvTimeoutError::Timeout) if stopped => {
                *outstanding = false;
                return Err(failed("renderer stopped during capture"));
            }
            Err(RecvTimeoutError::Timeout) if started.elapsed() < timeout => {}
            Err(RecvTimeoutError::Timeout) => return Err(RequestError::Timeout { previous }),
            Err(RecvTimeoutError::Disconnected) => {
                return Err(failed("sample channel disconnected"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::failure::{SceneRejection, SceneRejectionKind};

    #[test]
    fn an_unrelated_retirement_is_never_a_recoverable_rejection() {
        for retired in [true, false] {
            let error = CaptureError::Rejected {
                rejection: SceneRejection {
                    seed: 19,
                    kind: SceneRejectionKind::CameraPlacement,
                    reason: "placement".into(),
                },
                retired,
            };
            assert!(matches!(
                check_identity(Some(20), Err(error.clone())),
                Err(RequestError::Capture(CaptureError::Failed(_)))
            ));
            assert!(matches!(
                check_identity(Some(19), Err(error.clone())),
                Err(RequestError::Capture(received)) if received == error
            ));
        }
    }

    #[test]
    fn automatic_streams_verify_telemetry_against_the_actual_frame() {
        let telemetry = CaptureTelemetry {
            seed: Some(12),
            preparation: None,
            prefetch: None,
            completed_readbacks: 1,
            copied_bytes: 12,
        };
        assert!(matches!(
            check_identity(None, Ok((Sample::default(), Some(telemetry)))),
            Err(RequestError::Capture(CaptureError::Failed(_)))
        ));
    }
}
