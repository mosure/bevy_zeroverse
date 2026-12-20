//! Single producer per writer. Controlled requests only start their capture
//! clock after approval and always receive a terminal event.
use super::{
    ClipKey, GenConfig, WriteMode,
    admission::CaptureRequest,
    runtime::Run,
    writer::{self, WriteJob},
};
use anyhow::{Context, Result, ensure};
use bevy_zeroverse::{
    io::channels::{CaptureTelemetry, IdleWork},
    sample::{Sample, failure::CaptureError},
    scene::ZeroverseSceneType,
};
use std::{sync::mpsc, time::Instant};

const MAX_SAMPLE_RETRIES: usize = 32;

struct Plan<'a> {
    index: usize,
    request: Option<&'a CaptureRequest>,
    seed: Option<u64>,
    clip: Option<ClipKey>,
    lookahead: (usize, &'a [CaptureRequest]),
}

impl GenConfig {
    fn plan(&self, index: usize, end: usize) -> Plan<'_> {
        let ledger = self.capture_requests.as_deref();
        let request = ledger.map(|rows| &rows[index]);
        let seed = request
            .map(|r| r.seed)
            .or_else(|| self.seed.map(|s| s.wrapping_add(index as u64)));
        let depth =
            if self.indoor_prefetch && self.scene_type == ZeroverseSceneType::ProceduralIndoor {
                self.indoor_prefetch_depth.min(end - index - 1)
            } else {
                0
            };
        // Only precompute consecutive successors present in the ledger.
        let lookahead = if let (Some(rows), Some(current)) = (ledger, request) {
            let future = &rows[index + 1..index + 1 + depth];
            let count = future
                .iter()
                .enumerate()
                .take_while(|(i, next)| next.seed == current.seed.wrapping_add(*i as u64 + 1))
                .count();
            (count, &future[..count])
        } else {
            (depth, &[][..])
        };
        let clip = self.temporal_clip.map(|_| ClipKey {
            dataset_seed: self.seed.unwrap_or_default(),
            sequence: index as u64,
        });
        Plan {
            index,
            request,
            seed,
            clip,
            lookahead,
        }
    }
}

impl Run<'_> {
    fn validated(&self, plan: &Plan<'_>) -> Result<(Sample, Option<CaptureTelemetry>)> {
        let idle = if self.control.is_some() {
            IdleWork::CpuOnly
        } else {
            IdleWork::Preflight
        };
        for attempt in 1..=MAX_SAMPLE_RETRIES {
            let output = self.dataset.capture_next(
                plan.request,
                plan.clip,
                plan.lookahead,
                idle,
                self.control.is_some_and(|c| c.recovers_rejections()),
            )?;
            match self.config.validate_sample(&output.0, plan.seed) {
                Ok(()) => return Ok(output),
                Err(error)
                    if self.config.scene_type == ZeroverseSceneType::ProceduralIndoor
                        || attempt == MAX_SAMPLE_RETRIES
                        || self.stopped() =>
                {
                    return Err(error)
                        .with_context(|| format!("invalid capture after {attempt} attempt(s)"));
                }
                Err(_) => continue,
            }
        }
        unreachable!("the last attempt always returns its error")
    }

    pub(super) fn capture(&self, tx: mpsc::SyncSender<WriteJob>) -> Result<()> {
        let config = self.config;
        let mut pending = Vec::new();
        while let Some(index) = self.claim() {
            let plan = config.plan(index, self.end);
            let mut permit = if let Some(control) = self.control {
                let request = plan.request.cloned().unwrap_or_else(|| {
                    CaptureRequest::new(index, plan.seed.expect("controlled runs require a seed"))
                });
                let Some(permit) = control.acquire(request)? else {
                    break;
                };
                Some(permit)
            } else {
                None
            };
            let start = Instant::now();
            let (sample, telemetry) = match self.validated(&plan) {
                Ok(output) => output,
                Err(error) => {
                    if let Some(permit) = permit {
                        if let Some(CaptureError::Rejected {
                            rejection,
                            retired: true,
                        }) = error.downcast_ref()
                        {
                            ensure!(
                                plan.seed == Some(rejection.seed),
                                "rejected capture seed differs from admitted seed"
                            );
                            if writer::complete_rejection_after_exports(
                                &tx,
                                permit,
                                rejection.clone(),
                                start.elapsed(),
                            )? {
                                continue;
                            }
                            break;
                        }
                        permit.failed(format!("{error:#}"), start.elapsed());
                    }
                    return Err(error).with_context(|| {
                        format!(
                            "capture failed for sample {}; generation stopped without skipping it",
                            plan.index
                        )
                    });
                }
            };
            if let Some(permit) = &mut permit {
                permit.captured(start.elapsed(), telemetry, &sample);
            }
            if let Some(progress) = &config.progress {
                progress.record_samples(1);
            }
            if self.stopped() {
                return Ok(());
            }
            match config.write_mode {
                WriteMode::Fs => {
                    let output = if self.control.is_some_and(|c| c.recovers_rejections()) {
                        self.publication_index()?
                    } else {
                        index
                    };
                    writer::enqueue(&tx, output, vec![sample], permit)?;
                }
                WriteMode::Chunk => {
                    pending.push(sample);
                    if pending.len() == config.chunk_size {
                        writer::enqueue(
                            &tx,
                            self.publication_index()?,
                            std::mem::take(&mut pending),
                            permit,
                        )?;
                    } else {
                        debug_assert!(permit.is_none());
                    }
                }
            }
        }
        if !self.stopped() && !pending.is_empty() {
            writer::enqueue(&tx, self.publication_index()?, pending, None)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::validate_gen_config;

    #[test]
    fn prefetch_stops_at_the_first_missing_or_repeated_seed_and_the_requested_end() {
        let mut config = GenConfig::indoor("unused", 5);
        config.indoor_prefetch_depth = 4;
        config.capture_requests = Some(
            [9, 10, 11, 11, 12, 13]
                .into_iter()
                .enumerate()
                .map(|(index, seed)| CaptureRequest::new(index, seed))
                .collect(),
        );
        validate_gen_config(&config).unwrap();
        for (i, expected) in [2, 1, 0, 1, 0].into_iter().enumerate() {
            let plan = config.plan(i, 5);
            assert_eq!(
                (plan.lookahead.0, plan.lookahead.1.len()),
                (expected, expected)
            );
            assert_eq!(plan.request.unwrap().sequence, i);
        }
        config.indoor_prefetch = false;
        assert_eq!(config.plan(0, 5).lookahead.0, 0);
    }

    #[test]
    fn wrapping_scene_seeds_are_supported_but_sample_indices_never_wrap() {
        let mut config = GenConfig::indoor("unused", 2);
        config.seed = Some(u64::MAX);
        assert_eq!(config.plan(1, 2).seed, Some(0));
        config.sample_offset = usize::MAX - 1;
        assert!(validate_gen_config(&config).is_err());
        config.samples = 1;
        validate_gen_config(&config).unwrap();
        let last = config.plan(config.sample_offset, usize::MAX);
        assert_eq!(last.lookahead.0, 0);
    }
}
