//! A single writer owns each batch until its atomic publication completes.
use super::{
    GenConfig, WriteMode,
    admission::{self, Permit, PublicationReceipt},
    runtime::Run,
};
use crate::{chunk::save_chunk_with_codec, fs::save_sample_to_fs_with_codec};
use anyhow::{Context, Result, anyhow, ensure};
use bevy_zeroverse::{
    annotation::schematic::RenderOptions,
    sample::{Sample, failure::SceneRejection},
};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

pub(super) enum WriteJob {
    Fence,
    // Admission-controlled runs always publish one room per transaction.
    Save {
        index: usize,
        samples: Vec<Sample>,
        permit: Option<Box<Permit>>,
    },
}

pub(super) fn complete_rejection_after_exports(
    writer: &mpsc::SyncSender<WriteJob>,
    permit: Permit,
    rejection: SceneRejection,
    capture_elapsed: Duration,
) -> Result<bool> {
    // A zero-capacity send only completes after the writer has closed the
    // previous batch. Successful captures can otherwise overlap encoding.
    if writer.send(WriteJob::Fence).is_err() {
        let message = "CPU dataset writer stopped before rejection receipt";
        permit.failed(message.into(), capture_elapsed);
        anyhow::bail!(message);
    }
    permit.rejected(rejection, capture_elapsed)
}

impl Run<'_> {
    pub(super) fn write(&self, rx: mpsc::Receiver<WriteJob>) -> Result<()> {
        let mut guard = admission::WriterGuard(self.control.cloned());
        for job in rx {
            let WriteJob::Save {
                index,
                mut samples,
                permit,
            } = job
            else {
                continue;
            };
            if let Some(permit) = &permit {
                permit.exporting();
            }
            let start = Instant::now();
            let result = self.config.publish(index, &mut samples);
            let elapsed = start.elapsed();
            let error = result.as_ref().err().map(|e| format!("{e:#}"));
            if let (Some(control), Some(message)) = (self.control, &error) {
                control.fail(message.clone());
            }
            if let Some(permit) = permit {
                permit.finish(elapsed, error.as_deref(), result.as_ref().ok().cloned());
            }
            result?;
            if let Some(progress) = &self.config.progress {
                progress.record_chunks(1);
            }
        }
        guard.0 = None;
        Ok(())
    }
}

impl GenConfig {
    fn publish(&self, index: usize, samples: &mut [Sample]) -> Result<PublicationReceipt> {
        if let Some(sensor) = &self.rgb_sensor {
            for sample in &mut *samples {
                sensor.apply(sample, [self.width, self.height])?;
            }
        }
        if self.export_schematic {
            let options = RenderOptions {
                camera_gizmo_scale: self.schematic_camera_gizmo_scale,
                ..Default::default()
            };
            for (i, sample) in samples.iter().enumerate() {
                let relative = match self.write_mode {
                    WriteMode::Chunk => format!("schematics/chunk_{index:06}/{i:04}"),
                    WriteMode::Fs => format!("schematics/sample_{index:06}"),
                };
                sample.write_schematics(self.output.join(relative), options)?;
            }
        }
        let path = match self.write_mode {
            WriteMode::Chunk => save_chunk_with_codec(
                samples,
                &self.output,
                index,
                self.compression,
                self.width,
                self.height,
                self.export_ovoxel,
                self.color_codec,
            )
            .with_context(|| format!("failed to save chunk {index}"))?,
            WriteMode::Fs => {
                ensure!(samples.len() == 1, "filesystem export expects one sample");
                save_sample_to_fs_with_codec(
                    &samples[0],
                    &self.output,
                    index,
                    self.width,
                    self.height,
                    self.export_ovoxel,
                    self.color_codec,
                )
                .with_context(|| format!("failed to save sample {index} to fs output"))?
            }
        };
        Ok(PublicationReceipt { index, path })
    }
}

pub(super) fn enqueue(
    tx: &mpsc::SyncSender<WriteJob>,
    index: usize,
    samples: Vec<Sample>,
    permit: Option<Permit>,
) -> Result<()> {
    tx.send(WriteJob::Save {
        index,
        samples,
        permit: permit.map(Box::new),
    })
    .map_err(|_| anyhow!("CPU dataset writer stopped before publication {index}"))
}
