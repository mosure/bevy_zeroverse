//! Pace background uploads independently of the current room's render loop.
use bevy::{prelude::Resource, render::renderer::RenderAdapterInfo};
use std::time::Duration;

/// Pacing of the next automated indoor room. Insert before starting Studio.
/// This does not affect image quality, the active scene or dataset generation.
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StudioUploadPolicy {
    /// Use bounded larger batches on responsive hardware queues.
    #[default]
    Auto,
    /// Prefer small batches, including on native hardware. This is also
    /// the fallback for software renderers and missing queue signals.
    Conservative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hardware {
    Native,
    WebGpu,
}

impl StudioUploadPolicy {
    pub(super) fn hardware(self, adapter: &RenderAdapterInfo) -> Option<Hardware> {
        self.classify(adapter.backend, adapter.device_type)
    }

    fn classify(self, backend: wgpu::Backend, device: wgpu::DeviceType) -> Option<Hardware> {
        use wgpu::DeviceType::{DiscreteGpu, IntegratedGpu, Other};
        if self == Self::Conservative {
            return None;
        }
        match (backend, device) {
            // WebGPU reports non-fallback adapters as Other, fallback as Cpu.
            (wgpu::Backend::BrowserWebGpu, Other | DiscreteGpu | IntegratedGpu) => {
                Some(Hardware::WebGpu)
            }
            (_, DiscreteGpu | IntegratedGpu) => Some(Hardware::Native),
            _ => None,
        }
    }
}

const MIB: u64 = 1024 * 1024;

#[derive(Default)]
pub(super) struct Cadence {
    last: Option<Duration>,
    probe: Option<Duration>,
    web_ready: bool,
    previous: [Duration; 2],
}

impl Cadence {
    pub(super) fn waiting(&self, now: Duration, delayed: bool) -> bool {
        delayed
            && self
                .last
                .is_some_and(|last| now.saturating_sub(last) < Duration::from_millis(80))
    }

    pub(super) fn next(
        &mut self,
        now: Duration,
        delta: Duration,
        hardware: Option<Hardware>,
        delayed: bool,
    ) -> (usize, u64, usize) {
        let elapsed = self
            .last
            .replace(now)
            .map_or(delta, |last| now.saturating_sub(last));
        let base = self.budget(elapsed);
        let Some(hardware) = hardware else {
            // A changed policy or missing device must also invalidate an
            // earlier fast callback, even if its fence is still pending.
            self.probe = None;
            self.web_ready = false;
            return base;
        };
        let since_probe = self.probe.map(|issued| now.saturating_sub(issued));
        if delayed {
            // WebGPU callbacks often lag several draws. Allow smaller
            // follow-ups after a measured completion. The 80 ms pacing
            // interval limits these to five and they cannot extend credit.
            if hardware == Hardware::WebGpu
                && self.web_ready
                && since_probe.is_some_and(|t| t <= Duration::from_millis(460))
            {
                return (base.0.max(72), base.1.max(6 * MIB), base.2.max(2));
            }
            return base;
        }
        // Only an issued fence starts a new latency measurement.
        self.probe = Some(now);
        self.web_ready = false;
        let Some(latency) = since_probe else {
            return base;
        };
        let (assets, bytes, slices) = match hardware {
            // The native callback often spans three frames including the
            // old room's animated shadows. Permit one larger batch per
            // completed fence, reserving 12 MiB of the usual 32 MiB for
            // live assets. Delayed redraws cannot spend the signal twice.
            Hardware::Native if latency <= Duration::from_millis(1600) => (240, 20 * MIB, 6),
            // WebGPU also copies from the wasm heap on the main thread.
            Hardware::WebGpu if latency <= Duration::from_millis(1400) => {
                self.web_ready = true;
                (180, 12 * MIB, 4)
            }
            _ => return base,
        };
        (base.0.max(assets), base.1.max(bytes), base.2.max(slices))
    }

    /// Assets, nominal bytes and bake slices. The queue fence can separate
    /// batches by several display frames. A single hitch must not cause a
    /// large catch-up burst, so use the fastest of three consecutive batches.
    fn budget(&mut self, frame: Duration) -> (usize, u64, usize) {
        let sustained = frame.min(self.previous[0]).min(self.previous[1]);
        self.previous = [self.previous[1], frame];
        if sustained >= Duration::from_millis(48) {
            // Aim for 24 MiB/s even near the 80 ms pacing boundary. A 79/81
            // ms cadence used to alternate 1 MiB and 256 KiB indefinitely.
            // At 6–7 s per draw on software adapters there may be only four
            // full batches between the two small probes and the last fence.
            // Bound even sustained upload credit to two seconds.
            let ms = sustained.as_millis().min(2000) as u64;
            let bytes = 24 * MIB * ms / 1000;
            let assets = (ms * 2 / 5).max(24) as usize;
            let slices = (ms / 40).clamp(1, 8) as usize + ms.saturating_sub(1000) as usize / 250;
            (assets, bytes, slices)
        } else if frame >= Duration::from_millis(80) {
            (8, MIB / 4, 1)
        } else if frame > Duration::from_millis(32) {
            (24, MIB, 1)
        } else {
            (48, 2 * MIB, 2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cadence, Hardware, StudioUploadPolicy};
    use std::time::Duration;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn each_native_completion_earns_at_most_one_larger_batch() {
        let mut c = Cadence::default();
        let ms = Duration::from_millis;
        assert_eq!(
            c.next(ms(0), ms(16), Some(Hardware::Native), false),
            (48, 2 * MIB, 2)
        );
        assert!(c.waiting(ms(16), true));
        assert!(!c.waiting(ms(16), false));
        assert_eq!(
            c.next(ms(16), ms(16), Some(Hardware::Native), false),
            (240, 20 * MIB, 6)
        );
        assert!(c.waiting(ms(95), true));
        assert!(!c.waiting(ms(96), true));
        for t in (96..=1616).step_by(80) {
            assert!(c.next(ms(t), ms(16), Some(Hardware::Native), true).1 <= 2 * MIB);
        }
        // A delayed callback must not appear fast just because a fallback
        // batch ran on the preceding frame.
        assert!(c.next(ms(1632), ms(16), Some(Hardware::Native), false).1 <= 2 * MIB);
        assert!(c.next(ms(2112), ms(16), Some(Hardware::Native), true).1 <= 2 * MIB);
        assert_eq!(
            c.next(ms(2232), ms(16), Some(Hardware::Native), false),
            (240, 20 * MIB, 6)
        );
        assert_eq!(
            c.next(ms(2264), ms(16), Some(Hardware::Native), false),
            (240, 20 * MIB, 6)
        );
    }

    #[test]
    fn webgpu_follow_ups_expire_without_a_new_completion() {
        use wgpu::{Backend::*, DeviceType::*};
        let auto = StudioUploadPolicy::Auto;
        let web = auto.classify(BrowserWebGpu, Other);
        assert_eq!(web, Some(Hardware::WebGpu));
        assert_eq!(auto.classify(BrowserWebGpu, Cpu), None);
        assert_eq!(auto.classify(Vulkan, Other), None);
        assert_eq!(auto.classify(Metal, IntegratedGpu), Some(Hardware::Native));
        assert_eq!(
            StudioUploadPolicy::Conservative.classify(Vulkan, DiscreteGpu),
            None
        );
        assert_eq!(
            StudioUploadPolicy::Conservative.classify(BrowserWebGpu, Other),
            None
        );
        let mut c = Cadence::default();
        let ms = Duration::from_millis;
        assert_eq!(c.next(ms(0), ms(16), web, false), (48, 2 * MIB, 2));
        assert_eq!(c.next(ms(80), ms(16), web, true), (8, MIB / 4, 1));
        assert_eq!(c.next(ms(240), ms(16), web, false), (180, 12 * MIB, 4));
        for t in (320..=640).step_by(80) {
            assert_eq!(c.next(ms(t), ms(16), web, true), (72, 6 * MIB, 2));
        }
        assert!(c.next(ms(720), ms(16), web, true).1 < 6 * MIB);
        assert!(c.next(ms(1700), ms(16), web, false).1 < 6 * MIB);
        assert!(c.next(ms(1780), ms(16), web, true).1 < 6 * MIB);
        assert_eq!(c.next(ms(1900), ms(16), web, false), (180, 12 * MIB, 4));
        assert!(c.next(ms(1980), ms(16), None, true).1 < 6 * MIB);
        assert!(c.next(ms(2060), ms(16), web, false).1 < 6 * MIB);
    }

    #[test]
    fn slow_or_alternating_frames_keep_progress_without_an_upload_spike() {
        let mut c = Cadence::default();
        let mut budget = |ms| c.budget(Duration::from_millis(ms));
        assert_eq!(budget(16), (48, 2 * MIB, 2));
        assert_eq!(budget(4000), (8, MIB / 4, 1));
        assert_eq!(budget(16), (48, 2 * MIB, 2));
        budget(79);
        budget(81);
        for ms in [79, 81].into_iter().cycle().take(24) {
            let (assets, bytes, slices) = budget(ms);
            assert!((24..=48).contains(&assets));
            assert!((MIB * 7 / 4..=MIB * 2).contains(&bytes));
            assert!((1..=2).contains(&slices));
        }
        // One uncharacteristically long stall cannot itself raise the rate.
        assert!(budget(30_000).1 <= 2 * MIB);
        assert!(budget(30_000).1 <= 2 * MIB);
        assert_eq!(budget(30_000), (800, 48 * MIB, 12));
        assert_eq!(budget(12), (48, 2 * MIB, 2));
    }

    #[test]
    fn a_slow_adapter_has_room_for_the_last_fence_before_the_deadline() {
        let mut c = Cadence::default();
        let mut totals = (0, 0, 0);
        // Room 73 staged behind a full-HD fisheye on two CPU cores. Allow
        // 10 s for construction and reserve the last draw for completion.
        for ms in [10_000, 6500, 6500, 6500, 6500, 6500, 6500] {
            let (assets, bytes, slices) = c.budget(Duration::from_millis(ms));
            totals.0 += assets;
            totals.1 += bytes;
            totals.2 += slices;
        }
        assert!(totals.0 >= 1024 && totals.1 >= 144 * MIB && totals.2 >= 28);
        assert_eq!(c.budget(Duration::from_millis(1000)), (400, 24 * MIB, 8));
        assert_eq!(c.budget(Duration::from_millis(16)), (48, 2 * MIB, 2));
    }
}
