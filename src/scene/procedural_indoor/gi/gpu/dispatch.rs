//! Keep a single shader invocation to one full transport path. With the
//! original nested path loop, dense scenes on GB10 lost contributions as
//! rays/probe increased. Each dispatch owns disjoint probes and folds one
//! 64-ray block into their running moments, in increasing sample order.
use super::Params;

const RAYS: u32 = 64;
const PROBES: u32 = 8192;

/// Binding zero selects one page by dynamic offset. The transport buffers and
/// six float4s per probe are shared across all pages, even at 65,536 rays.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Page {
    pub params: Params,
    pub first_source: u32,
    pub first_ray: u32,
    pub sources: u32,
    _reserved: u32,
    _padding: [u32; 32],
}

impl Page {
    // WebGPU's portable dynamic uniform offset alignment.
    pub const STRIDE: u32 = 256;
    pub const SIZE: u64 = size_of::<Params>() as u64 + 16;

    pub fn plan(params: Params, sources: u32) -> Vec<Self> {
        const { assert!(size_of::<Page>() == Page::STRIDE as usize) };
        let rays = params.budget[0];
        let mut pages = Vec::with_capacity(
            (sources.div_ceil(PROBES).max(1) * rays.div_ceil(RAYS).max(1)) as usize,
        );
        // A zero-input test request still binds a complete uniform.
        for first_ray in (0..rays.max(1)).step_by(RAYS as usize) {
            for first_source in (0..sources.max(1)).step_by(PROBES as usize) {
                pages.push(Self {
                    params,
                    first_source,
                    first_ray,
                    sources: (sources - first_source).min(PROBES),
                    _reserved: 0,
                    _padding: [0; 32],
                });
            }
        }
        pages
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn every_source_traces_every_ray_once_in_order_with_a_bounded_working_set() {
        for sources in [1, 675, PROBES, PROBES + 1, u16::MAX as u32] {
            for rays in [16, 64, 65, 255, 256, 1024, 65_536] {
                let mut params = Params::zeroed();
                params.budget = [rays, 3, 17, 6];
                let pages = Page::plan(params, sources);
                let mut next_ray = 0;
                let mut next_source = 0;
                for p in &pages {
                    assert_eq!(p.first_source, next_source);
                    assert_eq!(p.first_ray, next_ray);
                    assert_eq!(p.params.budget, params.budget);
                    assert!((1..=PROBES).contains(&p.sources));
                    next_source += p.sources;
                    if next_source == sources {
                        next_ray = (next_ray + RAYS).min(rays);
                        next_source = 0;
                    }
                }
                assert_eq!((next_ray, next_source), (rays, 0));
                assert!(pages.len() * size_of::<Page>() <= 2 * 1024 * 1024);
            }
        }
    }
}
