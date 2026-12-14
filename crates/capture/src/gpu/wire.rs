//! Versioned descriptors and lease state, testable without a GPU or OS handles.
use serde::{Deserialize, Serialize};
pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionId {
    pub nonce: [u8; 16],
    pub lane: u32,
    pub incarnation: [u8; 16],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestId {
    pub sequence: u64,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseId {
    pub session: SessionId,
    pub generation: u64,
    pub request: RequestId,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Allocation {
    pub bytes: u64,
    pub allocation_bytes: u64,
    pub dedicated: bool,
}
impl Allocation {
    pub fn validate(&self, budget: u64) -> Result<(), &'static str> {
        if self.bytes == 0
            || !self.bytes.is_multiple_of(16)
            || self.allocation_bytes < self.bytes
            || self.allocation_bytes > budget
            || !self.dedicated
        {
            Err("invalid or over-budget dedicated allocation")
        } else {
            Ok(())
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewRange {
    pub camera: u32,
    pub timestep: u32,
    /// Native RGBA32F plane layout. Legacy uniform peers infer it from the session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent: Option<crate::formats::CameraExtent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_row: Option<u32>,
    pub offset: u64,
    pub bytes: u64,
}
/// Validate exact ordered view identities, alignment and non-overlapping ranges.
pub fn validate_views(
    views: &[ViewRange],
    cameras: usize,
    steps: usize,
    view_bytes: u64,
    allocation: u64,
) -> Result<(), &'static str> {
    validate_ranges(views, cameras, steps, allocation, None, |_, v| {
        v.bytes == view_bytes
    })
}
/// A native extent determines both the 256-byte row pitch and the byte offset
/// between successive copied RGBA32F planes in this view.
pub fn validate_native_views(
    views: &[ViewRange],
    extents: &[crate::formats::CameraExtent],
    steps: usize,
    planes: usize,
    allocation: u64,
    require_extent: bool,
) -> Result<(), &'static str> {
    validate_output_views(
        views,
        extents,
        steps,
        planes,
        allocation,
        require_extent,
        None,
    )
}

/// Validate native layout against the receiver's own immutable request.
pub fn validate_output_views(
    views: &[ViewRange],
    extents: &[crate::formats::CameraExtent],
    steps: usize,
    planes: usize,
    allocation: u64,
    require_extent: bool,
    outputs: Option<&crate::request::OutputPlan>,
) -> Result<(), &'static str> {
    if outputs.is_some_and(|p| !p.matches_rig(extents.len(), steps) || planes != 1) {
        return Err("output selection requires a matching RGB rig");
    }
    validate_ranges(
        views,
        extents.len(),
        steps,
        allocation,
        outputs,
        |slot, v| {
            let expected = extents[slot];
            expected.validate().is_ok()
                && planes > 0
                && expected.plane_bytes().checked_mul(planes as u64) == Some(v.bytes)
                && v.extent
                    .map_or(!require_extent, |extent| extent == expected)
                && v.bytes_per_row.map_or(!require_extent, |pitch| {
                    pitch == expected.padded_width() * 16
                })
        },
    )
}
fn validate_ranges(
    views: &[ViewRange],
    cameras: usize,
    steps: usize,
    allocation: u64,
    outputs: Option<&crate::request::OutputPlan>,
    valid: impl Fn(usize, &ViewRange) -> bool,
) -> Result<(), &'static str> {
    if outputs
        .map(|p| p.view_count())
        .or_else(|| cameras.checked_mul(steps))
        != Some(views.len())
        || views.is_empty()
    {
        return Err("view count mismatch");
    }
    let mut previous_end = 0;
    let mut ordered = true;
    for (index, view) in views.iter().enumerate() {
        let index = outputs.map_or(index, |p| p.dense_index(index));
        if view.camera as usize != index % cameras
            || view.timestep as usize != index / cameras
            || !valid(index % cameras, view)
            || !view.offset.is_multiple_of(16)
        {
            return Err("view identity/stride mismatch");
        }
        let end = view
            .offset
            .checked_add(view.bytes)
            .ok_or("view range overflow")?;
        if end > allocation {
            return Err("view outside allocation");
        }
        ordered &= previous_end <= view.offset;
        previous_end = end;
    }
    if outputs.is_some()
        && views
            .iter()
            .try_fold(0_u64, |sum, v| sum.checked_add(v.bytes))
            != views.iter().map(|v| v.offset + v.bytes).max()
    {
        return Err("noncompact selected view ranges");
    }
    if ordered {
        return Ok(());
    }
    let mut ranges: Vec<_> = views
        .iter()
        .map(|v| (v.offset, v.offset + v.bytes))
        .collect();
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err("overlapping view ranges");
    }
    Ok(())
}
/// One renderer-owned arena, one wait per completed signal. A replacement must
/// use a fresh session identity. Generations cannot be recycled after failure.
#[derive(Debug)]
pub struct LeaseState {
    session: SessionId,
    generation: u64,
    active: Option<LeaseId>,
    last_sequence: Option<u64>,
    poisoned: bool,
}
impl LeaseState {
    pub fn new(session: SessionId) -> Self {
        Self {
            session,
            generation: 0,
            active: None,
            last_sequence: None,
            poisoned: false,
        }
    }
    pub fn begin(&mut self, request: RequestId) -> Result<LeaseId, &'static str> {
        if self.poisoned
            || self.active.is_some()
            || self.last_sequence.is_some_and(|s| request.sequence <= s)
        {
            return Err("busy, stale or poisoned slot");
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("generation overflow")?;
        let lease = LeaseId {
            session: self.session,
            generation: self.generation,
            request,
        };
        self.active = Some(lease);
        self.last_sequence = Some(request.sequence);
        Ok(lease)
    }
    pub fn retire(&mut self, lease: LeaseId) -> Result<(), &'static str> {
        if self.poisoned || self.active != Some(lease) {
            return Err("stale or duplicate release");
        }
        self.active = None;
        Ok(())
    }
    pub fn poison(&mut self) {
        self.poisoned = true;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replacement_duplicates_and_aba_are_rejected() {
        let session = SessionId {
            nonce: [1; 16],
            lane: 0,
            incarnation: [2; 16],
        };
        let mut state = LeaseState::new(session);
        let first = state
            .begin(RequestId {
                sequence: 4,
                seed: 777,
            })
            .unwrap();
        assert!(state.begin(first.request).is_err());
        let mut wrong = first;
        wrong.session.incarnation[0] += 1;
        assert!(state.retire(wrong).is_err());
        state.retire(first).unwrap();
        assert!(state.retire(first).is_err());
        assert!(state.begin(first.request).is_err());
        let next = state
            .begin(RequestId {
                sequence: 5,
                seed: 777,
            })
            .unwrap();
        assert_ne!(first.generation, next.generation);
        assert!(state.retire(first).is_err());
        state.poison();
        assert!(state.retire(next).is_err());
    }
    #[test]
    fn production_and_boundary_ranges() {
        for (cameras, steps, side) in [(8, 5, 256), (8, 3, 512), (1, 1, 257), (12, 3, 256)] {
            let bytes = ((side as u64).div_ceil(16) * 16) * side as u64 * 16;
            let views: Vec<_> = (0..cameras * steps)
                .map(|i| ViewRange {
                    extent: None,
                    bytes_per_row: None,
                    camera: (i % cameras) as u32,
                    timestep: (i / cameras) as u32,
                    offset: i as u64 * bytes,
                    bytes,
                })
                .collect();
            let size = views.len() as u64 * bytes;
            assert!(validate_views(&views, cameras, steps, bytes, size).is_ok());
            let mut reversed = views.clone();
            for (slot, original) in reversed.iter_mut().zip(views.iter().rev()) {
                slot.offset = original.offset;
            }
            assert!(validate_views(&reversed, cameras, steps, bytes, size).is_ok());
            let mut bad = views.clone();
            bad[0].offset = u64::MAX - 15;
            assert_eq!(
                validate_views(&bad, cameras, steps, bytes, u64::MAX),
                Err("view range overflow")
            );
            if views.len() > 1 {
                let mut bad = views.clone();
                bad[1].offset = 0;
                assert!(validate_views(&bad, cameras, steps, bytes, size).is_err());
            }
        }
    }
}

#[cfg(test)]
mod native_tests {
    use super::*;
    use crate::formats::CameraExtent;
    #[test]
    fn compact_lease_matches_the_exact_schedule_and_uses_only_the_emitted_prefix() {
        use crate::request::OutputPlan;
        let bank = [
            CameraExtent {
                width: 17,
                height: 35,
            },
            CameraExtent {
                width: 31,
                height: 59,
            },
            CameraExtent {
                width: 17,
                height: 35,
            },
        ];
        let plan = OutputPlan::compile(Some(&[vec![2, 1], vec![0], vec![1, 0]]), 3, 3)
            .unwrap()
            .unwrap();
        let mut offset = 0;
        let ranges: Vec<_> = [(0, 1), (0, 2), (1, 0), (2, 0), (2, 1)]
            .into_iter()
            .map(|(t, id)| {
                let e = bank[id];
                let range = ViewRange {
                    timestep: t,
                    camera: id as u32,
                    extent: Some(e),
                    bytes_per_row: Some(e.padded_width() * 16),
                    offset,
                    bytes: e.plane_bytes(),
                };
                offset += range.bytes;
                range
            })
            .collect();
        let check =
            |v: &[ViewRange]| validate_output_views(v, &bank, 3, 1, offset * 2, true, Some(&plan));
        check(&ranges).unwrap();
        assert!(check(&ranges[..4]).is_err());
        assert!(
            validate_output_views(&ranges, &bank, 3, 1, offset - 1, true, Some(&plan)).is_err()
        );
        for i in 0..8 {
            let mut bad = ranges.clone();
            match i {
                0 => bad[1].camera = 0,
                1 => bad[2].timestep = 0,
                2 => bad[2].bytes += 16,
                3 => bad[2].bytes_per_row = Some(256),
                4 => bad[2].offset = bad[1].offset,
                5 => bad[4].offset += 16,
                6 => bad[2].offset = u64::MAX - 15,
                _ => bad.swap(0, 1),
            }
            assert!(check(&bad).is_err(), "mutation {i}");
        }
    }

    #[test]
    fn native_layout_validates_pitch_shape_range_and_logical_order() {
        let bank = [
            CameraExtent {
                width: 513,
                height: 384,
            },
            CameraExtent {
                width: 384,
                height: 512,
            },
            CameraExtent {
                width: 256,
                height: 256,
            },
        ];
        let mut offset = 0;
        let ranges: Vec<_> = (0..6)
            .map(|i| {
                let e = bank[i % 3];
                let bytes = e.plane_bytes() * 2;
                let r = ViewRange {
                    camera: (i % 3) as u32,
                    timestep: (i / 3) as u32,
                    offset,
                    bytes,
                    extent: Some(e),
                    bytes_per_row: Some(e.padded_width() * 16),
                };
                offset += bytes;
                r
            })
            .collect();
        let check = |v: &[ViewRange]| validate_native_views(v, &bank, 2, 2, offset, true);
        check(&ranges).unwrap();
        for i in 0..5 {
            let mut bad = ranges.clone();
            match i {
                0 => bad[0].bytes -= 256,
                1 => bad[0].extent = Some(bank[1]),
                2 => bad[2].offset = 0,
                3 => bad[0].bytes_per_row = Some(513 * 16),
                _ => bad[3].extent = None,
            };
            assert!(check(&bad).is_err());
        }
    }
}
