//! Compact split keys for the lazy collision tree. Selection visits large
//! ranges repeatedly. Keep the world-space vertices stationary and only fetch
//! them for candidates that survive both bounds checks.
use super::{overlaps, Bounds, Vec3, Vec3A, EMPTY_BOUNDS};
use std::ops::Range;

struct Key {
    bounds: Bounds,
    centroid_sum: Vec3,
    face: u32,
}

pub(super) struct Face {
    pub p: [Vec3; 3],
    pub part: u32,
}

pub(super) struct Triangles {
    keys: Vec<Key>,
    faces: Vec<Face>,
}

impl Triangles {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            keys: Vec::with_capacity(count),
            faces: Vec::with_capacity(count),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        assert_eq!(self.keys.capacity(), self.faces.capacity());
        self.keys.capacity()
    }

    pub fn push(&mut self, p: [Vec3; 3], part: usize) {
        let face = u32::try_from(self.faces.len()).expect("collision face index exceeds u32");
        let part = u32::try_from(part).expect("collision part index exceeds u32");
        self.faces.push(Face { p, part });
        self.keys.push(Key {
            bounds: (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2])),
            centroid_sum: p[0] + p[1] + p[2],
            face,
        });
    }

    pub fn bounds(&self, range: Range<usize>) -> Bounds {
        // Only widen the accumulators. Padding every stored key would add
        // traffic to both the partition and the subsequent leaf scans.
        let mut lo = Vec3A::from(EMPTY_BOUNDS.0);
        let mut hi = Vec3A::from(EMPTY_BOUNDS.1);
        for key in &self.keys[range] {
            lo = lo.min(key.bounds.0.into());
            hi = hi.max(key.bounds.1.into());
        }
        (lo.into(), hi.into())
    }

    pub fn partition<const AXIS: usize>(&mut self, range: Range<usize>) -> usize {
        let mid = range.len() / 2;
        let start = range.start;
        self.keys[range].select_nth_unstable_by(mid, |a, b| {
            a.centroid_sum[AXIS].total_cmp(&b.centroid_sum[AXIS])
        });
        start + mid
    }

    pub fn candidates(
        &self,
        range: Range<usize>,
        query: Bounds,
    ) -> impl Iterator<Item = (&Face, Bounds)> {
        self.keys[range]
            .iter()
            .filter(move |key| overlaps(query, key.bounds))
            .map(|key| (&self.faces[key.face as usize], key.bounds))
    }

    #[cfg(test)]
    pub fn inspect(&self) -> impl Iterator<Item = (&Face, Bounds, Vec3)> {
        assert_eq!(self.keys.len(), self.faces.len());
        self.keys
            .iter()
            .map(|key| (&self.faces[key.face as usize], key.bounds, key.centroid_sum))
    }
}
