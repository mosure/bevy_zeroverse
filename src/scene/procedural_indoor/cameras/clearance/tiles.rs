//! Small horizontal neighborhoods for short lens sweeps. Keep exact bounds in
//! insertion order. A query can always fall back to the original full slice.
use super::*;

const TILE: f32 = 2.;
const MARGIN: f32 = 1.25;
const MAX_SIDE: i32 = 64;

pub(super) struct Tiles {
    size: IVec2,
    buckets: Vec<Vec<Bounds>>,
}

fn cell(p: Vec2) -> IVec2 {
    (p / TILE).floor().as_ivec2()
}

impl Tiles {
    pub(super) fn build(room: Vec3, bounds: &[Bounds]) -> Option<Self> {
        let span = (room.xz() / (2. * TILE)).ceil().as_ivec2();
        if span.min_element() <= 0 || span.max_element() > MAX_SIDE / 2 {
            return None;
        }
        let size = span * 2;
        let mut grid = Self {
            size,
            buckets: vec![Vec::new(); (size.x * size.y) as usize],
        };
        let mut remaining = bounds.len().saturating_mul(16);
        for &(lo, hi) in bounds {
            if !lo.is_finite() || !hi.is_finite() || !lo.cmple(hi).all() {
                return None;
            }
            // Include the boundary on both sides of a tile seam. Clamp before
            // adding the index offset, including for exterior architecture.
            let first = cell(lo.xz() - MARGIN).max(-span);
            let last = cell(hi.xz() + MARGIN).min(span - IVec2::ONE);
            for z in first.y..=last.y {
                for x in first.x..=last.x {
                    remaining = remaining.checked_sub(1)?;
                    let i = grid.index(IVec2::new(x, z));
                    grid.buckets[i].push((lo, hi));
                }
            }
        }
        Some(grid)
    }

    fn index(&self, cell: IVec2) -> usize {
        let p = cell + self.size / 2;
        (p.x + p.y * self.size.x) as usize
    }

    pub(super) fn near(&self, a: Vec3, b: Vec3, pad: f32) -> Option<&[Bounds]> {
        let (a, b) = (a.xz(), b.xz());
        let tile = cell((a + b) * 0.5);
        let span = self.size / 2;
        if !tile.cmpge(-span).all() || !tile.cmplt(span).all() {
            return None;
        }
        // Guard the entire padded segment, not just its midpoint. The margin
        // left unused here covers rounding at either end of a cell.
        let room = MARGIN - pad - 0.001;
        let origin = tile.as_vec2() * TILE;
        if a.min(b).cmpge(origin - room).all() && a.max(b).cmple(origin + TILE + room).all() {
            Some(&self.buckets[self.index(tile)])
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_sweeps_at_tile_boundaries_preserve_every_intersection_in_order() {
        let boxes: Vec<Bounds> = (-7..=7)
            .flat_map(|x| {
                (-7..=7).map(move |z| {
                    let p = Vec3::new(x as f32, 1., z as f32);
                    (p - Vec3::new(0.75, 0.5, 0.), p + Vec3::new(0., 0.5, 0.75))
                })
            })
            .collect();
        let grid = Tiles::build(Vec3::new(11., 3., 11.), &boxes).unwrap();
        for seam in [-4f32, -2., 0., 2., 4.] {
            for x in [seam.next_down(), seam, seam.next_up()] {
                for z in [-4., -1.75, 0., 2., 4.25] {
                    // Keep each half chord and its padded radius within the seam guard.
                    let reach = MARGIN - CAMERA_CLEARANCE - 0.002;
                    for step in [
                        Vec3::ZERO,
                        Vec3::X * reach,
                        Vec3::Z * reach,
                        Vec3::new(-0.5, 0.25, -0.75),
                    ] {
                        let center = Vec3::new(x, 1., z);
                        let (a, b) = (center - step, center + step);
                        for pad in [0., CAMERA_CLEARANCE, 0.24] {
                            let local = grid.near(a, b, pad).unwrap();
                            assert!(local.len() < boxes.len());
                            let hits = |bounds: &[Bounds]| {
                                bounds
                                    .iter()
                                    .copied()
                                    .filter(|&(lo, hi)| segment_hits_box(a, b, lo - pad, hi + pad))
                                    .collect::<Vec<_>>()
                            };
                            assert_eq!(hits(local), hits(&boxes));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_rooms_or_queries_use_the_full_list() {
        let room = Vec3::new(12., 3., 12.);
        let boxes = vec![(-Vec3::ONE, Vec3::ONE); 32];
        let cache = OnceLock::new();
        for (a, b, pad) in [
            (-Vec3::X * 5., Vec3::X * 5., 0.),
            // Only the added lens radius pushes this across the seam guard.
            (-Vec3::X, Vec3::X, CAMERA_CLEARANCE),
            (Vec3::Z * 7., Vec3::Z * 7., 0.),
            (Vec3::ZERO, Vec3::ZERO, 2.),
            (Vec3::NAN, Vec3::ZERO, 0.),
        ] {
            assert!(std::ptr::eq(
                nearby(&cache, &boxes, room, a, b, pad),
                &boxes[..]
            ));
        }
        assert!(Tiles::build(Vec3::splat(1000.), &boxes).is_none());
        assert!(Tiles::build(room, &[(Vec3::NAN, Vec3::ONE)]).is_none());
        assert!(Tiles::build(room, &[(-room, room)]).is_none());
    }
}
