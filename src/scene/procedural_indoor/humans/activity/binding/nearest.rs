//! Transfer weights from the fitted bare and clothed surface. Preserve the
//! original cell traversal and first minimum, including at garment seams.
use super::*;

fn key(p: Vec3) -> IVec3 {
    (p * 40000.).round().as_ivec3()
}
fn cell(p: Vec3) -> IVec3 {
    (p * 25.).floor().as_ivec3()
}
struct Bucket {
    points: Vec<(Vec3, usize)>,
    bounds: Bounds,
}
pub(super) struct Vertices<'a> {
    posed: &'a [Vec3],
    exact: HashMap<IVec3, usize>,
    cells: HashMap<IVec3, usize>,
    buckets: Vec<Bucket>,
    neighbors: HashMap<IVec3, Vec<usize>>,
}
impl<'a> Vertices<'a> {
    pub(super) fn new(posed: &'a [Vec3], clothed: &[Vec3]) -> Self {
        let mut this = Self {
            posed,
            exact: HashMap::with_capacity(posed.len() * 2),
            cells: HashMap::new(),
            buckets: Vec::new(),
            neighbors: HashMap::new(),
        };
        for (i, (&p, &q)) in posed.iter().zip(clothed).enumerate() {
            this.insert(p, i);
            if p != q {
                this.insert(q, i);
            }
        }
        this
    }
    fn insert(&mut self, p: Vec3, i: usize) {
        self.exact.insert(key(p), i);
        let index = *self.cells.entry(cell(p)).or_insert_with(|| {
            self.buckets.push(Bucket {
                points: Vec::new(),
                bounds: (p, p),
            });
            self.buckets.len() - 1
        });
        let bucket = &mut self.buckets[index];
        bucket.points.push((p, i));
        bucket.bounds.0 = bucket.bounds.0.min(p);
        bucket.bounds.1 = bucket.bounds.1.max(p);
    }
    pub(super) fn index(&mut self, p: Vec3) -> usize {
        *self.exact.entry(key(p)).or_insert_with(|| {
            let center = cell(p);
            let neighbors = self.neighbors.entry(center).or_insert_with(|| {
                let mut ids = Vec::new();
                for x in -1..=1 {
                    for y in -1..=1 {
                        for z in -1..=1 {
                            if let Some(&i) = self.cells.get(&(center + IVec3::new(x, y, z))) {
                                ids.push(i);
                            }
                        }
                    }
                }
                ids
            });
            let mut best = (f32::INFINITY, 0);
            for &id in neighbors.iter() {
                let b = &self.buckets[id];
                let nearest = p.clamp(b.bounds.0, b.bounds.1);
                if p.distance_squared(nearest) > best.0 {
                    continue;
                }
                for &(q, i) in &b.points {
                    let d = p.distance_squared(q);
                    if d < best.0 {
                        best = (d, i);
                    }
                }
            }
            if !best.0.is_finite() {
                // Isolated details outside the grid neighborhood use the bare surface.
                for (i, &q) in self.posed.iter().enumerate() {
                    let d = p.distance_squared(q);
                    if d < best.0 {
                        best = (d, i);
                    }
                }
            }
            best.1
        })
    }
}
#[cfg(test)]
pub(super) mod tests;
