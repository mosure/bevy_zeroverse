//! Bounded-memory count of spatial signatures, excluding seed/colour identity.
use super::layout::{IndoorManifest, ObjectKind};

const REGISTER_BITS: u32 = 12;
const REGISTERS: usize = 1 << REGISTER_BITS;
const EXACT_LIMIT: usize = REGISTERS / size_of::<u64>();

// Keep whole fingerprints while they fit in the same space as the register
// table. Distinct single-object layouts can hit the same low 12 bits even
// in tiny catalogs. No estimator can recover those lost distinctions.
pub enum OccupancySketch {
    Exact(Vec<u64>),
    Dense(Box<[u8; REGISTERS]>),
}

impl Default for OccupancySketch {
    fn default() -> Self {
        Self::Exact(Vec::new())
    }
}

impl OccupancySketch {
    pub fn insert(&mut self, scene: &IndoorManifest) {
        let mut grid = [[0u64; ObjectKind::ALL.len().div_ceil(64)]; 144];
        for object in scene.objects.iter().filter(|o| !o.neighbor) {
            let x =
                ((object.position.x / scene.room_size.x + 0.5) * 12.0).clamp(0.0, 11.0) as usize;
            let z =
                ((object.position.z / scene.room_size.z + 0.5) * 12.0).clamp(0.0, 11.0) as usize;
            let kind = object.kind as usize;
            grid[z * 12 + x][kind / 64] |= 1u64 << (kind % 64);
        }
        let mut hash = 0xcbf29ce484222325u64;
        let mut bytes = |data: &[u8]| {
            for b in data {
                hash = (hash ^ *b as u64).wrapping_mul(0x100000001b3);
            }
        };
        for cell in grid {
            for word in cell {
                bytes(&word.to_le_bytes());
            }
        }
        if let Some(program) = &scene.program {
            for p in &program.partitions {
                bytes(&(p.axis as u32).to_le_bytes());
                for value in [p.coordinate, p.start, p.end, p.door_center, p.door_width] {
                    bytes(&((value * 10.0).round() as i32).to_le_bytes());
                }
            }
        }
        // Avalanche before splitting register/rank bits; FNV alone has biased
        // low bits for sparse structured occupancy arrays.
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xff51afd7ed558ccd);
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xc4ceb9fe1a85ec53);
        hash ^= hash >> 33;
        self.insert_hash(hash);
    }

    fn insert_hash(&mut self, hash: u64) {
        match self {
            Self::Exact(keys) => {
                let Err(index) = keys.binary_search(&hash) else {
                    return;
                };
                if keys.len() < EXACT_LIMIT {
                    keys.insert(index, hash);
                    return;
                }
                let mut registers = Box::new([0; REGISTERS]);
                for &key in keys.iter() {
                    Self::record(&mut registers, key);
                }
                Self::record(&mut registers, hash);
                *self = Self::Dense(registers);
            }
            Self::Dense(registers) => Self::record(registers, hash),
        }
    }

    fn record(registers: &mut [u8; REGISTERS], hash: u64) {
        let index = hash as usize & (REGISTERS - 1);
        let rank = ((hash >> REGISTER_BITS).leading_zeros() - REGISTER_BITS + 1) as u8;
        registers[index] = registers[index].max(rank);
    }

    pub fn estimate(&self) -> f64 {
        let registers = match self {
            Self::Exact(keys) => return keys.len() as f64,
            Self::Dense(registers) => registers,
        };
        let m = REGISTERS as f64;
        let zeros = registers.iter().filter(|&&x| x == 0).count();
        let raw = 0.7213 / (1.0 + 1.079 / m) * m * m
            / registers
                .iter()
                .map(|&r| 2f64.powi(-(r as i32)))
                .sum::<f64>();
        let estimate = if raw < 2.5 * m && zeros > 0 {
            m * (m / zeros as f64).ln()
        } else {
            raw
        };
        // The exact set already proved this many layouts distinct. Hash
        // collisions in the smaller register index cannot undo that proof.
        estimate.max((EXACT_LIMIT + 1) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occupancy_sketch_distinguishes_the_entire_catalog_without_aliasing() {
        let mut scene = IndoorManifest::generate_with_humans(
            13,
            super::super::layout::IndoorLayout::Mixed,
            0.35,
            0,
            0.,
        )
        .unwrap();
        scene.objects.truncate(1);
        let mut sketch = OccupancySketch::default();
        for kind in ObjectKind::ALL {
            scene.objects[0].kind = kind;
            sketch.insert(&scene);
        }
        let n = sketch.estimate();
        assert_eq!(n, ObjectKind::ALL.len() as f64);
        sketch.insert(&scene);
        assert_eq!(n, sketch.estimate());
    }

    #[test]
    fn repeated_fingerprints_do_not_promote_and_promotion_replays_every_hash() {
        let mut sketch = OccupancySketch::default();
        let mut reference = OccupancySketch::Dense(Box::new([0; REGISTERS]));
        // Three keys per register in different rank orders.
        let key = |i: usize| ((i / 3) as u64) | (1u64 << [63, 45, 55][i % 3]);
        for i in (0..EXACT_LIMIT).rev() {
            sketch.insert_hash(key(i));
            reference.insert_hash(key(i));
        }
        sketch.insert_hash(key(0));
        assert_eq!(sketch.estimate(), EXACT_LIMIT as f64);
        assert!(matches!(sketch, OccupancySketch::Exact(_)));
        for i in EXACT_LIMIT..=EXACT_LIMIT + 8 {
            sketch.insert_hash(key(i));
            reference.insert_hash(key(i));
            assert!(sketch.estimate() > EXACT_LIMIT as f64);
        }
        assert_eq!(sketch.estimate(), reference.estimate());
        let (OccupancySketch::Dense(a), OccupancySketch::Dense(b)) = (sketch, reference) else {
            panic!("expected a bounded register table");
        };
        assert_eq!(a, b);
    }
}
