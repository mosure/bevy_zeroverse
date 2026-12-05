use super::*;

#[derive(Clone, Copy)]
pub(super) struct LegacyPlacement {
    pub(super) base: Vec3,
    pub(super) yaw: f32,
}

/// Each run fronts one product. A depleted lane can be empty or set back.
/// The maximum rotated footprint determines both lane pitch and depth spacing.
pub(super) fn place(
    o: &IndoorObject,
    case: RefrigeratedCase,
    sizes: [Vec3; 4],
    mut put: impl FnMut(usize, usize, LegacyPlacement),
) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"ColdLoad"));
    let offset = r.random_range(0..4);
    for level in 0..case.levels {
        let shelf = case.shelf(o.size, level);
        let half = shelf.half_width - 0.012;
        let pitch = half * 2. / case.facings as f32;
        let split = r.random_range(1..case.facings);
        for (group, slots) in [(0, 0..split), (1, split..case.facings)] {
            let sku = (offset + level * 2 + group) % 4;
            let size = sizes[sku];
            // abs(sin(yaw)) <= 0.14, cos(yaw) <= 1.
            let width = size.x + 0.14 * size.z;
            let depth = size.z + 0.14 * size.x;
            let step = (width + r.random_range(0.007..0.030)).min(pitch);
            let count = slots.len();
            let spare = pitch * count as f32 - step * (count - 1) as f32 - width;
            let x0 = -half
                + pitch * slots.start as f32
                + spare.max(0.) * r.random_range(0.08..0.92)
                + width * 0.5;
            let front = shelf.front - depth * 0.5 - r.random_range(0.013..0.060);
            let anchor = r.random_range(0..count);
            let gap = r.random_range(0.008..0.026);
            for lane in 0..count {
                if lane != anchor && !r.random_bool(f64::from(case.stock)) {
                    continue;
                }
                let x = x0 + step * lane as f32;
                let mut z = front - r.random_range(0.0..0.023);
                let copies = r.random_range(1..=3);
                for _ in 0..copies {
                    if z - depth * 0.5 < shelf.back + 0.008 {
                        break;
                    }
                    put(
                        sku,
                        level,
                        LegacyPlacement {
                            base: Vec3::new(x, shelf.top, z),
                            yaw: r.random_range(-0.14..0.14),
                        },
                    );
                    z -= depth + gap;
                }
            }
        }
    }
}
