//! Shelf runs share a print lot and restocking depth. Round containers can
//! turn on their own footprint. Only lidded tubs can support another package.
use super::*;
use rand::seq::index;

struct Run {
    shelf: usize,
    start: usize,
    end: usize,
    required: Option<usize>,
}

fn runs(case: RefrigeratedCase, r: &mut ChaCha8Rng) -> Vec<Run> {
    let max_runs = case.facings.div_ceil(2).clamp(2, 5);
    let mut counts: Vec<_> = (0..case.levels)
        .map(|_| {
            if r.random_bool(0.18) {
                1
            } else {
                r.random_range(2..=max_runs)
            }
        })
        .collect();
    // Even a short two-deck case carries the four advertised products. Reserve
    // one facing for each across the case, independently of aisle side or level.
    let count: usize = counts.iter().sum();
    for _ in count..4 {
        // When the total is below four, each row has a free lane (facings >= 4).
        counts[r.random_range(0..case.levels)] += 1;
    }
    let mut runs = Vec::with_capacity(count.max(4));
    for (shelf, groups) in counts.into_iter().enumerate() {
        let mut cuts = groups - 1;
        let mut start = 0;
        for end in 1..=case.facings {
            if end < case.facings {
                if cuts == 0 || r.random_range(0..case.facings - end) >= cuts {
                    continue;
                }
                cuts -= 1;
            }
            runs.push(Run {
                shelf,
                start,
                end,
                required: None,
            });
            start = end;
        }
    }
    for (sku, i) in index::sample(r, runs.len(), 4).iter().enumerate() {
        runs[i].required = Some(sku);
    }
    runs
}

pub(super) fn place(
    o: &IndoorObject,
    case: RefrigeratedCase,
    products: &[(Sku, Vec3); 4],
    mut put: impl FnMut(ChilledPackage),
) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"ColdRows"));
    let vertical_share = r.random_range(0.12..0.52);
    // Each row is visited left to right. Its untouched slots still contain the
    // preceding row, allowing some brands to span shelves at the same position.
    let mut below = vec![0usize; case.facings];
    for run in runs(case, &mut r) {
        let sku = run.required.unwrap_or_else(|| {
            if run.shelf > 0 && r.random_bool(vertical_share) {
                below[(run.start + run.end - 1) / 2]
            } else {
                r.random_range(0..products.len())
            }
        });
        below[run.start..run.end].fill(sku);
        let anchor = run.required.map(|_| r.random_range(run.start..run.end));
        let (product, size) = products[sku];
        let shelf = case.shelf(o.size, run.shelf);
        let half = shelf.half_width - 0.012;
        let pitch = 2. * half / case.facings as f32;
        let round = product.pack != Pack::Gable;
        let (width, depth, yaw_limit) = if round {
            // Bottle and tub vertices lie on or inside their circumscribed circle.
            let yaw = if r.random_bool(0.26) {
                PI
            } else {
                r.random_range(0.16..0.48)
            };
            (size.x, size.x, yaw)
        } else {
            let swing = ((pitch - size.x - 0.003) / size.z).clamp(0., 0.19);
            (size.x + size.z * swing, size.z + size.x * swing, swing)
        };
        let count = run.end - run.start;
        let step = (width + r.random_range(0.006..0.030)).min(pitch);
        let spare = pitch * count as f32 - step * (count - 1) as f32 - width;
        let start = -half
            + pitch * run.start as f32
            + width * 0.5
            + spare.max(0.) * r.random_range(0.04..0.96);
        let near = shelf.back + depth * 0.5 + 0.008;
        let far = shelf.front - depth * 0.5 - 0.008;
        if far < near || width > pitch {
            continue;
        }
        let sold_down = r.random_bool(0.22);
        let setback = if sold_down {
            r.random_range(0.18..0.69)
        } else {
            r.random_range(0.01..0.16)
        };
        let front = far - (far - near) * setback;
        let gap = r.random_range(0.006..0.026);
        let fill = (case.stock + r.random_range(-0.06..0.19) - if sold_down { 0.18 } else { 0. })
            .clamp(0.18, 0.99);
        let tiers = if product.pack == Pack::Tub && r.random_bool(0.67) {
            ((shelf.clearance - 0.006) / size.y).floor().clamp(1., 3.) as usize
        } else {
            1
        };
        for lane in run.start..run.end {
            if Some(lane) != anchor && !r.random_bool(f64::from(fill)) {
                continue;
            }
            let x = start + step * (lane - run.start) as f32;
            let z = (front - r.random_range(0.0..0.023)).max(near);
            let copies = r.random_range(1..=3);
            for i in 0..copies {
                let z = z - (i / tiers) as f32 * (depth + gap);
                if z < near {
                    break;
                }
                let tier = i % tiers;
                put(ChilledPackage {
                    product: sku,
                    shelf: run.shelf,
                    lane,
                    tier,
                    base_m: Vec3::new(x, shelf.top + tier as f32 * size.y, z),
                    yaw_radians: r.random_range(-yaw_limit..yaw_limit),
                });
            }
        }
    }
}
