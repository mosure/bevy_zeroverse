//! Close-range garden surfaces are often within a metre of a camera.
//! Fit one repeating metric sheet for the actual inset. Adjacent tiles
//! share the same origin, including along paths cut through soft ground.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::{
    ground::GardenField, OPEN_EDGE_VERSION,
};

const SIDE: usize = 128;

pub(super) fn surface(scene: &IndoorManifest) -> Option<Cover> {
    if scene.generator_version < OPEN_EDGE_VERSION {
        return None;
    }
    let roof = scene.envelope.as_ref()?.courtyard.as_ref()?;
    Some(GardenField::sample(scene, roof)?.cover)
}

#[derive(Clone, Copy)]
struct Pavers {
    count: Vec2,
    pitch: Vec2,
    joint: f32,
    stagger: f32,
    relief: f32,
    seed: u64,
}

impl Pavers {
    fn sample(seed: u64, brick: bool) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"CourtPav"));
        let (length, depth, cols, rows) = if brick {
            let length = r.random_range(0.17..0.29);
            (
                length,
                length * r.random_range(0.43..0.61),
                r.random_range(3..=5),
                r.random_range(3..=5) * 2,
            )
        } else {
            let length = r.random_range(0.32..0.76);
            (
                length,
                length * r.random_range(0.54..1.09),
                r.random_range(2..=4),
                r.random_range(1..=2) * 2,
            )
        };
        Self {
            count: Vec2::new(cols as f32, rows as f32),
            pitch: Vec2::new(length, depth),
            joint: r.random_range(0.004..0.014),
            stagger: if r.random_bool(if brick { 0.91 } else { 0.49 }) {
                r.random_range(0.38..0.62)
            } else {
                0.
            },
            relief: r.random_range(0.0015..0.0048),
            seed,
        }
    }
    fn period(self) -> Vec2 {
        self.count * self.pitch
    }
    fn at(self, uv: Vec2) -> (Vec3, f32, f32) {
        let mut site = uv * self.count;
        if (site.y.floor() as i32) & 1 != 0 {
            site.x += self.stagger;
        }
        let cell = site.floor();
        let tile = hash(
            cell.x.rem_euclid(self.count.x) as u32,
            cell.y.rem_euclid(self.count.y) as u32,
            self.seed,
        );
        let dist = (0.5 - (site - cell - 0.5).abs()) * self.pitch;
        let filter = self.period() * (0.64 / SIDE as f32);
        let grout = field::band(dist.x, self.joint * 0.5, filter.x).max(field::band(
            dist.y,
            self.joint * 0.5,
            filter.y,
        ));
        let pores = periodic_noise(uv.x, uv.y, 39, 41, self.seed ^ 119);
        let mineral = periodic_noise(uv.x, uv.y, 7, 5, self.seed ^ 251);
        let base = Vec3::new(0.98, 0.96, 0.91).lerp(Vec3::new(0.89, 0.94, 0.99), tile);
        let value = base * (0.66 + tile * 0.20 + 0.08 * mineral + 0.06 * pores);
        let color = value.lerp(Vec3::splat(0.44 + pores * 0.17), grout);
        (
            color,
            0.00065 * (pores + tile) - grout * self.relief,
            0.63 + 0.16 * pores + 0.12 * grout,
        )
    }
}

fn turf(uv: Vec2, seed: u64, straw: f32) -> (Vec3, f32, f32) {
    let patch = periodic_noise(uv.x, uv.y, 4, 3, seed);
    let tuft = periodic_noise(uv.x + patch * 0.075, uv.y, 15, 19, seed ^ 0x52);
    let tilt = uv.x + 0.047 * tuft;
    let blades = periodic_noise(tilt, uv.y + patch * 0.044, 87, 43, seed ^ 0x88);
    let tips = periodic_noise(uv.x, uv.y, 119, 113, seed ^ 0x91);
    let dry = field::smooth(straw + 0.92 * patch + 0.39 * tuft + 0.1 * tips - 0.47);
    let color = Vec3::new(0.61, 0.82, 0.69).lerp(Vec3::new(1., 0.85, 0.75), dry);
    let cut = 0.55 * blades + 0.26 * tips + 0.19 * tuft;
    (
        color * (0.53 + 0.46 * cut),
        0.014 * cut + 0.008 * tuft,
        0.77 + 0.19 * tips,
    )
}

pub(super) fn material(
    cover: Cover,
    images: &mut impl AssetStore<Image>,
    seed: u64,
) -> StandardMaterial {
    match cover {
        Cover::PaleStone | Cover::Brick => {
            let paving = Pavers::sample(seed, cover == Cover::Brick);
            sheet::sheet_material::<SIDE>(images, paving.period(), 0., 1., |uv| paving.at(uv))
        }
        Cover::Gravel => {
            let period = cover.period(seed);
            let mut r = stream(seed, u64::from_le_bytes(*b"CourtAgg"));
            let size = r.random_range(0.022..0.052);
            let counts = (period / size)
                .round()
                .as_uvec2()
                .clamp(UVec2::splat(11), UVec2::splat(48));
            let stones = field::PreparedCellular::new(counts.to_array(), seed);
            sheet::sheet_material::<SIDE>(images, period, 0., 1., |uv| {
                let stone = stones.sample_edges(uv.to_array());
                let grit = periodic_noise(uv.x, uv.y, 91, 104, seed ^ 0x36);
                let ridge = field::smooth(stone.edge * 5.);
                let color =
                    Vec3::new(0.66, 0.69, 0.72).lerp(Vec3::new(0.99, 0.95, 0.84), stone.dye);
                (
                    color * (0.56 + 0.29 * ridge + 0.15 * grit),
                    size * (0.15 * ridge + 0.056 * grit),
                    0.72 + 0.19 * grit,
                )
            })
        }
        Cover::Lawn | Cover::DryGrass => {
            let straw = if cover == Cover::DryGrass { 0.28 } else { 0. };
            sheet::sheet_material::<SIDE>(images, cover.period(seed), 0., 1., |uv| {
                turf(uv, seed, straw)
            })
        }
        _ => cover.family().sheet(images, seed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn courtyard_fields_wrap_with_continuous_mortar_and_metric_relief() {
        let mut phase = [0; 2];
        for seed in 0..128 {
            let p = Pavers::sample(seed, seed % 2 == 0);
            phase[usize::from(p.stagger > 0.)] += 1;
            let a = p.at(Vec2::new(0., 0.5) / p.count);
            let b = p.at(Vec2::splat(0.5) / p.count);
            assert!(a.0.length() < b.0.length() && a.1 < b.1);
            for i in 0..17 {
                let pt = Vec2::new((i as f32 + 0.5) / 17., (i as f32 + 0.5) / 23.);
                for next in [pt + Vec2::X, pt + Vec2::Y] {
                    for (left, right) in [
                        (p.at(pt), p.at(next)),
                        (turf(pt, seed, 0.), turf(next, seed, 0.)),
                    ] {
                        assert!(left.0.abs_diff_eq(right.0, 0.0002));
                        assert!(
                            (left.1 - right.1).abs() < 2e-6 && (left.2 - right.2).abs() < 0.0002
                        );
                    }
                }
            }
        }
        assert!(phase.into_iter().all(|n| n > 20));
    }
}
