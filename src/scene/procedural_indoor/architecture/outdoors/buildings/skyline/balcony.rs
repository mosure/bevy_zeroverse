//! Small projecting balconies for an occupied stack of apartments.
//! Keep every guard inside the lot, including at the end of the slab.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Balcony {
    pub bay: usize,
    pub opening: f32,
    center: f32,
    width: f32,
    depth: f32,
    height: f32,
    solid: bool,
}

impl Balcony {
    pub fn fit(
        r: &mut impl Rng,
        columns: usize,
        half: f32,
        paving: f32,
        tangent: f32,
    ) -> Option<Self> {
        let cell = 2. * half / columns as f32;
        let bay = r.random_range(0..columns);
        let u = cell * (bay as f32 + 0.5) - half;
        let depth = r.random_range(0.83_f32..1.41).min(paving - 0.10);
        let bound = half - tangent * depth - 0.08;
        let width = (cell * r.random_range(1.05..1.84))
            .clamp(1.82, 4.76)
            .min(2. * bound);
        if depth < 0.74 || width < 1.62 {
            return None;
        }
        let center = u.clamp(-bound + 0.5 * width, bound - 0.5 * width);
        // A whole French door, including the latch side, opens onto the deck.
        let opening = (cell * 0.76).min(1.81);
        if (center - u).abs() + 0.5 * opening + 0.12 > width * 0.5 {
            return None;
        }
        Some(Self {
            bay,
            opening,
            center,
            width,
            depth,
            height: r.random_range(0.98..1.15),
            solid: r.random_bool(0.49),
        })
    }

    pub fn build(self, a: &mut Assembly, face: &Face, level: f32, wall: &str, trim: &str) {
        let Self {
            center,
            width,
            depth,
            height,
            solid,
            ..
        } = self;
        let slab = a.part(Surface::Concrete, wall);
        face.block(
            slab,
            Vec3::new(center, level - 0.072, -depth * 0.5 + 0.01),
            Vec3::new(width, 0.144, depth + 0.02),
        );
        let metal = a.part(Surface::Metal, trim);
        // The side panels stop underneath the continuous front rail.
        let field = if solid { 0.077 } else { 0.043 };
        let half = width * 0.5 - 0.084;
        let z = -depth + 0.088;
        for side in [-1., 1.] {
            face.block(
                metal,
                Vec3::new(center + side * half, level + height * 0.5, z * 0.5 + 0.001),
                Vec3::new(0.054, height + 0.016, -z + 0.051),
            );
        }
        face.block(
            metal,
            Vec3::new(center, level + height, z),
            Vec3::new(width - 0.094, 0.058, 0.085),
        );
        if solid {
            face.block(
                metal,
                Vec3::new(center, level + height * 0.5 - 0.017, z),
                Vec3::new(width - 0.119, height + 0.008, field),
            );
        } else {
            // Opaque spandrel above a recessed toe gap on slender supports.
            let n = (width * 0.95).ceil() as usize;
            for j in 1..n {
                let u = 2. * half * (j as f32 / n as f32 - 0.5);
                face.block(
                    metal,
                    Vec3::new(center + u, level + height * 0.5, z + 0.008),
                    Vec3::new(0.042, height + 0.016, 0.056),
                );
            }
            face.block(
                metal,
                Vec3::new(center, level + height * 0.48, z - 0.039),
                Vec3::new(width - 0.12, height * 0.80, field),
            );
        }
    }
}

#[test]
fn guards_clear_the_entire_door_and_stay_on_their_side_of_the_party_wall() {
    let mut counts = [0; 3];
    for seed in 0..256 {
        let mut r = stream(seed, u64::from_le_bytes(*b"Balconys"));
        let half = r.random_range(1.24_f32..6.4);
        let tangent = r.random_range(0.092..0.28);
        let columns = (2. * half / r.random_range(1.68..3.18))
            .round()
            .clamp(1., 6.) as usize;
        let paving = r.random_range(0.52..2.7);
        let Some(b) = Balcony::fit(&mut r, columns, half, paving, tangent) else {
            counts[0] += 1;
            continue;
        };
        counts[1 + usize::from(b.solid)] += 1;
        assert!(b.bay < columns);
        let cell = 2. * half / columns as f32;
        let u = (b.bay as f32 + 0.5) * cell - half;
        assert!((u - b.center).abs() + b.opening * 0.5 + 0.111 < b.width * 0.5);
        let face = Face {
            origin: Vec3::ZERO,
            axis: Vec3::X,
            normal: Vec3::Z,
            stitched: true,
        };
        let mut a = Assembly::default();
        b.build(&mut a, &face, 3., "other_structure", "other_structure");
        let mut slab = false;
        for ((material, _), g) in &a.parts {
            for [x, y, z] in g.positions.iter().copied() {
                assert!(x.abs() + z * tangent < half && z < paving);
                if *material == Surface::Concrete && y == 3. {
                    slab = true;
                }
            }
        }
        assert!(slab);
    }
    assert!(counts.into_iter().all(|n| n > 25), "{counts:?}");
}
