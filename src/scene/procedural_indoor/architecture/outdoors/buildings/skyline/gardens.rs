//! Opening a stretch of skyline cannot expose the cut edge of the world.
//! Keep a planted retaining wall at grade, or a planted roof on a shorter
//! wing across the street. The normal plot joins close both ends.
use super::*;
use streets::windbreak::canopy;

mod border;

/// Pick one or two contiguous stretches of lots, including across north.
/// A whole street can remain built up. Individual lot draws would leave
/// almost every street dotted with the same scattered trees.
pub(super) fn plots(seed: u64, count: usize, building_fraction: f32) -> u32 {
    debug_assert!((14..=24).contains(&count));
    let mut r = stream(seed, u64::from_le_bytes(*b"EdgePark"));
    let share = (r.random_range(0.0_f32..0.92) - 0.52 * building_fraction).clamp(0., 0.65);
    let n = (share * count as f32).round() as usize;
    if n == 0 {
        return 0;
    }
    let start = r.random_range(0..count);
    let (split, gap) = if n >= 4 && r.random_bool(0.52) {
        (r.random_range(2..=n - 2), r.random_range(2..=count - n - 2))
    } else {
        (n, 0)
    };
    let mut mask = 0;
    for i in 0..n {
        let offset = if i < split { i } else { i + gap };
        mask |= 1 << ((start + offset) % count);
    }
    mask
}

impl Plot {
    pub(super) fn terrace(&mut self, site: Elevation, outer: f32, curb: f32) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"ParkSide"));
        // Leave enough pavement for the shop and balcony rules on the lower floors.
        self.radius = (outer - r.random_range(1.52..2.42)).max(curb + 0.85);
        self.levels = usize::from(site.storeys);
        if self.levels > 0 {
            self.pitch =
                ((site.rise + r.random_range(-0.26..0.35)) / self.levels as f32).clamp(2.72, 3.92);
        }
        self.top = site.rise + r.random_range(0.84..1.18);
    }

    fn border(&self, a: &mut Assembly, face: &Face, half: f32, depth: f32) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"GreenLip"));
        if r.random_bool(0.78) {
            let h = r.random_range(0.064..0.145);
            let cap = finish(Surface::Concrete, "other_structure", self.seed);
            face.block(
                a.part(Surface::Concrete, &cap),
                Vec3::new(0., self.top + h * 0.5 - 0.012, 0.052),
                Vec3::new(2. * half - 0.08, h, 0.203),
            );
        }
        let soil = Face {
            origin: face.origin + Vec3::Y * self.top,
            ..*face
        };
        border::build(a, &soil, half, depth, &mut r);
    }

    pub(super) fn plant(
        &self,
        a: &mut Assembly,
        face: &Face,
        half: f32,
        depth: f32,
        headroom: f32,
    ) {
        self.border(a, face, half, depth);
        let mut r = stream(self.seed, u64::from_le_bytes(*b"RoofBeds"));
        let count = (2. * half / r.random_range(3.8..7.4)).round().clamp(1., 3.) as usize;
        let cell = 2. * half / count as f32;
        let habit = [
            Habit::Spreading,
            Habit::Vase,
            Habit::FlatTopped,
            Habit::Conifer,
        ][r.random_range(0..4)];
        for i in 0..count {
            // Fit the entire crown inside the inscribed rectangle. A
            // neighbouring building may be much taller and project forward.
            let limit = depth.min(cell) * r.random_range(0.39..0.49);
            let h = (limit / habit.radius_ratio(&mut r)).min(headroom - 0.12);
            let spread = limit.min(0.55 * h);
            let x = -half
                + cell * (i as f32 + 0.5)
                + r.random_range(-0.90..0.90) * (cell * 0.5 - spread);
            let z = depth * 0.5 + r.random_range(0.13..0.91) * (depth * 0.5 - spread);
            let root = face.point(Vec2::new(x, self.top - 0.006), z);
            let mut tree = stream(self.seed, u64::from_le_bytes(*b"RoofLeaf") + i as u64);
            canopy::build(a, root, habit, spread, h, &mut tree);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::architecture::outdoors::qualification;

    fn roof_garden(seed: u64) -> Plot {
        Plot {
            start: Vec3::NEG_Z,
            radius: 18.,
            pitch: 3.2,
            levels: 1,
            top: 4.,
            wall: Surface::Concrete,
            body: String::new(),
            seed,
            garden: true,
        }
    }

    #[test]
    fn indented_crowns_and_steep_shoots_keep_outward_normals() {
        let face = Face {
            origin: Vec3::new(16., 3., -17.),
            axis: Vec3::X,
            normal: Vec3::Z,
            stitched: true,
        };
        // Both cap orientations, and two valleys where the smooth profile
        // used to lean into the surface. Exercise the installed bed stream.
        for (seed, half, depth) in [
            (51, 2.497_381_7, 2.200_505_3),
            (344, 7.550_588, 1.368_309_4),
            (6530, 3.076_187_6, 1.638_787_9),
            (47639, 1.555_723, 1.899_334_9),
        ] {
            let mut a = Assembly::default();
            let plot = roof_garden(seed);
            plot.border(&mut a, &face, half, depth);
            let mut caps = [0; 2];
            for ((surface, _), g) in &a.parts {
                if !matches!(surface, Surface::Leaf | Surface::LeafLight) {
                    continue;
                }
                for &tri in g.indices.as_chunks::<3>().0 {
                    let [p, q, r] = tri.map(|i| Vec3::from(g.positions[i as usize]) - face.origin);
                    let cross = (q - p).cross(r - p);
                    for i in tri {
                        assert!(cross.dot(Vec3::from(g.normals[i as usize])) > 0., "{seed}");
                    }
                    if p.x == q.x && p.x == r.x {
                        assert!(cross.x * p.x > 0., "inward end of bed {seed}");
                        caps[usize::from(p.x > 0.)] += 1;
                    }
                }
            }
            assert_eq!(caps, [6, 6]);
        }
    }

    #[test]
    fn shrub_masses_are_rooted_and_clear_the_coping_and_next_lot() {
        let face = Face {
            origin: Vec3::ZERO,
            axis: Vec3::X,
            normal: Vec3::Z,
            stitched: true,
        };
        let mut low = 0;
        let mut tall = 0;
        for seed in 0..96 {
            let plot = roof_garden(seed);
            let half = [1.48, 3.72, 6.17][seed as usize % 3];
            let depth = [1.14, 1.81, 2.39][seed as usize / 3 % 3];
            let mut a = Assembly::default();
            plot.border(&mut a, &face, half, depth);
            assert!(qualification::check(&a) <= 620);
            let mut bottom = f32::INFINITY;
            let mut top = f32::NEG_INFINITY;
            for ((surface, _), g) in &a.parts {
                if *surface == Surface::Concrete {
                    continue;
                }
                for &[x, y, z] in &g.positions {
                    assert!(
                        x.abs() <= half && (-depth..-0.154).contains(&z),
                        "lot {seed} at {x}, {z}"
                    );
                    bottom = bottom.min(y - plot.top);
                    top = top.max(y - plot.top);
                }
            }
            assert!((-0.015..0.).contains(&bottom));
            assert!((0.1..1.66).contains(&top));
            low += usize::from(top < 0.65);
            tall += usize::from(top > 1.0);
        }
        assert!(low > 4 && tall > 4, "{low} low and {tall} tall borders");
    }

    #[test]
    fn planted_lots_form_openings_without_an_angular_preference() {
        for count in 14..=24 {
            let mut sites = [0; 3];
            let mut hits = vec![0; count];
            let mut dense = 0;
            for seed in 0..512 {
                let green = plots(seed, count, 0.30);
                assert_eq!(green >> count, 0);
                assert!(green.count_ones() as usize <= (count as f32 * 0.65).round() as usize);
                let mut patches = 0;
                for (i, hits) in hits.iter_mut().enumerate() {
                    if green & (1 << i) != 0 {
                        *hits += 1;
                        patches += usize::from(green & (1 << ((i + 1) % count)) == 0);
                    }
                }
                sites[patches] += 1;
                dense += plots(seed, count, 0.85).count_ones() as usize;
            }
            assert!(sites.into_iter().all(|n| n > 40), "{sites:?}");
            assert!(hits.iter().all(|&h| (90..230).contains(&h)), "{hits:?}");
            assert!(dense > 0 && dense * 2 < hits.iter().sum::<usize>());
        }
    }
}
