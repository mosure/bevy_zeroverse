//! Curved fibre bundles sculpt the connected scalp surface. All sampling and
//! spatial queries use the shaped rest head, including for animated people.
use super::super::{groom::Groom, CoilGroups};
use crate::scene::procedural_indoor::layout::stream;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::TAU;

const MAX_GROUPS: usize = 224;
const _: () = assert!(MAX_GROUPS <= u8::MAX as usize + 1);
const CELL_M: f32 = 0.030;
const MAX_RELIEF_M: f32 = 0.019;

struct Group {
    centre: Vec3,
    along: Vec3,
    across: Vec3,
    normal: Vec3,
    bend: f32,
    height: f32,
}

impl Group {
    // Bend one rounded ridge in its tangent plane. The finite support joins the
    // surrounding mass with zero slope.
    fn height(&self, p: Vec3) -> f32 {
        let d = p - self.centre;
        let x = d.dot(self.along);
        let y = d.dot(self.across) - self.bend * (x * x - 0.20);
        let z = d.dot(self.normal);
        let w = 1. - (x * x + y * y + z * z);
        self.height * w.max(0.).powi(2)
    }
}

pub(in super::super) struct Field {
    groups: Vec<Group>,
    cells: HashMap<IVec3, Vec<u8>>,
    relief_limit_m: f32,
}

fn cell(p: Vec3) -> IVec3 {
    (p / CELL_M).floor().as_ivec3()
}

impl Field {
    pub(in super::super) fn fit(
        groom: &Groom,
        cut: CoilGroups,
        rest: &[Vec3],
        faces: &[i64],
        head: impl Fn(usize) -> bool,
    ) -> Self {
        let mut triangles = Vec::new();
        let mut area = 0.;
        for q in faces.as_chunks::<4>().0 {
            if !q.iter().all(|&i| head(i as usize)) {
                continue;
            }
            let [a, b, c, d] = q.map(|i| rest[i as usize]);
            for tri in [[a, b, c], [a, c, d]] {
                let [a, b, c] = tri;
                let centre = (a + b + c) / 3.;
                let cross = (b - a).cross(c - a);
                // Sample the worn portion of the shaped head. The diced shell
                // applies the final fade at the exact hairline.
                if cross.length_squared() > 1e-16 && groom.hairline_field(centre) >= -0.003 {
                    area += cross.length() * 0.5;
                    triangles.push((area, tri));
                }
            }
        }
        let count = ((area * cut.groups_per_m2).round() as usize).min(MAX_GROUPS);
        let mut field = Self {
            groups: Vec::with_capacity(count),
            cells: HashMap::default(),
            relief_limit_m: (1.5 * cut.turn_radius_m).min(MAX_RELIEF_M),
        };
        let mut rng = stream(groom.seed, u64::from_le_bytes(*b"CurlRoot"));
        let mut index = 0;
        for i in 0..count {
            // Equal area strata over the entire scalp; source vertex density and
            // early saturation of the fixed budget cannot favour the forehead.
            let target = area * (i as f32 + rng.random::<f32>()) / count as f32;
            while index + 1 < triangles.len() && triangles[index].0 <= target {
                index += 1;
            }
            let [a, b, c] = triangles[index].1;
            let t = rng.random::<f32>().sqrt();
            let v = rng.random::<f32>();
            let centre = a + (b - a) * (t * (1. - v)) + (c - a) * (t * v);
            let n = (b - a).cross(c - a).normalize();
            let edge = (b - a).normalize();
            let (s, c) = rng.random_range(0.0..TAU).sin_cos();
            let along = c * edge + s * n.cross(edge);
            let across = n.cross(along);
            let length = (0.008 + cut.turn_radius_m * 0.95) * rng.random_range(0.88..1.36);
            let width = length * rng.random_range(0.43..0.80);
            let depth = 0.7 * length;
            let bend = rng.random_range(-0.95_f32..0.95);
            let height = (0.006 + cut.turn_radius_m * 0.9) * rng.random_range(0.64..1.40);
            let group = Group {
                centre,
                along: along / length,
                across: across / width,
                normal: n / depth,
                bend,
                height,
            };
            // Within support, |x|,|y|,|z| <= 1 before undoing the bend.
            let radius = along.abs() * length
                + across.abs() * (width * (1. + 0.8 * bend.abs()))
                + n.abs() * depth;
            let (lo, hi) = (cell(centre - radius), cell(centre + radius));
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        field
                            .cells
                            .entry(IVec3::new(x, y, z))
                            .or_default()
                            .push(i as u8);
                    }
                }
            }
            field.groups.push(group);
        }
        field
    }

    pub(in super::super) fn height(&self, rest: Vec3) -> f32 {
        let Some(ids) = self.cells.get(&cell(rest)) else {
            return 0.;
        };
        let mut height = 0.;
        for &i in ids {
            height += self.groups[i as usize].height(rest);
        }
        // Overlapping clumps merge into one surface. The smooth bound prevents
        // spikes where several sampled turns meet.
        height * (self.relief_limit_m / (self.relief_limit_m + height))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{
        hair::{HairProgram, HairStyle},
        sample_person, HumanPoseKind,
    };

    #[test]
    fn seeded_curl_field_is_area_sampled_bounded_and_continuous_across_cells() {
        let (lo, hi) = (
            -Vec3::new(0.081, 0.13, 0.096),
            Vec3::new(0.081, 0.13, 0.096),
        );
        // Equal area on either side, but subdivide just the left side.
        let edges = [-0.08, -0.06, -0.04, -0.02, 0., 0.08];
        let rest: Vec<_> = edges
            .into_iter()
            .flat_map(|x| [-0.10, 0.10].map(|z| Vec3::new(x, 0.13, z)))
            .collect();
        let faces: Vec<_> = (0_i64..5)
            .flat_map(|i| [2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
            .collect();
        let mut occupied = [0_usize; 2];
        let mut measured = Vec::new();
        for seed in 0..24 {
            let h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            let mut groom = Groom::new(&h, lo, hi);
            groom.program.fit_style(seed, HairStyle::Afro);
            let cut = groom.program.coil_groups.unwrap();
            let field = Field::fit(&groom, cut, &rest, &faces, |_| true);
            assert_eq!(
                field.groups.len(),
                (0.16 * 0.20 * cut.groups_per_m2).round() as usize
            );
            for group in &field.groups {
                assert!((group.centre.y - 0.13).abs() < 1e-6);
                occupied[usize::from(group.centre.x > 0.)] += 1;
            }
            for i in 0..450 {
                let p = Vec3::new(
                    -0.09 + (i % 25) as f32 * 0.007,
                    0.13,
                    -0.11 + (i / 25) as f32 * 0.013,
                );
                let raw = field.groups.iter().map(|g| g.height(p)).sum::<f32>();
                let limit = (cut.turn_radius_m * 1.5).min(MAX_RELIEF_M);
                let reference = raw * (limit / (limit + raw));
                let height = field.height(p);
                assert!((height - reference).abs() < 1e-7 && (0.0..limit).contains(&height));
                if p.x.abs() < 0.07 && p.z.abs() < 0.09 {
                    measured.push(height);
                }
            }
            // Cross a spatial index boundary, including beside the crest of a group.
            for group in &field.groups {
                let mut p = group.centre;
                p.x = (p.x / CELL_M).round() * CELL_M;
                assert!(
                    (field.height(p - Vec3::X * 1e-6) - field.height(p + Vec3::X * 1e-6)).abs()
                        < 0.00002
                );
            }
            assert_eq!(field.height(hi + Vec3::ONE), 0.);
            assert!(Field::fit(&groom, cut, &rest, &faces, |_| false)
                .groups
                .is_empty());
            let large: Vec<_> = rest
                .iter()
                .map(|p| Vec3::new(p.x * 3., 0.13, p.z * 3.))
                .collect();
            assert_eq!(
                Field::fit(&groom, cut, &large, &faces, |_| true)
                    .groups
                    .len(),
                MAX_GROUPS
            );
            let mut invalid = groom.program.clone();
            invalid.coil_groups.as_mut().unwrap().groups_per_m2 = f32::NAN;
            assert!(invalid.validate().is_err());
            groom.program.fit_style(seed, HairStyle::SidePart);
            let legacy = serde_json::to_value(&groom.program).unwrap();
            assert!(legacy.get("coil_groups").is_none());
            assert_eq!(
                serde_json::from_value::<HairProgram>(legacy).unwrap(),
                groom.program
            );
        }
        assert!(
            occupied[0].abs_diff(occupied[1]) < occupied[0] / 18,
            "{occupied:?}"
        );
        measured.sort_by(f32::total_cmp);
        let middle = measured[measured.len() / 2];
        let upper = measured[measured.len() * 95 / 100];
        println!(
            "rest patch curl relief p50/p95: {:.2}/{:.2} mm; left/right roots {occupied:?}",
            middle * 1000.,
            upper * 1000.
        );
        assert!(middle > 0.001 && upper - middle > 0.002);
    }

    #[test]
    fn population_assigns_curl_geometry_only_to_the_two_worn_cuts() {
        let mut counts = [0; 2];
        let mut radii = Vec::new();
        for seed in 0..2048 {
            let h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            let program = &h.appearance.as_ref().unwrap().hair_program;
            let style = HairStyle::from_id(h.hairstyle).unwrap();
            assert_eq!(program.coil_groups.is_some(), style.coiled());
            if let Some(groups) = program.coil_groups {
                counts[usize::from(style == HairStyle::Afro)] += 1;
                radii.push(groups.turn_radius_m);
                assert!(program.validate().is_ok());
            }
        }
        radii.sort_by(f32::total_cmp);
        println!("coiled cuts, TightCurls/Afro across 2048 actors: {counts:?}; central 90% radius {:.2}..{:.2} mm",
            radii[radii.len()/20]*1000.,radii[radii.len()*19/20]*1000.);
        assert!(counts.iter().all(|&n| n > 40));
        assert!(radii[radii.len() * 19 / 20] - radii[radii.len() / 20] > 0.005);
    }
}
