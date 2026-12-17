//! Cuffs follow the wearer's upper arm or forearm in rest space. Both
//! sleeves share a pattern, with some difference in how far each is pulled up.
use super::{GarmentCut, GarmentProgram, GarmentVertex};
use crate::scene::procedural_indoor::humans::{stream, HumanOutfit};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sleeves {
    /// Signed left minus right ease along the limb, in rest-body metres.
    pub stagger_m: f32,
    /// Width of the turned edge. Zero for plain, stitched and contrast edges.
    pub turnup_m: f32,
    /// Left and right slopes of the underarm edge in the fitted pattern.
    pub slope: [f32; 2],
}

impl Sleeves {
    pub(super) fn sample(seed: u64, outfit: HumanOutfit, cut: &GarmentProgram) -> Self {
        use HumanOutfit::*;
        let mut rng = stream(seed, u64::from_le_bytes(*b"ArmCuffs"));
        let (chance, widths) = match outfit {
            Shirt => (0.74, 0.027..0.053),
            Knitwear | Cardigan => (0.54, 0.022..0.050),
            Tee | Polo => (0.23, 0.012..0.026),
            Blazer => (0.0, 0.012..0.026),
        };
        let turnup_m = if cut.binding_width_m.is_none()
            && cut.upper_panels.is_none()
            && rng.random_bool(chance)
        {
            rng.random_range(widths)
        } else {
            0.
        };
        let slack = if turnup_m > 0. {
            0.036
        } else if outfit == Blazer {
            0.006
        } else {
            0.017
        };
        let stagger_m = if rng.random_bool(0.27) {
            0.
        } else {
            slack * (rng.random::<f32>() - rng.random::<f32>())
        };
        // The two sides share a cut. A real turn-up can sit more
        // obliquely on one side than a stitched or formal hem.
        let limit = if turnup_m > 0. {
            0.10
        } else if outfit == Blazer {
            0.026
        } else {
            0.061
        };
        let pattern = rng.random_range(-limit..limit);
        let wear = if turnup_m > 0. { 0.56 } else { 0.19 };
        let slope =
            std::array::from_fn(|_| pattern + wear * (rng.random_range(-limit..limit) - pattern));
        Self {
            stagger_m,
            turnup_m,
            slope,
        }
    }

    pub(crate) fn valid(self) -> bool {
        self.slope.iter().all(|s| s.abs() <= 0.10)
            && self.stagger_m.abs() <= 0.036
            && (self.turnup_m == 0. || (0.012..=0.053).contains(&self.turnup_m))
    }

    // Piecewise linear quantiles in fitted limb lengths. Keep intermediate
    // cuts possible between the common sleeve lengths. Zero is the elbow.
    fn reach(outfit: HumanOutfit, coverage: f32) -> f32 {
        use HumanOutfit::*;
        let (start, (a, short), (b, long), end) = match outfit {
            Tee => (-0.60, (0.84, -0.12), (0.92, 0.73), 0.94),
            Polo => (-0.53, (0.76, -0.09), (0.87, 0.73), 0.94),
            Shirt => (-0.51, (0.19, -0.12), (0.55, 0.74), 0.955),
            Knitwear => (-0.42, (0.14, -0.08), (0.47, 0.71), 0.95),
            Cardigan => (0.12, (0.08, 0.38), (0.31, 0.72), 0.95),
            Blazer => return 0.83 + 0.125 * coverage,
        };
        if coverage < a {
            start + (short - start) * (coverage / a)
        } else if coverage < b {
            short + (long - short) * ((coverage - a) / (b - a))
        } else {
            long + (end - long) * ((coverage - b) / (1. - b))
        }
    }
}

impl GarmentProgram {
    pub(in super::super) fn cuff(
        &self,
        outfit: HumanOutfit,
        coverage: f32,
        side: usize,
        shoulder: Vec3,
        elbow: Vec3,
        wrist: Vec3,
    ) -> (Vec3, Vec3) {
        let lower = (wrist - elbow).normalize();
        let Some(sleeves) = self.sleeves else {
            let length = if outfit.open_front() {
                0.86 + coverage * 0.09
            } else if matches!(outfit, HumanOutfit::Tee | HumanOutfit::Polo) {
                -0.55 + coverage * 0.5
            } else {
                -0.40 + coverage * 1.35
            };
            return (elbow.lerp(wrist, length), lower);
        };
        let t = Sleeves::reach(outfit, coverage);
        let upper = elbow - shoulder;
        let forearm = wrist - elbow;
        let span = forearm.length();
        let stagger = [0.5, -0.5][side] * sleeves.stagger_m;
        let reach = (t * if t < 0. { upper.length() } else { span } + stagger).min(span - 0.011);
        let upper = upper.normalize_or(lower);
        let axis = if reach < 0. { upper } else { lower };
        // Smooth the cutting plane through the hinge, even when a
        // pushed-up cuff ends just above the elbow on one side.
        let blend = super::fit::smooth(-0.035, 0.035, reach);
        let normal = upper.lerp(lower, blend).normalize_or(lower);
        let across = (Vec3::Y - normal * normal.y).normalize_or_zero();
        let cut = (normal + across * sleeves.slope[side]).normalize_or(normal);
        (elbow + axis * reach, cut)
    }
}

impl GarmentCut {
    pub(super) fn sleeve_fold(&self, poly: &[GarmentVertex]) -> Option<f32> {
        let width = self.program.sleeves?.turnup_m;
        if width <= 0.
            || poly.len() < 3
            || self.program.binding_width_m.is_some()
            || self.program.upper_panels.is_some()
        {
            return None;
        }
        // The skin field also cuts the neckline. Restrict the folded edge
        // to the neighbourhood of either rest cuff, independently of the
        // first vertex's dominant bone and how close a posed hand is to the chin.
        poly.iter()
            .any(|v| {
                v.skin_field > -width
                    && self
                        .cuffs
                        .iter()
                        .any(|(p, _)| p.distance_squared(v.rest) < 0.15_f32.powi(2))
            })
            .then_some(width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::appearance::Appearance;

    #[test]
    fn cuff_over_a_worktop_compresses_only_on_the_planted_arm() {
        use super::super::{tests::test_cut, HumanAssembly, HumanSurface};
        let mut cut = test_cut();
        cut.program.sleeves = Some(Sleeves {
            stagger_m: 0.,
            slope: [0.; 2],
            turnup_m: 0.038,
        });
        let table = 0.746;
        cut.cuff_support = [Some(table), None];
        for sign in [-1., 1.] {
            let end = Vec3::new(sign * 0.38, 1.21, 0.);
            cut.cuffs[usize::from(sign > 0.)] = (end, Vec3::X);
            for gap in [0.0005, 0.001, 0.005] {
                let mut mesh = HumanAssembly::default();
                let points = [[-0.054, 0.], [0., 0.], [0., 0.027]].map(|[x, y]| GarmentVertex {
                    rest: end + Vec3::new(x, y, 0.),
                    position: Vec3::new(x, table + gap, y),
                    normal: Vec3::NEG_Y,
                    uv: Vec2::new(x, y),
                    skin_field: x,
                    binding: None,
                });
                cut.emit_top(&points, &mut mesh);
                let g = &mesh.parts[&HumanSurface::Top];
                let bottom = g
                    .positions
                    .iter()
                    .map(|v| v[1])
                    .fold(f32::INFINITY, f32::min);
                let free = table + gap - 0.0026;
                let expected = if sign < 0. {
                    free.max(table + 0.0005)
                } else {
                    free
                };
                assert!((bottom - expected).abs() < 1e-6, "{sign} {gap} {bottom}");
            }
        }
    }

    #[test]
    fn rolled_edges_replace_the_cloth_even_when_the_sleeve_is_at_the_chin() {
        use super::super::{tests::test_cut, HumanAssembly, HumanSurface};
        let mut cut = test_cut();
        cut.program.sleeves = Some(Sleeves {
            stagger_m: 0.,
            slope: [0.; 2],
            turnup_m: 0.041,
        });
        let end = Vec3::new(0.38, 1.21, 0.);
        cut.cuffs[1] = (end, Vec3::X);
        // The fitted body puts these two patches in the same place.
        // Only the rest arm should receive a fold.
        for arm in [false, true] {
            let mut mesh = HumanAssembly::default();
            let points = [[-0.06, 0.], [0., 0.], [0., 0.03], [-0.06, 0.03]].map(|[x, y]| {
                let local = Vec3::new(x, y, 0.);
                let chin = Vec3::Y * cut.neck + local;
                GarmentVertex {
                    rest: if arm { end + local } else { chin },
                    position: chin,
                    normal: Vec3::Z,
                    uv: local.truncate(),
                    skin_field: x,
                    binding: None,
                }
            });
            for ids in [[0, 1, 2], [0, 2, 3]] {
                cut.emit_top(&ids.map(|i| points[i]), &mut mesh);
            }
            let top = &mesh.parts[&HumanSurface::Top];
            let mut area = 0.;
            let mut peak = 0.0_f32;
            for &[a, b, c] in top.indices.as_chunks::<3>().0 {
                let [a, b, c] = [a, b, c].map(|i| Vec3::from_array(top.positions[i as usize]));
                let twice = (b - a).cross(c - a).z;
                assert!(twice > 0.);
                area += 0.5 * twice;
                for v in [a, b, c] {
                    if v.x < -0.040999 || v.x > -1e-6 {
                        assert!(v.z.abs() < 1e-6);
                    }
                    peak = peak.max(v.z);
                }
            }
            assert_eq!(peak > 0.002, arm);
            assert!((area - 0.06 * 0.03).abs() < 1e-7);
        }
    }

    #[test]
    fn hems_follow_the_fitted_bone_and_old_sleeves_keep_their_plane() {
        use HumanOutfit::*;
        let shoulder = Vec3::new(-0.16, 1.51, 0.);
        let elbow = shoulder + Vec3::new(-0.25, -0.16, -0.020);
        let wrist = elbow + Vec3::new(-0.22, -0.09, -0.085);
        let upper = (elbow - shoulder).normalize();
        let lower = (wrist - elbow).normalize();
        // This is an archive with no fitted sleeve field.
        let old: GarmentProgram = serde_json::from_str("{}").unwrap();
        assert!(!serde_json::to_string(&old).unwrap().contains("sleeves"));
        let mut totals = [0usize; 4];
        for outfit in [Tee, Polo, Shirt, Knitwear, Cardigan, Blazer] {
            let mut counts = [0; 3];
            let mut offset = [0; 2];
            let mut folded = 0;
            let mut prior = -1.;
            for i in 0..=256 {
                let r = Sleeves::reach(outfit, i as f32 / 256.);
                assert!(r > prior && (-0.61..0.96).contains(&r));
                prior = r;
            }
            for seed in 0..1024 {
                let a = Appearance::sample_dressed(seed, outfit);
                let g = &a.garment;
                let sleeves = g.sleeves.unwrap();
                assert!(sleeves.valid());
                if seed < 8 {
                    let json = serde_json::to_string(g).unwrap();
                    assert_eq!(serde_json::from_str::<GarmentProgram>(&json).unwrap(), *g);
                }
                if sleeves.turnup_m > 0. {
                    folded += 1;
                    assert!(g.binding_width_m.is_none() && g.upper_panels.is_none());
                }
                let c = a.sleeve_coverage;
                let original = [0, 1].map(|side| old.cuff(outfit, c, side, shoulder, elbow, wrist));
                assert_eq!(original[0], original[1]);
                let length = match outfit {
                    Tee | Polo => -0.55 + c * 0.5,
                    Blazer | Cardigan => 0.86 + c * 0.09,
                    _ => -0.40 + c * 1.35,
                };
                assert_eq!(original[0], (elbow.lerp(wrist, length), lower));
                let [left, right] = [0, 1].map(|side| {
                    let (p, axis) = g.cuff(outfit, c, side, shoulder, elbow, wrist);
                    let above = (p - elbow).dot(upper) < 0.;
                    let d = if above { upper } else { lower };
                    let length = (p - elbow).dot(d);
                    assert!(axis.is_normalized() && (p - elbow).distance(d * length) < 1e-6);
                    assert!(p.distance(wrist) >= 0.0109 && p.distance(shoulder) >= 0.096);
                    if length.abs() > 0.035 {
                        // Up to 0.1 gradient on a pushed-up cuff. The cut
                        // should not inherit the bend at the opposite bone.
                        let cosine = d.dot(axis);
                        assert!(cosine > 0.995);
                        let grade = axis.dot((Vec3::Y - d * d.y).normalize()) / cosine;
                        assert!((grade - sleeves.slope[side]).abs() < 1e-5);
                    }
                    length
                });
                if (left - right).abs() > 0.002 {
                    offset[usize::from(left > right)] += 1;
                }
                let t = Sleeves::reach(outfit, c);
                counts[usize::from(t > 0.) + usize::from(t > 0.72)] += 1;
            }
            println!("Sleeves {outfit:?}, 1024 wearers, upper arm, forearm and wrist {counts:?}, {folded} folded, longer right or left {offset:?}");
            assert!(offset[0] > 75 && offset[1] > 75 && offset.iter().sum::<usize>() < 800);
            assert!(counts[2] > 30);
            if matches!(outfit, Tee | Polo | Shirt | Knitwear) {
                assert!(counts[0] > 100 && counts[1] > 35);
            }
            if outfit != Blazer {
                assert!(folded > 40 && folded < 800);
            }
            for (n, x) in totals
                .iter_mut()
                .zip([offset[0], offset[1], folded, counts[2]])
            {
                *n += x;
            }
        }
        println!("Sleeves over 6144 cuts, right, left, folded and wrist {totals:?}");
    }
}
