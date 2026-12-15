//! Front, back and raglan sleeves share a sewn pattern. The garment drops from
//! the shoulders of the wire hanger and retains open cuffs, neck and hem.
use super::{
    cloth,
    dressing::{Garment, GarmentKind},
    tailoring::Tailoring,
    *,
};
mod details;

const U: usize = 13;
const V: [f32; 9] = [0., 0.05, 0.25, 0.48, 0.68, 0.76, 0.84, 0.92, 1.];
const ARM: usize = 4;
const CUFF: usize = 5;
const NECK: usize = 2;

fn across(i: usize) -> f32 {
    (i as f32 - ((U - 1) / 2) as f32) / ((U - 1) / 2) as f32
}

type Body = [[Vec3; U]; V.len()];
type Sleeve = [[Vec3; ARM + 1]; CUFF];

struct Pattern<'a> {
    garment: &'a Garment,
    cut: Option<Tailoring>,
    front: Body,
    back: Body,
    sleeves: [[Sleeve; 2]; 2],
}
impl<'a> Pattern<'a> {
    fn new(garment: &'a Garment, cut: Option<Tailoring>) -> Self {
        let panel = |face| {
            V.map(|v| std::array::from_fn(|i| Self::point(garment, cut, across(i), v, face)))
        };
        let front = panel(1.);
        let back = panel(-1.);
        // Resolve folds and seams once. The lining, cuffs, edge turns,
        // closures and trim all use these same physical stations.
        let sleeves = [-1., 1.].map(|side| {
            [1., -1.].map(|face| {
                let edge = if side < 0. { 0 } else { U - 1 };
                let arm = (if face > 0. { &front } else { &back }).map(|row| row[edge]);
                std::array::from_fn(|k| {
                    std::array::from_fn(|j| {
                        Self::sleeve(
                            garment,
                            cut,
                            &arm,
                            side,
                            j,
                            k as f32 / (CUFF - 1) as f32,
                            face,
                        )
                    })
                })
            })
        });
        Self {
            garment,
            cut,
            front,
            back,
            sleeves,
        }
    }
    fn point(p: &Garment, cut: Option<Tailoring>, u: f32, v: f32, face: f32) -> Vec3 {
        let w = p.shoulder_width_m * 0.5;
        let shoulder = (v - 0.68).max(0.) / 0.32;
        let (width, collar, wave) = if let Some(fit) = cut {
            let (width, collar, wave) = fit.shape(u, v, face);
            (width, p.shoulder_width_m * collar, wave)
        } else {
            let width = match p.kind {
                GarmentKind::Dress => 0.78 + 0.48 * (1. - v).powi(2) + 0.22 * shoulder,
                GarmentKind::Shirt => 0.92 + 0.08 * shoulder - 0.035 * (v * PI).sin(),
                _ => 0.86 - 0.075 * (v * PI).sin() + 0.14 * shoulder,
            };
            let collar = (1. - (u.abs() * 3.).min(1.)).powi(2);
            (
                width,
                p.shoulder_width_m * (if face > 0. { 0.21 } else { 0.075 }) * collar,
                0.013,
            )
        };
        let width = w * width;
        let top = -w * 0.51 * u.abs() - collar;
        let hem = wave * (2.2 * u + p.fold_phase).sin();
        let fold = (p.fold_phase + u * PI * p.fold_count as f32 + v * 0.77).cos();
        let fullness = 0.36 + 0.64 * (1. - u * u);
        let x = face
            * p.half_depth_m
            * fullness
            * (0.74 + 0.18 * fold * (1. - 0.7 * shoulder) + 0.05 * (v * PI).sin());
        p.anchor_m + Vec3::new(x, (hem - p.length_m) * (1. - v) + top * v, u * width)
    }
    fn sleeve(
        p: &Garment,
        cut: Option<Tailoring>,
        arm: &[Vec3; V.len()],
        side: f32,
        j: usize,
        s: f32,
        face: f32,
    ) -> Vec3 {
        let t = j as f32 / (V.len() - 1 - ARM) as f32;
        let root = arm[ARM + j];
        let extent = p.width_m * 0.5;
        if matches!(p.kind, GarmentKind::Shirt | GarmentKind::Dress) {
            // A short sleeve projects out from the armhole. Using a coat's
            // hanging cuff here can pull the underarm back through its seam.
            // Keep both ends outside the shoulder and preserve shoulder-to-
            // underarm order around the cuff opening as the sleeve narrows.
            let shoulder = arm[8].y;
            let underarm = arm[ARM].y;
            let center = (shoulder + underarm) * 0.5;
            let drop = (shoulder - underarm) * p.tail_fraction
                + (extent - p.shoulder_width_m * 0.5) * 0.55;
            let cuff = Vec3::new(
                p.anchor_m.x + face * p.half_depth_m * (0.23 + 0.26 * (t * PI).sin()),
                center + (root.y - center) * cut.map_or(0.58, |c| c.cuff) - drop,
                p.anchor_m.z + side * extent,
            );
            return root.lerp(cuff, s) + Vec3::X * (face * (s * PI).sin() * p.half_depth_m * 0.065);
        }
        let cuff_w = if let Some(c) = cut {
            (extent - p.shoulder_width_m * 0.448).min(0.046 + 0.05 * c.cuff)
        } else {
            (extent - p.shoulder_width_m * 0.43).min(0.084)
        };
        let cuff = p.anchor_m
            + Vec3::new(
                face * p.half_depth_m * (0.22 + 0.52 * (t * PI).sin()),
                -p.length_m * p.tail_fraction + (t - 0.5) * 0.026,
                side * (extent - (1. - t) * cuff_w),
            );
        let elbow = (s * PI).sin();
        root.lerp(cuff, s)
            + Vec3::new(
                face * elbow * p.half_depth_m * 0.11,
                elbow * cut.map_or(0.018, |c| c.elbow),
                0.,
            )
    }
    fn lining(&self, p: Vec3) -> Vec3 {
        let center = self.garment.anchor_m - Vec3::Y * self.garment.length_m * 0.50;
        center + (p - center) * Vec3::new(0.91, 0.994, 0.991)
    }
    fn skin(&self, g: &mut Geometry, inner: bool, mut sleeves: Option<&mut Geometry>) {
        let map = |x| if inner { self.lining(x) } else { x };
        let back = self.back.map(|row| row.map(map));
        let front = self.front.map(|row| row.map(map));
        cloth::patch(g, front, !inner);
        cloth::patch(g, back, inner);
        for side in [-1., 1.] {
            let i = if side < 0. { 0 } else { U - 1 };
            // The side seam stops at the underarm. Sleeves share the remainder.
            let seam = |f: [[Vec3; U]; 9]| -> [Vec3; ARM + 1] { std::array::from_fn(|j| f[j][i]) };
            let polarity = if inner { -1. } else { 1. };
            cloth::band(g, seam(front), seam(back), Vec3::Z * (side * polarity));
            let [a, b] =
                self.sleeves[usize::from(side > 0.)].map(|sleeve| sleeve.map(|row| row.map(map)));
            // Reversed on the right/left according to the orientation of the cut.
            let flipped = (a[0][1] - a[0][0]).cross(a[1][0] - a[0][0]).x < 0.;
            let sleeve = sleeves.as_deref_mut().unwrap_or(g);
            cloth::patch(sleeve, a, flipped ^ inner);
            cloth::patch(sleeve, b, (!flipped) ^ inner);
            for j in [0, ARM] {
                let outward = if j == 0 {
                    -side * Vec3::Z - Vec3::Y
                } else {
                    side * Vec3::Z + Vec3::Y
                };
                cloth::band(sleeve, a.map(|r| r[j]), b.map(|r| r[j]), outward * polarity);
            }
            // Shoulder seam ends at the neckline, leaving a genuine opening.
            let first = if side < 0. { 0 } else { (U - 1) / 2 + NECK };
            let shoulder =
                |f: [[Vec3; U]; 9]| -> [Vec3; 5] { std::array::from_fn(|j| f[8][first + j]) };
            cloth::band(g, shoulder(front), shoulder(back), Vec3::Y * polarity);
        }
    }
    fn turn_edges(&self, g: &mut Geometry, mut sleeves: Option<&mut Geometry>) {
        // The two skins store the front first. Turn the openings back first
        // to retain the vertex and index sequence of archived garments.
        for (face, body) in [(1, &self.back), (0, &self.front)] {
            let hem = body[0];
            cloth::band(g, hem, hem.map(|p| self.lining(p)), Vec3::NEG_Y);
            let neck: [Vec3; 2 * NECK + 1] =
                std::array::from_fn(|i| body[8][i + (U - 1) / 2 - NECK]);
            cloth::band(g, neck, neck.map(|p| self.lining(p)), Vec3::Y);
            for pair in &self.sleeves {
                let cuff = pair[face][CUFF - 1];
                cloth::band(
                    sleeves.as_deref_mut().unwrap_or(g),
                    cuff,
                    cuff.map(|p| self.lining(p)),
                    Vec3::NEG_Y,
                );
            }
        }
        // Close the turned thickness at the two edges of each sewn opening.
        for (side, pair) in self.sleeves.iter().enumerate() {
            for (i, j, n) in [
                (side * (U - 1), 0, Vec3::NEG_Y),
                ((U - 1) / 2 - NECK + side * 2 * NECK, 8, Vec3::Y),
            ] {
                let p = [self.back[j][i], self.front[j][i]];
                cloth::band(g, p, p.map(|q| self.lining(q)), n);
            }
            for j in [0, ARM] {
                let p = [pair[1][CUFF - 1][j], pair[0][CUFF - 1][j]];
                cloth::band(
                    sleeves.as_deref_mut().unwrap_or(g),
                    p,
                    p.map(|q| self.lining(q)),
                    Vec3::NEG_Y,
                );
            }
        }
    }
}

pub(super) fn build(
    a: &mut Assembly,
    p: &Garment,
    label: &str,
    sleeve_finish_slot: Option<usize>,
    cut: Option<Tailoring>,
) {
    let pattern = Pattern::new(p, cut);
    let g = a.part(p.surface, label);
    let mut sleeves = sleeve_finish_slot.map(|_| Geometry::default());
    let torso = if matches!(p.kind, GarmentKind::Shirt | GarmentKind::Dress) {
        628
    } else if p.closure == 0 {
        760
    } else {
        960
    };
    if let Some(s) = &mut sleeves {
        s.reserve_mesh(360, 1008);
        g.reserve_mesh(torso, 1668);
    } else {
        g.reserve_mesh(torso + 360, 2676);
    }
    pattern.skin(g, false, sleeves.as_mut());
    pattern.skin(g, true, sleeves.as_mut());
    pattern.turn_edges(g, sleeves.as_mut());
    if !matches!(p.kind, GarmentKind::Shirt | GarmentKind::Dress) {
        details::sew(g, &pattern);
    }
    if let Some((slot, mesh)) = sleeve_finish_slot.zip(sleeves) {
        a.part(p.surface, &format!("clothes#finish{slot}"))
            .append(mesh);
    }
    if matches!(p.kind, GarmentKind::Shirt | GarmentKind::Dress) {
        return;
    }
    let fastener = |v| {
        if cut.is_some() {
            details::front(&pattern, 0., v)
        } else {
            Pattern::point(p, None, 0., v, 1.)
        }
    };
    if p.closure == 0 {
        // A zipper follows the actual front pattern, including its shallow folds.
        let points =
            std::array::from_fn::<_, 8, _>(|i| fastener(0.07 + i as f32 * 0.123) + Vec3::X * 0.001);
        a.part(Surface::Metal, "clothes").tube(&points, 0.0015, 6);
        let grip = points[7] + Vec3::new(0.002, -0.007, 0.);
        a.box_part(
            Surface::Metal,
            "clothes",
            grip,
            Vec3::new(0.003, 0.015, 0.005),
            0.001,
        );
    } else {
        for i in 0..4 {
            let center = fastener(0.20 + i as f32 * 0.19);
            a.part(Surface::Plastic, "clothes").lathe(
                &[
                    (0.0055, -0.0003),
                    (0.006, 0.001),
                    (0.005, 0.0025),
                    (0., 0.0025),
                ],
                10,
                Transform::from_translation(center)
                    .with_rotation(Quat::from_rotation_z(-FRAC_PI_2)),
            );
        }
    }
}
