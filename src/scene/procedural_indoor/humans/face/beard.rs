use super::super::{
    anatomy,
    appearance::PortraitFit,
    garments::{emit, split, GarmentVertex},
    grooming::{CutEdge, FacialGroom},
    HumanAssembly, HumanSurface,
};
use bevy::prelude::*;

enum CheekMap {
    Planar,
    Wrapped,
    Radial,
}

pub(in crate::scene::procedural_indoor::humans) struct BeardRegion {
    eye: Vec3,
    scale: f32,
    upper_lip: f32,
    mouth: Vec2,
    half_width: f32,
    chin: f32,
    cut: Option<FacialGroom>,
    cheeks: CheekMap,
}
impl BeardRegion {
    pub fn new(
        vertices: &[Vec3],
        faces: &[i64],
        topology: &super::projection::Topology,
        eyes: [Vec3; 2],
        cut: Option<FacialGroom>,
        portrait: Option<PortraitFit>,
    ) -> Self {
        let eye = (eyes[0] + eyes[1]) * 0.5;
        let scale = (eyes[0].distance(eyes[1]) / 0.064).clamp(0.65, 1.55);
        let (lo, hi) = anatomy::lip_bounds(vertices, faces);
        let centre = (lo.x + hi.x) * 0.5;
        let half_width = ((hi.x - lo.x) * 0.5 / scale).clamp(0.013, 0.040);
        // The anterior midline below the mouth measures the actual chin. Excluding
        // the neck keeps short and long faces anchored to their own jaw.
        let mut chin = lo.y - 0.04 * scale;
        if cut.is_some() {
            chin = topology
                .rest_points(vertices)
                .filter(|p| {
                    (p.x - centre).abs() < half_width * 0.55 * scale
                        && (lo.y - 0.067 * scale..lo.y - 0.019 * scale).contains(&p.y)
                        && p.z <= lo.z + 0.017 * scale
                })
                .map(|p| p.y)
                .reduce(f32::min)
                .unwrap_or(chin);
        }
        Self {
            eye,
            scale,
            upper_lip: hi.y,
            mouth: Vec2::new(centre, lo.y),
            half_width,
            chin: (chin - eye.y) / scale,
            cut,
            cheeks: match portrait {
                None => CheekMap::Planar,
                Some(p) if p.detail.is_none() => CheekMap::Wrapped,
                Some(_) => CheekMap::Radial,
            },
        }
    }
    #[cfg(test)]
    pub(super) fn legacy_fixture(scale: f32) -> Self {
        Self {
            eye: Vec3::ZERO,
            scale,
            upper_lip: -0.07 * scale,
            mouth: Vec2::ZERO,
            half_width: 0.025,
            chin: -0.12,
            cut: None,
            cheeks: CheekMap::Planar,
        }
    }
    // Centre the chart on this mouth. Map its corners, lower edge and the chin
    // to fixed landmarks so the pigment texture agrees with the fitted cut.
    fn chart(&self, p: Vec3) -> Vec2 {
        let x = (p.x - self.mouth.x) / self.scale * (0.025 / self.half_width);
        let mut y = (p.y - self.upper_lip) / self.scale;
        let mouth_height = ((self.upper_lip - self.mouth.y) / self.scale).max(0.004);
        if y < -mouth_height {
            let jaw_drop = ((self.mouth.y - self.eye.y) / self.scale - self.chin).max(0.015);
            y = -0.012 + (y + mouth_height) * (0.038 / jaw_drop);
        } else if y < 0. {
            y *= 0.012 / mouth_height;
        }
        let behind = (p.z - self.eye.z) / self.scale - 0.016;
        let side = (x.abs() - 0.025).max(0.) * (self.half_width / 0.025);
        let along = x.abs().min(0.025) + side;
        let lateral = match self.cheeks {
            CheekMap::Planar => return Vec2::new(x, y),
            CheekMap::Wrapped => {
                let edge = (0.073 + behind).clamp(0., 0.076);
                let cheek = ((x.abs() - 0.023) / 0.012).clamp(0., 1.);
                along + (edge - along).max(0.) * cheek * cheek * (3. - 2. * cheek)
            }
            CheekMap::Radial => {
                // Beyond the mouth the cheek doubles back in X. Project
                // around the skin chart's eye-centred axis instead of
                // mapping the front and side onto the same pigment texel.
                let q = (p - self.eye) / self.scale;
                let arc = 0.087 * q.x.abs().atan2(0.072 - q.z);
                let t = (side / 0.035).min(1.);
                let radial = along + (arc - along) * t * t * (3. - 2. * t);
                // A narrow jaw may reach the depth cut before it reaches
                // the end of the chart. Reserve the final few millimetres
                // for the sideburn taper even on that profile.
                let sideburn = (1. + behind / 0.015).clamp(0., 1.);
                let outer = ((radial - 0.025) / 0.012).clamp(0., 1.);
                radial + 0.020 * sideburn * sideburn * outer * outer * (3. - 2. * outer)
            }
        };
        // On the underside of the chin a vertical projection folds back
        // onto the patch under the lower lip. Continue down the chart as
        // the surface recedes and meet bare skin before the neck cut.
        let chin = ((-y - 0.018) / 0.019).clamp(0., 1.);
        if chin > 0. && lateral < 0.055 {
            let bottom = -0.063 + 0.042 * (lateral / 0.067).powi(2);
            let turn = (y - (bottom - 0.002 - behind)).max(0.);
            y -= turn * chin * chin * (3. - 2. * chin) * ((0.055 - lateral) / 0.013).min(1.);
        }
        Vec2::new(lateral.copysign(x), y)
    }
    pub(super) fn field(&self, point: Vec3) -> f32 {
        let Some(cut) = self.cut else {
            return self.legacy_field(point);
        };
        cut.field(self.chart(point))
            .max((point.z - self.eye.z) / self.scale - 0.016)
    }
    fn legacy_field(&self, point: Vec3) -> f32 {
        let p = (point - self.eye) / self.scale;
        // A cheek line rises smoothly from the moustache toward the sideburns.
        // A rectangular nose cutout produces an equally artificial square beard.
        let side = ((p.x.abs() - 0.026) / 0.049).clamp(0., 1.);
        let lip = (self.upper_lip - self.eye.y) / self.scale;
        let top = p.y - (lip + 0.006 + 0.054 * side * side * (3. - 2. * side));
        let nose = (0.027 - p.x.abs()).min((point.y - self.upper_lip) / self.scale - 0.007);
        top.max(-0.125 - p.y)
            .max(p.z - 0.025)
            .max(p.x.abs() - 0.075)
            .max(nose)
    }
    fn emit_hair(&self, poly: &mut [GarmentVertex], mesh: &mut HumanAssembly) {
        if self.cut.is_some() {
            for v in poly.iter_mut() {
                v.uv = FacialGroom::uv(self.chart(v.rest));
            }
        }
        emit(poly, HumanSurface::FacialHair, mesh);
    }
    pub fn append(
        &self,
        mut tri: [GarmentVertex; 3],
        mesh: &mut HumanAssembly,
        line: Option<&mut Vec<CutEdge>>,
    ) {
        // The forehead and back of the head cannot carry a fitted beard. Avoid
        // evaluating the mouth chart on these dense parts of the reference mesh.
        if self.cut.is_some_and(|g| {
            tri.iter()
                .all(|v| v.rest.y > self.upper_lip + self.scale * (0.007 + g.cheek_rise))
                || tri
                    .iter()
                    .all(|v| v.rest.z > self.eye.z + 0.016 * self.scale)
        }) {
            emit(&tri, HumanSurface::Skin, mesh);
            return;
        }
        let fields = tri.map(|v| self.field(v.rest));
        if fields.iter().all(|&d| d > 0.) {
            emit(&tri, HumanSurface::Skin, mesh);
        } else if fields.iter().all(|&d| d < 0.) {
            self.emit_hair(&mut tri, mesh);
        } else {
            let (mut hair, skin) = split(&tri, |p| self.field(p), None);
            emit(&skin, HumanSurface::Skin, mesh);
            if let (Some(line), Some(mapping)) = (line, mesh.skin_mapping) {
                // split() emits the very same two crossing points into both
                // polygons. Preserve that correspondence before replacing UVs.
                let mut edge = hair
                    .iter()
                    .filter(|v| skin.iter().any(|s| v.rest == s.rest));
                if let (Some(a), Some(b)) = (edge.next(), edge.next()) {
                    let facial = skin.iter().all(|v| mapping.facial(v.rest));
                    let pair = [a, b];
                    line.push(CutEdge {
                        stubble: pair.map(|v| FacialGroom::uv(self.chart(v.rest))),
                        skin: pair.map(|v| mapping.uv(v.rest, v.uv, facial)),
                    });
                }
            }
            self.emit_hair(hair.to_mut(), mesh);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::grooming::FacialHairStyle;
    #[test]
    fn cut_regions_respect_fitted_nose_mouth_and_jaw() {
        for scale in [0.7, 1., 1.4] {
            let mut mask = BeardRegion::legacy_fixture(scale);
            mask.mouth = Vec2::new(0.004 * scale, -0.082 * scale);
            mask.half_width = 0.024;
            let mut counts = Vec::new();
            for style in [
                FacialHairStyle::Stubble,
                FacialHairStyle::Boxed,
                FacialHairStyle::Goatee,
                FacialHairStyle::Moustache,
                FacialHairStyle::Chinstrap,
            ] {
                mask.cut = Some(FacialGroom {
                    style,
                    trim_width: 0.010,
                    cheek_rise: 0.050,
                    ..FacialGroom::sample(11)
                });
                let test = |x, y| mask.field(Vec3::new(x + 0.004, y, -0.022) * scale);
                for x in [-0.017, 0., 0.017] {
                    for y in [-0.06, -0.045, -0.025, 0.] {
                        assert!(test(x, y) > 0.);
                    }
                }
                assert_eq!(test(0., -0.069) < 0., style != FacialHairStyle::Chinstrap);
                assert_eq!(test(0., -0.116) < 0., style != FacialHairStyle::Moustache);
                assert_eq!(
                    test(0.055, -0.063) < 0.,
                    matches!(style, FacialHairStyle::Stubble | FacialHairStyle::Boxed)
                );
                let mut n = 0;
                for i in -76..77 {
                    for j in -140..0 {
                        n += usize::from(test(i as f32 * 0.001, j as f32 * 0.001) < 0.);
                    }
                }
                assert!(n > 85);
                counts.push(n);
            }
            counts.sort_unstable();
            counts.dedup();
            assert_eq!(counts.len(), 5);
        }
    }
}
