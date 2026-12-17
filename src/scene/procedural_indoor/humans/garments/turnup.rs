//! A folded cuff or waistband replaces a strip of cloth. Both edges return
//! to the ordinary skinned surface. Shared crossings carry the cloth weights.
use super::{
    emit, fit::smooth, split_values, GarmentCut, GarmentVertex, HumanAssembly, HumanSurface,
};

impl GarmentCut {
    pub(super) fn emit_trousers(&self, poly: &[GarmentVertex], mesh: &mut HumanAssembly) {
        if poly.len() < 3 {
            return;
        }
        let Some(wear) = self.program.legwear else {
            emit(poly, HumanSurface::Trousers, mesh);
            return;
        };
        if let Some((width, tuck)) = wear.waistband_m.zip(self.program.tuck) {
            // The full tuck meets a plane. Measure in rest space so the
            // fold sits at the cut through a seated bend or a twisting hip.
            let top = self.waist + tuck.rise_m;
            if tuck.front_offset_m.is_none() && poly.iter().any(|v| v.rest.y > top - width) {
                return folded_band(poly, mesh, HumanSurface::Trousers, width, None, |v| {
                    top - v.rest.y
                });
            }
        }
        let width = wear.turnup_m;
        if width > 0. && poly.iter().any(|v| -self.leg_field(v.rest) < width) {
            folded_band(poly, mesh, HumanSurface::Trousers, width, None, |v| {
                -self.leg_field(v.rest)
            });
        } else {
            emit(poly, HumanSurface::Trousers, mesh);
        }
    }
}

pub(super) fn folded_band(
    poly: &[GarmentVertex],
    mesh: &mut HumanAssembly,
    surface: HumanSurface,
    width: f32,
    support: Option<f32>,
    distance: impl Fn(GarmentVertex) -> f32,
) {
    let bevel = 0.0035_f32.min(width * 0.25);
    let thickness = (width * 0.072).min(0.0026);
    let height = |d: f32| thickness * smooth(0., bevel, d) * smooth(0., bevel, width - d);
    let [a, b, c] = [poly[0], poly[1], poly[2]];
    let ab = b.position - a.position;
    let ac = c.position - a.position;
    let n = ab.cross(ac);
    let da = distance(a);
    let gradient = ((distance(b) - da) * ac.cross(n) + (distance(c) - da) * n.cross(ab))
        / n.length_squared().max(1e-16);
    let gradient = gradient.clamp_length_max(1.8);
    let emit_band = |mut piece: super::Polygon<'_>, mesh: &mut HumanAssembly| {
        if piece.len() < 3 {
            return;
        }
        for v in piece.to_mut() {
            let d = distance(*v);
            // The body has already settled the underlying fabric against
            // the table. Compress just the added thickness at a bearing,
            // including newly interpolated strip vertices. The underside of
            // the cuff meets the same half-millimetre gap as the forearm.
            let relief = support.map_or(1., |table| {
                ((v.position.y - (table + 0.0005)) / thickness).clamp(0., 1.)
            });
            v.position += v.normal * (relief * height(d));
            let slope = relief * (height(d + 0.001) - height(d - 0.001)) / 0.002;
            v.normal = (v.normal - gradient * slope).normalize_or(v.normal);
        }
        emit(&piece, surface, mesh);
    };
    let (band, ordinary) = split_values(poly, |p| distance(p) - width, None);
    emit(&ordinary, surface, mesh);
    let (edge, band) = split_values(&band, |p| distance(p) - bevel, None);
    let (middle, top) = split_values(&band, |p| distance(p) - (width - bevel), None);
    for piece in [edge, middle, top] {
        emit_band(piece, mesh);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::garments::{tests::test_cut, LegCut, Legwear};
    use bevy::prelude::Vec3;
    #[test]
    fn folded_hem_replaces_its_surface_and_joins_flat_at_both_edges() {
        let mut cut = test_cut();
        cut.program.legwear = Some(Legwear {
            cut: LegCut::WalkingShorts,
            turnup_m: 0.029,
            waistband_m: None,
            socks: None,
        });
        let mut mesh = HumanAssembly::default();
        let point = |x, y| {
            let p = Vec3::new(x, y, 0.);
            GarmentVertex {
                rest: p,
                position: p,
                normal: Vec3::Z,
                uv: p.truncate(),
                skin_field: -1.,
                binding: None,
            }
        };
        let patch = [
            point(0.06, 0.),
            point(0.12, 0.),
            point(0.12, 0.052),
            point(0.06, 0.052),
        ];
        for tri in [[0, 1, 2], [0, 2, 3]] {
            cut.emit_trousers(&tri.map(|i| patch[i]), &mut mesh);
        }
        let g = &mesh.parts[&HumanSurface::Trousers];
        let mut projected = 0.;
        let mut peak = 0.0_f32;
        for t in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
            let cross = (b - a).cross(c - a);
            assert!(cross.z > 0.);
            projected += cross.z * 0.5;
            for p in [a, b, c] {
                if p.y < 1e-6 || p.y >= 0.029 - 1e-6 {
                    assert!(p.z.abs() < 1e-6);
                }
                peak = peak.max(p.z);
            }
        }
        assert!((0.0018..0.0026).contains(&peak));
        assert!((projected - 0.06 * 0.052_f32).abs() < 1e-8);
        assert_eq!(mesh.parts.len(), 1);
    }
}
