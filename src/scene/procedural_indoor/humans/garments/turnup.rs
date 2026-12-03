//! A folded hem replaces a narrow strip of trouser cloth. Both edges return
//! to the ordinary skinned surface. Shared crossings carry the cloth weights.
use super::{emit, fit::smooth, split, GarmentCut, GarmentVertex, HumanAssembly, HumanSurface};
use bevy::prelude::*;

impl GarmentCut {
    pub(super) fn emit_trousers(&self, poly: &[GarmentVertex], mesh: &mut HumanAssembly) {
        let width = self.program.legwear.map_or(0., |w| w.turnup_m);
        if width == 0. || poly.len() < 3 || poly.iter().all(|v| -self.leg_field(v.rest) >= width) {
            emit(poly, HumanSurface::Trousers, mesh);
            return;
        }
        let distance = |p: Vec3| -self.leg_field(p);
        let bevel = 0.0035_f32.min(width * 0.25);
        let thickness = (width * 0.072).min(0.0026);
        let height = |d: f32| thickness * smooth(0., bevel, d) * smooth(0., bevel, width - d);
        let [a, b, c] = [poly[0], poly[1], poly[2]];
        let ab = b.position - a.position;
        let ac = c.position - a.position;
        let n = ab.cross(ac);
        let da = distance(a.rest);
        let gradient = ((distance(b.rest) - da) * ac.cross(n)
            + (distance(c.rest) - da) * n.cross(ab))
            / n.length_squared().max(1e-16);
        let gradient = gradient.clamp_length_max(1.8);
        let emit_band = |mut piece: Vec<GarmentVertex>, mesh: &mut HumanAssembly| {
            for v in &mut piece {
                let d = distance(v.rest);
                v.position += v.normal * height(d);
                let slope = (height(d + 0.001) - height(d - 0.001)) / 0.002;
                v.normal = (v.normal - gradient * slope).normalize_or(v.normal);
            }
            emit(&piece, HumanSurface::Trousers, mesh);
        };
        let (band, ordinary) = split(poly, |p| distance(p) - width, None);
        emit(&ordinary, HumanSurface::Trousers, mesh);
        let (edge, band) = split(&band, |p| distance(p) - bevel, None);
        let (middle, top) = split(&band, |p| distance(p) - (width - bevel), None);
        for piece in [edge, middle, top] {
            emit_band(piece, mesh);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::garments::{tests::test_cut, LegCut, Legwear};
    #[test]
    fn folded_hem_replaces_its_surface_and_joins_flat_at_both_edges() {
        let mut cut = test_cut();
        cut.program.legwear = Some(Legwear {
            cut: LegCut::WalkingShorts,
            turnup_m: 0.029,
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
