//! Clothing regions live in the rest body, then follow the full Anny skinning.
//! Anatomical heights define waist/cuffs/necklines; rig ownership alone does not.
pub(super) mod details;
mod fastenings;
pub(super) mod fit;
pub(super) mod legs;
mod panels;
mod pocket;
pub use panels::{PanelCut, UpperPanels};
pub use pocket::{PocketCut, PocketShape};
mod program;
mod tailoring;
pub use program::{GarmentProgram, NecklineShape, ShirtHem};
pub use tailoring::OuterFront;
pub(super) mod drape;

use super::{HumanAssembly, HumanSurface, IndoorHuman};
use bevy::prelude::*;

pub(super) struct GarmentCut {
    pub waist: f32,
    pub neck: f32,
    pub chest: f32,
    pub depth_center: f32,
    pub fit: fit::TorsoFit,
    pub legs: [legs::LegFit; 2],
    pub shoe_top: f32,
    pub cuffs: [(Vec3, Vec3); 2],
    pub leg_cuffs: [(Vec3, Vec3); 2],
    pub program: GarmentProgram,
}
impl GarmentCut {
    fn front_hem(&self) -> f32 {
        self.waist - self.program.hem.map_or(0., |h| h.front_drop_m)
    }

    // Split a dyed binding out of the cloth itself. The ordinary top and its
    // binding keep exactly the same posed boundary, UVs and skin weights.
    fn emit_top(&self, poly: &[GarmentVertex], mesh: &mut HumanAssembly) {
        let fabric = |piece: &[GarmentVertex], mesh: &mut HumanAssembly| {
            if let Some(panels) = self.program.upper_panels {
                panels.emit(piece, self, mesh);
            } else {
                emit(piece, HumanSurface::Top, mesh);
            }
        };
        if let Some(w) = self.program.binding_width_m {
            if poly.iter().all(|v| v.skin_field >= -w) {
                emit(poly, HumanSurface::Shirt, mesh);
                return;
            }
            if poly.iter().any(|v| v.skin_field > -w) {
                let (body, binding) = split_values(poly, |v| v.skin_field + w, None);
                fabric(&body, mesh);
                emit(&binding, HumanSurface::Shirt, mesh);
                return;
            }
        }
        fabric(poly, mesh);
    }
    fn hem_field(&self, p: Vec3) -> f32 {
        let y = p.y - self.waist;
        let Some(hem) = self.program.hem else {
            return y;
        };
        let z = p.z - self.depth_center;
        let drop = if z < 0. {
            hem.front_drop_m
        } else {
            hem.back_drop_m
        };
        // Square cosine of the azimuth on a fitted torso ellipse. This meets
        // the side seam at zero slope for both front and rear pattern pieces.
        let z2 = (1.45 * z).powi(2);
        y + drop * z2 / (z2 + p.x * p.x).max(0.000001)
    }
    fn opening_half_width(&self, height: f32) -> f32 {
        let y = ((height - self.waist) / (self.neck - self.waist)).clamp(0., 1.);
        self.program.outer_front.map_or(
            self.program.placket_width + y * y * self.program.collar_width,
            |f| f.half_width(y),
        )
    }
    pub fn surface(&self, h: &IndoorHuman, p: Vec3, bone: &str) -> HumanSurface {
        self.vertex_cut(h, p, bone).1
    }

    pub fn vertex_cut(&self, h: &IndoorHuman, p: Vec3, bone: &str) -> (f32, HumanSurface) {
        let field = self.skin_field(p, bone);
        let surface = if bone.starts_with("eye.") {
            HumanSurface::Eye
        } else {
            self.surface_with_skin_field(h, p, field)
        };
        (field, surface)
    }

    pub fn skin_field(&self, p: Vec3, bone: &str) -> f32 {
        if is_arm(bone) || is_hand(bone) {
            let (point, normal) = self.cuffs[usize::from(bone.ends_with(".R"))];
            let field = (p - point).dot(normal);
            if is_hand(bone) {
                field.max(0.001)
            } else {
                field
            }
        } else {
            self.program.neckline(p, self.neck, self.depth_center)
        }
    }

    fn surface_with_skin_field(&self, h: &IndoorHuman, p: Vec3, field: f32) -> HumanSurface {
        if field > 0.0 {
            return HumanSurface::Skin;
        }
        if p.y < self.shoe_top {
            return HumanSurface::Shoes;
        }
        if p.y < self.waist && (p.y < self.waist - 0.075 || self.hem_field(p) < 0.) {
            return if self.leg_field(p) > 0.0 {
                HumanSurface::Skin
            } else {
                HumanSurface::Trousers
            };
        }
        let front = p.z < self.depth_center;
        if h.outfit.open_front() && front && p.x.abs() < self.opening_half_width(p.y) {
            return HumanSurface::Shirt;
        }
        HumanSurface::Top
    }

    /// Split faces at garment cuts instead of assigning an entire coarse quad
    /// from its first bone. Both sides retain identical interpolated positions,
    /// normals and face-corner UVs; cuffs and collars cannot develop cracks.
    pub fn append(
        &self,
        h: &IndoorHuman,
        bone: &str,
        triangle: [GarmentVertex; 3],
        mesh: &mut HumanAssembly,
    ) {
        if bone.starts_with("eye.") {
            emit(&triangle, HumanSurface::Eye, mesh);
            return;
        }
        let surface = self.surface_with_skin_field(h, triangle[0].rest, triangle[0].skin_field);
        let center = triangle.iter().map(|v| v.rest).sum::<Vec3>() / 3.0;
        let center_field = triangle.iter().map(|v| v.skin_field).sum::<f32>() / 3.0;
        // Almost all faces lie wholly within one garment. Only boundary faces
        // need polygon allocations or clipping; keep dense Anny builds cheap.
        if triangle
            .iter()
            .all(|v| self.surface_with_skin_field(h, v.rest, v.skin_field) == surface)
            && self.surface_with_skin_field(h, center, center_field) == surface
        {
            if surface == HumanSurface::Top {
                self.emit_top(&triangle, mesh);
            } else {
                emit(&triangle, surface, mesh);
            }
            return;
        }
        // Each source vertex owns its skin field. Adjacent triangles share that
        // value even when their first corner belongs to a different rig bone.
        let (below_neck, skin) = split_values(&triangle, |v| v.skin_field, Some((mesh, 0.0022)));
        emit(&skin, HumanSurface::Skin, mesh);
        let (legs, top) = split(&below_neck, |p| self.hem_field(p), Some((mesh, 0.0011)));
        let (shoes, legs) = split(&legs, |p| p.y - self.shoe_top, None);
        let (trousers, bare_legs) = split(&legs, |p| self.leg_field(p), Some((mesh, 0.0014)));
        emit(&bare_legs, HumanSurface::Skin, mesh);
        emit(&shoes, HumanSurface::Shoes, mesh);
        emit(&trousers, HumanSurface::Trousers, mesh);
        if h.outfit.open_front() {
            let (shirt, jacket) = split(
                &top,
                |p| (p.x.abs() - self.opening_half_width(p.y)).max(p.z - self.depth_center),
                Some((mesh, 0.0011)),
            );
            emit(&shirt, HumanSurface::Shirt, mesh);
            self.emit_top(&jacket, mesh);
        } else {
            self.emit_top(&top, mesh);
        }
    }

    fn leg_field(&self, p: Vec3) -> f32 {
        let (point, normal) = self.leg_cuffs[usize::from(p.x > 0.0)];
        (p - point).dot(normal)
    }

    /// Ease smooths anatomical contours into a hanging torso silhouette. It is
    /// evaluated before skinning, so it also works on leaning/seated people.
    pub fn ease(&self, p: Vec3, surface: HumanSurface) -> Vec3 {
        if matches!(surface, HumanSurface::Top | HumanSurface::Shirt) {
            self.fit.delta(p, self.waist, self.chest + 0.03, self.neck)
        } else if surface == HumanSurface::Trousers {
            let side = usize::from(p.x > 0.0);
            self.legs[side].delta(p, self.leg_cuffs[side], self.waist)
        } else {
            Vec3::ZERO
        }
    }
}

fn is_arm(bone: &str) -> bool {
    ["upperarm", "lowerarm", "wrist", "finger", "thumb"]
        .iter()
        .any(|prefix| bone.starts_with(prefix))
}

fn is_hand(bone: &str) -> bool {
    ["wrist", "finger", "thumb", "metacarpal"]
        .iter()
        .any(|prefix| bone.starts_with(prefix))
}

#[derive(Clone, Copy)]
pub(super) struct GarmentVertex {
    pub rest: Vec3,
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    pub skin_field: f32,
    pub binding: Option<super::activity::binding::Binding>,
}

pub(super) fn split(
    poly: &[GarmentVertex],
    field: impl Fn(Vec3) -> f32,
    seam: Option<(&mut HumanAssembly, f32)>,
) -> (Vec<GarmentVertex>, Vec<GarmentVertex>) {
    split_values(poly, |v| field(v.rest), seam)
}

fn split_values(
    poly: &[GarmentVertex],
    field: impl Fn(GarmentVertex) -> f32,
    seam: Option<(&mut HumanAssembly, f32)>,
) -> (Vec<GarmentVertex>, Vec<GarmentVertex>) {
    let mut inside = Vec::with_capacity(6);
    let mut outside = Vec::with_capacity(6);
    let mut crossings = Vec::with_capacity(2);
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let da = field(a);
        let db = field(b);
        if da <= 0.0 {
            inside.push(a);
        }
        if da >= 0.0 {
            outside.push(a);
        }
        if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
            // Canonical edge orientation makes adjacent faces produce exactly
            // the same boundary positions, independent of triangle winding.
            let (a, b, da, db) = if a.rest.to_array() < b.rest.to_array() {
                (a, b, da, db)
            } else {
                (b, a, db, da)
            };
            let t = (da as f64 / (da as f64 - db as f64)) as f32;
            let v = GarmentVertex {
                rest: a.rest.lerp(b.rest, t),
                position: a.position.lerp(b.position, t),
                normal: a.normal.lerp(b.normal, t).normalize_or(a.normal),
                uv: a.uv.lerp(b.uv, t),
                skin_field: a.skin_field + (b.skin_field - a.skin_field) * t,
                binding: a
                    .binding
                    .zip(b.binding)
                    .map(|(a, b)| super::activity::binding::Binding::blend([(a, 1. - t), (b, t)])),
            };
            inside.push(v);
            outside.push(v);
            crossings.push(v);
        }
    }
    if let (Some((mesh, radius)), [a, b]) = (seam, crossings.as_slice()) {
        let p = a.position + a.normal * 0.0012;
        let q = b.position + b.normal * 0.0012;
        let seam = mesh.part(HumanSurface::Seam);
        let start = seam.positions.len();
        seam.rod(p, q, radius);
        if let Some((a, b)) = a.binding.zip(b.binding) {
            // The capped cylinder has rings only at its two endpoints.
            let seam = &mesh.parts[&HumanSurface::Seam];
            let part = mesh
                .fitted_surfaces
                .as_mut()
                .unwrap()
                .entry(HumanSurface::Seam)
                .or_default();
            debug_assert_eq!(part.len(), start);
            part.extend(seam.positions[start..].iter().map(|v| {
                let v = Vec3::from_array(*v);
                Some(if v.distance_squared(p) <= v.distance_squared(q) {
                    a
                } else {
                    b
                })
            }));
        }
    }
    (inside, outside)
}

pub(super) fn emit(poly: &[GarmentVertex], surface: HumanSurface, mesh: &mut HumanAssembly) {
    if poly.len() < 3 {
        return;
    }
    let mapping = mesh.skin_mapping.filter(|_| surface == HumanSurface::Skin);
    let facial = mapping.is_some_and(|m| poly.iter().all(|v| m.facial(v.rest)));
    let g = mesh.part(surface);
    let base = g.positions.len() as u32;
    for v in poly {
        g.positions.push(v.position.to_array());
        g.normals.push(v.normal.to_array());
        g.uvs.push(
            mapping
                .map_or(v.uv, |m| m.uv(v.rest, v.uv, facial))
                .to_array(),
        );
    }
    for i in 1..poly.len() as u32 - 1 {
        let a = poly[0].position;
        let b = poly[i as usize].position;
        let c = poly[i as usize + 1].position;
        if (b - a).cross(c - a).length_squared() > 1e-18 {
            g.indices.extend([base, base + i, base + i + 1]);
        }
    }
    if poly[0].binding.is_some()
        && matches!(
            surface,
            HumanSurface::Skin | HumanSurface::Top | HumanSurface::Shirt | HumanSurface::Trousers
        )
    {
        mesh.record_bindings(surface, base as usize, poly.iter().map(|v| v.binding));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{finishes::LayerFinishes, HumanOutfit};
    use super::*;

    pub(super) fn test_cut() -> GarmentCut {
        GarmentCut {
            legs: std::array::from_fn(|_| {
                legs::LegFit::new(&[], Vec3::Y, Vec3::ZERO, &GarmentProgram::default())
            }),
            waist: 1.0,
            neck: 1.5,
            chest: 1.4,
            depth_center: 0.0,
            fit: fit::TorsoFit::new(&[], 1.0, 1.4),
            shoe_top: 0.15,
            cuffs: [(Vec3::ZERO, Vec3::X); 2],
            leg_cuffs: [(Vec3::ZERO, Vec3::NEG_Y); 2],
            program: GarmentProgram::default(),
        }
    }

    #[test]
    fn casual_necklines_have_distinct_cut_profiles_and_sample_all_three() {
        let mut counts = [0; 3];
        for seed in 0..512 {
            let p = GarmentProgram::sample_for(seed, HumanOutfit::Tee);
            let cut = |x| p.neckline(Vec3::new(x * p.neckline_width, 1.5, -0.12), 1.5, 0.);
            let depth = cut(0.);
            assert!((depth - p.neckline_depth).abs() < 1e-6);
            assert_eq!(cut(1.), 0.);
            let (slot, mid) = match p.neckline_shape.unwrap() {
                NecklineShape::Crew => (0, 0.5625),
                NecklineShape::Scoop => (1, 0.75),
                NecklineShape::V => (2, 0.5),
            };
            assert!((cut(0.5) / depth - mid).abs() < 1e-5);
            counts[slot] += 1;
        }
        assert!(
            counts[0] > 240 && counts[1] > 65 && counts[2] > 65,
            "{counts:?}"
        );
    }

    #[test]
    fn contrasting_binding_partitions_the_same_cloth_under_skinning() {
        let mut cut = test_cut();
        cut.program.binding_width_m = Some(0.016);
        let triangle = [(-0.015, -0.04), (0.019, -0.04), (0.012, 0.)].map(|(x, y)| {
            let p = Vec3::new(x, 1.4 + y, -0.12);
            GarmentVertex {
                rest: p,
                position: Quat::from_rotation_x(0.4) * p,
                normal: Vec3::NEG_Z,
                uv: p.xy(),
                skin_field: y,
                binding: None,
            }
        });
        let mut mesh = HumanAssembly::default();
        cut.emit_top(&triangle, &mut mesh);
        let a = &mesh.parts[&HumanSurface::Top];
        let b = &mesh.parts[&HumanSurface::Shirt];
        let area = |a: Vec3, b: Vec3, c: Vec3| (b - a).cross(c - a).length();
        let total = [a, b]
            .iter()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().map(|tri| {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    area(a, b, c)
                })
            })
            .sum::<f32>();
        assert!(
            (total
                - area(
                    triangle[0].position,
                    triangle[1].position,
                    triangle[2].position
                ))
            .abs()
                < 1e-8
        );
        assert_eq!(
            a.positions
                .iter()
                .filter(|p| b.positions.contains(p))
                .count(),
            2
        );
        assert_eq!(a.uvs.iter().filter(|uv| b.uvs.contains(uv)).count(), 2);
    }

    #[test]
    fn shirt_tails_join_at_the_sides_and_share_the_cut_across_both_triangles() {
        let mut cut = test_cut();
        cut.program.hem = Some(ShirtHem {
            front_drop_m: 0.035,
            back_drop_m: 0.06,
        });
        let at = |x, y, z| Vec3::new(x, cut.waist + y, z);
        assert!(cut.hem_field(at(0., -0.035, -0.1)).abs() < 1e-6);
        assert!(cut.hem_field(at(0., -0.060, 0.1)).abs() < 1e-6);
        assert_eq!(cut.hem_field(at(0.15, 0., 0.)), 0.);
        let mut person = super::super::sample_person(
            0,
            0,
            Vec3::ZERO,
            0.,
            super::super::HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        person.outfit = HumanOutfit::Tee;
        let vertex = |p| GarmentVertex {
            rest: p,
            position: p,
            normal: Vec3::NEG_Z,
            uv: Vec2::ZERO,
            skin_field: -1.,
            binding: None,
        };
        let [a, b, c, d] = [
            at(-0.06, -0.09, -0.10),
            at(-0.06, 0.03, -0.10),
            at(0.06, 0.03, -0.10),
            at(0.06, -0.09, -0.10),
        ]
        .map(vertex);
        let mut assembly = HumanAssembly::default();
        for tri in [[a, b, c], [a, c, d]] {
            cut.append(&person, "spine01", tri, &mut assembly);
        }
        let top = &assembly.parts[&HumanSurface::Top];
        let leg = &assembly.parts[&HumanSurface::Trousers];
        let mut seam: Vec<_> = top
            .positions
            .iter()
            .filter(|p| leg.positions.contains(p))
            .collect();
        seam.sort_by(|p, q| p[0].total_cmp(&q[0]));
        seam.dedup();
        assert_eq!(seam.len(), 3);
        assert!(seam
            .iter()
            .all(|p| p[1] < cut.waist - 0.02 && p[1] > cut.waist - 0.036));
    }

    #[test]
    fn open_garment_buttons_clear_the_inner_shirt_and_closed_plackets_follow_the_midline() {
        let cut = test_cut();
        for seed in 0..128 {
            let finish = LayerFinishes::sample(seed);
            for (outfit, counts) in [
                (HumanOutfit::Blazer, 1..=3),
                (HumanOutfit::Cardigan, 3..=6),
                (HumanOutfit::Polo, 2..=4),
                (HumanOutfit::Shirt, 5..=8),
                (HumanOutfit::Tee, 0..=0),
            ] {
                let buttons: Vec<_> = fastenings::buttons(&cut, outfit, &finish).collect();
                assert!(counts.contains(&buttons.len()));
                for (p, r) in buttons {
                    assert!((cut.waist..cut.neck).contains(&p.y));
                    if outfit.open_front() {
                        assert!(p.x * finish.button_side - r > cut.opening_half_width(p.y));
                    } else {
                        assert_eq!(p.x, 0.);
                    }
                }
            }
        }
    }

    #[test]
    fn palms_and_fingers_are_skin_even_below_the_waist() {
        let h = super::super::sample_person(
            0,
            0,
            Vec3::ZERO,
            0.,
            super::super::HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let cut = test_cut();
        for side in ["L", "R"] {
            for bone in [
                "metacarpal1",
                "metacarpal4",
                "wrist",
                "finger1-1",
                "finger5-3",
            ] {
                let bone = format!("{bone}.{side}");
                let p = Vec3::new(-0.2, 0.8, -0.05);
                assert_eq!(cut.surface(&h, p, &bone), HumanSurface::Skin);
                assert_eq!(cut.ease(p, cut.surface(&h, p, &bone)), Vec3::ZERO);
                let tri = [p, p + Vec3::X * 0.01, p + Vec3::Y * 0.01].map(|p| GarmentVertex {
                    rest: p,
                    position: p,
                    normal: Vec3::Z,
                    uv: p.truncate(),
                    skin_field: cut.skin_field(p, &bone),
                    binding: None,
                });
                let mut mesh = HumanAssembly::default();
                cut.append(&h, &bone, tri, &mut mesh);
                assert_eq!(mesh.parts.len(), 1);
                assert_eq!(mesh.parts[&HumanSurface::Skin].positions.len(), 3);
            }
        }
        assert_eq!(
            cut.surface(&h, Vec3::new(0.0, 1.6, -0.1), "oris05"),
            HumanSurface::Skin
        );
    }

    #[test]
    fn sleeve_material_boundaries_do_not_depend_on_first_face_bone() {
        let h = super::super::sample_person(
            0,
            0,
            Vec3::ZERO,
            0.,
            super::super::HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let cut = GarmentCut {
            legs: std::array::from_fn(|_| {
                legs::LegFit::new(&[], Vec3::Y, Vec3::ZERO, &GarmentProgram::default())
            }),
            waist: 1.0,
            neck: 1.5,
            chest: 1.4,
            depth_center: 0.,
            fit: fit::TorsoFit::new(&[], 1.0, 1.4),
            shoe_top: 0.15,
            cuffs: [
                (Vec3::new(-0.45, 1.2, 0.), Vec3::NEG_X),
                (Vec3::new(0.45, 1.2, 0.), Vec3::X),
            ],
            leg_cuffs: [(Vec3::ZERO, Vec3::NEG_Y); 2],
            program: GarmentProgram::default(),
        };
        let triangle = [
            Vec3::new(0.44, 1.20, -0.05),
            Vec3::new(0.46, 1.20, -0.05),
            Vec3::new(0.44, 1.24, -0.05),
        ]
        .map(|p| GarmentVertex {
            rest: p,
            position: p,
            normal: Vec3::Z,
            uv: p.truncate(),
            skin_field: cut.skin_field(p, "upperarm01.R"),
            binding: None,
        });
        let mut expected = HumanAssembly::default();
        cut.append(&h, "upperarm01.R", triangle, &mut expected);
        assert!(expected.parts.contains_key(&HumanSurface::Top));
        assert!(expected.parts.contains_key(&HumanSurface::Skin));
        for first_bone in ["spine01", "lowerarm01.R", "wrist.R", "metacarpal1.R"] {
            let mut mesh = HumanAssembly::default();
            cut.append(&h, first_bone, triangle, &mut mesh);
            assert_eq!(mesh.parts.len(), expected.parts.len());
            for (surface, g) in &expected.parts {
                let actual = &mesh.parts[surface];
                assert_eq!(actual.positions, g.positions, "{first_bone}/{surface:?}");
                assert_eq!(actual.normals, g.normals);
                assert_eq!(actual.uvs, g.uvs);
                assert_eq!(actual.indices, g.indices);
            }
        }
    }

    #[test]
    fn garment_cut_preserves_area_and_shared_edges() {
        let v = |x, y| GarmentVertex {
            rest: Vec3::new(x, y, 0.0),
            position: Vec3::new(x, y, 0.0),
            normal: Vec3::Z,
            uv: Vec2::new(x, y),
            skin_field: 0.0,
            binding: None,
        };
        let vertices = [v(0.0, 0.0), v(1.0, 0.0), v(1.0, 1.0), v(0.0, 1.0)];
        let mut boundary = Vec::new();
        let mut area = 0.0;
        for indices in [[0, 1, 2], [0, 2, 3]] {
            let triangle = indices.map(|i| vertices[i]);
            let (a, b) = split(&triangle, |p| p.y - 0.37, None);
            for poly in [a, b] {
                for v in &poly {
                    if (v.position.y - 0.37).abs() < 1e-6 {
                        boundary.push(v.position);
                    }
                    assert!(v.uv.distance(v.position.truncate()) < 1e-6);
                }
                for i in 1..poly.len() - 1 {
                    area += (poly[i].position - poly[0].position)
                        .cross(poly[i + 1].position - poly[0].position)
                        .z
                        * 0.5;
                }
            }
        }
        assert!((area - 1.0).abs() < 1e-6);
        assert_eq!(boundary.iter().filter(|p| p.x == p.y).count(), 4);
    }
}
