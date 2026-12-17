//! Fit the uncut arm mesh before the material split. A table edge can run
//! through a triangle with two low corners outside and one high corner
//! inside. Checking only the original vertices leaves a dipping cuff.
use super::super::contact::{ContactReport, WorktopContact};
use super::{HumanSurface, OnceLock, Vec3};

pub(super) struct Patch {
    indices: Vec<usize>,
    // Triangles use the compact indices above. Left and right never share
    // an edge, even for crossed arms or two palms on the same surface.
    triangles: Vec<[usize; 3]>,
}

pub(super) fn forearms(
    dominant: &[usize],
    labels: &[String],
    faces: &[i64],
) -> &'static [Patch; 2] {
    static ARMS: OnceLock<[Patch; 2]> = OnceLock::new();
    ARMS.get_or_init(|| {
        [".L", ".R"].map(|side| {
            let mut local = vec![usize::MAX; dominant.len()];
            let mut indices = Vec::new();
            for (i, &bone) in dominant.iter().enumerate() {
                let name = &labels[bone];
                if name.ends_with(side)
                    && ["lowerarm", "wrist", "finger", "metacarpal"]
                        .iter()
                        .any(|p| name.starts_with(p))
                {
                    local[i] = indices.len();
                    indices.push(i);
                }
            }
            let mut triangles = Vec::new();
            for q in faces.as_chunks::<4>().0 {
                let [a, b, c, d] = q.map(|v| local[v as usize]);
                for t in [[a, b, c], [a, c, d]] {
                    if !t.contains(&usize::MAX) {
                        triangles.push(t)
                    }
                }
            }
            Patch { indices, triangles }
        })
    })
}

#[derive(PartialEq, Eq)]
enum Support {
    Clear,
    Rim,
    OnTop,
}

impl Patch {
    pub(super) fn settle(
        &self,
        contact: &WorktopContact,
        positions: &mut [Vec3],
        cuts: &[(f32, HumanSurface)],
        joints: &[Vec3],
        arm: usize,
        scale: f32,
    ) -> ContactReport {
        let mut report = ContactReport {
            arm,
            minimum_gap_metres: f32::INFINITY,
            palm_gap_metres: f32::INFINITY,
            ..Default::default()
        };
        let mut support = self
            .indices
            .iter()
            .map(|&i| {
                if contact.covers_fitted_surface(positions[i]) {
                    Support::OnTop
                } else {
                    Support::Clear
                }
            })
            .collect::<Vec<_>>();
        for &tri in &self.triangles {
            if tri.iter().any(|&i| support[i] == Support::OnTop) {
                for i in tri {
                    if support[i] == Support::Clear {
                        support[i] = Support::Rim;
                    }
                }
            }
        }
        for (&i, kind) in self.indices.iter().zip(support) {
            if kind == Support::Clear {
                continue;
            }
            let p = &mut positions[i];
            let compression = (contact.height + 0.0005 - p.y).max(0.);
            let skin = cuts[i].1 == HumanSurface::Skin;
            // Only a thin lip of loose fabric can bridge onto the tabletop.
            // Never promote neighbors into actual pose or palm contacts.
            if kind == Support::Rim && (skin || compression > 0.006) {
                continue;
            }
            p.y += compression;
            if skin {
                report.skin_compression_metres = report.skin_compression_metres.max(compression);
            } else {
                report.cloth_compression_metres = report.cloth_compression_metres.max(compression);
            }
            if kind != Support::OnTop {
                continue;
            }
            let gap = p.y - contact.height;
            report.minimum_gap_metres = report.minimum_gap_metres.min(gap);
            if super::super::contact::palm_region(joints, arm, *p, scale) {
                report.palm_gap_metres = report.palm_gap_metres.min(gap);
            }
            report.contact_vertices += usize::from(gap < 0.003);
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::Vec2;
    #[test]
    fn cloth_spans_an_edge_before_material_interpolation_without_extending_contact() {
        let patch = Patch {
            indices: (0..6).collect(),
            triangles: vec![[0, 1, 2], [1, 2, 3], [1, 2, 4], [1, 2, 5]],
        };
        let contact = WorktopContact {
            table: 0,
            height: 0.75,
            outline: vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
            palms: [true, false],
        };
        let mut points = [
            Vec3::new(0.030, 0.752, 0.5),
            Vec3::new(-0.008, 0.747, 0.51),
            Vec3::new(-0.002, 0.748, 0.49),
            Vec3::new(-0.017, 0.748, 0.492),
            Vec3::new(-0.024, 0.741, 0.493),
            Vec3::new(-0.009, 0.748, 0.51),
        ];
        let old = points;
        let mut cuts = [(-0.04, HumanSurface::Top); 6];
        cuts[5].1 = HumanSurface::Skin;
        assert!(old[0].midpoint(old[1]).y < contact.height);
        let report = patch.settle(&contact, &mut points, &cuts, &[Vec3::ZERO; 16], 0, 1.);
        assert!(points[..3].iter().all(|p| p.y >= contact.height));
        assert_eq!(report.contact_vertices, 1);
        assert_eq!(old[3..], points[3..]);
        assert!((report.cloth_compression_metres - 0.0035).abs() < 1e-6);
        assert_eq!(report.skin_compression_metres, 0.);
    }
}
