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
    Spanning,
    OnTop,
}

/// Where would this cloth edge pass through the plane, after the
/// supported end is settled? An outside corner can hang below the
/// desktop if the cloth leaves the outline before descending.
fn crosses_top(contact: &WorktopContact, mut top: Vec3, outside: Vec3) -> bool {
    top.y = top.y.max(contact.height + 0.0005);
    let fraction = (top.y - contact.height) / (top.y - outside.y);
    contact.covers_fitted_surface(top.lerp(outside, fraction))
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
                    if support[i] != Support::Rim {
                        continue;
                    }
                    // Keep the 6 mm allowance for a loose hem. For a deeper
                    // fold, require a real crossing from this same face.
                    // A previously settled rim is never a new source of support.
                    let v = self.indices[i];
                    let p = positions[v];
                    let lift = contact.height + 0.0005 - p.y;
                    if lift > 0.006
                        && lift <= 0.025
                        && cuts[v].1 != HumanSurface::Skin
                        && tri.iter().any(|&j| {
                            support[j] == Support::OnTop
                                && crosses_top(contact, positions[self.indices[j]], p)
                        })
                    {
                        support[i] = Support::Spanning;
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
            // Never promote neighbours into actual pose or palm contacts.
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
    fn a_fold_across_the_rim_clears_while_a_hanging_fold_and_skin_keep_their_shape() {
        let patch = Patch {
            indices: (0..7).collect(),
            triangles: vec![[0, 1, 2], [1, 2, 3], [0, 1, 4], [0, 1, 5], [6, 1, 2]],
        };
        let table = WorktopContact {
            table: 0,
            height: 0.75,
            outline: vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
            palms: [true, false],
        };
        let mut points = [
            Vec3::new(0.006, 0.749, 0.5),
            Vec3::new(-0.016, 0.753, 0.51),
            Vec3::new(-0.019, 0.740, 0.49),
            Vec3::new(-0.021, 0.749, 0.5),
            Vec3::new(-0.017, 0.738, 0.51),
            Vec3::new(-0.019, 0.704, 0.52),
            Vec3::new(0.003, 0.785, 0.53),
        ];
        let mut cuts = [(-0.035, HumanSurface::Top); 7];
        cuts[4].1 = HumanSurface::Skin;
        let old = points;
        assert!(crosses_top(&table, old[0], old[2]));
        assert!(!crosses_top(&table, old[6], old[2]));
        let r = patch.settle(&table, &mut points, &cuts, &[Vec3::ZERO; 16], 0, 1.);
        assert_eq!(r.contact_vertices, 1);
        assert!(points[0].lerp(points[2], 0.15).y > table.height);
        assert_eq!(points[3..], old[3..]);
        assert!((r.cloth_compression_metres - 0.0105).abs() < 1e-6);
        assert_eq!(r.skin_compression_metres, 0.);
    }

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
