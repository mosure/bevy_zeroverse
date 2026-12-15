//! A closed fall for loose hair. Adjacent locks share surface vertices, so a bob
//! can have a graduated hem without a row of daylight gaps or exposed tube caps.
use super::Geometry;
use bevy::prelude::*;

pub(super) struct Guide {
    pub path: Vec<Vec3>,
    pub ridge: f32,
    pub tip: f32,
}

/// Root and upper edge vertices are shared. At a cut, the two lower edges
/// diverge from the same vertex and each has a closed side and a tapered hem.
pub(super) fn append(
    g: &mut Geometry,
    guides: &[Guide],
    sections: &[super::sections::Section],
    fibres: &super::Fibres,
) {
    if sections.is_empty() {
        return;
    }
    const SUB: usize = 3;
    let rows = guides[0].path.len();
    let mut prev = vec![0; rows];
    let mut col = vec![0; rows];
    for section in sections {
        let cols = (section.end - section.start) * SUB;
        let shape: Vec<_> = (0..rows).map(|r| section.row(guides, r)).collect();
        for k in 0..=cols {
            let i = section.start + (k / SUB).min(section.end - section.start - 1);
            let u = (k - (i - section.start) * SUB) as f32 / SUB as f32;
            let part = k as f32 / cols as f32;
            let (a, b) = (&guides[i], &guides[i + 1]);
            let ridge_profile = 4. * u * (1. - u);
            let mut along = 0.;
            let mut column = super::fibres::Column::default();
            let mut previous = Vec3::ZERO;
            let mid = |row: usize| a.path[row].lerp(b.path[row], u);
            for row in 0..rows {
                let t = row as f32 / (rows - 1) as f32;
                let down = mid((row + 1).min(rows - 1)) - mid(row.saturating_sub(1));
                let across = b.path[row] - a.path[row];
                let outward = down.cross(across).normalize_or(Vec3::Z);
                let transverse = outward.cross(down).normalize_or(Vec3::X);
                let hem = super::smooth(0.84, 1., t);
                let p = mid(row) + shape[row].offset(part, transverse, outward)
                    - Vec3::Y * (hem * ridge_profile * a.tip);
                let distance = if row > 0 { p.distance(previous) } else { 0. };
                along += distance;
                previous = p;
                let ridge = ridge_profile
                    * a.ridge
                    * (1. - 0.72 * hem)
                    * super::smooth(0.010, 0.094, along);
                let outside = 0.0004 + ridge;
                let uv = column.advance(fibres, p + outward * outside, distance);
                if k == 0 && section.start > 0 && row <= section.left_join {
                    col[row] = prev[row];
                } else {
                    col[row] = g.positions.len() as u32;
                    for offset in [-0.0028 + hem * 0.0020, outside] {
                        g.positions.push((p + outward * offset).to_array());
                        g.normals.push(outward.to_array());
                        g.uvs.push(uv.to_array());
                    }
                }
            }
            let mut quad = |a, b, c, d| g.indices.extend([a, b, c, a, c, d]);
            if k > 0 {
                for row in 0..rows - 1 {
                    let (a, b, c, d) = (prev[row], col[row], col[row + 1], prev[row + 1]);
                    quad(a, b, c, d);
                    quad(a + 1, d + 1, c + 1, b + 1);
                }
                let (a, b) = (prev[0], col[0]);
                quad(a, a + 1, b + 1, b);
                let (a, b) = (prev[rows - 1], col[rows - 1]);
                quad(a, b, b + 1, a + 1);
            }
            if k == 0 {
                let fork = if section.start == 0 {
                    0
                } else {
                    section.left_join
                };
                for edge in col[fork..].windows(2) {
                    let (a, b) = (edge[0], edge[1]);
                    quad(a, b, b + 1, a + 1);
                }
            } else if k == cols {
                let fork = if section.end == guides.len() - 1 {
                    0
                } else {
                    section.right_join
                };
                for edge in col[fork..].windows(2) {
                    let (a, b) = (edge[0], edge[1]);
                    quad(a, a + 1, b + 1, b);
                }
                if section.flyaway_m > 0. {
                    // Grow fine loose fibres from the actual outside of this
                    // lock. Both the base and the free end follow its bend.
                    let edge = &col[section.right_join..];
                    let path: Vec<_> = edge
                        .iter()
                        .enumerate()
                        .map(|(i, &id)| {
                            let t = i as f32 / (edge.len() - 1) as f32;
                            let outer = (id + 1) as usize;
                            let n = Vec3::from_array(g.normals[outer]);
                            Vec3::from_array(g.positions[outer])
                                + n * (-0.0012
                                    + section.flyaway_m
                                        * super::smooth(0., 0.44, t)
                                        * (1. - 0.6 * t * t))
                        })
                        .collect();
                    let first_uv = g.uvs.len();
                    let [across, along] = g.uvs[(edge[0] + 1) as usize];
                    super::strands::loose_lock(
                        g,
                        &path,
                        Vec2::new(0.0008, 0.00055),
                        Vec3::X,
                        |t| 1. - 0.80 * t,
                        across,
                    );
                    // Continue the parent lock's metric fibre coordinates at
                    // the fork, including the small buried attachment cap.
                    for uv in &mut g.uvs[first_uv..] {
                        uv[1] += along;
                    }
                }
            }
            std::mem::swap(&mut prev, &mut col);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::super::sections::Section;
    use super::*;
    use crate::scene::procedural_indoor::humans::{
        hair::{groom::Groom, HairStyle},
        sample_person, HumanPoseKind,
    };
    use std::collections::HashMap;

    #[test]
    fn graduated_sections_share_roots_and_enclose_each_free_tip() {
        let rows = 33;
        let locks = 21;
        let guides: Vec<_> = (0..=locks)
            .map(|i| Guide {
                path: (0..rows)
                    .map(|j| Vec3::new(-0.084 + i as f32 * 0.008, 0.14 - j as f32 * 0.012, 0.08))
                    .collect(),
                ridge: 0.0015,
                tip: 0.002,
            })
            .collect();
        for (s, style) in [
            HairStyle::Bob,
            HairStyle::StraightLong,
            HairStyle::WavyLong,
            HairStyle::CurlyLong,
        ]
        .into_iter()
        .enumerate()
        {
            let mut h = sample_person(
                75 + s as u64,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            h.set_hairstyle(style);
            let ext = Vec3::new(0.09, 0.13, 0.11);
            let mut groom = Groom::new(&h, -ext, ext);
            groom.program.flyaways = 0.;
            let sections = Section::sample(&groom, style, 0, locks, rows);
            let mut g = Geometry::default();
            let fibres = groom.loose_fibres.as_ref().unwrap();
            append(&mut g, &guides, &sections, fibres);
            let split_rows: usize = sections
                .iter()
                .skip(1)
                .map(|s| rows - 1 - s.left_join)
                .sum();
            assert_eq!(g.positions.len(), 2 * ((locks * 3 + 1) * rows + split_rows));
            assert_eq!(g.positions.len(), g.uvs.len());
            let mut edges = HashMap::new();
            let mut volume = 0.;
            for &[a, b, c] in g.indices.as_chunks::<3>().0 {
                let [p, q, r] = [a, b, c].map(|i| Vec3::from_array(g.positions[i as usize]));
                assert!(
                    (q - p).cross(r - p).length_squared() > 1e-17,
                    "zero area in {style:?}"
                );
                volume += (p.as_dvec3()).dot(q.as_dvec3().cross(r.as_dvec3())) / 6.;
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let count = edges.entry((u.min(v), u.max(v))).or_insert((0, 0));
                    count.0 += 1;
                    count.1 += if u < v { 1 } else { -1 };
                }
            }
            assert!(volume > 0.00003, "{style:?} enclosed cubic metres {volume}");
            assert!(
                edges.values().all(|&counts| counts == (2, 0)),
                "open or inverted edge in {style:?}"
            );
            assert_eq!(g.positions.len() + g.indices.len() / 3, edges.len() + 2);
            // At the roots the full section is continuous, including its UV chart.
            let mut roots: Vec<_> = g
                .positions
                .as_chunks::<2>()
                .0
                .iter()
                .zip(g.uvs.as_chunks::<2>().0)
                .filter(|(p, _)| (p[0][1] - 0.14).abs() < 1e-6)
                .collect();
            roots.sort_by(|a, b| a.0[0][0].total_cmp(&b.0[0][0]));
            assert_eq!(roots.len(), locks * 3 + 1);
            for (i, (pair, uv)) in roots.into_iter().enumerate() {
                let cross = i as f32 * 0.008 / 3.;
                assert!((pair[0][0] + 0.084 - cross).abs() < 1e-5);
                let crown_uv = fibres.crown(Vec3::from_array(pair[1]));
                assert!(crown_uv.distance(Vec2::from_array(uv[1])) < 1e-6);
                assert_eq!(uv[0], uv[1]);
                assert!((0.003..0.0051).contains(&(pair[1][2] - pair[0][2])));
            }
            assert!(g.uvs.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }
}
