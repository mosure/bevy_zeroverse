//! A drinking spout and the button in a flask lid are turned parts. Only
//! the grip around the outside of the cap needs the full row of knurls.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

pub(super) const SIDES: usize = 24;

pub(super) fn build(
    g: &mut Geometry,
    grip: &RevolvedOutline,
    skirt: &[(f32, f32); 5],
    crown: &[(f32, f32)],
    sport: bool,
) {
    static DIE: OnceLock<RevolvedOutline> = OnceLock::new();
    let die = DIE.get_or_init(|| RevolvedOutline::round(SIDES as u32, 0., 0));
    grip.sweep(g, skirt, ProfileJoints::Smooth, Transform::IDENTITY);
    let (outer, hi) = skirt[4];
    let inner = crown[0].0;
    deck(g, grip, die, outer, inner, hi);
    if sport {
        // A shallow groove around the flush push seal. Neither surface
        // closes over the other, even on the smallest mould.
        let mut valve = [(0., 0.); 9];
        valve[..5].copy_from_slice(&crown[..5]);
        let end = crown[4].1;
        let recess = (end - hi) * 0.09;
        valve[5..].copy_from_slice(&[
            (inner * 0.59, end),
            (inner * 0.49, end - recess),
            (inner * 0.39, end),
            (0., end),
        ]);
        die.sweep(g, &valve, ProfileJoints::Smooth, Transform::IDENTITY);
    } else {
        die.sweep(g, crown, ProfileJoints::Smooth, Transform::IDENTITY);
    }
}

/// Join the two complete rings in angular order. The deck is planar
/// and has its own normals. Take the same boundary points used by the
/// adjacent sweeps so every edge has a mate, including at the seam.
fn deck(
    g: &mut Geometry,
    grip: &RevolvedOutline,
    die: &RevolvedOutline,
    outside: f32,
    inside: f32,
    y: f32,
) {
    let start = g.positions.len() as u32;
    let n = grip.meridians().len() as u32 - 1;
    let m = SIDES as u32;
    for (section, radius) in [(grip, outside), (die, inside)] {
        for (point, _, _) in section.meridians() {
            let p = point * radius;
            g.positions.push([p.x, y, p.y]);
            g.uvs.push(p.to_array());
            g.normals.push(Vec3::Y.to_array());
        }
    }
    let mut i = 0;
    let mut j = 0;
    while i < n || j < m {
        let a = start + i;
        let b = start + n + 1 + j;
        if (i + 1) * m <= (j + 1) * n {
            g.indices.extend([a, b, a + 1]);
            i += 1;
        } else {
            g.indices.extend([a, b, b + 1]);
            j += 1;
        }
    }
}
