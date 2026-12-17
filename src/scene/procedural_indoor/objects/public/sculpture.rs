//! Connected sculptural constructions with independent form and finish streams.
use super::*;
mod carved_mesh;
mod carving;
pub use carving::{Aperture, Carving, CarvingAxis};
#[cfg(test)]
mod tests;

/// Freestanding work in the landscape, including its own anchored foot.
pub(crate) const OUTDOOR: u32 = 0x0c46;

#[derive(Clone, Debug, serde::Serialize)]
pub struct SculptureProgram {
    pub form: u32,
    pub elements: usize,
    pub turns: f32,
    pub bend: f32,
    pub phase: f32,
    pub breadth: f32,
    pub taper: f32,
    pub thickness: f32,
    pub surface: Surface,
    pub base: Surface,
    pub base_width: Vec2,
    pub base_height: f32,
    /// Forms 9 and 10 are single solids with one and two through-bores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub carving: Option<Carving>,
}
pub fn parameters(o: &IndoorObject) -> SculptureProgram {
    parameters_at(o, bevy_zeroverse_capture::GENERATOR_VERSION)
}

pub fn parameters_at(o: &IndoorObject, version: u32) -> SculptureProgram {
    let mut r = stream(o.seed, 8250);
    let mut f = stream(o.finish_seed.unwrap_or(o.seed), 8251);
    let mut p = SculptureProgram {
        form: r.random_range(0..9),
        elements: r.random_range(2..=9),
        turns: r.random_range(0.65..1.8),
        bend: r.random_range(-0.16..0.16),
        phase: r.random_range(0.0..TAU),
        breadth: r.random_range(0.14..0.35),
        taper: r.random_range(0.35..0.85),
        thickness: r.random_range(0.035..0.075),
        surface: [
            Surface::Ceramic,
            Surface::Metal,
            Surface::Chrome,
            Surface::Wood,
            Surface::Concrete,
        ][f.random_range(0..5)],
        base_width: Vec2::new(r.random_range(0.64..0.94), r.random_range(0.64..0.94)),
        base_height: r.random_range(0.015..0.05),
        base: [Surface::Metal, Surface::Wood, Surface::Concrete][f.random_range(0..3)],
        carving: None,
    };
    if o.variant == OUTDOOR
        && version >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION
    {
        p.base = if f.random_bool(0.63) {
            Surface::Concrete
        } else {
            Surface::Metal
        };
        p.base_height = r.random_range(0.033..0.055);
        p.breadth = r.random_range(0.19..0.35);
        // Bound the number of separately turned leaves on a full-size piece.
        if matches!(p.form, 0 | 4 | 7) {
            p.elements = r.random_range(2..=5);
        }
    }
    if let Some(carving) = Carving::sample(o, version, &mut p) {
        p.form = 8 + carving.apertures.len() as u32;
        p.elements = 1;
        p.carving = Some(carving);
    } else if version >= 498 && o.variant != OUTDOOR {
        // Powder-coated constructions and fired clay appear both in
        // galleries and on everyday furniture. Keep the original footing.
        match f.random_range(0..10) {
            0..=2 => p.surface = Surface::Accent,
            3 => p.surface = Surface::Terracotta,
            _ if p.surface == p.base && f.random_bool(0.65) => {
                p.base = if p.surface == Surface::Metal {
                    Surface::Wood
                } else {
                    Surface::Metal
                };
            }
            _ => {}
        }
    }
    p
}

/// Fold a broad slab in both axes. Parallel edges on consecutive sections
/// give planar facets, even where the section tapers. Strictly increasing
/// section heights prevent the tight returns from cutting into each other.
fn folded_slab(g: &mut Geometry, s: Vec3, p: &SculptureProgram) {
    let steps = p.elements.clamp(3, 7);
    let section = |i: usize| {
        let t = i as f32 / steps as f32;
        let phase = t * p.turns * TAU + p.phase;
        let neck = 1. - t * p.taper * 0.68;
        let dx = neck * (0.07 + p.breadth * 0.38);
        let dz = neck * (0.07 + p.thickness * 1.5);
        let y = p.base_height * 0.8 + t * 0.91;
        // Sink the foot into the base and keep all its corners on it.
        let x = if i == 0 {
            0.
        } else {
            (0.12 + p.bend.abs()) * phase.sin()
        };
        let z = p.bend * phase.cos() * 0.85;
        [
            Vec3::new(x - dx, y, z - dz),
            Vec3::new(x + dx, y, z - dz),
            Vec3::new(x + dx, y, z + dz),
            Vec3::new(x - dx, y, z + dz),
        ]
        .map(|pt| pt * s)
    };
    let mut lo = section(0);
    g.metric_quad(lo, Vec3::NEG_Y);
    for i in 1..=steps {
        let hi = section(i);
        for (j, normal) in [Vec3::NEG_Z, Vec3::X, Vec3::Z, Vec3::NEG_X]
            .into_iter()
            .enumerate()
        {
            let k = (j + 1) % 4;
            g.metric_quad([lo[j], lo[k], hi[k], hi[j]], normal);
        }
        lo = hi;
    }
    g.metric_quad(lo, Vec3::Y);
}

/// Fit tube thickness to the realized bends, including the closed-loop seam.
/// A thick sweep around a narrow ellipse can invert its inner triangles even
/// when every centerline point and vertex stays inside the admitted envelope.
/// Tilted cross-sections must also stay above the sculpture's support plane.
fn sweep_radius(points: &[Vec3], desired: f32) -> f32 {
    let closed = points[0].distance_squared(*points.last().unwrap()) < 1e-12;
    let count = points.len() - usize::from(closed);
    let mut radius = desired;
    for i in 0..count {
        // Match Geometry::tube's endpoint and centered tangents. The vertical
        // extent of its circular cross-section is r * |tangent x up|,
        // independent of the transported frame or polygonal side count.
        let before = if closed {
            (i + count - 1) % count
        } else {
            i.saturating_sub(1)
        };
        let after = if closed {
            (i + 1) % count
        } else {
            (i + 1).min(count - 1)
        };
        let tangent = (points[after] - points[before]).normalize();
        let vertical_extent = tangent.cross(Vec3::Y).length();
        if vertical_extent > 1e-5 {
            radius = radius.min(points[i].y / vertical_extent * (1. - 4. * f32::EPSILON));
        }
    }
    let range = if closed { 0..count } else { 1..count - 1 };
    for i in range {
        let a = points[i] - points[(i + count - 1) % count];
        let b = points[(i + 1) % count] - points[i];
        let cosine = a.normalize().dot(b.normalize()).clamp(-0.9999, 1.);
        let tan_half = ((1. - cosine) / (1. + cosine)).sqrt();
        if tan_half > 1e-5 {
            radius = radius.min(0.20 * a.length().min(b.length()) / tan_half);
        }
    }
    radius
}

pub(crate) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = parameters_at(o, version);
    let s = o.size;
    let label = o.kind.class_name();
    let radius = s.min_element() * p.thickness;
    panel(
        a,
        o,
        p.base,
        label,
        [0., p.base_height * 0.5, 0.],
        [p.base_width.x, p.base_height, p.base_width.y],
    );
    if let Some(carving) = &p.carving {
        carving.build(a, p.surface);
        return;
    }
    match p.form {
        0 => {
            // Joined stone/ceramic totem: a visible spine supports each lobe.
            let at = |t: f32| {
                Vec3::new(
                    p.bend * (TAU * t).sin(),
                    0.10 + 0.78 * t,
                    p.bend * (TAU * t + p.phase).sin(),
                ) * s
            };
            // Lobe count must not undersample the curved armature. Sparse
            // samples can turn adjacent sweep frames through a large angle
            // and invert triangles in squat, wide sculptures.
            let spine_segments = (p.elements * 4).max(24);
            let pts: Vec<_> = (0..=spine_segments)
                .map(|i| at(i as f32 / spine_segments as f32))
                .collect();
            let radius = sweep_radius(&pts, radius);
            a.part(p.surface, label).tube(&pts, radius, 10);
            a.part(p.base, label).rod(
                Vec3::new(pts[0].x, s.y * p.base_height * 0.5, pts[0].z),
                pts[0],
                radius,
            );
            for i in 0..p.elements {
                let t = (i as f32 + 0.5) / p.elements as f32;
                a.part(p.surface, label).ellipsoid(
                    Vec3::new(
                        s.x * p.breadth * 0.70,
                        s.y * 0.36 / p.elements as f32,
                        s.z * p.breadth * 0.65,
                    ),
                    Transform::from_translation(at(t)),
                );
            }
        }
        1 => {
            // Welded continuous loop; depth undulation changes with the same curve.
            let pts: Vec<_> = (0..=48)
                .map(|i| {
                    let t = i as f32 / 48. * TAU;
                    Vec3::new(
                        p.breadth * t.sin(),
                        0.51 - 0.38 * t.cos(),
                        p.bend * (2. * t + p.phase).sin(),
                    ) * s
                })
                .collect();
            let radius = sweep_radius(&pts, radius);
            a.part(p.surface, label).tube(&pts, radius, 10);
            a.part(p.base, label).rod(
                Vec3::new(pts[0].x, s.y * p.base_height * 0.5, pts[0].z),
                pts[0],
                radius,
            );
        }
        2 if version >= 498 && o.variant != OUTDOOR => {
            folded_slab(a.part(p.surface, label), s, &p);
        }
        2 => {
            // A folded, faceted column, distinct from the rounded loop/totem.
            let pts: Vec<_> = (0..=p.elements)
                .map(|i| {
                    let t = i as f32 / p.elements as f32;
                    let phase = t * p.turns * TAU + p.phase;
                    Vec3::new(p.bend * phase.sin(), 0.12 + 0.74 * t, p.bend * phase.cos()) * s
                })
                .collect();
            let radius = sweep_radius(&pts, s.min_element() * p.breadth * 0.26);
            a.part(p.surface, label).tube(&pts, radius, 4);
            a.part(p.base, label).rod(
                Vec3::new(pts[0].x, s.y * p.base_height * 0.5, pts[0].z),
                pts[0],
                radius,
            );
        }
        3 => {
            // Turned solid form, with a neck and shoulder continuously controlled.
            let r = s.x.min(s.z) * p.breadth;
            a.part(p.surface, label).lathe(
                &[
                    (0., s.y * p.base_height),
                    (r * 0.45, s.y * p.base_height),
                    (r * 0.65, s.y * 0.16),
                    (r, s.y * 0.37),
                    (r * 0.87, s.y * 0.62),
                    (r * p.taper, s.y * 0.80),
                    (r * p.taper * 1.08, s.y * 0.95),
                    (0., s.y * 0.95),
                ],
                24,
                Transform::IDENTITY,
            );
        }
        4 => {
            // Cantilevered kinetic-style discs remain attached to their armature.
            let tilted = version >= 498 && o.variant != OUTDOOR;
            a.part(p.base, label).rod(
                Vec3::Y * s.y * p.base_height,
                Vec3::Y * s.y * 0.94,
                radius * 0.65,
            );
            for i in 0..p.elements {
                let t = (i as f32 + 0.5) / p.elements as f32;
                let angle = p.phase + t * p.turns * TAU;
                let center = if tilted {
                    let reach = 0.195 + p.breadth * 0.27;
                    Vec3::new(angle.cos() * reach, 0.15 + t * 0.68, angle.sin() * reach) * s
                } else {
                    Vec3::new(
                        angle.cos() * p.breadth * 0.65,
                        0.15 + t * 0.68,
                        angle.sin() * p.breadth * 0.65,
                    ) * s
                };
                a.part(p.base, label)
                    .rod(Vec3::new(0., center.y, 0.), center, radius * 0.50);
                let disc = a.part(p.surface, label);
                let tf = Transform::from_translation(center);
                if tilted {
                    // Pivot about the weld. Reserve separate height bands
                    // including the rim on low, densely spaced sculptures.
                    let pitch = s.y * 0.68 / p.elements as f32;
                    let r = s.x.min(s.z) * (0.119 + 0.038 * (p.phase + t * TAU).cos());
                    let rise = (pitch * 0.35 / r).min(1.12) * (p.phase + t * TAU * 1.27).sin();
                    let axis = Vec3::new(center.x, 0., center.z).normalize();
                    disc.ellipsoid(
                        Vec3::new(r, (r * 0.12).min(pitch * 0.07), r),
                        tf.with_rotation(Quat::from_axis_angle(axis, rise)),
                    );
                } else {
                    disc.ellipsoid(Vec3::new(s.x * 0.15, s.y * 0.022, s.z * 0.15), tf);
                }
            }
        }
        5 => {
            // Continuous freestanding arch, with both ends fixed into its base.
            let points: Vec<_> = (0..=40)
                .map(|i| {
                    let t = i as f32 / 40. * PI;
                    Vec3::new(
                        t.cos() * p.breadth.min(p.base_width.x * 0.45 - 0.015),
                        p.base_height + t.sin() * 0.86,
                        p.bend * (2. * t).sin(),
                    ) * s
                })
                .collect();
            a.part(p.surface, label).tube(
                &points,
                sweep_radius(
                    &points,
                    (s.min_element() * p.thickness * 1.5).min(s.y * (0.99 - p.base_height - 0.86)),
                ),
                8,
            );
        }
        6 => {
            // Stacked cubist volumes: adjacent layers overlap vertically and
            // remain tied to a central armature rather than levitating.
            let n = p.elements.min(6);
            let step = s.y * 0.82 / n as f32;
            a.part(p.base, label)
                .rod(Vec3::Y * s.y * p.base_height, Vec3::Y * s.y * 0.91, radius);
            for i in 0..n {
                let t = (i as f32 + 0.5) / n as f32;
                let angle = p.phase + t * p.turns * PI;
                let width = s.x.min(s.z) * (0.28 + p.breadth * (1. - t * p.taper));
                a.part(p.surface, label).cuboid(
                    Vec3::new(width, step * 1.03, width * (0.55 + p.taper * 0.4)),
                    width * 0.04,
                    Transform::from_xyz(
                        s.x * p.bend * t * 0.4,
                        s.y * 0.06 + step * (i as f32 + 0.5),
                        s.z * p.bend * t * 0.4,
                    )
                    .with_rotation(Quat::from_rotation_y(angle)),
                );
            }
        }
        7 => {
            // Welded branching construction. Every broad plate has a real strut.
            a.part(p.base, label)
                .rod(Vec3::Y * s.y * p.base_height, Vec3::Y * s.y * 0.92, radius);
            for i in 0..p.elements {
                let t = (i as f32 + 0.5) / p.elements as f32;
                let angle = p.phase + t * p.turns * TAU;
                let root = Vec3::Y * s.y * (0.10 + t * 0.63);
                let tip = root
                    + Vec3::new(
                        angle.cos() * s.x * 0.27,
                        s.y * 0.10,
                        angle.sin() * s.z * 0.27,
                    );
                a.part(p.surface, label).rod(root, tip, radius * 0.6);
                a.part(p.surface, label).ellipsoid(
                    // Rotating an anisotropic plate must not exchange the
                    // short reservation axis with the long object's radius.
                    Vec3::new(s.x.min(s.z) * 0.14, s.y * 0.04, s.x.min(s.z) * 0.08),
                    Transform::from_translation(tip).with_rotation(Quat::from_rotation_y(angle)),
                );
            }
        }
        _ => {
            // Radial sheet sculpture: taper, twist and spacing change its silhouette.
            a.part(p.base, label)
                .rod(Vec3::Y * s.y * p.base_height, Vec3::Y * s.y * 0.91, radius);
            for i in 0..p.elements {
                let t = (i as f32 + 0.5) / p.elements as f32;
                let breadth = s.x.min(s.z) * (0.38 + p.breadth * (PI * t).sin());
                a.part(p.surface, label).cuboid(
                    Vec3::new(
                        breadth,
                        s.y * 0.64 / p.elements as f32,
                        s.x.min(s.z) * p.thickness,
                    ),
                    0.002,
                    Transform::from_xyz(0., s.y * (0.13 + t * 0.73), 0.)
                        .with_rotation(Quat::from_rotation_y(p.phase + t * p.turns * TAU)),
                );
            }
        }
    }
}
