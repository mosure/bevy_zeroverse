//! An arch is a convex opening removed from a wall. A projecting lining
//! occupies the difference of two nested openings. Intersect both with the
//! very same chords used by the mesh, in room metres.

use super::*;

#[derive(Clone, Copy)]
pub(crate) struct ArchCut {
    hole: Vec2,
    limit: Option<Vec2>,
    spring: f32,
    along_z: bool,
}

impl Arch {
    pub(crate) fn optical_parts(
        self,
        w: &Partition,
        height: f32,
        mut emit: impl FnMut(Vec3, Vec3, ArchCut, &'static str),
    ) {
        let mut layer = |hole, limit, depth, top, label| {
            let center = w.position(w.door_center, top * 0.5);
            let size = w.size(self.outer.x * 2., top, depth);
            let cut = ArchCut {
                hole,
                limit,
                spring: self.spring - center.y,
                along_z: w.axis == 0,
            };
            emit(center, size, cut, label);
        };
        if let Some(lining) = self.lining {
            layer(self.outer, None, w.thickness, height, "wall");
            layer(
                self.inner,
                Some(self.outer),
                w.thickness + 2. * lining.projection,
                self.spring + self.outer.y,
                "door_frame",
            );
        } else {
            layer(self.inner, None, w.thickness, height, "wall");
        }
    }
}

impl ArchCut {
    /// The slab intersection is already clipped against both faces. Rays at
    /// eye level need only the two straight jamb planes. Test the crown
    /// only for a ray reaching above the spring within that slab.
    pub(crate) fn first_surface(
        self,
        position: Vec3,
        direction: Vec3,
        slab: (f32, f32),
    ) -> Option<f32> {
        let project = |p: Vec3| Vec2::new(if self.along_z { p.z } else { p.x }, p.y);
        let start = project(position) - Vec2::Y * self.spring;
        let delta = project(direction);
        let solid = if let Some(outer) = self.limit {
            clip(outer, start, delta, slab)?
        } else {
            slab
        };
        match clip(self.hole, start, delta, solid) {
            Some((a, b)) if a == solid.0 => (b < solid.1).then_some(b),
            _ => Some(solid.0),
        }
    }
}

fn clip(
    radii: Vec2,
    start: Vec2,
    delta: Vec2,
    (mut near, mut far): (f32, f32),
) -> Option<(f32, f32)> {
    if delta.x.abs() < 1e-7 {
        if start.x.abs() > radii.x {
            return None;
        }
    } else {
        let a = (-radii.x - start.x) / delta.x;
        let b = (radii.x - start.x) / delta.x;
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far {
            return None;
        }
    }
    if start.y + delta.y * if delta.y > 0. { far } else { near } > 0. {
        let p = start / radii;
        let d = delta / radii;
        let a = p + d * near;
        let b = p + d * far;
        // Reject the part of the header strictly above the entire
        // opening. Inside, every chord clears the inscribed circle.
        // Convexity makes the two endpoints sufficient in either case.
        // Keep a guard band around both tests for grazing sightlines.
        const HALF_ANGLE: f32 = std::f32::consts::FRAC_PI_2 / STEPS as f32;
        const INSIDE: f32 = 1. - HALF_ANGLE * HALF_ANGLE - 0.001;
        if a.y.min(b.y) > 1.001 {
            return None;
        }
        let inside = |v: Vec2| Vec2::new(v.x, v.y.max(0.)).length_squared() < INSIDE;
        if !inside(a) || !inside(b) {
            return clip_chords(p, d, near, far);
        }
    }
    Some((near, far))
}

fn clip_chords(p: Vec2, d: Vec2, mut near: f32, mut far: f32) -> Option<(f32, f32)> {
    for &n in planes() {
        let gap = 1. - p.dot(n);
        let velocity = d.dot(n);
        if velocity.abs() < 1e-7 {
            if gap < 0. {
                return None;
            }
        } else if velocity > 0. {
            far = far.min(gap / velocity);
        } else {
            near = near.max(gap / velocity);
        }
        if near > far {
            return None;
        }
    }
    Some((near, far))
}

/// Unit semicircle chord normals scaled so that both endpoints have dot
/// product one. Shared across rooms, axes, widths and arch heights.
fn planes() -> &'static [Vec2; STEPS] {
    static PLANES: OnceLock<[Vec2; STEPS]> = OnceLock::new();
    PLANES.get_or_init(|| {
        let p = arc();
        std::array::from_fn(|i| (p[i] + p[i + 1]) / (1. + p[i].dot(p[i + 1])))
    })
}

#[cfg(test)]
#[test]
fn crown_shortcuts_match_all_chord_intersections() {
    let mut rng = stream(793, 530);
    // The x-clipped ray interval is already inside the two jambs. Exercise
    // rays wholly under the arch, wholly above it and grazing its apex.
    let mut hits = 0;
    for sample in 0..16384 {
        let radii = Vec2::new(rng.random_range(0.42..1.6), rng.random_range(0.14..0.62));
        let mut endpoint = || {
            let x: f32 = rng.random_range(-0.995..0.995);
            let y = if sample % 3 == 0 {
                (1. - x * x).sqrt() + rng.random_range(-0.01..0.01)
            } else {
                rng.random_range(-0.6..2.4)
            };
            radii * Vec2::new(x, y)
        };
        let lo = endpoint();
        let hi = endpoint();
        let p = lo - (hi - lo) * 3.;
        let d = hi - lo;
        let fast = clip(radii, p, d, (3., 4.));
        let exact = clip_chords(p / radii, d / radii, 3., 4.);
        assert_eq!(fast, exact, "radii={radii:?} from {lo:?} to {hi:?}");
        hits += usize::from(fast.is_some());
    }
    assert!(hits > 2000 && hits < 15000);
}
