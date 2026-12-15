//! Reuse each intersecting cable's world-space samples and capsule clearance
//! throughout a route check. Clearance uses both jackets symmetrically.
use super::*;

/// Broad phase for the polyline. Count touching faces, and retain a small
/// guard for the rounding difference between room and cable coordinates.
/// The segment tests below remain authoritative at every contact.
pub(super) fn route_blocked(
    path: &[Vec3],
    radius: f32,
    columns: &[(Vec3, Vec3)],
    humans: &[(Vec3, Vec3, f32)],
) -> bool {
    let (min, max) = path.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), &p| (min.min(p), max.max(p)),
    );
    let nearby = |lo: Vec3, hi: Vec3| min.cmple(hi + 0.0001).all() && max.cmpge(lo - 0.0001).all();
    columns.iter().any(|&(a, b)| {
        let (lo, hi) = (a - radius, b + radius);
        nearby(lo, hi)
            && path
                .windows(2)
                .any(|p| segment_hits_box(p[0], p[1], lo, hi))
    }) || humans.iter().any(|&(a, b, r)| {
        let reach = r + radius;
        nearby(a.min(b) - reach, a.max(b) + reach)
            && path.windows(2).any(|p| {
                wires::segment_distance_squared(p[0], p[1], a, b) <= f64::from(reach).powi(2)
            })
    })
}

pub(super) enum Peer<F> {
    Rigid(F),
    Wire(Wire),
}

pub(super) struct Wire {
    lo: Vec3,
    hi: Vec3,
    points: Option<Vec<Vec3>>,
    gap_squared: f64,
    plug: Option<(Vec3, Vec3)>,
}
impl Wire {
    pub fn new(other: &IndoorObject, radius: f32) -> Self {
        let (lo, hi) = other.bounds();
        let tf = other.transform();
        let gap = f64::from(radius + wires::bound_radius(other));
        Self {
            lo: lo - radius,
            hi: hi + radius,
            points: other
                .cable_path
                .as_ref()
                .map(|path| path.iter().map(|&p| tf.transform_point(p)).collect()),
            gap_squared: gap * gap,
            plug: wires::MainsPlug::world(other).map(|plug| {
                let (lo, hi) = plug.bounds();
                (lo - radius, hi + radius)
            }),
        }
    }
    pub fn hits(&self, start: Vec3, end: Vec3) -> bool {
        if start.min(end).cmpgt(self.hi).any() || start.max(end).cmplt(self.lo).any() {
            return false;
        }
        if self
            .plug
            .is_some_and(|(lo, hi)| segment_hits_box(start, end, lo, hi))
        {
            return true;
        }
        self.points.as_ref().is_none_or(|points| {
            points.windows(2).any(|seg| {
                wires::segment_distance_squared(start, end, seg[0], seg[1]) <= self.gap_squared
            })
        })
    }
}

pub(super) fn overlaps((a, b): (Vec3, Vec3), (c, d): (Vec3, Vec3)) -> bool {
    a.cmplt(d).all() && b.cmpgt(c).all()
}

pub(super) fn plug_clear(
    scene: &IndoorManifest,
    cable: &IndoorObject,
    plug: wires::MainsPlug,
    target: &IndoorObject,
    columns: &[(Vec3, Vec3)],
    humans: &[(Vec3, Vec3, f32)],
) -> bool {
    let bounds = plug.bounds();
    let (lo, hi) = bounds;
    if columns.iter().any(|&b| overlaps(bounds, b))
        || humans
            .iter()
            .any(|&(a, b, r)| segment_hits_box(a, b, lo - r, hi + r))
    {
        return false;
    }
    let edges = plug.outer_edges();
    for (a, b) in edges {
        if scene.envelope.as_ref().map_or_else(
            || {
                [a, b]
                    .iter()
                    .any(|p| p.xz().abs().cmpgt(scene.room_size.xz() * 0.5).any())
            },
            |env| {
                !super::super::super::envelope::polygon::segment_inside(
                    &env.footprint,
                    a.xz(),
                    b.xz(),
                    0.,
                )
            },
        ) || [a, (a + b) * 0.5, b]
            .iter()
            .any(|p| p.y < scene.floor_height(p.xz()) || p.y > scene.ceiling_height(p.xz()))
        {
            return false;
        }
    }
    !scene.objects.iter().any(|other| {
        if other.id == cable.id || other.id == target.id || !overlaps(bounds, other.bounds()) {
            return false;
        }
        if other.kind != ObjectKind::Cable {
            return true;
        }
        if wires::MainsPlug::world(other).is_some_and(|p| overlaps(bounds, p.bounds())) {
            return true;
        }
        let tf = other.transform();
        let r = wires::bound_radius(other);
        other.cable_path.as_ref().is_none_or(|path| {
            path.windows(2).any(|s| {
                segment_hits_box(
                    tf.transform_point(s[0]),
                    tf.transform_point(s[1]),
                    lo - r,
                    hi + r,
                )
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyline_filter_matches_exhaustive_slab_and_capsule_tests() {
        use rand::Rng;
        let mut rng = stream(480235, 502);
        let mut accepted = 0;
        let mut rejected = 0;
        for _ in 0..2048 {
            let mut next = || {
                Vec3::new(
                    rng.random_range(-1.0..1.),
                    rng.random_range(-1.0..1.),
                    rng.random_range(-1.0..1.),
                )
            };
            let path: [Vec3; 6] = std::array::from_fn(|_| next());
            let columns: [(Vec3, Vec3); 3] = std::array::from_fn(|_| {
                let a = next();
                (a, a + Vec3::splat(0.20))
            });
            let people: [(Vec3, Vec3, f32); 3] = std::array::from_fn(|_| (next(), next(), 0.06));
            let r = 0.004;
            let exact = path.windows(2).any(|seg| {
                columns
                    .iter()
                    .any(|&(lo, hi)| segment_hits_box(seg[0], seg[1], lo - r, hi + r))
                    || people.iter().any(|&(a, b, rr)| {
                        wires::segment_distance_squared(seg[0], seg[1], a, b)
                            <= f64::from(rr + r).powi(2)
                    })
            });
            assert_eq!(route_blocked(&path, r, &columns, &people), exact);
            if exact {
                rejected += 1
            } else {
                accepted += 1
            }
        }
        assert!(accepted > 256 && rejected > 256);
    }

    #[test]
    fn a_touching_wire_and_interior_bend_remain_obstacles() {
        let path = [Vec3::ZERO, Vec3::Y, Vec3::X];
        // Binary fractions for exact contact.
        let r = 1. / 256.;
        let low = Vec3::new(-1., 1. + r, -1.);
        assert!(route_blocked(&path, r, &[(low, Vec3::splat(2.))], &[]));
        let limb = [(
            Vec3::new(-0.5, 1.0 + 3. * r, 0.),
            Vec3::new(0.5, 1.0 + 3. * r, 0.),
            2. * r,
        )];
        assert!(route_blocked(&path, r, &[], &limb));
        assert!(!route_blocked(&path, r * 0.5, &[], &limb));
    }
}
