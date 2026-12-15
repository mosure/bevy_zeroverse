//! The contact point of a rolling rigid shoe lies on the lower convex hull of
//! its sagittal outline. As the active vertex changes, the distance between
//! consecutive contact points on the floor equals the length of that edge.
use super::*;
use crate::scene::procedural_indoor::humans::activity::binding::shoe_side;

struct Corner {
    point: Vec2, // forward-back coordinate z, then height y, relative to the ankle
    angle: f32,
    arc: f32,
}
pub(super) struct Sole {
    outline: Vec<Corner>,
    flat_pitch: f32,
    flat: (Vec3, Quat),
    origin_z: f32,
    pub(super) medial_width: f32,
}
impl Sole {
    pub(super) fn fit_pair(body: &HumanAssembly, shoe_yaws: Option<[f32; 2]>) -> [Self; 2] {
        let ankles = [body.local_joints[15], body.local_joints[19]];
        let mut points = [Vec::new(), Vec::new()];
        let mut medial = [0.0_f32; 2];
        let yaw = shoe_yaws.map(|q| q.map(f32::sin_cos));
        if let Some(mesh) = body
            .parts
            .get(&HumanSurface::Sole)
            .or_else(|| body.parts.get(&HumanSurface::Shoes))
        {
            for &p in &mesh.positions {
                let p = Vec3::from_array(p);
                let side = shoe_side(p, ankles);
                let d = p - ankles[side];
                let lateral = yaw.map_or(d.x, |a| a[side].1 * d.x + a[side].0 * d.z);
                medial[side] = medial[side].max(if side == 0 { lateral } else { -lateral });
                points[side].push(Vec2::new(d.z, d.y));
            }
        }
        std::array::from_fn(|i| {
            let mut points = std::mem::take(&mut points[i]);
            if points.is_empty() {
                let toe = body.local_joints[16 + 4 * i] - ankles[i];
                points.extend([
                    Vec2::new(toe.z, -ankles[i].y),
                    Vec2::new(-0.25 * toe.z, -ankles[i].y),
                ]);
            }
            Self::new(points, medial[i])
        })
    }
    fn new(mut points: Vec<Vec2>, medial_width: f32) -> Self {
        points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        points.dedup_by(|a, b| a.x == b.x);
        let mut hull: Vec<Vec2> = Vec::new();
        for p in points {
            while hull.len() >= 2 {
                let b = hull[hull.len() - 1];
                let a = hull[hull.len() - 2];
                if (b - a).perp_dot(p - b) > 0. {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        // A fitted still pose can have a raised heel. Use the slope through
        // the central outsole as neutral, away from the curved toe and heel.
        let front = hull[0].x;
        let length = hull.last().unwrap().x - front;
        let height = |z: f32| {
            let i = hull.partition_point(|p| p.x < z);
            if i == 0 {
                return hull[0].y;
            }
            let a = hull[i - 1];
            let b = hull[i];
            a.y + (b.y - a.y) * ((z - a.x) / (b.x - a.x))
        };
        let flat_pitch = if length > 0.001 {
            (height(front + 0.65 * length) - height(front + 0.35 * length))
                .atan2(0.30 * length)
                .clamp(-0.48, 0.48)
        } else {
            0.
        };
        let mut outline = Vec::with_capacity(hull.len());
        let mut arc = 0.;
        for (i, &point) in hull.iter().enumerate() {
            let angle = if i == 0 {
                -PI
            } else {
                let edge = point - hull[i - 1];
                arc += edge.length();
                edge.y.atan2(edge.x)
            };
            outline.push(Corner { point, angle, arc });
        }
        let flat = &outline[outline.partition_point(|p| p.angle <= flat_pitch) - 1];
        let (sin, cos) = flat_pitch.sin_cos();
        let origin_z = flat.point.x * cos + flat.point.y * sin - flat.arc;
        let flat_height = flat.point.x * sin - flat.point.y * cos;
        Self {
            flat: (Vec3::Y * flat_height, Quat::from_rotation_x(flat_pitch)),
            outline,
            flat_pitch,
            origin_z,
            medial_width,
        }
    }
    /// Offset from the flat footprint and rotation to apply to the fitted foot.
    pub(super) fn roll(&self, pitch: f32) -> (Vec3, Quat) {
        if pitch == 0. {
            return self.flat;
        }
        let angle = self.flat_pitch + pitch;
        let p = &self.outline[self.outline.partition_point(|p| p.angle <= angle) - 1];
        let (sin, cos) = angle.sin_cos();
        let y = p.point.x * sin - p.point.y * cos;
        let z = self.origin_z + p.arc - (p.point.x * cos + p.point.y * sin);
        (Vec3::new(0., y, z), Quat::from_rotation_x(angle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bevels_transfer_contact_continuously_with_a_fixed_ground_pivot() {
        // A pitched bind pose with a raised toe and a bevel at the rear.
        let bind = Quat::from_rotation_x(-0.21);
        let v: Vec<_> = [
            (-0.16, -0.07),
            (-0.12, -0.08),
            (0.045, -0.08),
            (0.083, -0.074),
            (0.09, -0.060),
        ]
        .into_iter()
        .map(|(z, y)| bind * Vec3::new(0., y, z))
        .collect();
        let sole = Sole::new(v.iter().map(|p| Vec2::new(p.z, p.y)).collect(), 0.05);
        assert!((sole.flat_pitch - 0.21).abs() < 1e-5);
        let mut visited = std::collections::BTreeSet::new();
        let mut previous: Option<(usize, Vec3)> = None;
        for j in -500..=500 {
            let (offset, q) = sole.roll(j as f32 * 0.001);
            let feet: Vec<_> = v.iter().map(|&p| offset + q * p).collect();
            let i = (0..feet.len())
                .min_by(|&a, &b| feet[a].y.total_cmp(&feet[b].y))
                .unwrap();
            assert!(feet[i].y.abs() < 1e-6);
            visited.insert(i);
            if let Some((old, point)) = previous {
                if i == old {
                    assert!(feet[i].distance(point) < 1e-6);
                } else {
                    // The old contact lifts as the shoe turns about the new one.
                    assert!((feet[old].z - point.z).abs() < 1e-6);
                    assert!(feet[old].y <= v[old].distance(v[i]) * 0.00101 + 1e-6);
                }
            }
            previous = Some((i, feet[i]));
        }
        assert!(visited.len() >= 4, "only {visited:?} supported the sole");
    }
}
