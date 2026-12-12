//! Projected garment patches. A turned collar stands over its seam and folds
//! back towards the chest at the free edge. Other applied details lie flat.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Profile {
    Applied(f32),
    Turned(f32),
}

impl Profile {
    fn minimum_segments(self) -> f32 {
        match self {
            Self::Turned(_) => 6.,
            Self::Applied(_) => 2.,
        }
    }

    fn height(self, u: f32, v: f32) -> f32 {
        match self {
            Self::Applied(lift) => lift * u * (1. - 0.4 * v),
            Self::Turned(roll) => {
                let ridge = 6.75 * v * (1. - v).powi(2);
                let span = 0.62 + 0.38 * 4.0 * u * (1. - u);
                // The projection already includes a 4 mm facing offset. Seat
                // the seam and the tip close to the support, leaving the roll proud.
                -0.002 + roll * ridge * span
            }
        }
    }

    fn uv(self, xy: Vec2) -> Vec2 {
        match self {
            Self::Applied(_) => xy * 0.4,
            Self::Turned(_) => Vec2::new(xy.y, xy.x.abs()) * 0.4,
        }
    }
}

pub(super) fn append(
    mesh: &mut HumanAssembly,
    surface: HumanSurface,
    outline: &[Vec2; 4],
    profile: Profile,
    sample: &impl Fn(Vec2) -> Option<ClothPoint>,
) {
    let n = (outline
        .iter()
        .enumerate()
        .map(|(i, p)| p.distance(outline[(i + 1) % 4]))
        .fold(0.0, f32::max)
        / 0.022)
        .ceil()
        .clamp(profile.minimum_segments(), 16.0) as usize;
    let mut points = Vec::with_capacity((n + 1) * (n + 1));
    for y in 0..=n {
        for x in 0..=n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let xy = outline[0]
                .lerp(outline[1], u)
                .lerp(outline[3].lerp(outline[2], u), v);
            let Some(mut point) = sample(xy) else {
                return;
            };
            point.position += point.normal * profile.height(u, v);
            points.push((point, xy));
        }
    }
    let g = mesh.part(surface);
    let base = g.positions.len() as u32;
    for &(p, xy) in &points {
        g.positions.push(p.position.to_array());
        g.normals.push([0.0; 3]);
        g.uvs.push(profile.uv(xy).to_array());
    }
    for y in 0..n {
        for x in 0..n {
            let i = (y * (n + 1) + x) as u32;
            for mut ids in [
                [i, i + 1, i + n as u32 + 2],
                [i, i + n as u32 + 2, i + n as u32 + 1],
            ] {
                let [a, b, c] = ids.map(|j| points[j as usize].0.position);
                let mut normal = (b - a).cross(c - a);
                if normal.dot(points[i as usize].0.normal) < 0.0 {
                    ids.swap(1, 2);
                    normal = -normal;
                }
                for j in ids {
                    let index = (base + j) as usize;
                    g.normals[index] = (Vec3::from_array(g.normals[index]) + normal).to_array();
                    g.indices.push(base + j);
                }
            }
        }
    }
    for (i, &(point, _)) in points.iter().enumerate() {
        g.normals[base as usize + i] = Vec3::from_array(g.normals[base as usize + i])
            .normalize_or(point.normal)
            .to_array();
    }
    mesh.record_bindings(
        surface,
        base as usize,
        points.iter().map(|(p, _)| p.binding),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn turned_wing_has_a_supported_seam_and_tip_and_an_outward_facing_roll() {
        let rotation = Quat::from_euler(EulerRot::XYZ, 0.47, -0.33, 0.14);
        let normal = rotation * Vec3::NEG_Z;
        let outline = [
            Vec2::new(0.008, 0.93),
            Vec2::new(0.065, 0.98),
            Vec2::new(0.076, 0.964),
            Vec2::new(0.027, 0.894),
        ];
        let mut mesh = HumanAssembly::default();
        let support = |xy: Vec2| {
            Some(ClothPoint {
                position: rotation * xy.extend(0.) + 0.004 * normal,
                normal,
                binding: None,
            })
        };
        append(
            &mut mesh,
            HumanSurface::Top,
            &outline,
            Profile::Turned(0.012),
            &support,
        );
        let g = &mesh.parts[&HumanSurface::Top];
        let n = g.positions.len().isqrt() - 1;
        let mut peak = 0.0_f32;
        for (i, p) in g.positions.iter().enumerate() {
            let height = Vec3::from_array(*p).dot(normal);
            assert!((0.00199..=0.01401).contains(&height));
            if i / (n + 1) == 0 || i / (n + 1) == n {
                assert!((height - 0.002).abs() < 1e-6);
            }
            peak = peak.max(height);
            assert!(Vec3::from_array(g.normals[i]).dot(normal) > 0.25);
        }
        assert!(peak > 0.013);
        assert_eq!(g.indices.len(), n * n * 6);
    }
}
