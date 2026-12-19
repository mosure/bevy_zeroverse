//! True silhouettes, without alpha-tested cutouts or camera-facing cards.
//! Leaf proportions belong to the tree. The shoot still chooses its own
//! size, twist and approach to the twig.
use super::*;

pub(super) struct Form {
    stretch: f32,
    center: f32,
    skew: f32,
    fold: f32,
    // Distance along the midrib and half-width relative to a diamond.
    basal: Vec2,
    apical: Vec2,
}

impl Form {
    pub(super) fn sample(tree: &Canopy, fall: f32) -> Option<Self> {
        if tree.habit == Habit::Conifer {
            return None;
        }
        let stock = tree.planting?;
        let mut r = stream(tree.seed, u64::from_le_bytes(*b"LeafEdge"));
        let stretch = match stock {
            Collection::Woodland => r.random_range(1.03..1.25),
            Collection::Tropical => r.random_range(1.06..1.34),
            Collection::DryGarden => r.random_range(1.14..1.42),
        } + fall * 0.48;
        // Ovate and obovate blades carry their widest point on opposite
        // ends of the midrib. Normalise the area of the two trapezoids
        // and end triangles to keep the original light interception.
        let center = r.random_range(0.36..0.61);
        let band = r.random_range(0.126..0.203);
        let bias = (0.5 - center) * 1.43;
        let k = 1. / (1. + 2. * band + bias * (2. * center - 1.));
        Some(Self {
            stretch,
            center,
            skew: r.random_range(-0.094..0.094),
            fold: r.random_range(0.13..0.46),
            basal: Vec2::new(center - band, (1. + bias) * k),
            apical: Vec2::new(center + band, (1. - bias) * k),
        })
    }

    pub(super) fn length(&self, tree: &Canopy, shoot: [Vec3; 3], reach: f32) -> f32 {
        let [a, b, c] = shoot.map(|p| p.y - tree.root.y);
        let head = tree.height - a.max(b).max(c);
        let low = a.min(b).min(c) - (tree.clear_stem - 0.045) * tree.height;
        (reach * self.stretch)
            .min(tree.radius * 0.148)
            .min(0.94 * head.min(low))
    }
}

/// The centre crease runs from the exact attachment point to the tip.
/// Give larger leaves a second pair of shoulders at the same four-triangle
/// cost as the previous bent diamond. Narrow blades use just two triangles.
pub(super) fn emit(
    g: &mut Geometry,
    base: Vec3,
    tip: Vec3,
    width: f32,
    twist: f32,
    form: Option<&Form>,
) {
    let dir = (tip - base).normalize();
    let tangent = dir
        .cross(Vec3::Y)
        .try_normalize()
        .unwrap_or_else(|| dir.any_orthonormal_vector());
    let side = Quat::from_axis_angle(dir, twist) * tangent;
    let up = side.cross(dir);
    let Some(f) = form else {
        compact(g, base, tip, side, up, width);
        return;
    };

    let left = (side - up * f.fold) * width;
    let right = (-side - up * f.fold) * width;
    if width < 0.063 {
        let a = f.center + f.skew;
        let b = f.center - f.skew;
        append_leaf_patch(
            g,
            [
                base,
                base.lerp(tip, a) + left,
                tip,
                base.lerp(tip, b) + right,
            ],
            [[0.5, 0.], [1., a], [0.5, 1.], [0., b]],
            &[0, 1, 2, 0, 2, 3],
        );
        return;
    }
    let Vec2 { x: a, y: w } = f.basal;
    let Vec2 { x: b, y: v } = f.apical;
    let near = base.lerp(tip, a);
    let far = base.lerp(tip, b);
    append_leaf_patch(
        g,
        [
            base,
            near + left * w,
            far + left * v,
            tip,
            far + right * v,
            near + right * w,
        ],
        [[0.5, 0.], [1., a], [1., b], [0.5, 1.], [0., b], [0., a]],
        &[0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5],
    );
}

/// Terminal buds, conifers and earlier serialized plantings.
fn compact(g: &mut Geometry, base: Vec3, tip: Vec3, side: Vec3, up: Vec3, width: f32) {
    let middle = base.lerp(tip, 0.48);
    // A narrow blade only needs the two faces meeting along its midrib.
    // Keep the curved rib on the largest broad leaves. Both use the same
    // outline from every camera, including for depth and shadows.
    if width < 0.063 {
        let edge = middle - up * (0.3 * width);
        append_leaf_patch(
            g,
            [base, edge + side * width, tip, edge - side * width],
            [[0.5, 0.], [1., 0.48], [0.5, 1.], [0., 0.48]],
            &[0, 1, 2, 0, 2, 3],
        );
        return;
    }
    append_leaf_patch(
        g,
        [
            base,
            middle + side * width,
            middle + up * (0.30 * width),
            middle - side * width,
            tip,
        ],
        [[0.5, 0.], [1., 0.48], [0.5, 0.48], [0., 0.48], [0.5, 1.]],
        &[0, 1, 2, 0, 2, 3, 1, 4, 2, 2, 4, 3],
    );
}

#[cfg(test)]
#[test]
fn courtyard_blades_have_attached_tips_varied_shoulders_and_consistent_veins() {
    let mut basal = 0;
    let mut apical = 0;
    let mut range = [f32::MAX, 0.0_f32];
    let mut g = Geometry::default();
    for seed in 0..96 {
        let planting = [
            Collection::Tropical,
            Collection::Woodland,
            Collection::DryGarden,
        ][seed as usize % 3];
        let tree = Canopy {
            root: Vec3::ZERO,
            height: 4.,
            radius: 1.4,
            habit: Habit::Vase,
            clear_stem: 0.35,
            narrow: 0.85,
            seed,
            planting: Some(planting),
            yaw: 0.,
        };
        let f = Form::sample(&tree, 0.18).unwrap();
        basal += usize::from(f.basal.y > f.apical.y);
        apical += usize::from(f.apical.y > f.basal.y);
        range[0] = range[0].min(f.center);
        range[1] = range[1].max(f.center);
        for (width, cost) in [(0.028, 2), (0.072, 4)] {
            let base = Vec3::new(-0.16, 1.94, 0.25);
            let tip = base + Vec3::new(0.12, 0.08, -0.09);
            let start = g.positions.len();
            let first = g.indices.len();
            emit(&mut g, base, tip, width, seed as f32 * 0.11, Some(&f));
            let vertices = &g.positions[start..];
            assert_eq!(vertices.len(), cost + 2);
            assert_eq!(vertices[0], base.to_array());
            assert_eq!(vertices[1 + cost / 2], tip.to_array());
            assert_eq!(g.uvs[start], [0.5, 0.]);
            assert_eq!(g.uvs[start + 1 + cost / 2], [0.5, 1.]);
            let mut normal = Vec3::ZERO;
            assert_eq!(g.indices.len() - first, 3 * cost);
            for tri in g.indices[first..].as_chunks::<3>().0 {
                let [p, q, s] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let n = (q - p).cross(s - p);
                assert!(tri
                    .iter()
                    .all(|&i| Vec3::from_array(g.normals[i as usize]).dot(n) > 0.));
                normal += n;
            }
            // The projected area is stable across shoulder positions and folds.
            assert!((0.5 * normal.length() - width * base.distance(tip)).abs() < 1e-6);
        }
    }
    assert!(basal >= 23 && apical >= 23 && range[1] - range[0] > 0.22);
}
