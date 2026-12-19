//! Optical cross-checks against the same physical tree viewed from different cameras.
use super::*;
use crate::{
    render::semantic::SemanticLabel, sample::View, scene::procedural_indoor::envelope::ray_triangle,
};

pub(crate) fn wall_mesh(
    o: &crate::scene::procedural_indoor::layout::IndoorObject,
    version: u32,
) -> Vec<[Vec3; 3]> {
    let tf = o.transform();
    let mut mesh = Assembly::default();
    super::super::build_at_version(&mut mesh, o, version);
    mesh.parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| t.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize]))))
        })
        .collect()
}

pub(crate) fn wall_depth(
    view: &View,
    o: &crate::scene::procedural_indoor::layout::IndoorObject,
    mesh: &[[Vec3; 3]],
) -> (usize, usize, usize) {
    let tf = o.transform();
    check_plant_depth(view, mesh, |point| {
        let p = tf.rotation.inverse() * (point - o.position);
        (p - Vec3::Y * (o.size.y * 0.5))
            .abs()
            .cmple(o.size * 0.5 + Vec3::splat(0.0006))
            .all()
    })
}

pub(crate) fn triangles(tree: Canopy) -> Vec<[Vec3; 3]> {
    let mut mesh = Assembly::default();
    tree.build(&mut mesh);
    mesh.parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|ids| ids.map(|i| Vec3::from_array(g.positions[i as usize])))
        })
        .collect()
}

// Restrict the independent triangle oracle to plant pixels reconstructed in
// this tree's upper crown. The understory and the far side of the site also
// carry the plant label. Treat pixel edges in the same way as the rasterizer.
pub(crate) fn check_depth(
    view: &View,
    tree: Canopy,
    triangles: &[[Vec3; 3]],
) -> (usize, usize, usize) {
    check_plant_depth(view, triangles, |position| {
        let local = position - tree.root;
        (tree.clear_stem * tree.height..=tree.height + 0.01).contains(&local.y)
            && local.xz().length() < tree.radius + 0.01
    })
}

// Select rays in world space so the oracle also works for rotated planters.
pub(crate) fn check_plant_depth(
    view: &View,
    triangles: &[[Vec3; 3]],
    inside: impl Fn(Vec3) -> bool,
) -> (usize, usize, usize) {
    let label = SemanticLabel::Plant.color().to_linear().to_f32_array();
    let k = view.calibration.as_ref().unwrap();
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let eye = world.w_axis.truncate();
    let [w, h] = k.image_size.map(|n| n as usize);
    let depths = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let colors = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
    let mut hits = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if labels[i] != label {
                continue;
            }
            let pixel = [x as f32 + 0.5, y as f32 + 0.5];
            let depth = depths[i][0];
            let point = Vec3::from_array(k.unproject(pixel, depth).unwrap());
            if inside(world.transform_point3(point)) {
                assert!(colors[i].iter().all(|v| v.is_finite()));
                hits.push((world.transform_vector3(point).normalize(), point.length()));
            }
        }
    }
    let mut matched = 0;
    let mut checked = 0;
    for &(dir, measured) in hits.iter().step_by(hits.len().div_ceil(64).max(1)) {
        checked += 1;
        let nearest = triangles
            .iter()
            .filter_map(|&tri| ray_triangle(eye, dir, tri))
            .min_by(f32::total_cmp);
        matched += usize::from(nearest.is_some_and(|t| (t - measured).abs() < 0.012));
    }
    (hits.len(), checked, matched)
}

/// Rays through the middle of the projected crown that miss every leaf and
/// limb should be able to return the scene behind it, even inside its outline.
pub(crate) fn background_in_gaps(view: &View, tree: Canopy, triangles: &[[Vec3; 3]]) -> usize {
    let k = view.calibration.as_ref().unwrap();
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let eye = world.w_axis.truncate();
    let camera = world.inverse();
    let right = world.x_axis.truncate();
    let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let [w, h] = k.image_size;
    let mut gaps = 0;
    for row in 0..7 {
        for col in -3..=3 {
            let y = tree.clear_stem + (0.17 + row as f32 * 0.11) * (1. - tree.clear_stem);
            let target =
                tree.root + Vec3::Y * (y * tree.height) + right * (col as f32 * 0.18 * tree.radius);
            let Some([x, y]) = k.project(camera.transform_point3(target).to_array()) else {
                continue;
            };
            if !(0.0..w as f32).contains(&x) || !(0.0..h as f32).contains(&y) {
                continue;
            }
            let pixel = [x.floor() + 0.5, y.floor() + 0.5];
            let d = depth[y as usize * w as usize + x as usize][0];
            let Some(p) = k.unproject(pixel, d) else {
                continue;
            };
            let p = world.transform_point3(Vec3::from_array(p));
            // A foreground wall can hide the tree at a real window. Count
            // only reconstructed background beyond the whole planting volume.
            let center = tree.root + Vec3::Y * (0.5 * tree.height);
            if eye.distance(p) <= eye.distance(center) + tree.radius.hypot(0.5 * tree.height) {
                continue;
            }
            let ray = (p - eye).normalize();
            if !triangles
                .iter()
                .any(|&tri| ray_triangle(eye, ray, tri).is_some())
            {
                gaps += 1;
            }
        }
    }
    gaps
}
