//! A footrest is welded between the two front uprights. The supports tuck
//! inward above that joint on rounded seats, clear of the edge of the pad.
use super::super::runners::{rounded_side, tube_glide, PATH_NODES};
use super::*;

struct Sled {
    half_span: f32,
    tube: f32,
    sole: f32,
    glide_z: f32,
    length: f32,
    path: [Vec3; PATH_NODES + 2],
}

impl Sled {
    fn fit(p: &StoolProgram, radius: f32, seed: u64, bearing: Option<&CushionSurface>) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"SledTube"));
        let tube: f32 = r.random_range(0.011..0.016);
        let sole = r.random_range(0.004..0.009);
        let floor = sole + tube;
        let rail = p.footrest_height_m;
        let half_span = radius * 0.66;
        let depth = radius * p.seat_aspect;
        let z = 0.65 * depth;
        // The bend is tangent to a straight bearing and clears the weld on
        // low stools. Never run a glide around a corner.
        let bend = (tube * r.random_range(2.15..3.35))
            .min(0.50 * z)
            .min(rail - floor - 0.004);
        let straight = z - bend;
        let length = (straight * r.random_range(0.42..0.69)).min(0.058);
        let glide_z = straight * r.random_range(0.48..0.635);
        let tuck = (3.3 - p.seat_roundness).clamp(0., 1.) * 0.14;
        let mount_z = z - depth * tuck;
        let top = p.socket_height(Vec2::new(half_span, mount_z), bearing);
        let front = Vec3::new(0., floor, -z);
        let rear = front.with_z(z);
        let rise = (rail + 0.024).max(floor + 2.5 * bend);
        let mut path = [Vec3::ZERO; PATH_NODES + 2];
        path[1..=PATH_NODES].copy_from_slice(&rounded_side(
            [front.with_y(rise), front, rear, rear.with_y(rise)],
            bend,
            f32::INFINITY,
        ));
        path[0] = Vec3::new(0., top, -mount_z);
        path[PATH_NODES + 1] = Vec3::new(0., top, mount_z);
        Self {
            half_span,
            tube,
            sole,
            glide_z,
            length,
            path,
        }
    }
}

pub(super) fn build(
    a: &mut Assembly,
    p: &StoolProgram,
    radius: f32,
    seed: u64,
    bearing: Option<&CushionSurface>,
) {
    let fit = Sled::fit(p, radius, seed, bearing);
    let mut runner = Geometry::default();
    runner.planar_tube(&fit.path, fit.tube, 12, Vec3::X);
    let mut pad = Geometry::default();
    pad.reserve_first_quads(26);
    tube_glide(&mut pad, 0., 0., fit.length, fit.tube, fit.sole);
    let glides = a.part(Surface::Rubber, "chair");
    glides.reserve_mesh(4 * pad.positions.len(), 4 * pad.indices.len());
    for x in [-fit.half_span, fit.half_span] {
        for z in [-fit.glide_z, fit.glide_z] {
            glides.append_translated(&pad, Vec3::new(x, 0., z), Vec2::ZERO);
        }
    }
    let frame = a.part(p.frame, "chair");
    frame.reserve_mesh(
        2 * runner.positions.len() + 126,
        2 * runner.indices.len() + 240,
    );
    for x in [-fit.half_span, fit.half_span] {
        frame.append_translated(&runner, Vec3::X * x, Vec2::ZERO);
    }
    let bar = Vec3::new(fit.half_span, p.footrest_height_m, fit.path[1].z);
    frame.rod(bar.with_x(-bar.x), bar, 0.012);
}

#[cfg(test)]
mod tests;
