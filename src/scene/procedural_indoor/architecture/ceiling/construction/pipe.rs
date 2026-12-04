use super::*;

pub(super) fn build(
    mesh: Option<&mut Assembly>,
    scene: &IndoorManifest,
    f: &Frame,
    stock: UtilityPipe,
) -> Vec<Vec3> {
    let radius = stock.fitted_radius(f.m);
    let end = stock.end_x(f.m);
    let elbow = (radius * 1.65).min(end * 0.27);
    let straight = end - elbow;
    let y = f.height * 0.54;
    let supports = [-0.62, 0.62].map(|s| (Vec3::new(straight * s, y, 0.), radius));
    services::suspended(mesh, f, supports, |a| {
        let finish = match stock.finish {
            PipeFinish::BareMetal => Surface::Metal,
            PipeFinish::Painted => Surface::Paint,
            PipeFinish::Insulated => Surface::Rubber,
        };
        let count = if stock.paired { 2 } else { 1 };
        for i in 0..count {
            let lane = (i as f32 - (count - 1) as f32 * 0.5) * f.width * 0.39;
            let at = |t: f32| {
                let u = ((t - 0.24) / 0.52).clamp(0., 1.);
                Vec3::new(
                    (2. * t - 1.) * straight,
                    y,
                    lane + (u * u * (3. - 2. * u) - 0.5) * stock.offset * f.width * 0.17,
                )
            };
            let mut path = Vec::with_capacity(21);
            for sign in [-1., 1.] {
                let base = at((sign + 1.) * 0.5);
                let riser = base + Vec3::X * (sign * elbow);
                let roof =
                    scene.ceiling_height(f.tf.transform_point(riser).xz()) - f.tf.translation.y;
                let knee = elbow.min((roof - y) * 0.70);
                // Keep the top cap inside the slab on the high side of pitched roofs.
                let top =
                    (roof + radius * 0.20).min(f.m.support_top_m + 0.001 - f.tf.translation.y);
                let arc = |j: usize| {
                    let angle = j as f32 * std::f32::consts::FRAC_PI_2 / 4.;
                    base + Vec3::new(sign * elbow * angle.sin(), knee * (1. - angle.cos()), 0.)
                };
                if sign < 0. {
                    path.push(riser.with_y(top));
                    path.extend((0..=4).rev().map(arc));
                    path.extend((1..8).map(|j| at(j as f32 / 8.)));
                } else {
                    path.extend((0..=4).map(arc));
                    path.push(riser.with_y(top));
                }
            }
            f.tube(a, finish, &path, radius, 12);
            for t in [0.18, 0.82] {
                let c = at(t);
                f.rod(
                    a,
                    Surface::Metal,
                    c - Vec3::X * radius * 0.33,
                    c + Vec3::X * radius * 0.33,
                    radius * 1.16,
                );
            }
        }
    })
}
