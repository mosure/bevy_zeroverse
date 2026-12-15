//! Shared-root forms for manifests through generator 472.
use super::*;

pub(super) fn rubber(a: &mut Assembly, o: &IndoorObject, g: &Growth, base: Vec3, spread: f32) {
    let mut r = stream(o.seed, 6450);
    let height = o.size.y - base.y;
    for j in 0..g.leader_count {
        let dir = radial(g.angle(j));
        let stature = if j == 0 {
            0.84
        } else {
            r.random_range(0.53..0.80)
        };
        let reach = spread * g.shoot_splay * (1. - stature * 0.6);
        let top = base + dir * reach + Vec3::Y * height * stature;
        let points = [base, base.lerp(top, 0.42) - dir * spread * 0.08, top];
        stem(a, &points, o.size.y * 0.009);
        let n = g.count(r.random_range(10..=13));
        for k in 0..n {
            // Last leaf is attached to the growing tip, not a bare extension.
            let t = g.crown_base + (1. - g.crown_base) * g.node(k, n - 1);
            let p = along(&points, t);
            let d = radial(g.angle(k) + j as f32 * 1.37);
            let root = p + d * spread * 0.065 + Vec3::Y * height * 0.012;
            stem(a, &[p, root], o.size.y * 0.0022);
            let length = spread * r.random_range(0.55..0.74) * (1. - t * 0.16);
            blade(
                a,
                root,
                incline(
                    d,
                    length,
                    r.random_range(-0.65..0.55),
                    root.y,
                    base.y,
                    o.size.y,
                ),
                spread * r.random_range(0.25..0.31) * (1. - t * 0.24),
                0,
                r.random(),
                g,
            );
        }
    }
}

pub(super) fn umbrella(a: &mut Assembly, o: &IndoorObject, g: &Growth, base: Vec3, spread: f32) {
    let mut r = stream(o.seed, 6452);
    let height = o.size.y - base.y;
    for j in 0..g.leader_count {
        let dir = radial(g.angle(j));
        let end = base
            + dir * spread * g.shoot_splay * 0.42
            + Vec3::Y
                * height
                * if j == 0 {
                    0.84
                } else {
                    r.random_range(0.55..0.80)
                };
        let points = [base, base.lerp(end, 0.45) - dir * spread * 0.04, end];
        stem(a, &points, o.size.y * 0.006);
        let nodes = r.random_range(3..=5);
        for node in 0..nodes {
            let p = along(&points, 0.29 + 0.71 * g.node(node, nodes - 1));
            let d = radial(g.angle(node) + j as f32 * 1.2);
            let center = p + d * spread * 0.28 + Vec3::Y * height * 0.025;
            stem(a, &[p, center], o.size.y * 0.0020);
            let leaflets = r.random_range(6..=9);
            let pitch = r.random_range(-0.40..0.40);
            for k in 0..leaflets {
                let d = radial(k as f32 * TAU / leaflets as f32 + g.angle(node));
                blade(
                    a,
                    center,
                    incline(
                        d,
                        spread * r.random_range(0.44..0.59),
                        pitch + r.random_range(-0.12..0.12),
                        center.y,
                        base.y,
                        o.size.y,
                    ),
                    spread * r.random_range(0.115..0.14),
                    0,
                    r.random(),
                    g,
                );
            }
        }
    }
}
