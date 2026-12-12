//! Separate rooted canes with solitary leaves or palmate sprays.
use super::{
    lamina::{Blade, Outline},
    *,
};

pub(super) fn build(
    a: &mut Assembly,
    foliage: &mut Assembly,
    o: &IndoorObject,
    g: &Growth,
    space: Canopy,
) {
    let umbrella = o.variant % SPECIES == 12;
    let habit = Habit::sample(o, g);
    let mut r = stream(o.seed, u64::from_le_bytes(*b"WoodNode"));
    let pitch = TAU / g.leader_count as f32;
    let disk = space.roots.min(space.spread * 0.48);
    let wood = a.part(Surface::Bark, "other_prop");
    for j in 0..g.leader_count {
        // One root per sector. The first segment is upright until it clears
        // the lip, so the roots also work in tapered and square planters.
        let angle = g.shoot_phase + (j as f32 + r.random_range(-0.14..0.14)) * pitch;
        let outward = radial(angle);
        let lean = radial(angle + r.random_range(-0.56..0.56));
        let radius = (o.size.y * if umbrella { 0.006 } else { 0.009 }).min(disk * 0.081);
        let start = space.base + outward * disk * r.random_range(0.26..0.54);
        let root = buried(start, radius);
        let clear = start.with_y(space.rim + space.height * 0.035);
        let stature = if j == 0 {
            habit.tallest
        } else {
            habit.tallest * r.random_range(0.67..0.97)
        };
        let reach = space.spread * g.shoot_splay * r.random_range(0.24..0.54);
        let end = space.base + lean * reach + Vec3::Y * (space.height * stature);
        let bend = clear.lerp(end, r.random_range(0.41..0.58))
            + radial(angle + r.random_range(-1.7..1.7))
                * space.spread
                * r.random_range(-0.085..0.085);
        wood.tapered_tube(&[root, clear, bend, end], radius, radius * 0.51, 8);

        let nodes = if umbrella {
            r.random_range(3..=5)
        } else {
            g.count(r.random_range(9..=14))
        };
        let phase = angle + r.random_range(-0.80..0.80);
        for node in 0..nodes {
            let rank = g.node(node, nodes - 1);
            let t = habit.lower + (1. - habit.lower) * rank;
            let p = along(&[clear, bend, end], t);
            let age = (1. - rank) * r.random_range(0.78..1.);
            let bearing = phase + g.angle(node) - g.shoot_phase + r.random_range(-0.23..0.23);
            let reach = if umbrella {
                r.random_range(0.20..0.37)
            } else {
                r.random_range(0.045..0.12)
            };
            let rise = space.height * r.random_range(0.009..0.042);
            let direction = radial(bearing);
            let hub = p + direction * (space.spread * reach) + Vec3::Y * rise;
            let stalk = radius * if umbrella { 0.37 } else { 0.25 };
            wood.tapered_tube(&[p, hub], stalk, stalk * 0.675, 5);
            let tilt = if umbrella {
                r.random_range(-0.24..0.43) + (0.38 - age) * 0.55
            } else {
                r.random_range(-0.55..0.46) + (0.50 - age) * 0.64
            };
            let (sin, cos) = tilt.sin_cos();
            let forward = direction * cos + Vec3::Y * sin;
            let normal = Vec3::Y * cos - direction * sin;
            let length = space.spread * r.random_range(0.55..0.79) * (0.85 + 0.15 * age);
            let blade = Blade {
                hub,
                axis: forward,
                normal,
                length,
                width: length * r.random_range(if umbrella { 0.20..0.28 } else { 0.30..0.48 }),
                outline: Outline::Rubber,
                age,
            };
            if umbrella {
                fan(blade, foliage, space, g, &mut r);
            } else {
                blade.draw(foliage, space, g, &mut r);
            }
        }
    }
}

pub(super) fn fan(
    leaf: Blade,
    foliage: &mut Assembly,
    space: Canopy,
    g: &Growth,
    r: &mut impl Rng,
) {
    let n = r.random_range(5..=9);
    let step = TAU / n as f32;
    let mut angles = [0.; 11];
    // Leave a gap pointing back along the petiole. Padding on each side
    // carries the angular limits across the wrap without a sort.
    for (k, angle) in angles[1..=n].iter_mut().enumerate() {
        *angle = -PI + (k as f32 + r.random_range(0.31..0.69)) * step;
    }
    angles[0] = angles[n] - TAU;
    angles[n + 1] = angles[1] + TAU;
    let side = leaf.axis.cross(leaf.normal);
    let aspect = leaf.width / leaf.length;
    let mut left = ((angles[1] - angles[0]) * 0.46).tan();
    for triad in angles[..n + 2].windows(3) {
        let (sin, cos) = triad[1].sin_cos();
        // In the tilted plane all vertices lie inside the two half-angle
        // boundaries, including both first triangles at the common hub.
        let right = ((triad[2] - triad[1]) * 0.46).tan();
        let length = leaf.length * (0.94 + 0.18 * cos) * r.random_range(0.87..1.14);
        Blade {
            axis: leaf.axis * cos + side * sin,
            length,
            width: length * aspect * r.random_range(0.88..1.12),
            outline: Outline::Leaflet([left, right]),
            ..leaf
        }
        .draw(foliage, space, g, r);
        left = right;
    }
}
