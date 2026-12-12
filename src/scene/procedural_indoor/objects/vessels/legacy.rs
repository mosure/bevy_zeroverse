//! Reproduce the original turned profiles and tessellation through generator 471.
use super::*;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let p = parameters(o);
    let s = o.size;
    let bowl = o.kind == ObjectKind::Bowl;
    let r = s.x.min(s.z) * 0.47;
    let knots = p.knots();
    let radius_at = |t| r * p.radius_fraction(bowl, &knots, t);
    let wall = r * p.wall_fraction;
    let lip_rise = (wall * p.lip_rounding).min(0.048 * s.y);
    let wall_top = s.y - lip_rise;
    let inner_floor = (p.foot_recess_m + wall * 0.85).min(0.24 * wall_top);
    let sides = if p.relief > 0. {
        // Sample entire lobes. Two samples per flute alias the rib silhouette.
        ((64 + p.flutes / 2) / p.flutes).max(4) * p.flutes
    } else if p.profile == 4 {
        10
    } else {
        32
    };
    // Spend the angular budget on ribs while retaining enough profile samples
    // between shoulder stations. Both walls use the exact same sampled rings.
    let rows = (1024 / sides).clamp(10, 20);
    let mut profile = Vec::with_capacity(2 * rows as usize + 16);
    let foot = radius_at(0.);
    profile.push((0., p.foot_recess_m));
    if p.foot_recess_m > 0. {
        profile.extend([(foot * 0.68, p.foot_recess_m), (foot * 0.78, 0.)]);
    }
    let mut outer = Vec::with_capacity(rows as usize + 7);
    // Include the inner floor as an outer knot so both surfaces still have
    // positive thickness on a strongly flared foot, including shallow bowls.
    let mut stations: Vec<f32> = (0..=rows).map(|i| i as f32 / rows as f32).collect();
    stations.push(inner_floor / wall_top);
    if !bowl {
        stations.extend(knots[1..5].iter().map(|v| v.0));
    } else {
        stations.push(0.06);
    }
    stations.sort_unstable_by(f32::total_cmp);
    // Closely spaced knots produce sliver triangles. Preserve the floor height
    // exactly by inserting it into the inner wall separately below.
    stations.dedup_by(|a, b| (*a - *b).abs() < 0.002);
    for t in stations {
        outer.push((radius_at(t), wall_top * t));
    }
    profile.extend_from_slice(&outer);
    let mouth = radius_at(1.);
    rolled_lip(&mut profile, mouth, wall, wall_top, lip_rise);
    for &(outer_r, y) in outer.iter().rev().skip(1) {
        if y > inner_floor + wall_top * 0.002 {
            profile.push((outer_r - wall, y));
        }
    }
    profile.extend([
        (radius_at(inner_floor / wall_top) - wall, inner_floor),
        (0., inner_floor),
    ]);
    let outline = if p.relief == 0. && p.profile == 4 {
        RevolvedOutline::polygon(sides)
    } else {
        RevolvedOutline::round(sides, p.relief, p.flutes)
    };
    outline.sweep(
        a.part(p.finish, o.kind.class_name()),
        &profile,
        ProfileJoints::Smooth,
        Transform::IDENTITY,
    );
}
