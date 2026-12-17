use super::*;
use crate::scene::procedural_indoor::{
    architecture::outdoors::qualification::check, geometry::preview,
};

fn plot(seed: u64) -> Parcel {
    Parcel {
        kind: 2,
        seed,
        center: Vec2::ZERO,
        size: Vec2::new(4.5, 4.1),
        yaw: 0.,
    }
}

#[test]
fn patio_cafe_stock_keeps_the_deck_service_and_pole_clearances() {
    let mut counts = [0; 3];
    let mut cost = [0; 2];
    let mut peak = 0;
    let mut measured = Vec::new();
    for seed in 0..256 {
        let p = plot(seed);
        let draw = |version| Setting::sample(&mut stream(seed, 7110), &p, version);
        let old = draw(TERRACE_VERSION);
        let now = draw(OPEN_EDGE_VERSION);
        assert_eq!(old.entrance(), now.entrance());
        assert_eq!(old.clear_radius(), now.clear_radius());
        assert_eq!(old.seats.len(), now.seats.len());
        for (a, b) in old.seats.iter().zip(&now.seats) {
            assert_eq!(a.frame(Transform::IDENTITY), b.frame(Transform::IDENTITY));
        }
        let (table, _) = now.stock.unwrap();
        let mut top = Assembly::default();
        table.build(&mut top, &now, seed, Transform::IDENTITY);
        check(&top);
        let mut cap = 0.;
        for g in top.parts.values() {
            for t in g.indices.as_chunks::<3>().0 {
                let pts = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                if !pts.iter().all(|p| (p.y - now.height).abs() < 1e-5) {
                    continue;
                }
                let [a, b, c] = pts.map(|p| p.xz());
                cap += 0.5 * (c - a).perp_dot(b - a);
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    let axis = q - p;
                    let close = p + axis * ((-p).dot(axis) / axis.length_squared()).clamp(0., 1.);
                    if let Some(shade) = &now.shade {
                        assert!(close.length() > shade.mast + 0.001);
                    }
                    if p.length() > 0.16 && q.length() > 0.16 {
                        // The service solver puts a footprint wholly in
                        // this disk, including at grazing angles to a side.
                        assert!(close.length() > now.radius * 0.98 - 0.012);
                    }
                }
            }
        }
        let ratio = cap / (PI * now.radius.powi(2));
        counts[usize::from(ratio > 1.02) + usize::from(ratio > 1.19)] += 1;
        assert!((0.89..1.60).contains(&ratio));
        measured.clear();
        now.measure(&mut measured);
        assert!(measured.len() >= 6);
        let tf = Transform::from_xyz(-9., 0.13, 11.)
            .with_rotation(Quat::from_rotation_y(seed as f32 * 0.344));
        for (i, setting) in [&old, &now].into_iter().enumerate() {
            let mut a = Assembly::default();
            setting.build(&mut a, seed, tf);
            let n = check(&a);
            cost[i] += n;
            peak = peak.max(n);
            for v in a.parts.values().flat_map(|g| &g.positions) {
                let v = Vec3::from_array(*v) - tf.translation;
                assert!(v.xz().length() <= setting.clear_radius() + 1e-4 && v.y >= -1e-5);
            }
        }
    }
    eprintln!("256 patio tables by cap area {counts:?}, total triangles {cost:?}, peak {peak}");
    assert!(counts.iter().all(|&n| n > 32));
    assert!(peak < 9000 && cost[1] <= cost[0]);
}

#[test]
fn patio_chair_back_silhouettes_vary_at_one_width_and_height() {
    let s = Seat {
        center: Vec2::ZERO,
        yaw: 0.,
        width: 0.416,
        height: 0.453,
        back: 0.82,
    };
    let mut filled = Vec::new();
    for seed in 0..128 {
        let now = Setting::sample(&mut stream(seed, 7110), &plot(seed), OPEN_EDGE_VERSION);
        let mut g = Assembly::default();
        let (_, chair) = now.stock.unwrap();
        chair.build(&mut g, &s, now.seat_stock, seed, Transform::IDENTITY);
        check(&g);
        let mut floor = [false; 4];
        for p in g.parts.values().flat_map(|g| &g.positions) {
            let [x, y, z] = *p;
            if y.abs() < 1e-5 {
                floor[usize::from(x > 0.) + 2 * usize::from(z > 0.)] = true;
            }
            assert!(y >= -1e-5 && y < s.back + 0.007);
            assert!(Vec2::new(x, z).length() < s.width * 0.72 + 0.04);
        }
        assert!(floor.iter().all(|&b| b), "{chair:?}");
        let view = preview::orthographic(&g, Vec3::Y * 0.64, 0.4, 64, Vec3::Z);
        let sky = view.get_pixel(0, 0);
        let n = (0..64)
            .flat_map(|i| (14..50).map(move |j| (i, j)))
            .filter(|&(x, y)| view.get_pixel(x, y) != sky)
            .count();
        filled.push(n as f32 / 2304.);
    }
    filled.sort_by(f32::total_cmp);
    eprintln!(
        "128 fixed-size patio backs, visible area at p10, p50 and p90 {:?}",
        [filled[13], filled[64], filled[115]]
    );
    assert!(filled[13] < 0.40 && filled[115] > 0.67);
}

/// A cap can project beyond the round service disk. Check the actual
/// chair geometry against the top and its apron under different yaw.
#[test]
fn patio_pulled_back_seats_leave_each_support_and_approach_clear() {
    let mut arms = 0;
    let mut tot = 0;
    for seed in 0..512 {
        let now = Setting::sample(&mut stream(seed, 7110), &plot(seed), OPEN_EDGE_VERSION);
        let (table, chair) = now.stock.unwrap();
        let mut mesh = Assembly::default();
        table.build(&mut mesh, &now, seed, Transform::IDENTITY);
        let mut cap = 0_f32;
        let mut rail = 0_f32;
        let underside = now.height - table.thickness;
        for p in mesh.parts.values().flat_map(|g| &g.positions) {
            let radius = p[0].hypot(p[2]);
            if p[1] < underside - 1e-4 {
                rail = rail.max(radius);
            }
            cap = cap.max(radius);
        }
        let mut values = Vec::new();
        now.measure(&mut values);
        arms += values
            .iter()
            .find(|(k, _)| *k == "exterior_patio_chair_arms")
            .unwrap()
            .1 as usize;
        // Every seat in the same purchase uses the same blank.
        let mut seat = Assembly::default();
        chair.build(
            &mut seat,
            &now.seats[0],
            now.seat_stock,
            seed,
            Transform::IDENTITY,
        );
        let mut bounding = 0_f32;
        for p in seat.parts.values().flat_map(|g| &g.positions) {
            let v = Vec3::from_array(*p);
            bounding = bounding.max(v.xz().length());
            for s in &now.seats {
                let d = s
                    .frame(Transform::IDENTITY)
                    .transform_point(v)
                    .xz()
                    .length();
                assert!(d > rail + 0.01, "base {seed}");
                assert!(
                    v.y < underside - 0.01 || d > cap + 0.01,
                    "upper structure {seed}"
                );
            }
        }
        for (j, s) in now.seats.iter().enumerate() {
            assert!(s.center.length() + bounding < now.clear_radius() - 0.15);
            for peer in &now.seats[..j] {
                assert!(s.center.distance(peer.center) > bounding * 2. + 0.02);
            }
        }
        tot += now.seats.len();
    }
    eprintln!("{tot} café chairs at 512 tables, {arms} sets with armrests");
    assert!((90..210).contains(&arms));
}
