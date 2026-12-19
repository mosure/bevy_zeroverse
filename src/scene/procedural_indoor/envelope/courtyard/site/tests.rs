use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::IndoorManifest};

#[test]
fn courtyard_proportions_and_open_edges_do_not_cost_a_usable_gallery() {
    let mut masks = [0; 16];
    let mut long = [0; 2];
    let mut sky = [1_f32, 0.];
    for seed in 0..4096 {
        let size = room_size(seed);
        let half = size.xz() * 0.5;
        let area = size.x * size.z;
        assert!(area < 271.01);
        long[0] += usize::from(size.x > size.z * 1.85);
        long[1] += usize::from(size.z > size.x * 1.85);
        let roof = CourtyardRoof::sample(seed, size, OPEN_EDGE_VERSION);
        let posts = roof.columns(seed, size, OPEN_EDGE_VERSION);
        assert!(
            roof.valid(size) && roof.supported_corners(size, &posts),
            "{seed} {roof:?}"
        );
        assert!(
            posts.len() >= 3
                && posts
                    .iter()
                    .all(|p| (half - p.center.abs()).min_element() > p.radius + 0.1
                        && !roof.overlaps(p.center - p.radius, p.center + p.radius)),
            "invalid bearing in courtyard {seed}"
        );
        let mask = roof
            .open_edges(size)
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &open)| bits | (usize::from(open) << i));
        assert_eq!(mask & 4, 0);
        masks[mask] += 1;
        let fraction = roof.open_area_m2() / area;
        sky = [sky[0].min(fraction), sky[1].max(fraction)];
        assert!((roof.daylight_factors(size, Vec3::Y, None).y - fraction).abs() < 1e-5);
    }
    eprintln!("4096 courts by open rim {masks:?}, long-axis lots over 1.85 {long:?}, projected sky {sky:?}");
    assert!(long.iter().all(|&n| n >= 100));
    assert!(sky[0] < 0.25 && sky[1] > 0.80);
    assert!(masks[0] >= 1200 && (1..16).filter(|i| i & 4 == 0).all(|i| masks[i] >= 100));
}

#[test]
fn courtyard_terrace_caps_and_eaves_match_the_rendered_roof_and_mounts() {
    let mut r = stream(0, 777);
    let mut edges = 0;
    for seed in 0..128 {
        let size = room_size(seed);
        let roof = CourtyardRoof::sample(seed, size, OPEN_EDGE_VERSION);
        let open = roof.open_edges(size);
        if !open.iter().any(|&v| v) {
            continue;
        }
        let mut mesh = Assembly::default();
        roof.build(&mut mesh, size);
        let tris: Vec<_> = mesh
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|face| face.map(|i| Vec3::from(g.positions[i as usize])))
            })
            .collect();
        let mut area = 0.;
        for &[a, b, c] in &tris {
            let cross = (b - a).cross(c - a);
            assert!(cross.length_squared() > 1e-10);
            area += cross.y.max(0.) * 0.5;
        }
        assert!((area + roof.open_area_m2() - size.x * size.z).abs() < 0.0002);
        let h = size.xz() * 0.5;
        let y = size.y + roof.slab_m * 0.5;
        let point = |v: Vec2| Vec3::new(v.x, y, v.y);
        for (i, (a, b)) in super::super::super::polygon::edges(&corners(-h, h)).enumerate() {
            if !open[i] {
                continue;
            }
            edges += 1;
            let inward = (b - a).perp().normalize();
            for t in [0.018, 0.33, 0.53, 0.982] {
                let origin = point(a.lerp(b, t) - inward * 0.6);
                let ray = point(inward).with_y(0.);
                let expected = tris
                    .iter()
                    .filter_map(|&f| ray_triangle(origin, ray, f))
                    .min_by(f32::total_cmp);
                let actual = roof.ray_hit_before(size, origin, ray, 50.);
                assert_eq!(
                    expected.is_some(),
                    actual.is_some(),
                    "{seed} edge {i} t {t}"
                );
                if let Some(d) = expected {
                    assert!((d - actual.unwrap()).abs() < 1e-4);
                }
            }
        }
        for _ in 0..64 {
            let p = roof
                .sample_mount(-h + 0.32, h - 0.32, 0.13, &mut r)
                .unwrap();
            assert!(roof.supports_rail(p, p, 0.129));
            assert!(tris
                .iter()
                .any(|&f| ray_triangle(point(p).with_y(1.), Vec3::Y, f).is_some()));
        }
    }
    assert!(edges > 60);
}

#[test]
fn courtyard_open_rims_require_their_matching_low_wall() {
    let seed = (0..100).find(|&s| open_edges(s)[0]).unwrap();
    let room =
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.6, 0, 0.).unwrap();
    let mut e = room.envelope.clone().unwrap();
    e.validate(&room).unwrap();
    let index = e.walls.iter().position(|w| w.edge == 0).unwrap();
    let mut frontage = e.walls[index].open_frontage.take().unwrap();
    assert!(e.validate(&room).is_err());
    frontage.head_m -= 0.4;
    e.walls[index].open_frontage = Some(frontage);
    assert!(e.validate(&room).is_err());
}
