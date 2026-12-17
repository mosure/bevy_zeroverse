use super::*;
use crate::scene::procedural_indoor::{
    architecture,
    layout::{IndoorLayout, IndoorManifest},
    objects::{audit, build_object},
    photometry,
};

#[test]
fn courtyard_post_emits_from_the_tilted_opening() {
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::FloorLamp, seed);
        let mut r = stream(seed, 483);
        o.variant = VARIANT;
        o.finish_seed = Some(seed / 3);
        o.size = Vec3::new(
            r.random_range(0.235..0.425),
            r.random_range(1.76..2.52),
            r.random_range(0.49..0.78),
        );
        o.position = Vec3::new(-3., 0., 8.);
        o.yaw = r.random_range(-PI..PI);
        let a = build_object(&o);
        audit::check(&o, &a).unwrap();
        let head = Head::sample(&o);
        let beam = head.beam(&o);
        let lens = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Light)
            .unwrap()
            .1;
        let mut area = 0.;
        for tri in lens.indices.as_chunks::<3>().0 {
            let points = tri.map(|i| {
                o.transform()
                    .transform_point(Vec3::from_array(lens.positions[i as usize]))
            });
            for p in points {
                let v = beam.position - p;
                assert!((v.dot(beam.direction) - 0.006).abs() < 2e-6);
                assert!(v.reject_from_normalized(beam.direction).length() <= beam.radius + 2e-6);
            }
            let [a, b, c] = points;
            let cross = (b - a).cross(c - a);
            assert!(cross.normalize().dot(beam.direction) > 0.999);
            area += 0.5 * cross.length();
        }
        assert!((area - head.area()).abs() < 1e-6);
    }
}

#[test]
fn courtyard_posts_switch_with_daylight_and_have_one_source_per_head() {
    let mut counts = [0; 3];
    for seed in 0..96 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let ids: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| applies(o))
            .map(|o| o.id)
            .collect();
        counts[ids.len()] += 1;
        if ids.is_empty() {
            continue;
        }
        let posts = photometry::spot_fixtures(&scene)
            .filter(|(o, _)| applies(o))
            .map(|(o, range)| {
                assert_eq!(range, RANGE);
                o.id
            })
            .collect::<Vec<_>>();
        assert_eq!(posts, ids);
        assert!(!photometry::point_fixtures(&scene).any(applies));
        let beams = |scene: &IndoorManifest, daytime| {
            scene
                .objects
                .iter()
                .filter(|o| applies(o))
                .map(|o| {
                    let (beam, power) = architecture::object_fixture_photometry(scene, o);
                    assert_eq!(power.lumens == 0., daytime);
                    assert!(power.lumens.is_finite() && beam.direction.y < -0.6);
                    beam
                })
                .collect::<Vec<_>>()
        };
        let set_sky = |scene: &mut IndoorManifest, sky| {
            let lighting = &mut scene
                .program
                .as_mut()
                .unwrap()
                .domain
                .as_mut()
                .unwrap()
                .photometry;
            lighting.sky_radiance = Vec3::splat(sky);
            lighting.sun_lux = 0.;
        };
        set_sky(&mut scene, 0.);
        let night = beams(&scene, false);
        set_sky(&mut scene, 900.);
        assert_eq!(night, beams(&scene, true));
    }
    assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
}
