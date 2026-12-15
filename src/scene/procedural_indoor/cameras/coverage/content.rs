//! Exact short circuit for sparse occupied views. Two of the 35 content
//! rays must hit a person first. A visible anatomical landmark alone is
//! insufficient, especially in a narrow opening or at the edge of a lens.
use super::Collider;
use bevy::prelude::Vec3;

/// Try the central column first. An intersection with a proxy only qualifies
/// a ray for the ordinary first-surface query. Store the result at its original
/// cell so the content histogram never casts a ray twice.
pub(super) fn two_person_hits(
    people: &[Collider],
    eye: Vec3,
    ray: impl Fn(usize, usize) -> Option<Vec3>,
    trace: impl Fn(Vec3) -> &'static str,
    known: &mut [[Option<&'static str>; 7]; 5],
) -> bool {
    let mut seen = false;
    for x in [3, 2, 4, 1, 5, 0, 6] {
        for y in [2, 1, 3, 0, 4] {
            let Some(direction) = ray(x, y) else { continue };
            if people.iter().any(|p| p.hit(eye, direction).is_some()) {
                let first = trace(direction);
                known[y][x] = Some(first);
                if first == "person" {
                    if seen {
                        return true;
                    }
                    seen = true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        cameras::{
            coverage::{ColliderShape, Coverage},
            CameraSettings,
        },
        layout::{stream, IndoorLayout, IndoorManifest},
    };
    use bevy::prelude::{Quat, Vec2};
    use rand::Rng;
    use std::cell::Cell;

    #[test]
    fn disjoint_person_rays_skip_full_trace_and_occluded_hits_do_not_count() {
        let person = Collider {
            shape: ColliderShape::Box,
            center: Vec3::new(0., 0., -2.),
            half: Vec3::new(0.2, 0.9, 0.2),
            inverse: Quat::IDENTITY,
            label: "person",
        };
        let ray = |x: usize, y: usize| {
            if x == 6 {
                return None;
            }
            Some(Vec3::new(x as f32 - 3., (y as f32 - 2.) * 0.30, -1.).normalize())
        };
        let calls = Cell::new(0);
        let mut cells = [[None; 7]; 5];
        assert!(!two_person_hits(
            std::slice::from_ref(&person),
            Vec3::ZERO,
            ray,
            |d| {
                calls.set(calls.get() + 1);
                if d.y == 0. {
                    "person"
                } else {
                    "door"
                }
            },
            &mut cells
        ));
        assert_eq!(calls.get(), 3);
        assert_eq!(cells[2][3], Some("person"));
        assert_eq!(cells[1][3], Some("door"));
        assert!(cells[0].iter().all(Option::is_none));
        let mut cells = [[None; 7]; 5];
        calls.set(0);
        assert!(two_person_hits(
            &[person],
            Vec3::ZERO,
            ray,
            |_| {
                calls.set(calls.get() + 1);
                "person"
            },
            &mut cells
        ));
        assert_eq!(calls.get(), 2);
        // Completing the grid uses those same two hits, even in the masked column's presence.
        for (y, row) in cells.into_iter().enumerate() {
            for (x, seen) in row.into_iter().enumerate() {
                if seen.is_none() && ray(x, y).is_some() {
                    calls.set(calls.get() + 1);
                }
            }
        }
        assert_eq!(calls.get(), 30);
    }

    #[test]
    fn sparse_person_check_agrees_with_full_content_on_calibrated_routes() {
        let mut rng = stream(910093, 0x537061727365);
        let mut verified = [0; 2];
        let mut admitted = [0; 2];
        let mut rejected = [0; 2];
        for seed in [910093, 910020] {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.25)
                    .unwrap();
            let circular = crate::camera::lens::LensSampling {
                probability: 1.,
                circular_probability: 1.,
                elliptical_probability: 0.,
                fov_degrees: [150., 150.],
                ..Default::default()
            };
            for (k, lenses) in [None, Some(circular)].into_iter().enumerate() {
                let settings = CameraSettings {
                    primary_room: false,
                    multiview: None,
                    motion_fraction: 0.,
                    lenses,
                    ..Default::default()
                };
                scene.resample_cameras(1, settings, 224. / 176.).unwrap();
                assert_eq!(scene.cameras[0].fisheye.is_some(), k == 1);
                let mut coverage = Coverage::for_ceiling_search(&scene);
                let proxies = coverage.person_proxies.clone();
                assert!((1..=4).contains(&proxies.len()));
                for (i, c) in coverage.colliders.iter().enumerate() {
                    assert_eq!(c.label == "person", proxies.contains(&i));
                }
                for i in 0..160 {
                    let mut view = scene.cameras[0].clone();
                    if i > 0 {
                        view.start += Vec3::new(
                            rng.random_range(-0.72..0.72),
                            rng.random_range(-0.30..0.30),
                            rng.random_range(-0.72..0.72),
                        );
                        view.end = view.start;
                        view.roll_radians = rng.random_range(-0.8..0.8);
                        view.principal_point_offset = Some(Vec2::new(
                            rng.random_range(-0.09..0.09),
                            rng.random_range(-0.09..0.09),
                        ));
                        view.fov_degrees = rng.random_range(32.0..120.);
                        if i % 2 == 0 {
                            let mut moving = scene.camera_settings.clone();
                            moving.motion_fraction = 1.;
                            moving.prepare_motion(seed, 0, &mut view, &mut rng);
                        }
                    }
                    let wanted: Option<fn(&str) -> bool> =
                        (i % 5 == 1).then_some(|s| matches!(s, "desk" | "chair" | "floor"));
                    coverage.person_proxies = 0..0;
                    let full = coverage.suitable_with_subject(&view, true, wanted);
                    coverage.person_proxies = proxies.clone();
                    assert_eq!(
                        full,
                        coverage.suitable_with_subject(&view, true, wanted),
                        "{seed} viewpoint {k}/{i}"
                    );
                    verified[k] += 1;
                    if full {
                        admitted[k] += 1;
                    } else {
                        rejected[k] += 1;
                    }
                }
            }
        }
        assert_eq!(verified, [320; 2]);
        assert!(
            admitted.into_iter().chain(rejected).all(|n| n > 0),
            "{admitted:?} {rejected:?}"
        );
    }
}
