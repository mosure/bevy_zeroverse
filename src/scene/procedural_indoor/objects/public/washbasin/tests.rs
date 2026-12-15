use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    objects::{audit, build_object, part_label},
    validation::validate_layout,
};
use std::collections::BTreeSet;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn hit(a: &Assembly, origin: Vec3, direction: Vec3) -> Option<(f32, &str)> {
    a.parts
        .iter()
        .filter_map(|((_, label), g)| {
            let t = g
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|tri| {
                    crate::scene::procedural_indoor::envelope::ray_triangle(
                        origin,
                        direction,
                        tri.map(|index| Vec3::from_array(g.positions[index as usize])),
                    )
                })
                .min_by(f32::total_cmp)?;
            Some((t, part_label(label)))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn washbasins_have_recessed_wastes_working_spouts_and_an_open_underside() {
    let mut forms = [0; 3];
    let mut controls = [0; 3];
    let mut combinations = BTreeSet::new();
    let mut height_range = (f32::INFINITY, 0_f32);
    let mut max_triangles = 0;
    for seed in 0..192 {
        let o = audit::fixture(ObjectKind::HandwashBasin, seed);
        let p = Washbasin::for_object(&o);
        let a = build_object(&o);
        let review = audit::check(&o, &a).unwrap_or_else(|why| panic!("{seed} {why}"));
        max_triangles = max_triangles.max(review.triangles);
        assert!(review.batches <= 8 && review.triangles < 6500);
        let (min, max) = a.bounds();
        assert!(min.y.abs() < 1e-5 && (min.z + o.size.z * 0.5).abs() < 1e-5);
        assert!((max.x - o.size.x * 0.5).abs() < 1e-5);
        let low = p.deck_m - p.depth_m;
        let d = p.waste_center_m;
        let at = |x, z| Vec3::new(x, p.deck_m + 0.001, z);
        let down = |eye: Vec3| {
            let (t, label) = hit(&a, eye, Vec3::NEG_Y).unwrap();
            assert_eq!(label, "sink");
            eye.y - t
        };
        assert!(
            (down(at(d.x, d.y)) - (low - 0.00375)).abs() < 0.0002,
            "grate {seed}"
        );
        assert!(
            (down(at(d.x + 0.21 * p.strainer_radius_m, d.y)) - (low - 0.021)).abs() < 0.0002,
            "waste {seed}"
        );
        assert!(
            down(at(d.x + 0.08 * o.size.x, d.y + 0.09 * o.size.z)) < p.deck_m - 0.70 * p.depth_m
        );
        for i in 0..p.taps {
            let mount = p.tap_mount(o.size, i);
            assert!((down(at(mount.x + 0.040, mount.z)) - p.deck_m).abs() < 0.001);
            let cap = o.size.y - p.deck_m;
            let path = p
                .tap
                .centerline(mount, Vec3::Z * p.reach_m, cap * 0.93, cap);
            let outlet = *path.last().unwrap() - Vec3::Y * p.tap.head_length_m;
            let (bore, class) = hit(&a, outlet - Vec3::Y * 0.007, Vec3::Y).unwrap();
            assert_eq!(class, "faucet");
            assert!((bore - (0.007 + (p.tap.head_length_m * 0.19).min(0.006))).abs() < 0.0002);
            assert!(down(at(outlet.x, outlet.z)) < p.deck_m - 0.06);
        }
        // Cross the front of the reserved box under the bowl, clear of both brackets.
        let eye = Vec3::new(0., 0.014, 0.6 * o.size.z);
        assert!(hit(&a, eye, Vec3::NEG_Z).is_none());
        forms[p.form as usize] += 1;
        controls[p.control as usize] += 1;
        combinations.insert((p.form as usize, p.taps, p.soap_x_m.is_some()));
        let rim = mount_height_m(seed) + p.deck_m;
        height_range = (height_range.0.min(rim), height_range.1.max(rim));
    }
    assert!(forms.iter().all(|&n| n > 30) && controls.iter().all(|&n| n > 22));
    assert_eq!(combinations.len(), 8);
    eprintln!("192 washbasins: forms {forms:?}, controls {controls:?}, rim elevations {height_range:?}, max {max_triangles} triangles");
}

#[test]
fn washbasins_fit_real_working_walls_and_keep_their_approach_clear() {
    let mut populated = Vec::new();
    for layout in [
        IndoorLayout::LockerRoom,
        IndoorLayout::Studio,
        IndoorLayout::Workshop,
    ] {
        let mut fit = Vec::new();
        let mut first = std::collections::BTreeMap::new();
        let mut anchors = 0;
        let kind = match layout {
            IndoorLayout::LockerRoom => ObjectKind::Locker,
            IndoorLayout::Studio => ObjectKind::ArtistEasel,
            _ => ObjectKind::Workbench,
        };
        for seed in 610..650 {
            let room = IndoorManifest::generate_with_humans(
                seed,
                layout,
                [0.35, 0.65, 0.92][seed as usize % 3],
                0,
                0.,
            )
            .unwrap();
            validate_layout(&room).unwrap_or_else(|e| panic!("{layout:?} {seed}: {e}"));
            anchors += usize::from(room.objects.iter().any(|o| o.kind == kind && !o.neighbor));
            let Some(o) = room
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::HandwashBasin)
            else {
                continue;
            };
            fit.push(seed);
            let p = Washbasin::for_object(o);
            first.entry((p.form as usize, p.taps)).or_insert(seed);
            assert!(room.objects.iter().any(|o| o.kind == kind && !o.neighbor));
            assert!(
                o.solid
                    && o.support.is_none()
                    && room.wall_attachment_clear(o)
                    && room.placement_clear(o, 0.)
            );
            let mut shifted = o.clone();
            shifted.position.y += 0.035;
            assert!(!room.placement_clear(&shifted, 0.));
            shifted = o.clone();
            shifted.position += o.transform().rotation * Vec3::Z * 0.032;
            assert!(!room.placement_clear(&shifted, 0.));
            let mut chair = audit::fixture(ObjectKind::Chair, seed);
            chair.id = room.objects.len();
            chair.size = Vec3::new(0.25, 0.80, 0.25);
            chair.position = o
                .transform()
                .transform_point(Vec3::Z * (o.size.z * 0.5 + 0.35));
            chair.position.y = room.floor_height(chair.position.xz());
            assert!(!room.placement_clear(&chair, 0.));
            if layout == IndoorLayout::LockerRoom {
                assert!(room
                    .functional_programs()
                    .iter()
                    .any(|p| p.members.contains(&o.id)
                        && p.realized_capacity(&room.objects) == p.accepted_capacity));
            }
        }
        eprintln!(
            "{layout:?} in 40 rooms: {anchors} anchored, fitted {} seeds {fit:?}, first form/tap fixtures {first:?}",
            fit.len()
        );
        populated.push(fit.len());
    }
    assert!(
        populated.iter().all(|&n| (2..40).contains(&n)),
        "{populated:?}"
    );
}

#[test]
#[ignore = "bounded CPU benchmark on furnished three-camera rooms"]
fn benchmark_washbasin_rooms() {
    use crate::scene::procedural_indoor::{
        objects::build_manifest_object, preparation::SceneGeometry,
    };
    use std::{hint::black_box, time::Instant};
    let cases = [
        (IndoorLayout::LockerRoom, 622),
        (IndoorLayout::LockerRoom, 637),
        (IndoorLayout::Studio, 622),
        (IndoorLayout::Studio, 635),
        (IndoorLayout::Workshop, 629),
        (IndoorLayout::Workshop, 641),
    ];
    let mut samples: [Vec<f64>; 3] = Default::default();
    // One warm round, then measure complete independent rooms. The standalone
    // basin time is a component cost; material/GPU rendering is outside this scope.
    for pass in 0..6 {
        let mut times = [0.; 3];
        for &(layout, seed) in &cases {
            let now = Instant::now();
            let room = IndoorManifest::generate_with_humans(
                seed,
                layout,
                [0.35, 0.65, 0.92][seed as usize % 3],
                3,
                0.,
            )
            .unwrap();
            times[0] += now.elapsed().as_secs_f64();
            let now = Instant::now();
            let (mesh, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
            black_box(&mesh);
            times[1] += now.elapsed().as_secs_f64();
            let o = room
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::HandwashBasin)
                .unwrap();
            let now = Instant::now();
            for _ in 0..8 {
                black_box(build_manifest_object(&room, o));
            }
            times[2] += now.elapsed().as_secs_f64() / 8.;
            black_box(mesh);
        }
        if pass > 0 {
            for (row, t) in samples.iter_mut().zip(times) {
                row.push(t * 1000. / cases.len() as f64);
            }
        }
    }
    let medians = samples.map(|mut s| {
        s.sort_by(f64::total_cmp);
        s[2]
    });
    eprintln!("six installed, furnished three-camera rooms, five warm rounds: median ms/room layout+camera {:.3}, full room mesh {:.3}, basin mesh alone {:.3}",medians[0],medians[1],medians[2]);
}

#[test]
fn washbasin_molded_surfaces_share_normals_while_the_flat_deck_keeps_its_finish() {
    use crate::scene::procedural_indoor::materials::worktop_finish::BASIN_LABEL;
    for seed in 0..36 {
        let o = audit::fixture(ObjectKind::HandwashBasin, seed);
        let p = Washbasin::for_object(&o);
        let a = build_object(&o);
        let g = a
            .parts
            .iter()
            .find(|((surface, label), _)| *surface == p.surface() && label == BASIN_LABEL)
            .unwrap()
            .1;
        if p.form == BasinForm::Trough {
            for tri in g.indices[..11 * 32 * 6].as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|v| Vec2::from_array(g.uvs[v as usize]));
                assert!(
                    (b - a).perp_dot(c - a).abs() > 1e-9,
                    "collapsed stock chart at {seed}"
                );
            }
        }
        for i in 0..32 {
            for ring in [2, 3, 4, 7, 8, 9] {
                let top = g.indices[((ring - 1) * 32 + i) * 6 + 1] as usize;
                let bottom = g.indices[(ring * 32 + i) * 6] as usize;
                assert_eq!(g.positions[top], g.positions[bottom]);
                assert_eq!(g.normals[top], g.normals[bottom]);
            }
            // The flange annulus spans sections 5–6 at exactly the rim elevation.
            let on_deck = g.indices[(5 * 32 + i) * 6] as usize;
            assert!(Vec3::from_array(g.normals[on_deck]).dot(Vec3::Y) > 0.9999);
        }
    }
}

#[test]
fn washbasins_in_occupied_rooms_pass_full_geometry_and_camera_validation() {
    use crate::scene::procedural_indoor::validation::validate_geometry;
    for (layout, first, density) in [
        (IndoorLayout::LockerRoom, 622, 0.65),
        (IndoorLayout::Studio, 614, 0.92),
        (IndoorLayout::Workshop, 629, 0.92),
    ] {
        // Both the fixture and occupancy are sampled. Select on those facts
        // alone, then require the first match to pass the entire camera check.
        let mut room = (first..first + 16)
            .map(|seed| {
                IndoorManifest::generate_with_humans(seed, layout, density, 0, 0.45).unwrap()
            })
            .find(|scene| {
                !scene.humans.is_empty()
                    && scene
                        .objects
                        .iter()
                        .any(|o| o.kind == ObjectKind::HandwashBasin)
            })
            .unwrap_or_else(|| panic!("no occupied {layout:?} with a fitted washbasin"));
        let seed = room.seed;
        room.resample_cameras(3, room.camera_settings.clone(), room.camera_aspect_ratio)
            .unwrap();
        assert_eq!(room.cameras.len(), 3);
        validate_layout(&room).unwrap();
        let report = validate_geometry(&room).unwrap();
        assert!(report.vertices > 1000);
        eprintln!(
            "{layout:?} room {seed}: {} vertices, {} people, three cameras",
            report.vertices,
            room.humans.len()
        );
    }
}
