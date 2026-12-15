use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest, GENERATOR_VERSION},
    motion::IndoorMotionConfig,
    objects::{audit, part_label},
    validation,
};
use stock::CartJob;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn returns(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::MobileCart && CartJob::read(o, INTRODUCED) == CartJob::LibraryReturns
}

#[test]
fn return_shelves_support_every_volume_and_fit_the_cart_motion_envelope() {
    let mut shapes = [[0; 2]; 2];
    let mut empty = 0;
    let mut books = 0;
    let mut pitch = [f32::MAX, 0_f32];
    let mut max_triangles = 0;
    let (mut adjacent, mut same_binding) = (0u32, 0u32);
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::MobileCart, seed);
        o.size = dimensions(seed);
        CartJob::LibraryReturns.write(&mut o);
        let p = parameters(&o);
        let still = build_object(&o);
        let checked = audit::check(&o, &still).unwrap();
        max_triangles = max_triangles.max(checked.triangles);
        let (lo, hi) = still.bounds();
        assert!(lo.y.abs() < 1e-5 && (hi.y - o.size.y).abs() < 1e-5);
        assert!(still
            .parts
            .keys()
            .all(|(_, l)| matches!(part_label(l), "books" | "mobile_cart")));
        let audit = audit::program(&o);
        assert_eq!(audit["shelf_use"], "library_returns");
        let tiers = p.shelf_tops.len() - 1;
        assert_eq!(audit["return_shelves"].as_array().unwrap().len(), tiers);
        for level in 0..tiers {
            let shelf = BookShelf::new(&o, &p, level);
            shapes[tiers - 1][usize::from(shelf.faces) - 1] += 1;
            pitch = [pitch[0].min(shelf.pitch_deg), pitch[1].max(shelf.pitch_deg)];
            let mut count = 0;
            let mut last_binding = [None, None];
            shelf.books(GENERATOR_VERSION, |book| {
                let front = book.tf.rotation * Vec3::Z;
                let face = u8::from(front.z.signum() != shelf.first_side);
                let rack = shelf.transform(face).compute_affine().inverse();
                let mut mesh = Assembly::default();
                book.build(&mut mesh, GENERATOR_VERSION);
                let binding = mesh
                    .parts
                    .keys()
                    .find(|(_, l)| l.contains("#finish"))
                    .unwrap();
                if let Some(last) = last_binding[usize::from(face)].replace(binding.clone()) {
                    adjacent += 1;
                    same_binding += u32::from(last == *binding);
                }
                let (bottom, top) = mesh.bounds();
                assert!(
                    bottom.y >= shelf.floor - 1e-5 && top.y < p.shelf_tops[level + 1] - p.thickness
                );
                if shelf.faces == 2 {
                    assert!(bottom.z * front.z.signum() > 0. && top.z * front.z.signum() > 0.);
                }
                let mut contact = Vec2::splat(f32::INFINITY);
                for v in mesh.parts.values().flat_map(|g| &g.positions) {
                    let q = rack.transform_point3(Vec3::from_array(*v));
                    assert!(q.x.abs() <= shelf.stock_width * 0.5 + 1e-5);
                    assert!(q.z <= shelf.run + 1e-5 && q.y < shelf.height + 1e-5);
                    contact = contact.min(Vec2::new(q.y, q.z));
                }
                assert!(
                    contact.abs().max_element() < 1e-5,
                    "unsupported seed={seed} {contact:?}"
                );
                count += 1;
            });
            assert_eq!(audit["return_shelves"][level]["titles"], count);
            assert!(count <= 18 * u32::from(shelf.faces));
            empty += usize::from(count == 0);
            books += count;
        }
        if seed < 8 {
            let policy = IndoorMotionConfig {
                cart_fraction: 1.,
                ..default()
            };
            let points = |a: &Assembly| {
                let mut positions: Vec<_> = a
                    .parts
                    .values()
                    .flat_map(|g| &g.positions)
                    .map(|p| p.map(f32::to_bits))
                    .collect();
                positions.sort_unstable();
                positions
            };
            // Articulation must preserve the load for each generation of the binding.
            let archived = build_object_at_version(&o, None, INTRODUCED);
            for (version, parked) in [(INTRODUCED, &archived), (GENERATOR_VERSION, &still)] {
                let moving = build_object_at_version(&o, Some(&policy), version);
                assert_eq!(moving.joints.len(), 1);
                assert_eq!(moving.joints[0].parts.len(), parked.parts.len());
                assert_eq!(points(parked), points(&moving));
            }
            let old = build_object_at_version(&o, None, INTRODUCED - 1);
            CartJob::Utility.write(&mut o);
            let control = build_object_at_version(&o, None, INTRODUCED);
            assert_eq!(old.parts.len(), control.parts.len());
            for (key, mesh) in old.parts {
                let g = &control.parts[&key];
                assert_eq!(
                    (&mesh.positions, &mesh.indices, &mesh.uvs),
                    (&g.positions, &g.indices, &g.uvs)
                );
            }
        }
    }
    assert!(shapes.iter().flatten().all(|&count| count > 0) && empty > 0 && books > 150);
    assert!(
        same_binding > 0 && same_binding * 4 < adjacent,
        "consecutive matching bindings {same_binding}/{adjacent}"
    );
    eprintln!("library truck meshes=96 tiers_by_faces={shapes:?} titles={books} empty_tiers={empty} pitch={pitch:?} max_triangles={max_triangles} adjacent_matching_bindings={same_binding}/{adjacent}");
}

#[test]
fn library_trucks_leave_the_browsing_aisles_and_door_approaches_clear() {
    let mut stocked = 0;
    let mut eligible = 0;
    let mut first = None;
    for seed in 8000..8096 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Library, 0.65, 0, 0.20)
                .unwrap();
        validation::validate_layout(&scene).unwrap();
        let trucks: Vec<_> = scene.objects.iter().filter(|o| returns(o)).collect();
        assert!(trucks.len() <= 1);
        let stacks: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::LibraryStack && !o.neighbor)
            .collect();
        eligible += usize::from(!stacks.is_empty());
        if let Some(&o) = trucks.first() {
            if stocked < 2 {
                let geometry = validation::validate_geometry(&scene).unwrap();
                assert!(geometry.vertices > 1000);
                eprintln!(
                    "validated complete library mesh seed={seed} vertices={}",
                    geometry.vertices
                );
            }
            assert!(
                scene.placement_clear(o, 0.)
                    && scene.floor_support_clear(o.bounds().0, o.bounds().1)
            );
            assert!(stacks.iter().any(|s| {
                let local = s
                    .transform()
                    .compute_affine()
                    .inverse()
                    .transform_point3(o.position);
                local.x.abs() > s.size.x * 0.5
                    && local.x.abs() < s.size.x * 0.5 + 1.2
                    && local.z.abs() <= s.size.z * 0.75 + 1e-4
            }));
            if first.is_none() {
                first = Some(seed);
                let replay = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Library,
                    0.65,
                    0,
                    0.20,
                )
                .unwrap();
                assert_eq!(scene, replay);
                let archived: IndoorObject =
                    serde_json::from_slice(&serde_json::to_vec(o).unwrap()).unwrap();
                assert_eq!(*o, archived);
            }
            stocked += 1;
        }
    }
    assert!(
        stocked >= 5 && stocked < eligible,
        "installed={stocked} with stacks={eligible}"
    );
    eprintln!("library trucks rooms=96 with_stacks={eligible} installed={stocked} first={first:?}");
}

#[test]
#[ignore = "matched complete furnished-room CPU preparation timing"]
fn measure_library_returns_preparation() {
    use crate::scene::procedural_indoor::preparation::{PreparedIndoor, StagedAssets};
    use std::{hint::black_box, time::Instant};
    crate::headless::setup_globals(None);
    let rooms: Vec<_> = (8000..8096)
        .filter_map(|seed| {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Library, 0.65, 0, 0.)
                    .unwrap();
            let id = room.objects.iter().position(returns)?;
            Some((room, id))
        })
        .take(6)
        .collect();
    assert_eq!(rooms.len(), 6);
    let mut times = [Vec::new(), Vec::new()];
    for trial in 0..5 {
        for installed in [trial % 2, 1 - trial % 2] {
            let now = Instant::now();
            for (room, id) in &rooms {
                let mut room = room.clone();
                if installed == 0 {
                    CartJob::Utility.write(&mut room.objects[*id]);
                }
                let owners = (
                    Assets::<Image>::default(),
                    Assets::<StandardMaterial>::default(),
                    Assets::<Mesh>::default(),
                );
                black_box(
                    bevy::tasks::block_on(PreparedIndoor::build_with_materials(
                        room,
                        default(),
                        default(),
                        vec![],
                        StagedAssets::new(&owners.0),
                        StagedAssets::new(&owners.1),
                        StagedAssets::new(&owners.2),
                        true,
                    ))
                    .unwrap(),
                );
            }
            if trial > 0 {
                times[installed].push(now.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    eprintln!(
        "paired library preparation six rooms utility_ms={:?} returns_ms={:?}",
        times[0], times[1]
    );
}
