use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;
#[cfg(not(target_arch = "wasm32"))]
mod optical;
// Address the planted crown by form. Parcel indices can change when a
// street is installed outside the window.
const WINDOW_SITES: &[(u64, Habit)] = &[
    (35, Habit::Spreading),
    (33, Habit::Conifer),
    (10, Habit::FlatTopped),
    (68, Habit::Vase),
];

// Use the same aperture rule when discovering a fixture and rendering it.
// Two trees in one neighbourhood can share a habit (e.g. room 35).
fn facing_window(windows: &[WindowView], root: Vec2) -> Option<&WindowView> {
    windows
        .iter()
        .filter(|w| w.width >= 1.0 && w.sill < 2.2 && w.head - w.sill > 0.8)
        .filter(|w| w.normal.dot((root - w.center).normalize_or_zero()) > 0.85)
        .min_by(|a, b| {
            a.center
                .distance_squared(root)
                .total_cmp(&b.center.distance_squared(root))
        })
}

#[test]
#[ignore = "paired 64-room exterior mesh construction benchmark"]
fn measure_landscape_tree_cost() {
    use std::time::Instant;
    let mut samples = Vec::new();
    for seed in 0..64 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 3, 0.25).unwrap();
        let mut triangles = [0; 2];
        let mut elapsed = [0.; 2];
        for i in [seed as usize % 2, 1 - seed as usize % 2] {
            room.generator_version = VERSION - 1 + i as u32;
            let mut mesh = Assembly::default();
            let begin = Instant::now();
            super::super::build(&mut mesh, &room);
            elapsed[i] = begin.elapsed().as_secs_f64() * 1000.;
            triangles[i] = mesh
                .parts
                .values()
                .map(|g| g.indices.len() / 3)
                .sum::<usize>();
        }
        samples.push((seed, triangles, elapsed));
    }
    let sum = |i: usize| samples.iter().map(|(_, _, ms)| ms[i]).sum::<f64>();
    let tris = |i: usize| {
        samples
            .iter()
            .map(|(_, counts, _)| counts[i])
            .sum::<usize>()
    };
    eprintln!(
        "64 matched exterior builds: 415 {:.2} ms, {} triangles; 416 {:.2} ms, {} triangles",
        sum(0),
        tris(0),
        sum(1),
        tris(1)
    );
    if let Some(path) = std::env::var_os("ZEROVERSE_TREE_COST") {
        std::fs::write(path, serde_json::to_vec(&samples).unwrap()).unwrap();
    }
}

#[test]
fn rooted_trees_fit_their_plots_companions_and_sky_and_replay() {
    let mut forms = [0; 4];
    let mut tall = 0;
    let mut heights = Vec::new();
    let mut counts = [0; MAX_TREES + 1];
    let mut max_triangles = 0;
    let mut candidates = Vec::new();
    for seed in 0..96 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let plan = ExteriorPlan::new(&scene, &District::sample(&scene));
        let plots = sites(&scene, &plan.sites);
        assert!(plots.len() <= MAX_TREES);
        scene.world_yaw = 0.78;
        assert_eq!(plots, sites(&scene, &plan.sites));
        let mut count = 0;
        for i in plots.into_iter().filter(|&i| plan.sites[i].kind == 1) {
            let p = &plan.sites[i];
            let (plants, Some(tree)) = garden_stock(&scene, p, true) else {
                continue;
            };
            let (again, replay) = garden_stock(&scene, p, true);
            assert_eq!(again, plants);
            assert_eq!(replay, Some(tree));
            let nursery = garden_plants(&scene, p);
            for (j, neighbour) in plants.iter().enumerate() {
                if j != tree.stem {
                    assert_eq!(neighbour, &nursery[j]);
                }
            }
            let stem = tree.stem;
            let tree = tree.canopy;
            let frame = ground::Frame::new(p.center, p.yaw);
            assert!(frame
                .local(tree.root.xz())
                .abs()
                .cmple(p.size * 0.5 - tree.radius)
                .all());
            assert_eq!(plants[stem].position, tree.root);
            let mut soil = Assembly::default();
            ground::planting_bed::build(&mut soil, p, &plants);
            let ray = tree.root + Vec3::Y;
            let support = soil
                .parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(|ids| {
                        let tri = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
                        crate::scene::procedural_indoor::envelope::ray_triangle(
                            ray,
                            Vec3::NEG_Y,
                            tri,
                        )
                    })
                })
                .min_by(f32::total_cmp);
            assert!(
                support.is_some_and(|d| (d - 1.).abs() < 1e-4),
                "seed {seed}: soil at {support:?}"
            );
            count += 1;
            forms[tree.habit as usize] += 1;
            heights.push(tree.height);
            tall += usize::from(tree.height > 4.5);
            let mut a = Assembly::default();
            tree.build(&mut a);
            let view = facing_window(&plan.windows, tree.root.xz());
            if view.is_some() && WINDOW_SITES.contains(&(seed, tree.habit)) {
                if let Some(dir) = std::env::var_os("ZEROVERSE_TREE_AUDIT_DIR") {
                    let dir = std::path::PathBuf::from(dir);
                    std::fs::create_dir_all(&dir).unwrap();
                    crate::scene::procedural_indoor::geometry::preview::orthographic(
                        &a,
                        tree.root + 0.5 * tree.height * Vec3::Y,
                        tree.height * 1.17,
                        300,
                        Vec3::new(0.42, 0.10, 1.),
                    )
                    .save(dir.join(format!("tree-{seed}.png")))
                    .unwrap();
                }
            }
            let tris = super::super::qualification::check(&a);
            max_triangles = max_triangles.max(tris);
            assert!(tris <= 28_000, "seed {seed}, {tris} triangles");
            let sky = super::super::super::background::radius(&scene) * 0.966;
            let mut ymin = f32::INFINITY;
            let mut ymax = f32::NEG_INFINITY;
            for ((surface, class), g) in &a.parts {
                assert_eq!(
                    crate::scene::procedural_indoor::objects::part_label(class),
                    "plant"
                );
                if let Some(slot) =
                    crate::scene::procedural_indoor::materials::finish_slot(*surface, class)
                {
                    assert!(
                        crate::scene::procedural_indoor::materials::registered_finish(
                            *surface, slot
                        )
                    );
                }
                assert!(matches!(
                    surface,
                    Surface::Bark | Surface::Leaf | Surface::LeafLight
                ));
                for v in &g.positions {
                    let point = Vec3::from_array(*v);
                    let local = point - tree.root;
                    ymin = ymin.min(local.y);
                    ymax = ymax.max(local.y);
                    assert!(point.length() < sky);
                    assert!(
                        local.xz().length() <= tree.radius,
                        "seed {seed}: crown outside fit"
                    );
                    for (_, other) in plants.iter().enumerate().filter(|(j, _)| *j != stem) {
                        if point.y < other.position.y + other.size.y + 0.01 {
                            assert!(
                                point.xz().distance(other.position.xz())
                                    > other.size.xz().length() * 0.5,
                                "seed {seed}: understory collision"
                            );
                        }
                    }
                }
            }
            assert!(ymin < 0. && ymin > -0.06 && (ymax - tree.height).abs() < 0.003);
            if let Some(w) = view {
                let delta = tree.root.xz() - w.center;
                candidates.push((
                    seed,
                    i,
                    tree.habit as u8,
                    tree.height,
                    delta.length(),
                    w.normal.dot(delta.normalize_or_zero()),
                    w.width,
                ));
            }
        }
        counts[count] += 1;
        scene.generator_version = VERSION - 1;
        assert!(sites(&scene, &plan.sites).is_empty());
    }
    heights.sort_by(f32::total_cmp);
    for &(seed, form) in WINDOW_SITES {
        assert!(
            candidates.iter().any(|v| v.0 == seed && v.2 == form as u8),
            "no facing window for {form:?} at seed {seed}"
        );
    }
    eprintln!("landscape trees: room counts {counts:?}, forms {forms:?}, tall {tall}, sampled heights {:?}, max triangles {max_triangles}", [heights[0], heights[heights.len()/2], *heights.last().unwrap()]);
    if let Some(path) = std::env::var_os("ZEROVERSE_TREE_FIXTURES") {
        std::fs::write(path, serde_json::to_vec(&candidates).unwrap()).unwrap();
    }
    assert!(counts[0] > 8 && counts[1] > 8 && counts[2] + counts[3] > 2);
    assert!(forms.iter().all(|&n| n >= 3) && tall >= 8);
}
