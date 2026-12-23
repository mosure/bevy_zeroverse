use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{semantic::SemanticLabel, RenderMode},
    scene::procedural_indoor::{
        layout::IndoorLayout,
        motion::capture_tests::{
            aim, camera_config, capture, load, save_color_gallery_to, SAMPLER,
        },
    },
};
mod canvas;
mod daylight;
mod greenery;
mod outlooks;
mod visitors;

#[test]
#[ignore = "furnished multi-view RGB, metric depth and semantics on software or hardware Vulkan"]
fn courtyard_arcades_in_furnished_color_views() {
    use crate::scene::procedural_indoor::plants::{
        bed::tree_well::TreeWell,
        landscape::optical::{background_in_gaps, check_depth, triangles},
    };
    let _guard = SAMPLER.lock().unwrap();
    let mut visible = 0;
    let mut open_views = 0;
    for seed in [2, 8, 15, 27] {
        let cfg = camera_config(seed, IndoorLayout::Courtyard);
        let modes = cfg.render_modes.clone();
        let (mut app, room) = load(cfg);
        let size = room.room_size;
        let roof = room.envelope.as_ref().unwrap().courtyard.unwrap();
        eprintln!(
            "court {seed}: galleries {:?}, {:.1}% open to sky",
            roof.galleries(size),
            100. * roof.open_area_m2() / size.xz().element_product()
        );
        let target = Vec3::new(-0.06 * size.x, 1.22, -0.09 * size.z);
        aim(
            &mut app,
            &[
                (Vec3::new(0.28 * size.x, 1.68, 0.43 * size.z), target),
                (
                    Vec3::new(-0.40 * size.x, 2.45, -0.38 * size.z),
                    -target + 2.60 * Vec3::Y,
                ),
            ],
            71.,
        );
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        for (i, view) in sample.views.iter().enumerate() {
            let (beyond, parapet) = open_bay_depths(&room, view);
            if beyond > 0 || parapet > 0 {
                eprintln!("court {seed} view {i}: {beyond} samples beyond open bays, {parapet} on the parapet");
            }
            open_views += usize::from(beyond >= 16 && parapet >= 8);
        }
        let floor = SemanticLabel::Floor.color().to_linear().to_f32_array();
        let mut paved_pixels = 0;
        for view in &sample.views {
            let semantics = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
            let depths = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
            paved_pixels += semantics
                .iter()
                .zip(depths)
                .filter(|(l, d)| **l == floor && d[0].is_finite() && d[0] > 0.)
                .count();
        }
        assert!(paved_pixels > 500, "missing courtyard paving at {seed}");
        for o in &room.objects {
            let Some(well) = TreeWell::for_object(o, room.generator_version) else {
                continue;
            };
            let mut canopy = well.canopy;
            canopy.root = o.transform().transform_point(canopy.root);
            canopy.yaw += o.yaw;
            let mesh = triangles(canopy);
            for (index, v) in sample.views.iter().enumerate() {
                let (pixels, checked, matched) = check_depth(v, canopy, &mesh);
                let gaps = background_in_gaps(v, canopy, &mesh);
                eprintln!("courtyard {seed} view {index} {:?}: {pixels} labeled crown pixels, {matched}/{checked} within 12 mm, {gaps} rays to background", canopy.habit);
                if checked >= 16 {
                    assert!(matched * 10 >= checked * 9);
                    visible += usize::from(gaps >= 2);
                }
            }
        }
        if let Some(dir) = std::env::var_os("ZEROVERSE_PATIO_VIEWS") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            save_color_gallery_to(&sample, 2, &[0], &dir.join(format!("court-{seed}.png")));
        }
    }
    assert!(
        visible >= 2,
        "expected measurable tree foliage and gaps from multiple views"
    );
    assert!(
        open_views >= 2,
        "expected a visible parapet and exterior in multiple exposures, got {open_views}"
    );
}

/// Reconstruct samples using each exposure's actual calibration. Test the
/// complete wall thickness so oblique rays onto jambs are not counted as sky.
fn open_bay_depths(room: &IndoorManifest, view: &crate::sample::View) -> (usize, usize) {
    let (beyond, parapet, _) = inspect_bay_depths(room, view);
    (beyond, parapet)
}

fn inspect_bay_depths(room: &IndoorManifest, view: &crate::sample::View) -> (usize, usize, usize) {
    let e = room.envelope.as_ref().unwrap();
    let k = view.calibration.as_ref().unwrap();
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let z = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let classes = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let colors = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
    let wall = SemanticLabel::Wall.color().to_linear().to_f32_array();
    let glass = SemanticLabel::Window.color().to_linear().to_f32_array();
    let [width, height] = k.image_size;
    let mut beyond = 0;
    let mut parapet = 0;
    let mut arch_faces = 0;
    for w in &e.walls {
        let Some(f) = &w.open_frontage else { continue };
        let tf = e.wall_transform(w.edge);
        let eye = tf.rotation.inverse() * (world.w_axis.truncate() - tf.translation);
        for y in (0..height).step_by(5) {
            for x in (0..width).step_by(5) {
                let idx = (y * width + x) as usize;
                let pixel = [x as f32 + 0.5, y as f32 + 0.5];
                let Some(point) = k.unproject(pixel, z[idx][0]) else {
                    continue;
                };
                let point =
                    tf.rotation.inverse() * world.transform_vector3(Vec3::from_array(point));
                if !point.is_finite() || point.z >= -1e-6 {
                    continue;
                }
                let front = eye - point * (eye.z / point.z);
                let back = eye - point * ((eye.z + e.wall_thickness()) / point.z);
                for b in &f.bays_m {
                    let in_span = |p: Vec3| p.x > b.x + 0.06 && p.x < b.y - 0.06;
                    if !in_span(front) || !in_span(back) {
                        continue;
                    }
                    let actual_z = eye.z + point.z;
                    // Independent of the mesh and ray clipper. Chords sit
                    // inside the analytic ellipse by at most 1-cos(pi/32)
                    // in normalized space. Stay away from its silhouette.
                    let radius = |p: Vec3| {
                        f.arch_rise_m.map_or(0., |rise| {
                            let u = (2. * p.x - b.x - b.y) / (b.y - b.x);
                            let v = (1. + (p.y - f.head_m) / rise).max(0.);
                            if v > 0. {
                                u.hypot(v)
                            } else {
                                0.
                            }
                        })
                    };
                    if front.y < f.head_m - 0.04 && radius(front) > 1.025 {
                        assert!(
                            actual_z > -0.015,
                            "missing spandrel at {}, pixel {pixel:?}",
                            room.seed
                        );
                        arch_faces += usize::from(classes[idx] == wall && actual_z.abs() < 0.015);
                    } else if [front, back].iter().all(|p| {
                        p.y > f.sill_m + 0.08 && p.y < f.head_m - 0.08 && radius(*p) < 0.975
                    }) {
                        if actual_z < -e.wall_thickness() - 0.3 {
                            assert!(colors[idx].iter().all(|c| c.is_finite()));
                            beyond += 1;
                        } else if actual_z < 0.015
                            && (classes[idx] == wall || classes[idx] == glass)
                        {
                            // A wall or glass pane cannot occupy the open reveal.
                            assert!(
                                actual_z < -e.wall_thickness() + 0.015,
                                "spurious depth inside open bay at {}, pixel {pixel:?}",
                                room.seed
                            );
                        }
                    } else if front.y > 0.16
                        && front.y < f.sill_m - 0.12
                        && classes[idx] == wall
                        && actual_z.abs() < 0.035
                    {
                        parapet += 1;
                    }
                }
            }
        }
    }
    (beyond, parapet, arch_faces)
}

#[derive(Clone, Copy)]
struct WindowSite {
    seed: u64,
    parcel: usize,
    opening: WindowView,
    score: f32,
}

impl WindowSite {
    fn interior(&self, table: Vec3, height: f32) -> (Vec3, Vec3) {
        let w = self.opening;
        let target = table + Vec3::Y * (height + 0.05);
        let glass = w.center.extend(w.sill + 0.52 * (w.head - w.sill)).xzy();
        (glass + (glass - target).normalize() * 1.15, target)
    }
}

fn dining_windows() -> [WindowSite; 3] {
    let mut best = [None; 3];
    // Mixed scenes can change use, glazing and vistas as the generator evolves.
    // Choose by the physical sightline before rendering. Each kind needs a
    // real interior view and enough space outdoors for its control camera.
    for seed in 0..512 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let district = District::sample(&room);
        let plan = ExteriorPlan::new(&room, &district);
        // Use an actual clear pane. The midpoint of a whole opening can be
        // solid joinery, or a closed shade can hide an otherwise visible table.
        let mut panes = Vec::new();
        if let Some(e) = &room.envelope {
            for wall in &e.walls {
                let Some(f) = wall.facade.as_ref().filter(|f| {
                    f.shade == crate::scene::procedural_indoor::architecture::facade::Shade::None
                }) else {
                    continue;
                };
                let tf = e.wall_transform(wall.edge);
                for window in f
                    .openings
                    .iter()
                    .filter(|w| w.glazing.as_ref().is_some_and(|g| g.treatment == 0))
                {
                    for pane in f.pane_installations(window) {
                        let mid = pane.min.midpoint(pane.max);
                        panes.push(WindowView {
                            center: tf.transform_point(Vec3::new(mid.x, 0., 0.)).xz(),
                            normal: (tf.rotation * Vec3::NEG_Z).xz(),
                            width: pane.max.x - pane.min.x,
                            sill: pane.min.y,
                            head: pane.max.y,
                        });
                    }
                }
            }
        }
        for (i, p) in plan.sites.iter().enumerate() {
            let p = seating::patio_frame(p, room.generator_version);
            let Some(dining) = Dining::fit(&p, room.generator_version) else {
                continue;
            };
            let (kind, height) = match &dining.furniture {
                Furniture::Picnic { top, .. } => (0, top.y),
                Furniture::Cafe(cafe) => (1 + usize::from(cafe.shade.is_some()), cafe.height),
            };
            let table = dining.transform(&p).translation - district.elevation.rise * Vec3::Y;
            let target = table.xz();
            for w in &panes {
                let direction = target - w.center;
                let distance = direction.length();
                let front = w.normal.dot(direction.normalize_or_zero());
                if front < 0.91
                    || w.sill > 1.45
                    || w.width < 0.52
                    || w.head - w.sill < 0.55
                    || !(4.6..=14.).contains(&distance)
                {
                    continue;
                }
                let score = distance + 6. * (1. - front) + w.sill - w.width.min(2.8) * 0.5;
                if best[kind].is_none_or(|b: WindowSite| score < b.score) {
                    let site = WindowSite {
                        seed,
                        parcel: i,
                        opening: *w,
                        score,
                    };
                    let (eye, aim) = site.interior(table, height);
                    if room.camera_clear(eye) && room.camera_view_clear(eye, aim) {
                        best[kind] = Some(site);
                    }
                }
            }
        }
    }
    std::array::from_fn(|i| {
        best[i].unwrap_or_else(|| {
            panic!(
                "no clear window onto {}",
                [
                    "a picnic table",
                    "an open café table",
                    "a shaded café table"
                ][i]
            )
        })
    })
}

#[test]
#[ignore = "real glazing, an exterior control and calibrated RGB/semantic/depth on Vulkan"]
fn outdoor_dining_is_visible_through_room_windows() {
    let _guard = SAMPLER.lock().unwrap();
    for (name, site) in ["picnic", "bistro", "shade"]
        .into_iter()
        .zip(dining_windows())
    {
        let cfg = camera_config(site.seed, IndoorLayout::Mixed);
        let modes = cfg.render_modes.clone();
        let (mut app, room) = load(cfg);
        let district = District::sample(&room);
        let plan = ExteriorPlan::new(&room, &district);
        let p = seating::patio_frame(&plan.sites[site.parcel], room.generator_version);
        let set = Dining::fit(&p, room.generator_version).unwrap();
        let mut tf = set.transform(&p);
        tf.translation.y -= district.elevation.rise;
        let (h, half) = match &set.furniture {
            Furniture::Picnic { top, .. } => (top.y, top.xz() * 0.5),
            Furniture::Cafe(cafe) => (cafe.height, Vec2::splat(cafe.radius)),
        };
        let (eye, target) = site.interior(tf.translation, h);
        let toward_window = (eye - target).xz().normalize().extend(0.).xzy();
        aim(
            &mut app,
            &[
                (eye, target),
                (
                    tf.translation + toward_window * 3.90 + Vec3::Y * 1.70,
                    target + Vec3::Y * if name == "shade" { 0.52 } else { 0.10 },
                ),
            ],
            54.,
        );
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        let table = SemanticLabel::Table.color().to_linear().to_f32_array();
        let sky = SemanticLabel::Sky.color().to_linear().to_f32_array();
        let inv = tf.compute_affine().inverse();
        for (i, view) in sample.views.iter().enumerate() {
            let k = view.calibration.as_ref().unwrap();
            let world = Mat4::from_cols_array_2d(&view.world_from_view);
            let width = k.image_size[0] as usize;
            let semantics = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
            let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
            let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
            let count = semantics
                .iter()
                .enumerate()
                .filter(|&(j, label)| {
                    if *label != table && *label != sky {
                        return false;
                    }
                    let point = k
                        .unproject(
                            [(j % width) as f32 + 0.5, (j / width) as f32 + 0.5],
                            depth[j][0],
                        )
                        .expect("finite depth on the tabletop or sky shell");
                    let point = world.transform_point3(Vec3::from_array(point));
                    if *label == sky {
                        assert!(
                            point.y >= ground::GRADE - district.elevation.rise - 0.02,
                            "sky below patio grade at {}: {point}",
                            site.seed
                        );
                        return false;
                    }
                    let local = inv.transform_point3(point);
                    local.xz().abs().cmple(half + 0.015).all()
                        && (local.y - h).abs() < 0.04
                        && rgb[j].iter().all(|c| c.is_finite())
                })
                .count();
            eprintln!(
                "{name} seed {} camera {i}: {count} calibrated tabletop pixels",
                site.seed
            );
            assert!(
                count >= if i == 0 { 20 } else { 80 },
                "{name} tabletop not visible in camera {i} of room {}",
                site.seed
            );
        }
        if let Some(dir) = std::env::var_os("ZEROVERSE_PATIO_VIEWS") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            save_color_gallery_to(
                &sample,
                2,
                &[0],
                &dir.join(format!("window-{name}-{}.png", site.seed)),
            );
        }
    }
}

#[test]
#[ignore = "furnished pocket patio on the RGB, depth and semantic render paths"]
fn courtyard_pocket_patio_in_color_and_metric_depth() {
    use crate::scene::procedural_indoor::plants::landscape::optical::{
        background_in_gaps, check_depth, triangles,
    };
    let _guard = SAMPLER.lock().unwrap();
    // Select on furnishings alone; do not use camera poses or resulting pixels.
    let (seed, p, tree, root) = (0..96)
        .find_map(|seed| {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let plan = ExteriorPlan::new(&room, &District::sample(&room));
            trees::sites(&room, &plan.sites).into_iter().find_map(|i| {
                let p = seating::patio_frame(&plan.sites[i], room.generator_version);
                if p.kind != 2 || Dining::fit(&p, room.generator_version).is_some() {
                    return None;
                }
                let (mut plants, tree) = garden_stock(&room, &p, true);
                let t = tree?;
                let bed = ground::patio(
                    &mut Assembly::default(),
                    &p,
                    &mut plants,
                    room.generator_version,
                );
                let seats = seating::plan(&p, bed, &plants);
                seats.iter().any(Option::is_some).then_some((
                    seed,
                    p,
                    t.canopy,
                    plants[t.stem].position,
                ))
            })
        })
        .expect("planted patio with a bench and standing room");
    let cfg = camera_config(seed, IndoorLayout::Courtyard);
    let modes = cfg.render_modes.clone();
    let (mut app, _) = load(cfg);
    let frame = ground::Frame::new(p.center, p.yaw);
    let mut corners = [
        Vec2::ONE,
        -Vec2::ONE,
        Vec2::new(1., -1.),
        Vec2::new(-1., 1.),
    ]
    .map(|s| frame.point(s * 0.46 * p.size, 1.60));
    corners.sort_by(|a, b| {
        b.distance_squared(root)
            .total_cmp(&a.distance_squared(root))
    });
    let center = root + Vec3::Y * (tree.height * 0.45);
    aim(
        &mut app,
        &[(corners[0], center), (corners[1].with_y(1.90), center)],
        73.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    let mut canopy = tree;
    canopy.root = root;
    let mesh = triangles(canopy);
    let mut verified = 0;
    for (index, view) in sample.views.iter().enumerate() {
        let (pixels, checked, matched) = check_depth(view, canopy, &mesh);
        let gaps = background_in_gaps(view, canopy, &mesh);
        eprintln!("pocket patio {seed} view {index}: {pixels} plant pixels, {matched}/{checked} crown rays within 12 mm, {gaps} rays through gaps");
        if checked >= 16 {
            assert!(matched * 10 >= checked * 9);
            verified += usize::from(gaps >= 2);
        }
    }
    assert!(verified >= 1, "missing pocket patio tree");
    if let Some(dir) = std::env::var_os("ZEROVERSE_PATIO_VIEWS") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        save_color_gallery_to(&sample, 2, &[0], &dir.join(format!("pocket-{seed}.png")));
    }
}
