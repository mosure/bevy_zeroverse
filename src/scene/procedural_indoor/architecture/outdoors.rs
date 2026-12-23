//! Compact exterior context: separated parcels, varied buildings and courtyards.
//! The finite sky closure remains behind these metric, shadow-casting meshes.
use super::super::{layout::IndoorObject, plants};
use super::*;
mod buildings;
pub(crate) use buildings::terrace::gallery_wing;
mod courtside;
mod elevation;
use elevation::Elevation;
pub(crate) use elevation::VERSION as ELEVATION_VERSION;
mod frontage_layout;
mod frontages;
mod ground;
mod midground;
mod patio;
mod pergola;
mod planting;
mod plinth;
mod program;
#[cfg(test)]
mod qualification;
mod seating;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sky_tests;
mod trees;
use program::{Building, District};
mod streets;

const MAX_PARCELS: usize = 18;
const _: () = assert!(MAX_PARCELS <= u32::BITS as usize);

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
struct Parcel {
    center: Vec2,
    size: Vec2,
    yaw: f32,
    kind: u8,
    seed: u64,
}
fn counts(sites: &[Parcel]) -> [usize; 4] {
    let mut counts = [0; 4];
    for p in sites {
        counts[p.kind as usize] += 1;
    }
    counts
}

/// Realized exterior construction controls for dataset distribution reports.
pub(crate) fn measurements(scene: &IndoorManifest) -> Vec<(&'static str, f32)> {
    let d = District::sample(scene);
    let level = d.elevation;
    let mut out = vec![
        ("exterior_storeys_below_room", f32::from(level.storeys)),
        ("exterior_floor_above_grade_m", level.rise - ground::GRADE),
        ("exterior_solar_probability", level.solar_fraction),
        (
            "exterior_planted_plot_fraction",
            buildings::skyline::planted_fraction(scene, &d),
        ),
        (
            "exterior_perimeter_street",
            u8::from(level.street.is_some()) as f32,
        ),
        ("exterior_building_probability", d.building_fraction),
        ("exterior_parcel_scale", d.parcel_scale),
        ("exterior_walkway_width_m", d.paving_width),
    ];
    let ExteriorPlan {
        windows,
        sites: parcels,
        rows: terraces,
        frontage,
    } = ExteriorPlan::new(scene, &d);
    for (name, count) in [
        "exterior_building_parcels",
        "exterior_garden_parcels",
        "exterior_courtyard_parcels",
        "exterior_pergola_parcels",
    ]
    .into_iter()
    .zip(counts(&parcels))
    {
        out.push((name, count as f32));
    }
    if let Some(fraction) = window_context_fraction(&windows, &parcels) {
        out.push(("exterior_window_context_fraction", fraction));
    }
    if let Some(fraction) = frontage {
        out.push(("exterior_ground_storey_frontage_fraction", fraction));
    }
    for p in parcels.iter().filter(|p| p.kind == 3) {
        let shelter = pergola::Program::sample(p);
        shelter.measure(&mut out);
        if let Some(deck) = shelter.deck(p, scene) {
            deck.measure(p, scene, &mut out);
        }
    }
    let sides = frontages::viewed_sides(&parcels, &windows);
    out.push((
        "exterior_viewed_frontages",
        sides.iter().flatten().count() as f32,
    ));
    out.push(("exterior_terrace_rows", terraces.len() as f32));
    for row in &terraces {
        out.push(("exterior_terrace_frontage_m", row.size.x));
        out.push(("exterior_terrace_roof_clearance_m", row.eaves_limit));
    }
    let mut entrances = Vec::new();
    for (i, p) in parcels.iter().enumerate().filter(|(_, p)| p.kind == 0) {
        let b = Building::on_site(scene, p, level);
        if let Some(base) = &b.plinth {
            base.measure(&b, p.size, &mut out);
        }
        if let Some(entry) = buildings::main_entrance(p, &b) {
            entrances.push((i, entry));
        }
        out.extend([
            ("exterior_building_width_m", p.size.x),
            ("exterior_building_depth_m", p.size.y),
            ("exterior_storeys", b.levels as f32),
            ("exterior_storey_height_m", b.pitch),
            ("exterior_roof_type", b.roof as f32),
            (
                "exterior_building_wings",
                if b.split < 1. { 2. } else { 1. },
            ),
            ("exterior_window_bay_pitch_m", b.bay_pitch),
            (
                "exterior_window_requested_width_fraction",
                b.window_fraction,
            ),
            ("exterior_window_height_fraction", b.window_height),
            (
                "exterior_window_nominal_recess_m",
                b.window_installation.recess_m,
            ),
            (
                "exterior_window_sash_rebate_m",
                b.window_installation.rebate_m,
            ),
            ("exterior_building_distance_m", p.center.length()),
        ]);
    }
    ground::measure(scene, &windows, &d, &parcels, &mut entrances, &mut out);
    streets::measure(
        scene, &d, &windows, &parcels, &terraces, &entrances, &mut out,
    );
    out
}
/// Permanent facade apertures in the room frame. Landscape placement is
/// independent of the requested cameras, trajectory and world yaw.
#[derive(Clone, Copy)]
struct WindowView {
    center: Vec2,
    normal: Vec2,
    width: f32,
    sill: f32,
    head: f32,
}

fn window_openings(scene: &IndoorManifest) -> Vec<WindowView> {
    let mut windows = Vec::new();
    let mut collect = |tf: Transform, min: Vec2, max: Vec2| {
        let normal = (tf.rotation * Vec3::NEG_Z).xz();
        let x = (min.x + max.x) * 0.5;
        windows.push(WindowView {
            center: tf.transform_point(Vec3::new(x, 0., 0.)).xz(),
            normal,
            width: max.x - min.x,
            sill: min.y,
            head: max.y,
        });
    };
    if let Some(e) = &scene.envelope {
        for wall in &e.walls {
            let tf = e.wall_transform(wall.edge);
            for (min, max) in wall.aperture_bounds() {
                collect(tf, min, max);
            }
        }
    } else if let Some(exterior) = &scene.exterior {
        for f in &exterior.facades {
            let tf = f.side.transform(scene.room_size);
            for o in &f.openings {
                collect(tf, o.min, o.max);
            }
        }
    }
    if let Some(w) = scene
        .adjoining_elevation
        .as_ref()
        .and_then(|p| p.windows.as_ref())
    {
        if let Some((a, b)) = w.endpoints(scene) {
            let tf = super::super::envelope::polygon::wall_frame(a, b);
            for o in &w.facade.openings {
                collect(tf, o.min, o.max);
            }
        }
    }
    windows
}

fn window_context_fraction(rays: &[WindowView], sites: &[Parcel]) -> Option<f32> {
    if rays.is_empty() {
        return None;
    }
    Some(
        rays.iter()
            .filter(|w| {
                sites.iter().any(|s| {
                    let delta = s.center - w.center;
                    delta.normalize_or_zero().dot(w.normal) > 0.85 && delta.length() < 15.
                })
            })
            .count() as f32
            / rays.len() as f32,
    )
}

struct ExteriorPlan {
    windows: Vec<WindowView>,
    sites: Vec<Parcel>,
    rows: Vec<midground::Terrace>,
    frontage: Option<f32>,
}

impl ExteriorPlan {
    fn new(scene: &IndoorManifest, district: &District) -> Self {
        let windows = window_openings(scene);
        let (mut sites, fixed) = propose_parcels(scene, &windows, district);
        // The footprint intersections stay valid when a parcel changes use.
        let horizon = frontage_layout::Horizon::new(&sites, &windows);
        horizon.assign(&mut sites, scene.seed, district.building_fraction, fixed);
        let frontage = horizon.coverage(&sites);
        let rows = midground::plan(scene, district, &horizon, &sites);
        Self {
            windows,
            sites,
            rows,
            frontage,
        }
    }
}

fn propose_parcels(
    scene: &IndoorManifest,
    windows: &[WindowView],
    district: &District,
) -> (Vec<Parcel>, usize) {
    let mut rng = stream(scene.seed, 6340);
    let mut parcels: Vec<Parcel> = vec![];
    let half = scene.room_size.xz() * 0.5;
    let limits = courtside::SiteLimits::new(scene, district);
    courtside::reserve_frontages(scene, windows, district, &limits, &mut parcels);
    let fixed = parcels.len();
    let directed = (windows.len() * 9).min(128);
    for attempt in 0..directed + 192 {
        if parcels.len() >= MAX_PARCELS {
            break;
        }
        // Larger continuous footprints break the repeated narrow tower silhouette.
        // Late proposals use smaller plots to fill genuine available gaps.
        let scale = if attempt < directed + 64 {
            district.parcel_scale
        } else {
            1.
        };
        let size = Vec2::new(
            rng.random_range(2.6..4.8) * scale,
            rng.random_range(2.2..4.4) * scale,
        );
        let radius = size.length() * 0.5;
        let (center, yaw) = if attempt < directed {
            let WindowView {
                center: origin,
                normal,
                ..
            } = windows[attempt % windows.len()];
            let tangent = Vec2::new(-normal.y, normal.x);
            let center = origin
                + normal * rng.random_range(3.2..12.5)
                + tangent * rng.random_range(-3.4..3.4);
            (
                center,
                (-normal.x).atan2(-normal.y) + rng.random_range(-0.10..0.10),
            )
        } else {
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            (
                Vec2::new(angle.cos(), angle.sin()) * (half.length() + rng.random_range(3.0..10.0)),
                district.street_yaw + rng.random_range(-0.12..0.12),
            )
        };
        if !limits.fits(&parcels, center, radius) {
            continue;
        }
        let kind = if rng.random_bool(district.building_fraction as f64) {
            0
        } else {
            rng.random_range(1..=3)
        };
        parcels.push(Parcel {
            center,
            size,
            yaw,
            kind,
            seed: rng.random(),
        });
    }
    (parcels, fixed)
}
fn box_at(
    a: &mut Assembly,
    p: &Parcel,
    surface: Surface,
    label: &str,
    center: Vec3,
    size: Vec3,
    bevel: f32,
) {
    let rotation = Quat::from_rotation_y(p.yaw);
    a.part(
        surface,
        &super::super::materials::exterior::label(surface, label, p.seed),
    )
    .cuboid(
        size,
        bevel,
        Transform::from_translation(Vec3::new(p.center.x, 0., p.center.y) + rotation * center)
            .with_rotation(rotation),
    );
}
fn garden_plants(scene: &IndoorManifest, p: &Parcel) -> Vec<IndoorObject> {
    if scene.generator_version < plants::LANDSCAPE_VERSION {
        return scene
            .objects
            .first()
            .map_or_else(Vec::new, |template| planting::historical(p, template));
    }
    planting::sample(scene.seed, p)
}

/// Potted exterior vegetation for callers building a palette without a list of mesh parts.
pub(crate) fn pergola_plants(scene: &IndoorManifest) -> impl Iterator<Item = IndoorObject> + '_ {
    ExteriorPlan::new(scene, &District::sample(scene))
        .sites
        .into_iter()
        .filter(|p| p.kind == 3)
        .flat_map(move |p| {
            pergola::Program::sample(&p)
                .deck(&p, scene)
                .map_or_else(|| garden_plants(scene, &p), |deck| deck.plants)
        })
}

fn garden_stock(
    scene: &IndoorManifest,
    p: &Parcel,
    tree_site: bool,
) -> (Vec<IndoorObject>, Option<trees::Tree>) {
    let mut plants = garden_plants(scene, p);
    let tree = if tree_site {
        trees::Tree::fit(scene, p, &mut plants)
    } else {
        None
    };
    (plants, tree)
}

fn garden(
    a: &mut Assembly,
    p: &Parcel,
    vegetation: &[IndoorObject],
    version: u32,
    tree: Option<&trees::Tree>,
) {
    for (i, plant) in vegetation.iter().enumerate() {
        if let Some(tree) = tree.filter(|t| t.stem == i) {
            // Paved patios sink their soil below the deck after placing plants.
            let mut canopy = tree.canopy;
            canopy.root = plant.position;
            canopy.build(a);
            continue;
        }
        let tf = plant.transform();
        let mut parts = Assembly::default();
        let rooted = if p.kind != 3 {
            plants::build_in_ground(&mut parts, plant, version);
            if version >= plants::LANDSCAPE_VERSION {
                for ((surface, _), g) in parts.parts {
                    a.part(surface, "plant")
                        .append_rigid(&g, tf.rotation, tf.translation);
                }
                continue;
            }
            parts.parts.retain(|(s, _), _| {
                matches!(
                    s,
                    Surface::Bark | Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated
                )
            });
            parts
                .parts
                .iter()
                .filter(|((s, _), _)| *s == Surface::Bark)
                .flat_map(|(_, g)| g.positions.iter().map(|v| v[1]))
                .fold(f32::INFINITY, f32::min)
        } else {
            plants::build_at_version(&mut parts, plant, version);
            0.
        };
        for ((surface, label), mut g) in parts.parts {
            for v in &mut g.positions {
                *v = tf
                    .transform_point(Vec3::from_array(*v) - Vec3::Y * rooted)
                    .to_array();
            }
            for n in &mut g.normals {
                *n = (tf.rotation * Vec3::from_array(*n)).to_array();
            }
            // All parts share the plant class. Keep the finish selected by the
            // planter when this parcel is merged into the exterior architecture.
            a.part(
                surface,
                if label.starts_with("plant#") {
                    &label
                } else {
                    "plant"
                },
            )
            .append(g);
        }
    }
}
pub(crate) fn raised_apron(scene: &IndoorManifest) -> bool {
    scene.generator_version >= elevation::VERSION && District::sample(scene).elevation.storeys != 0
}
pub(crate) fn street_finishes(scene: &IndoorManifest) -> (bool, bool, bool) {
    let site = District::sample(scene).elevation;
    (
        site.solar_fraction > 0.,
        site.street.is_some(),
        site.storeys > 0,
    )
}

pub(crate) fn build(a: &mut Assembly, scene: &IndoorManifest) {
    debug_assert!(a.parts.is_empty(), "assemble the neighborhood separately");
    let district = District::sample(scene);
    let level = district.elevation;
    let ExteriorPlan {
        windows,
        sites,
        rows,
        ..
    } = ExteriorPlan::new(scene, &district);
    let foundation = ground::grade(a, scene, &windows, &district);
    let sides = frontages::viewed_sides(&sites, &windows);
    for row in &rows {
        buildings::terrace::build(a, row, scene.generator_version);
    }
    let mut entrances = Vec::new();
    let tree_sites = trees::sites(scene, &sites);
    for (index, (p, side)) in sites.iter().zip(sides).enumerate() {
        if p.kind == 0 {
            if let Some(entry) = buildings::build(a, p, &Building::on_site(scene, p, level), side) {
                entrances.push((index, entry));
            }
            continue;
        }
        let p = &seating::patio_frame(p, scene.generator_version);
        let shelter = (p.kind == 3).then(|| pergola::Program::sample(p));
        if let Some(frame) = &shelter {
            if let Some(mut deck) = frame.deck(p, scene) {
                ground::patio(a, p, &mut deck.plants, scene.generator_version);
                deck.build(a, p, scene);
                pergola::build(a, p, frame);
                continue;
            }
        }
        let dining = patio::Dining::fit(p, scene.generator_version);
        let (mut vegetation, tree) = if let Some(setting) = &dining {
            (setting.border(p, scene), None)
        } else {
            garden_stock(scene, p, tree_sites.contains(&index))
        };
        let bed = if scene.generator_version >= ground::FIRST_VERSION && matches!(p.kind, 2 | 3) {
            ground::patio(a, p, &mut vegetation, scene.generator_version)
        } else if scene.generator_version >= super::super::materials::exterior::ground::VERSION
            && p.kind == 1
        {
            ground::planting_bed::build(a, p, &vegetation);
            None
        } else {
            box_at(
                a,
                p,
                if p.kind == 1 {
                    Surface::Soil
                } else {
                    Surface::Concrete
                },
                "floor",
                Vec3::new(0., -0.025, 0.),
                Vec3::new(p.size.x, 0.11, p.size.y),
                0.012,
            );
            None
        };
        garden(a, p, &vegetation, scene.generator_version, tree.as_ref());
        if let Some(dining) = dining {
            if scene.generator_version >= super::super::envelope::courtyard::OPEN_EDGE_VERSION {
                entrances.push((index, dining.approach(p)));
            }
            if let Some(divider) =
                patio::Divider::fit(p, &dining, &vegetation, scene.generator_version)
            {
                divider.build(a, p, scene.seed);
            }
            dining.build(a, p, scene.generator_version);
            dining.service(p, scene).build(a);
        } else if p.kind == 2 {
            if scene.generator_version >= seating::FIRST_VERSION {
                for seat in seating::plan(p, bed, &vegetation).into_iter().flatten() {
                    seat.build(a, scene.generator_version);
                }
            } else {
                seating::legacy(a, p);
            }
        } else if let Some(frame) = &shelter {
            pergola::build(a, p, frame);
        }
    }
    streets::build(a, scene, &district, &windows, &sites, &rows, &entrances);
    buildings::skyline::build(a, scene, &district);
    level.place(a, foundation);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn window_facing_context_is_broadly_available() {
        let mut fractions = Vec::new();
        for seed in 0..128 {
            let scene = IndoorManifest::generate_with_humans(
                seed,
                super::super::super::layout::IndoorLayout::Mixed,
                0.65,
                0,
                0.,
            )
            .unwrap();
            let plan = ExteriorPlan::new(&scene, &District::sample(&scene));
            fractions.extend(window_context_fraction(&plan.windows, &plan.sites));
        }
        let mean = fractions.iter().sum::<f32>() / fractions.len() as f32;
        assert!(mean > 0.85, "window-normal near-field coverage {mean:.3}");
        assert!(
            fractions.iter().filter(|&&x| x < 0.5).count() <= 3,
            "many empty window corridors: {fractions:?}"
        );
    }
    #[test]
    fn parcels_are_replayable_disjoint_and_external() {
        let mut kinds = std::collections::BTreeSet::new();
        for seed in 0..128 {
            let scene = IndoorManifest::generate_with_humans(
                seed,
                super::super::super::layout::IndoorLayout::Mixed,
                0.65,
                0,
                0.,
            )
            .unwrap();
            let d = District::sample(&scene);
            let sites = ExteriorPlan::new(&scene, &d).sites;
            assert_eq!(sites, ExteriorPlan::new(&scene, &d).sites);
            assert!(sites.len() >= 4 && sites.len() <= 18);
            for (i, p) in sites.iter().enumerate() {
                kinds.insert(p.kind);
                for q in &sites[i + 1..] {
                    assert!(
                        p.center.distance(q.center)
                            > p.size.length() * 0.5 + q.size.length() * 0.5 + 0.59
                    );
                }
            }
            let mut a = Assembly::default();
            build(&mut a, &scene);
            let h = scene.room_size.xz() * 0.5;
            for ((_, label), g) in &a.parts {
                for point in &g.positions {
                    let v = Vec3::from_array(*point);
                    assert!(v.is_finite());
                    if label.split('#').next() != Some("floor") {
                        assert!(
                            v.length() < super::super::background::radius(&scene),
                            "seed {seed}: {label} crosses sky at {v}"
                        );
                    }
                    assert!(
                        v.x.abs() > h.x + 0.3
                            || v.z < -h.y - 0.3
                            || v.z > h.y + scene.adjoining_space().max_depth() + 0.3
                            || (label.split('#').next() == Some("floor")
                                && scene
                                    .adjoining_space()
                                    .recesses(scene.room_size)
                                    .any(|(lo, hi)| v.xz().cmpge(lo - Vec2::splat(0.001)).all()
                                        && v.xz().cmple(hi + Vec2::splat(0.001)).all())),
                        "seed {seed}: exterior enters room at {v}"
                    );
                }
            }
        }
        assert_eq!(kinds.len(), 4);
    }
}
