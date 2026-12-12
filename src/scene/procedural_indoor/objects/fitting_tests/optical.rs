use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
        },
        ZeroverseSceneType,
    },
};
use ObjectKind::{CeilingMicrophoneArray, PcTower, TableMicrophoneArray, WirelessAccessPoint};

#[test]
#[ignore = "native lossless calibrated RGB, semantic and depth capture"]
fn upright_and_flat_headphones_and_press_match_camera_depth() {
    check(
        465132,
        IndoorLayout::Conference,
        0.65,
        0.,
        [(Headphones, 0), (Headphones, 1), (Stapler, 0)],
        "ZV_DESK_FITTINGS",
    );
}

#[test]
#[ignore = "native lossless calibrated RGB, semantic and depth capture"]
fn inclined_and_flat_benches_match_camera_depth() {
    check(
        465186,
        IndoorLayout::FitnessRoom,
        0.90,
        0.6,
        [(WeightBench, 0), (WeightBench, 1)],
        "ZV_BENCH_FITTINGS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of installed office equipment"]
fn office_networking_and_table_audio_match_camera_depth() {
    check(
        466166,
        IndoorLayout::OpenOffice,
        0.32,
        0.6,
        [
            (PcTower, 0),
            (TableMicrophoneArray, 0),
            (WirelessAccessPoint, 0),
        ],
        "ZV_OFFICE_EQUIPMENT",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of installed coworking equipment"]
fn coworking_desktop_and_overhead_audio_match_camera_depth() {
    check(
        466169,
        IndoorLayout::Coworking,
        0.32,
        0.25,
        [
            (PcTower, 1),
            (CeilingMicrophoneArray, 0),
            (WirelessAccessPoint, 0),
        ],
        "ZV_COWORKING_EQUIPMENT",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of wall lights"]
fn gallery_wall_lights_align_with_their_installed_geometry() {
    check(
        467025,
        IndoorLayout::Mixed,
        0.65,
        0.25,
        [0, 1, 2].map(|i| (ObjectKind::WallSconce, i)),
        "ZV_GALLERY_LIGHTS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of wall lights"]
fn cafeteria_wall_lights_align_with_their_installed_geometry() {
    check(
        467212,
        IndoorLayout::Cafeteria,
        0.90,
        0.,
        [0, 1, 2].map(|i| (ObjectKind::WallSconce, i)),
        "ZV_CAFE_LIGHTS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of floor and table planters"]
fn coworking_planters_match_their_mounted_sections() {
    check(
        467076,
        IndoorLayout::Mixed,
        0.32,
        0.,
        [0, 2, 4, 5].map(|i| (ObjectKind::Plant, i)),
        "ZV_COWORKING_PLANTERS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of shelf and table planters"]
fn studio_planters_match_their_mounted_sections() {
    check(
        467008,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [3, 4, 5, 8].map(|i| (ObjectKind::Plant, i)),
        "ZV_STUDIO_PLANTERS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of travel bags"]
fn personal_luggage_matches_the_sewn_panels() {
    check(
        467052,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [0, 1].map(|n| (ObjectKind::Bag, n)),
        "ZV_LUGGAGE",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of a loaded stand"]
fn personal_hat_matches_the_supported_crown() {
    check(
        467112,
        IndoorLayout::Mixed,
        0.65,
        0.,
        [(ObjectKind::CoatRack, 0)],
        "ZV_HAT",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of outerwear"]
fn personal_outerwear_matches_the_hangers() {
    check(
        467076,
        IndoorLayout::Mixed,
        0.32,
        0.,
        [(ObjectKind::CoatRack, 0)],
        "ZV_COATS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of retail lines"]
fn personal_stock_matches_the_sewn_cloth() {
    check(
        467188,
        IndoorLayout::ClothingStore,
        0.65,
        0.,
        [1, 4].map(|n| (ObjectKind::ApparelDisplay, n)),
        "ZV_SHOP",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of bottles"]
fn bottle_loops_buttons_and_printed_ribs_align_with_the_installed_mesh() {
    check(
        467064,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [0, 1, 2].map(|n| (ObjectKind::WaterBottle, n)),
        "ZV_BOTTLES",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of bottles"]
fn bottle_cup_and_twist_lids_align_with_the_installed_mesh() {
    check(
        467084,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [0, 1].map(|n| (ObjectKind::WaterBottle, n)),
        "ZV_BOTTLES_CUP",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of a sports bottle"]
fn bottle_sport_valve_aligns_with_the_installed_mesh() {
    check(
        467044,
        IndoorLayout::Mixed,
        0.32,
        0.,
        [(ObjectKind::WaterBottle, 0)],
        "ZV_BOTTLES_SPORT",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of dining bowls"]
fn vessel_bowls_show_their_openings_and_rolled_rims() {
    check(
        467040,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [0, 1, 4].map(|n| (ObjectKind::Bowl, n)),
        "ZV_POTTERY_BOWLS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of fluted vases"]
fn vessel_flasks_match_their_necks_and_recessed_shoulders() {
    check(
        467052,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [
            (ObjectKind::Bowl, 0),
            (ObjectKind::Vase, 0),
            (ObjectKind::Vase, 1),
        ],
        "ZV_POTTERY_FLASKS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of oval and faceted vases"]
fn vessel_ovals_and_facets_match_their_installed_outlines() {
    check(
        467072,
        IndoorLayout::Mixed,
        0.90,
        0.,
        [0, 3, 4].map(|n| (ObjectKind::Vase, n)),
        "ZV_POTTERY_OVALS",
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of tall and broad canes"]
fn woody_studio_canopies_match_their_leaf_surfaces() {
    inspect(
        467036,
        IndoorLayout::Mixed,
        0.65,
        0.,
        [0, 1, 3].map(|n| (ObjectKind::Plant, n)),
        "ZV_WOODY_STUDIO",
        Some(0.28),
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of overhead foliage"]
fn woody_office_canopies_match_their_leaf_surfaces() {
    inspect(
        467044,
        IndoorLayout::Mixed,
        0.32,
        0.,
        [3, 4, 5].map(|n| (ObjectKind::Plant, n)),
        "ZV_WOODY_OFFICE",
        Some(1.10),
    );
}

#[test]
#[ignore = "native calibrated RGB, semantic and depth capture of miniature crowns"]
fn woody_lounge_canopies_match_their_leaf_surfaces() {
    inspect(
        467200,
        IndoorLayout::Lounge,
        0.90,
        0.,
        [10, 13, 17].map(|n| (ObjectKind::Plant, n)),
        "ZV_WOODY_LOUNGE",
        Some(0.52),
    );
}

#[test]
#[ignore = "native lossless calibrated RGB, semantic and depth capture of low stool frames"]
fn fitted_stool_feet_and_seat_bearings() {
    use ObjectKind::Chair;
    check(
        467136,
        IndoorLayout::Coworking,
        0.90,
        0.,
        [(Chair, 0), (Chair, 1), (Chair, 2)],
        "ZV_STOOL_FIT",
    );
}

#[test]
#[ignore = "native lossless calibrated RGB, semantic and depth capture of fitted upholstery"]
fn fitted_chair_cushions_and_bolsters() {
    use ObjectKind::Chair;
    check(
        467124,
        IndoorLayout::Mixed,
        0.65,
        0.,
        [(Chair, 4), (Chair, 5), (Chair, 14)],
        "ZV_CHAIR_FIT",
    );
}

fn check<const N: usize>(
    seed: u64,
    layout: IndoorLayout,
    density: f32,
    people: f32,
    targets: [(ObjectKind, usize); N],
    output: &str,
) {
    inspect(seed, layout, density, people, targets, output, None);
}

fn inspect<const N: usize>(
    seed: u64,
    layout: IndoorLayout,
    density: f32,
    people: f32,
    targets: [(ObjectKind, usize); N],
    output: &str,
    canopy_elevation: Option<f32>,
) {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: people,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: N,
        width: 512.,
        height: 352.,
        ssaa_factor: 2,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    });
    let objects = targets.map(|(kind, n)| {
        room.objects
            .iter()
            .filter(|o| o.kind == kind && !o.neighbor)
            .nth(n)
            .unwrap()
    });
    let shots = objects.map(|o| {
        if o.kind == ObjectKind::Plant {
            use crate::scene::procedural_indoor::plants::{Growth, PotProfile};
            let (radius, h) = PotProfile::sample(o.seed).dimensions(o, &Growth::sample(o.seed));
            let target = o.position + Vec3::Y * (h * 0.77);
            let toward_center = (-o.position * Vec3::new(1., 0., 1.)).normalize_or(Vec3::X);
            if let Some(elevation) = canopy_elevation {
                let live = o.size.y - h;
                let target = o.position + Vec3::Y * (h + live * 0.45);
                let size = live.max(o.size.x.min(o.size.z) * 0.91);
                let distance = (1.38 * size).max(0.11 + size * 0.75);
                let (sin, cos) = elevation.sin_cos();
                return (
                    target + (toward_center * cos + Vec3::Y * sin) * distance,
                    target,
                );
            }
            // The inspection camera has a 10 cm near plane. Include the
            // whole occupied section even on miniature desktop planters.
            let bound = (0.45 * o.size.x.min(o.size.z)).hypot(0.77 * h);
            let distance = (h.max(2. * radius) * 2.18).max(0.105 + bound);
            let offset = (toward_center + Vec3::Y * 0.41).normalize() * distance;
            return (target + offset, target);
        }
        if o.kind == ObjectKind::Chair {
            let tf = o.transform();
            let y = chairs::seat_surface_height(o, room.generator_version);
            let (eye, height) = if matches!(o.variant, 6 | 7) {
                (Vec3::new(-0.53, 0.245, 0.76), y * 0.56)
            } else {
                (Vec3::new(0.75, y + 0.032, -0.24), y - 0.015)
            };
            return (
                tf.transform_point(eye),
                tf.transform_point(Vec3::Y * height),
            );
        }
        if o.kind == ObjectKind::CoatRack {
            let rack = utilities::racks::parameters(o);
            let (target, offset) = if rack.rail {
                (
                    o.position + Vec3::Y * (rack.height - 0.55),
                    o.transform().rotation * Vec3::new(0.86, 0.22, 1.34),
                )
            } else {
                (
                    o.position + Vec3::Y * (rack.height - 0.103),
                    (-o.position.xz()).normalize().extend(0.25).xzy() * 0.63,
                )
            };
            return (target + offset, target);
        }
        let (lo, hi) = build_manifest_object(&room, o).bounds();
        let target = o.transform().transform_point((lo + hi) * 0.5);
        let local = match o.kind {
            ObjectKind::Vase => Vec3::new(0.62, 0.95, 1.38) * o.size.max_element().max(0.123),
            ObjectKind::Bowl => Vec3::new(0.46, 0.87, 0.83) * o.size.max_element().max(0.148),
            // Look down onto the valve and recessed button. Inspect the
            // low coffee table from the open side, clear of its tissue box.
            ObjectKind::WaterBottle if o.position.y < 0.5 => {
                Vec3::new(-0.58, 0.98, -1.40) * o.size.y
            }
            ObjectKind::WaterBottle => Vec3::new(0.58, 0.98, 1.40) * o.size.y,
            ObjectKind::Bag => Vec3::new(0.48, 0.41, 1.33) * o.size.max_element(),
            ObjectKind::ApparelDisplay => Vec3::new(0.66, 0.21, 1.24) * o.size.y,
            PcTower if o.size.y < 0.11 => Vec3::new(0.18, 0.21, 0.34),
            PcTower => Vec3::new(-0.39, 0.23, 0.52),
            WirelessAccessPoint | CeilingMicrophoneArray => {
                Vec3::new(-0.49, -1.16, 0.83) * o.size.x
            }
            TableMicrophoneArray => Vec3::new(0.38, 0.83, 0.83) * o.size.x,
            ObjectKind::WallSconce => {
                let p = equipment::sconce::parameters(o);
                let axis = p.mount_rotation * Vec3::NEG_Y;
                let offset = axis * 0.90 + Vec3::new(0.61, 0., 1.65);
                offset * o.size.max_element()
            }
            WeightBench => Vec3::new(-1.45, 0.90, -0.72),
            Stapler => Vec3::new(0.18, 0.11, 0.08),
            _ if o.size.y < o.size.z => Vec3::new(0.13, 0.26, -0.12),
            _ => Vec3::new(0.14, 0.10, 0.28),
        };
        (target + o.transform().rotation * local, target)
    });
    aim(&mut app, &shots, 42.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), N);
    save_color_gallery(&sample, N, &[0], output);
    for (o, view) in objects.into_iter().zip(&sample.views) {
        let cloth = matches!(o.kind, ObjectKind::CoatRack | ObjectKind::ApparelDisplay);
        let label = SemanticLabel::from_label(if cloth {
            "clothes"
        } else {
            o.kind.class_name()
        })
        .unwrap();
        let tf = o.transform();
        let mut triangles = Vec::new();
        let mut section = Vec::new();
        for ((surface, group), g) in &build_manifest_object(&room, o).parts {
            if cloth && part_label(group) != "clothes" {
                continue;
            }
            let selected_part = match (o.kind, canopy_elevation) {
                (ObjectKind::Plant, Some(_)) => {
                    matches!(surface, Surface::Leaf | Surface::LeafLight)
                }
                (ObjectKind::Plant, None) => matches!(
                    surface,
                    Surface::Ceramic
                        | Surface::Metal
                        | Surface::Plastic
                        | Surface::Concrete
                        | Surface::Terracotta
                ),
                _ => false,
            };
            for tri in g.indices.as_chunks::<3>().0 {
                let face = tri.map(|i| tf.transform_point(Vec3::from(g.positions[i as usize])));
                triangles.push(face);
                if selected_part
                    || (o.kind == ObjectKind::Chair
                        && tri.iter().any(|&i| {
                            let y = g.positions[i as usize][1];
                            if matches!(o.variant, 6 | 7) {
                                y < 0.11
                            } else {
                                (0.33..0.52).contains(&y)
                            }
                        }))
                {
                    section.push(face);
                }
            }
        }
        let errors =
            labeled_depth_errors(view, &triangles, label.color().to_linear().to_f32_array());
        assert!(errors.len() > 100, "{:?} {} hits", o.kind, errors.len());
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!("{:?} {} pixels {} p95={p95} m", o.kind, o.id, errors.len());
        assert!(p95 < 0.001);
        if o.kind == ObjectKind::Chair {
            let hits =
                labeled_depth_errors(view, &section, label.color().to_linear().to_f32_array())
                    .partition_point(|&d| d < 0.001);
            eprintln!("seat or lower frame {} matched {hits}", o.id);
            assert!(hits > 20);
        }
        if o.kind == ObjectKind::Plant {
            // The vessel, branches and leaves share a semantic class. The
            // requested part must actually be visible at the recorded depth.
            let selected =
                labeled_depth_errors(view, &section, label.color().to_linear().to_f32_array());
            let hits = selected.partition_point(|&d| d < 0.00015);
            let (part, minimum) = if canopy_elevation.is_some() {
                ("Foliage", 100)
            } else {
                ("Vessel", 320)
            };
            eprintln!("{part} {} matched {hits} / {}", o.id, selected.len());
            assert!(
                hits > minimum,
                "plant {} visible {part} samples {hits}",
                o.id
            );
        }
    }
}
