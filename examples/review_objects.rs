//! Persistent-renderer studio qualification for the fixed-envelope object audit.
//! Selects six farthest-spread samples per category, without changing dimensions,
//! camera, recorded finish assignments or illumination within a category. Selection is illustrative.
#![recursion_limit = "256"]
use anyhow::{ensure, Result};
use bevy::prelude::*;
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    camera::{
        CaptureCameraIndex, ExtrinsicsSampler, ExtrinsicsSamplerType, LookingAtSampler,
        PerspectiveSampler, TrajectorySampler, ZeroverseCamera,
    },
    headless::{create_app, setup_globals},
    render::{semantic::SemanticLabel, RenderMode},
    sample::SamplerState,
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest, IndoorObject, ObjectKind},
            materials::IndoorMaterials,
            objects::{self, audit},
        },
        SceneAabbNode, ZeroverseSceneRoot, ZeroverseSceneType,
    },
};
use clap::Parser;
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};
#[derive(Parser)]
struct Args {
    #[arg(long)]
    audit: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    category: Option<String>,
    /// Review all three exit legends across four mounting modes.
    #[arg(long)]
    exit_matrix: bool,
    /// Frame the fullest stocked tray inside each bakery display case.
    #[arg(long, conflicts_with = "rear")]
    bakery_detail: bool,
    /// Inspect rear housings, mounting hardware and connection surfaces.
    #[arg(long)]
    rear: bool,
}
#[derive(Resource)]
struct Materials(IndoorMaterials);
#[derive(Resource)]
struct Batch {
    objects: Vec<IndoorObject>,
    attachments: Vec<IndoorObject>,
    install: bool,
    rear: bool,
    bakery_detail: bool,
}
#[derive(Component)]
struct ReviewRoot;
fn install(
    mut commands: Commands,
    mut batch: ResMut<Batch>,
    materials: Res<Materials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut assets: ResMut<Assets<StandardMaterial>>,
    roots: Query<Entity, With<ReviewRoot>>,
    mut sampler: ResMut<SamplerState>,
) {
    if !batch.install {
        return;
    }
    for root in &roots {
        commands.entity(root).despawn();
    }
    let root = commands
        .spawn((
            ReviewRoot,
            ZeroverseSceneRoot,
            SceneAabbNode,
            Transform::IDENTITY,
            Visibility::default(),
        ))
        .id();
    for o in &batch.attachments {
        objects::spawn_object(o, root, &mut commands, &mut meshes, &materials.0);
    }
    for (i, o) in batch.objects.iter().enumerate() {
        objects::spawn_object(o, root, &mut commands, &mut meshes, &materials.0);
        let wall_equipment = o.kind == ObjectKind::BasketballGoal
            || objects::public::plumbing_mount_height(o).is_some();
        if matches!(o.kind, ObjectKind::ExitSign | ObjectKind::WallSconce)
            || (wall_equipment && !batch.rear)
        {
            // A neutral wall/ceiling section makes the fixture's actual contact
            // plane visible in the review. It is context, not another instance.
            let wall = wall_equipment || o.kind == ObjectKind::WallSconce || o.variant % 4 == 0;
            let size = if wall_equipment {
                Vec3::new(o.size.x * 2.5, o.position.y + o.size.y + 0.45, 0.05)
            } else if wall {
                Vec3::new(o.size.x * 1.6, o.size.y * 1.8, 0.05)
            } else {
                Vec3::new(o.size.x * 1.45, 0.05, o.size.z + 0.16)
            };
            let center = o.position
                + if wall_equipment {
                    Vec3::new(0., size.y * 0.5 - o.position.y, -o.size.z * 0.5 - 0.026)
                } else if wall {
                    Vec3::new(0., o.size.y * 0.5, -o.size.z * 0.5 - 0.026)
                } else {
                    Vec3::new(0., o.size.y + 0.026, 0.)
                };
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::from_size(size))),
                MeshMaterial3d(assets.add(StandardMaterial {
                    base_color: Color::srgb(0.62, 0.64, 0.63),
                    perceptual_roughness: 0.85,
                    ..default()
                })),
                if wall {
                    SemanticLabel::Wall
                } else {
                    SemanticLabel::Ceiling
                },
                Transform::from_translation(center),
                ChildOf(root),
            ));
        }
        let folded_table =
            objects::public::folded_apparel(o, bevy_zeroverse_capture::GENERATOR_VERSION);
        let target_height = folded_table
            .as_ref()
            .map_or(o.size.y * 0.48, |table| table.deck_y_m * 0.85);
        let target = o.position + Vec3::Y * target_height;
        let scale = o.size.max_element();
        let forward = if batch.rear
            || matches!(o.kind, ObjectKind::Chair | ObjectKind::Sofa)
            || (o.kind == ObjectKind::ExitSign && o.variant % 4 == 3)
        {
            -1.
        } else {
            1.
        };
        // Show the room-facing side of overhead fittings.
        let vertical = if matches!(
            o.kind,
            ObjectKind::FireDetector
                | ObjectKind::SecurityCamera
                | ObjectKind::WirelessAccessPoint
                | ObjectKind::CeilingMicrophoneArray
                | ObjectKind::ExtractionHood
        ) {
            -0.90
        } else if matches!(o.kind, ObjectKind::ExitSign | ObjectKind::WallSconce) {
            0.18
        } else {
            0.90
        };
        // Show a floor covering's cut and bound perimeter at a useful scale.
        let from = if o.kind == ObjectKind::Rug {
            target + scale * Vec3::new(0.44, 1.42, 0.70 * forward)
        } else if o.kind == ObjectKind::LaundryCart
            && objects::public::laundry::cart::LaundryCart::for_object(o).basket
                == objects::public::laundry::cart::Basket::Canvas
        {
            // Look over the opaque bag's lip to show its liner and any linen inside.
            target + scale * Vec3::new(0.42, 1.66, 0.49 * forward)
        } else if folded_table.is_some()
            || (o.kind == ObjectKind::GroceryDisplay && o.size.y < 1.15)
        {
            // Look over the crate rims or across the top garment's folds.
            target + scale * Vec3::new(0.45, 1.15, 1.15 * forward)
        } else {
            target + Vec3::new(scale * 0.85, scale * vertical, scale * 1.55 * forward)
        };
        let (from, target) = if batch.bakery_detail {
            let case = objects::public::casework::parameters(o);
            let stock = case
                .bakery_batches(o, bevy_zeroverse_capture::GENERATOR_VERSION)
                .into_iter()
                .max_by_key(|b| b.portions.len());
            stock.map_or((from, target), |b| {
                let orientation = Quat::from_rotation_y(o.yaw);
                let z = b.tray.center_m.y;
                let y = b.shelf_y_m + b.tray.deck_m;
                let focus = Vec3::new(b.tray.center_m.x, y + 0.02, z);
                let distance = (b.tray.size_m.x * 1.34).max(o.size.z * 0.5 - z + 0.07);
                let ceiling = case
                    .levels
                    .get(b.level + 1)
                    .map_or(o.size.y, |level| o.size.y * level);
                let rise = ((ceiling - y) * 0.55).clamp(0.04, 0.21);
                let target = o.position + orientation * focus;
                (
                    target + orientation * Vec3::new(distance * 0.12, rise, distance),
                    target,
                )
            })
        } else {
            (from, target)
        };
        commands.spawn((
            CaptureCameraIndex(i),
            ZeroverseCamera {
                perspective_sampler: PerspectiveSampler::exact(42.),
                trajectory: TrajectorySampler::Static {
                    start: ExtrinsicsSampler {
                        position: ExtrinsicsSamplerType::Transform(Transform::from_translation(
                            from,
                        )),
                        looking_at: LookingAtSampler::Exact(target),
                        ..default()
                    },
                },
                ..default()
            },
            materials.0.environment.clone(),
            ChildOf(root),
        ));
    }
    batch.install = false;
    *sampler = SamplerState {
        enabled: true,
        regenerate_scene: false,
        render_modes: vec![RenderMode::Color, RenderMode::Normal, RenderMode::Semantic],
        warmup_frames: 20,
        frames: 3,
        timesteps: vec![],
        ..default()
    };
}
fn main() -> Result<()> {
    let args = Args::parse();
    let report: Value = serde_json::from_slice(&fs::read(&args.audit)?)?;
    let provenance = bevy_zeroverse::provenance::capture_provenance();
    ensure!(
        report["build_provenance"]["source_sha256"] == provenance["source_sha256"],
        "audit/render identity mismatch"
    );
    fs::create_dir_all(&args.output)?;
    setup_globals(None);
    std::env::set_var("BEVY_ASSET_ROOT", env!("CARGO_MANIFEST_DIR"));
    let mut groups = Vec::new();
    let mut instance_base = 0;
    for category in report["categories"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing categories"))?
    {
        let name = category["kind"].as_str().unwrap();
        if args.category.as_ref().is_some_and(|s| s != name) {
            continue;
        }
        ensure!(
            !args.bakery_detail || name == "DisplayCase",
            "--bakery-detail requires --category DisplayCase"
        );
        ensure!(
            category["failures"]
                .as_array()
                .is_some_and(|f| f.is_empty()),
            "invalid category {name}"
        );
        let maps: Vec<Vec<f32>> = serde_json::from_value(category["depth_descriptors"].clone())?;
        ensure!(
            !maps.is_empty()
                && category["samples"]
                    .as_array()
                    .is_some_and(|s| s.len() == maps.len()),
            "expected one depth descriptor per sample in non-empty category {name}"
        );
        let mut chosen = vec![0usize];
        while chosen.len() < 6.min(maps.len()) {
            let next = (0..maps.len())
                .filter(|i| !chosen.contains(i))
                .max_by(|&a, &b| {
                    let d = |i: usize| {
                        chosen
                            .iter()
                            .map(|&j| audit::distance(&maps[i], &maps[j]))
                            .fold(f32::INFINITY, f32::min)
                    };
                    d(a).total_cmp(&d(b)).then_with(|| b.cmp(&a))
                })
                .unwrap();
            chosen.push(next);
        }
        if args.exit_matrix {
            ensure!(
                name == "ExitSign",
                "--exit-matrix requires --category ExitSign"
            );
            chosen.clear();
            for legend in ["EuropeanPictogram", "AmericanRed", "AmericanGreen"] {
                for mount in ["Wall", "CeilingCanopy", "PendantRods", "PendantCables"] {
                    chosen.push(
                        category["samples"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .position(|row| {
                                row["program"]["legend"] == legend
                                    && row["program"]["mount"] == mount
                            })
                            .ok_or_else(|| {
                                anyhow::anyhow!("missing exit {legend}/{mount}; audit more samples")
                            })?,
                    );
                }
            }
        }
        let rows: Vec<_> = chosen
            .iter()
            .map(|&i| category["samples"][i].clone())
            .collect();
        let mut objects: Vec<IndoorObject> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let mut o: IndoorObject = serde_json::from_value(r["object"].clone()).unwrap();
                o.id = instance_base + i;
                if args.exit_matrix {
                    // Display plausible mounting drops as well as fixed-envelope
                    // audit shape. Record these exact render inputs below.
                    o.size.y = [0.20, 0.30, 0.62, 0.62][(o.variant % 4) as usize];
                    audit::check(&o, &objects::build_object(&o)).unwrap();
                }
                o.position = Vec3::X * i as f32 * 8.;
                if let Some(height) = objects::public::plumbing_mount_height(&o) {
                    o.position.y = height;
                }
                if o.kind == ObjectKind::BasketballGoal {
                    let goal = objects::public::basketball::BasketballGoal::for_object(&o);
                    o.position.y = 3.05 - goal.rim_height();
                }
                if matches!(
                    o.kind,
                    ObjectKind::FireDetector
                        | ObjectKind::SecurityCamera
                        | ObjectKind::WirelessAccessPoint
                        | ObjectKind::CeilingMicrophoneArray
                        | ObjectKind::ExtractionHood
                ) {
                    o.position.y = o.size.max_element() * 2.;
                }
                o
            })
            .collect();
        // Assembly audits may include supported appliances/props. Remap both
        // instance IDs and support links, keeping each camera on its own unit.
        let mut attachments = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let original: IndoorObject = serde_json::from_value(row["object"].clone())?;
            let children: Vec<IndoorObject> = row
                .get("attachments")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?
                .unwrap_or_default();
            let mut ids = std::collections::BTreeMap::from([(original.id, objects[i].id)]);
            for (j, child) in children.iter().enumerate() {
                ensure!(!ids.contains_key(&child.id), "duplicate assembly instance");
                ids.insert(
                    child.id,
                    instance_base + objects.len() + attachments.len() + j,
                );
            }
            for mut child in children {
                child.id = ids[&child.id];
                child.support = child
                    .support
                    .map(|id| {
                        ids.get(&id)
                            .copied()
                            .ok_or_else(|| anyhow::anyhow!("missing support {id}"))
                    })
                    .transpose()?;
                child.position += objects[i].position - original.position;
                attachments.push(child);
            }
        }
        // A real tabletop shows the glass refraction and the linen contact shadow.
        let first_attachment_id = instance_base + objects.len();
        for prop in objects
            .iter_mut()
            .filter(|o| matches!(o.kind, ObjectKind::DrinkingGlass | ObjectKind::TableNapkin))
        {
            let mut table = audit::fixture(ObjectKind::Table, 0);
            table.id = first_attachment_id + attachments.len();
            table.position = prop.position;
            prop.position.y += table.size.y;
            prop.support = Some(table.id);
            attachments.push(table);
        }
        instance_base += objects.len() + attachments.len();
        groups.push((name.to_string(), objects, attachments, rows));
    }
    ensure!(!groups.is_empty(), "no matching category");
    // Emissive bindings must use the actual reviewed instances, not unrelated
    // objects from the palette scene. IDs are unique across renderer batches.
    let review_objects: Vec<_> = groups
        .iter()
        .flat_map(|(_, objects, children, _)| objects.iter().chain(children).cloned())
        .collect();
    // A shop-only review uses the same seasonal dye lots as installed stock.
    let palette_layout = if review_objects
        .iter()
        .all(|o| o.kind == ObjectKind::ApparelDisplay)
    {
        IndoorLayout::ClothingStore
    } else {
        IndoorLayout::Conference
    };
    let annotation_glass = if args.bakery_detail {
        bevy_zeroverse::render::glass::AnnotationGlass::Through
    } else {
        Default::default()
    };
    let mut app = create_app(
        None,
        Some(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::Custom,
            initialize_scene: false,
            annotation_glass,
            headless: true,
            editor: false,
            gizmos: false,
            keybinds: false,
            image_copiers: true,
            num_cameras: groups[0].1.len(),
            width: 320.,
            height: 320.,
            render_modes: vec![RenderMode::Color, RenderMode::Normal, RenderMode::Semantic],
            playback_steps: 1,
            ..default()
        }),
        false,
    );
    app.add_systems(
        Startup,
        move |mut commands: Commands,
              mut meshes: ResMut<Assets<Mesh>>,
              mut images: ResMut<Assets<Image>>,
              mut materials: ResMut<Assets<StandardMaterial>>| {
            let mut scene =
                IndoorManifest::generate_with_humans(0, palette_layout, 0.5, 0, 0.).unwrap();
            scene.objects = review_objects.clone();
            scene.humans.clear();
            // Exercise the normal generator's consumed-map path. A six-product
            // review does not need every unrelated room texture and content slot.
            let parts: Vec<_> = scene
                .objects
                .iter()
                .flat_map(|o| objects::build_object(o).parts.into_keys())
                .collect();
            commands.insert_resource(Materials(IndoorMaterials::build_for_parts(
                &scene,
                &mut *images,
                &mut *materials,
                parts
                    .iter()
                    .map(|(surface, label)| (*surface, label.as_str())),
            )));
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(500., 0.1, 500.))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.32, 0.34, 0.37),
                    perceptual_roughness: 0.9,
                    ..default()
                })),
                SemanticLabel::Floor,
                Transform::from_xyz(20., -0.05, 0.),
            ));
            for (p, lux) in [
                (Vec3::new(-3., 6., -5.), 1400.),
                (Vec3::new(5., 2., -1.), 250.),
            ] {
                commands.spawn((
                    DirectionalLight {
                        illuminance: lux,
                        shadow_maps_enabled: true,
                        ..default()
                    },
                    Transform::from_translation(p).looking_at(Vec3::ZERO, Vec3::Y),
                ));
            }
        },
    );
    app.insert_resource(Batch {
        objects: groups[0].1.clone(),
        attachments: groups[0].2.clone(),
        install: true,
        rear: args.rear,
        bakery_detail: args.bakery_detail,
    });
    app.add_systems(PreUpdate, install);
    app.finish();
    app.cleanup();
    let mut manifest = Vec::new();
    for (index, (name, objects, attachments, rows)) in groups.iter().enumerate() {
        if index > 0 {
            *app.world_mut().resource_mut::<Batch>() = Batch {
                objects: objects.clone(),
                attachments: attachments.clone(),
                install: true,
                rear: args.rear,
                bakery_detail: args.bakery_detail,
            };
        }
        let start = Instant::now();
        loop {
            app.update();
            ensure!(
                start.elapsed() < Duration::from_secs(180),
                "capture timeout {name}"
            );
            if let Ok(sample) = bevy_zeroverse::io::channels::sample_receiver()
                .unwrap()
                .lock()
                .unwrap()
                .try_recv()
            {
                ensure!(
                    sample.views.len() == objects.len()
                        && sample.object_obbs.len() == objects.len() + attachments.len(),
                    "incomplete object batch {name}"
                );
                for (i, v) in sample.views.iter().enumerate() {
                    for (mode, data) in [
                        ("color", &v.color),
                        ("normal", &v.normal),
                        ("semantic", &v.semantic),
                    ] {
                        ensure!(data.len() == 320 * 320 * 16, "invalid {mode} length");
                        let floats: &[f32] = bytemuck::cast_slice(data);
                        let mut bytes = Vec::with_capacity(320 * 320 * 3);
                        for p in floats.as_chunks::<4>().0 {
                            for value in &p[..3] {
                                ensure!(value.is_finite(), "nonfinite {mode}");
                                let value = if mode == "color" {
                                    bevy_zeroverse::render::color::linear_to_srgb(*value)
                                } else {
                                    *value
                                };
                                bytes.push((value.clamp(0., 1.) * 255.).round() as u8);
                            }
                        }
                        image::RgbImage::from_raw(320, 320, bytes)
                            .unwrap()
                            .save(args.output.join(format!("{name}-{i}-{mode}.png")))?;
                    }
                    ensure!(!v.semantic.is_empty(), "missing semantics");
                }
                manifest.push(json!({"kind":name,"selected":rows,"rendered_objects":objects,"attachments":attachments,"selection":"farthest-spread geometry representatives from the recorded audit; correlated samples, not isolated parameter interventions","elapsed_seconds":start.elapsed().as_secs_f64()}));
                println!(
                    "Captured {name}: {} matched studio views in {:.2}s",
                    objects.len(),
                    start.elapsed().as_secs_f64()
                );
                break;
            }
        }
    }
    fs::write(
        args.output.join("renders.json"),
        serde_json::to_vec_pretty(
            &json!({"schema_version":1,"build_provenance":provenance,"image_size":[320,320],"rear_view":args.rear,"bakery_detail":args.bakery_detail,"annotation_glass":annotation_glass,"material_palette_layout":palette_layout,"lighting":"fixed 1400/250 lux directional studio lights with shadows and shared procedural PBR environment","categories":manifest}),
        )?,
    )?;
    Ok(())
}
