use super::{geometry::Geometry, layout::*, validation::*};
use bevy::prelude::*;

mod metric_scale;

#[test]
fn sampled_niches_keep_wall_mounts_on_solid_wall_and_reject_invalid_fields() {
    let mut niche_widths = std::collections::BTreeSet::new();
    for seed in 0..256 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.0).unwrap();
        validate_layout(&scene).unwrap();
        if scene.architecture_style != ArchitectureStyle::Classic {
            continue;
        }
        let (lo, hi) = super::architecture::details::niche_region(&scene);
        niche_widths.insert(((hi.x - lo.x) * 100.0) as i32);
        for o in &scene.objects {
            if !o.neighbor
                && o.support.is_none()
                && matches!(
                    o.kind,
                    ObjectKind::Display
                        | ObjectKind::Whiteboard
                        | ObjectKind::WallArt
                        | ObjectKind::Clock
                )
            {
                let (a, b) = o.bounds();
                assert!(
                    !super::architecture::details::overlaps_niche(&scene, a, b),
                    "seed {seed}: unsupported wall mount"
                );
            }
        }
    }
    assert!(niche_widths.len() > 15);
    let mut scene =
        IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.65, 0, 0.0).unwrap();
    scene.program.as_mut().unwrap().zones[0]
        .furnishing
        .as_mut()
        .unwrap()
        .curvature = f32::NAN;
    assert!(validate_layout(&scene).is_err());
}

#[test]
fn legacy_config_json_does_not_require_new_indoor_fields() {
    let mut json = serde_json::to_value(crate::app::BevyZeroverseConfig::default()).unwrap();
    let object = json.as_object_mut().unwrap();
    for key in [
        "indoor_seed",
        "indoor_layout",
        "indoor_density",
        "indoor_human_density",
        "indoor_quality",
        "indoor_gpu_materials",
        "indoor_gi_rays",
    ] {
        object.remove(key);
    }
    let config: crate::app::BevyZeroverseConfig = serde_json::from_value(json).unwrap();
    assert_eq!(config.indoor_seed, None);
    assert_eq!(config.indoor_layout, IndoorLayout::Mixed);
    assert_eq!(config.indoor_density, 0.65);
    assert_eq!(config.indoor_human_density, 0.25);
    assert_eq!(config.indoor_gi_rays, 256);
    assert!(config.indoor_gpu_materials);
}

#[test]
fn seeded_replay_and_independent_camera_streams() {
    let a = IndoorManifest::generate(501, IndoorLayout::Mixed, 0.65, 4).unwrap();
    let b = IndoorManifest::generate(501, IndoorLayout::Mixed, 0.65, 4).unwrap();
    assert_eq!(a, b);
    let c = IndoorManifest::generate(501, IndoorLayout::Mixed, 0.65, 8).unwrap();
    assert_eq!(a.objects, c.objects);
    // Group proposals account for requested count; they need not form nested
    // prefixes. Geometry/people and replay for the same controls stay stable.
    assert_eq!(a.cameras.len(), 4);
    assert_eq!(c.cameras.len(), 8);
    assert_eq!(
        c,
        IndoorManifest::generate(501, IndoorLayout::Mixed, 0.65, 8).unwrap()
    );
    validate_layout(&a).unwrap();
    validate_layout(&c).unwrap();
    assert_ne!(
        a.objects,
        IndoorManifest::generate(502, IndoorLayout::Mixed, 0.65, 4)
            .unwrap()
            .objects
    );
    let json = serde_json::to_string(&a).unwrap();
    assert_eq!(a, serde_json::from_str::<IndoorManifest>(&json).unwrap());
    validate_layout(&IndoorManifest::generate(u64::MAX, IndoorLayout::Mixed, 1.0, 8).unwrap())
        .unwrap();
}

#[test]
fn procedural_texture_uploads_have_complete_mips_and_correct_color_spaces() {
    use bevy::pbr::LightProbeComponent;
    use bevy::render::render_resource::TextureFormat;
    let mut scene = IndoorManifest::generate(3, IndoorLayout::Mixed, 0.5, 1).unwrap();
    scene.world_yaw = 0.731;
    let mut images = Assets::<Image>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let generated = super::materials::IndoorMaterials::build(&scene, &mut images, &mut materials);
    let root = GlobalTransform::from(Transform::from_rotation(Quat::from_rotation_y(
        scene.world_yaw,
    )));
    assert!(generated
        .environment
        .rotation
        .abs_diff_eq(root.rotation(), 1e-6));
    assert!(!generated.reflections.is_empty());
    for probe in &generated.reflections {
        let world = root.mul_transform(probe.transform);
        // Exercise Bevy's actual extraction contract, including its additional
        // EnvironmentMapLight rotation, against the room's geometric frame.
        let extracted = probe.map.get_world_from_light_matrix(&world.affine());
        for point in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
            let expected = root.transform_point(probe.transform.transform_point(point));
            assert!(extracted
                .transform_point3(point)
                .abs_diff_eq(expected, 1e-5));
        }
    }
    let wood = materials
        .get(&generated.get(super::materials::Surface::Wood))
        .unwrap();
    let albedo = images
        .get(wood.base_color_texture.as_ref().unwrap())
        .unwrap();
    let normal = images
        .get(wood.normal_map_texture.as_ref().unwrap())
        .unwrap();
    let roughness = images
        .get(wood.metallic_roughness_texture.as_ref().unwrap())
        .unwrap();
    assert_eq!(
        albedo.texture_descriptor.format,
        TextureFormat::Rgba8UnormSrgb
    );
    assert_eq!(normal.texture_descriptor.format, TextureFormat::Rgba8Unorm);
    assert_eq!(
        roughness.texture_descriptor.format,
        TextureFormat::Rgba8Unorm
    );
    // Visible sky and CPU transport sample the same single-resolution radiance field.
    let sky = materials
        .get(&generated.for_part(super::materials::Surface::Light, "sky#exterior"))
        .unwrap()
        .emissive_texture
        .as_ref()
        .unwrap()
        .id();
    let sky_descriptor = &images.get(sky).unwrap().texture_descriptor;
    assert_eq!(sky_descriptor.format, TextureFormat::Rgba8UnormSrgb);
    assert_eq!(sky_descriptor.size.width, generated.sky_field.size as u32);
    assert_eq!(sky_descriptor.size.height, generated.sky_field.size as u32);
    for (id, image) in images.iter() {
        let size = image.width();
        let descriptor = &image.texture_descriptor;
        let diffuse_cube = generated.environment.diffuse_map.id() == id
            || generated
                .reflections
                .iter()
                .any(|probe| probe.map.diffuse_map.id() == id);
        assert_eq!(
            descriptor.mip_level_count,
            if diffuse_cube || id == sky {
                1
            } else {
                size.ilog2() + 1
            }
        );
        let pixels: u32 = (0..descriptor.mip_level_count)
            .map(|level| (size >> level).pow(2))
            .sum();
        let bytes_per_pixel = match descriptor.format {
            TextureFormat::R8Unorm => {
                // A uniform, linear visibility term for a recessed exterior
                // room only needs the red channel. Never use it as albedo.
                assert_eq!(
                    descriptor.size,
                    bevy::render::render_resource::Extent3d::default()
                );
                assert!(materials
                    .iter()
                    .any(|(_, m)| { m.occlusion_texture.as_ref().is_some_and(|v| v.id() == id) }));
                assert!(materials
                    .iter()
                    .all(|(_, m)| { m.base_color_texture.as_ref().is_none_or(|v| v.id() != id) }));
                1
            }
            TextureFormat::Rg8Unorm => {
                // Coated roofs and masonry use a linear roughness map. The
                // raster and ray paths read different channels, so every
                // mip must carry the same value in both and no metal.
                let mut referenced = false;
                for (_, mat) in materials.iter() {
                    if mat
                        .metallic_roughness_texture
                        .as_ref()
                        .is_some_and(|m| m.id() == id)
                    {
                        assert_eq!(mat.metallic, 0.);
                        assert_eq!(mat.perceptual_roughness, 1.);
                        referenced = true;
                    }
                    assert!(mat.base_color_texture.as_ref().is_none_or(|m| m.id() != id));
                    assert!(mat.normal_map_texture.as_ref().is_none_or(|m| m.id() != id));
                    assert!(mat.occlusion_texture.as_ref().is_none_or(|m| m.id() != id));
                }
                assert!(referenced);
                let (texels, extra) = image.data.as_deref().unwrap().as_chunks::<2>();
                assert!(extra.is_empty() && texels.iter().all(|[r, g]| r == g));
                2
            }
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => 4,
            TextureFormat::Rgba16Float => 8,
            format => panic!("unexpected procedural texture format {format:?}"),
        };
        assert_eq!(
            image.data.as_ref().unwrap().len(),
            (pixels * descriptor.size.depth_or_array_layers * bytes_per_pixel) as usize
        );
    }
    assert_eq!(
        wood.perceptual_roughness, 1.0,
        "roughness texture must not be multiplied twice"
    );
    let chrome = materials
        .get(&generated.get(super::materials::Surface::Chrome))
        .unwrap();
    assert_eq!(chrome.metallic, 1.);
    assert!(
        chrome.normal_map_texture.is_none(),
        "micron slopes must not become quantized visible bumps"
    );
    assert_eq!(
        generated.environment.intensity, 1.,
        "HDR radiance is already in cd/m²"
    );
    let specular = images.get(&generated.environment.specular_map).unwrap();
    assert_eq!(
        specular.texture_descriptor.format,
        TextureFormat::Rgba16Float
    );
    let values: Vec<_> = specular
        .data
        .as_ref()
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|p| {
            p[..6]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
        })
        .collect();
    assert!(values.iter().all(|v| v.is_finite() && *v >= 0.));
    assert!(
        values.iter().any(|v| *v > 1.),
        "room radiance was clipped to LDR"
    );
}

#[test]
fn distribution_is_valid_and_covers_all_families() {
    let report = audit(0, 1024, 8, 0.65);
    assert!(
        report.invalid_seeds.is_empty(),
        "{:?}",
        &report.invalid_seeds[..report.invalid_seeds.len().min(10)]
    );
    assert_eq!(report.layout_counts.len(), IndoorLayout::PROFILES.len());
    assert_eq!(report.palette_counts.len(), 6);
    assert_eq!(report.floor_counts.len(), 3);
    assert_eq!(report.lighting_counts.len(), 3);
    assert_eq!(report.architecture_counts.len(), 4);
    assert_eq!(
        report.plant_species_counts.len(),
        super::plants::SPECIES as usize
    );
    for layout in IndoorLayout::PROFILES {
        let probability = layout.mixed_percent() / 100.;
        let expected = 1024. * probability;
        let tolerance = 6. * (1024. * probability * (1. - probability)).sqrt();
        let count = report.layout_counts[&format!("{layout:?}")];
        assert!(
            (count as f64 - expected).abs() <= tolerance,
            "{layout:?} observed {count}, expected {expected:.1} ± {tolerance:.1} in 1024 rooms"
        );
    }
    assert!(report.camera_height_range[0] < 0.85 && report.camera_height_range[1] > 2.1);
    assert!(report.fov_range[0] < 49.0 && report.fov_range[1] > 73.0);
    let specific = audit_layout(0, 32, 2, 0.5, IndoorLayout::Conference);
    assert!(
        specific.invalid_seeds.is_empty(),
        "{:?}",
        specific.invalid_seeds
    );
    assert_eq!(specific.layout_counts.len(), 1);
    assert_eq!(specific.layout_counts["Conference"], 32);
}

#[test]
fn visibility_sampling_handles_high_back_seats_and_glazed_rooms() {
    for seed in [100075, 102210, 105756, 105940, 107796] {
        if let Err(error) = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 2) {
            let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 0).unwrap();
            let heads: Vec<_> = scene
                .humans
                .iter()
                .filter(|h| !h.neighbor)
                .map(|h| {
                    (
                        h.joints[4].y,
                        h.chair
                            .and_then(|id| scene.objects.iter().find(|o| o.id == id))
                            .map(|o| o.size.y),
                    )
                })
                .collect();
            panic!("{error}; seated head/seat envelope heights: {heads:?}");
        }
    }
}

#[test]
fn all_grammars_and_density_extremes_remain_valid() {
    for layout in IndoorLayout::PROFILES {
        for density in [0.0, 1.0] {
            for seed in 0..32 {
                let scene = IndoorManifest::generate(seed, layout, density, 8)
                    .unwrap_or_else(|e| panic!("{layout:?}, density {density}, seed {seed}: {e}"));
                validate_layout(&scene).unwrap();
            }
        }
    }
    assert!(IndoorManifest::generate(0, IndoorLayout::Mixed, f32::NAN, 4).is_err());
    assert!(IndoorManifest::generate(0, IndoorLayout::Mixed, -0.1, 4).is_err());
    assert!(IndoorManifest::generate(0, IndoorLayout::Mixed, 0.5, 257).is_err());
}

#[test]
fn procedural_meshes_have_valid_topology_normals_and_tangents() {
    for seed in 0..12 {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 2).unwrap();
        let stats = validate_geometry(&scene).unwrap();
        assert!(stats.triangles > 10000);
        assert!(stats.semantic_triangles.len() >= 12);
        for object in &scene.objects {
            let assembly = super::objects::build_object(object);
            let (lo, hi) = assembly.bounds();
            assert!(
                lo.y >= -0.001,
                "floating support origin: {:?} {lo:?}",
                object.kind
            );
            assert!(
                hi.y <= object.size.y + 0.05,
                "height envelope: {:?} {hi:?}",
                object.kind
            );
            assert!(
                lo.x >= -object.size.x * 0.5 - 0.05 && hi.x <= object.size.x * 0.5 + 0.05,
                "width envelope: {:?} {lo:?} {hi:?}",
                object.kind
            );
            assert!(
                lo.z >= -object.size.z * 0.5 - 0.06 && hi.z <= object.size.z * 0.5 + 0.06,
                "depth envelope: {:?} {lo:?} {hi:?}",
                object.kind
            );
            for (_, geometry) in assembly.parts {
                let mesh = geometry.into_mesh();
                assert!(mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some());
            }
        }
    }
}

#[test]
fn annotation_gate_detects_a_wrong_frame_or_camera() {
    let n = 64u32;
    let mut view = crate::sample::View {
        world_from_view: Mat4::IDENTITY.to_cols_array_2d(),
        fovy: std::f32::consts::FRAC_PI_2,
        near: 0.1,
        far: 50.,
        ..default()
    };
    for y in 0..n {
        for x in 0..n {
            let point = Vec3::new(
                ((x as f32 + 0.5) / n as f32 * 2.0 - 1.0) * 2.0,
                (1.0 - (y as f32 + 0.5) / n as f32 * 2.0) * 2.0,
                -2.0,
            );
            let encoded = (point + Vec3::splat(4.0)) / 8.0;
            view.position.extend(bytemuck::cast_slice(&[
                encoded.x, encoded.y, encoded.z, 1.0,
            ]));
            view.depth
                .extend(bytemuck::cast_slice(&[2.0_f32, 2.0, 2.0, 1.0]));
            view.normal
                .extend(bytemuck::cast_slice(&[0.5_f32, 0.5, 1.0, 1.0]));
        }
    }
    let aabb = [[-4.0; 3], [4.0; 3]];
    validate_annotations(&view, aabb, n, n).unwrap();
    view.world_from_view[3][0] += 1.0;
    assert!(validate_annotations(&view, aabb, n, n).is_err());
}

#[test]
fn single_camera_stream_still_covers_camera_heights() {
    // Occupants alter feasible candidates. Use a broad cohort for tail coverage
    // rather than making one rare camera in 128 rooms the acceptance boundary.
    let report = audit(0, 512, 1, 0.5);
    assert!(
        report.camera_height_range[0] < 0.85 && report.camera_height_range[1] > 2.1,
        "realized eye-height coverage: {:?}",
        report.camera_height_range
    );
}

#[test]
fn continuous_camera_sweeps_detect_thin_obstacles() {
    let lo = Vec3::new(-0.001, -1.0, -1.0);
    let hi = Vec3::new(0.001, 1.0, 1.0);
    assert!(segment_hits_box(-Vec3::X, Vec3::X, lo, hi));
    assert!(segment_hits_box(Vec3::ZERO, Vec3::ZERO, lo, hi));
    assert!(!segment_hits_box(
        Vec3::Y * 2.0,
        Vec3::X + Vec3::Y * 2.0,
        lo,
        hi
    ));
}

#[test]
fn metric_uvs_do_not_stretch_with_box_size() {
    let mut geometry = Geometry::default();
    geometry.cuboid(Vec3::new(3.0, 0.1, 1.0), 0.0, Transform::IDENTITY);
    let max_u = geometry.uvs.iter().map(|uv| uv[0]).fold(0.0, f32::max);
    assert_eq!(max_u, 3.0);
}

#[test]
fn tabletop_wood_grain_follows_the_long_axis() {
    use super::materials::Surface;
    use super::objects::tables::BOARDROOM_VARIANT;
    let scene = IndoorManifest::generate(0, IndoorLayout::Conference, 0.65, 0).unwrap();
    let mut object = scene
        .objects
        .iter()
        .find(|o| matches!(o.kind, ObjectKind::Table | ObjectKind::Desk))
        .unwrap()
        .clone();
    object.kind = ObjectKind::Table;
    for (variant, size) in [
        (0, Vec3::new(1.5, 0.75, 3.5)),
        (0, Vec3::new(1.5, 0.75, 0.7)),
        (BOARDROOM_VARIANT, Vec3::new(2.2, 0.75, 6.)),
        (BOARDROOM_VARIANT, Vec3::new(14.85, 0.75, 3.69)),
    ] {
        object.variant = variant;
        object.size = size;
        while super::objects::tables::parameters(&object).top_surface != Surface::Wood {
            object.seed = object.seed.wrapping_add(1);
        }
        let assembly = super::objects::build_object(&object);
        let top = assembly
            .parts
            .iter()
            .find(|((surface, label), _)| {
                *surface == Surface::Wood
                    && super::objects::part_label(label) == object.kind.class_name()
            })
            .unwrap()
            .1;
        let along = if size.x > size.z { 0 } else { 2 };
        let across = 2 - along;
        let sign = if size.x > size.z { -1. } else { 1. };
        let mut cap_triangles = 0;
        for triangle in top.indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| i as usize);
            if ![a, b, c]
                .into_iter()
                .all(|i| top.normals[i][1] > 0.99999 && (top.positions[i][1] - size.y).abs() < 1e-5)
            {
                continue;
            }
            cap_triangles += 1;
            // Each veneer strip and modular leaf has its own UV origin. Within a
            // triangle, bookmatching may mirror U and the cut may skew it by 2.5%.
            let edges = [b, c].map(|v| {
                let length = sign * (top.positions[v][along] - top.positions[a][along]);
                let width = top.positions[v][across] - top.positions[a][across];
                let du = top.uvs[v][0] - top.uvs[a][0];
                let dv = top.uvs[v][1] - top.uvs[a][1];
                assert!((dv - length).abs() < 1e-5, "wood UVs lost physical scale");
                (du, width, length)
            });
            assert!(
                [-1., 1.].into_iter().any(|mirror| edges
                    .iter()
                    .all(|&(du, width, length)| (du - mirror * width).abs()
                        <= 0.025 * length.abs() + 1e-5)),
                "grain crosses the long edge"
            );
        }
        assert!(cap_triangles > 0, "missing wooden tabletop at {size:?}");
    }
}

#[test]
fn floor_furniture_has_real_geometry_at_the_contact_plane() {
    for seed in 0..24 {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 1.0, 0).unwrap();
        for object in scene.objects.iter().filter(|o| o.solid) {
            let (lo, _) = super::objects::build_object(object).bounds();
            assert!(
                (-0.001..=0.002).contains(&lo.y),
                "seed {seed}: {:?}/{} floats or sinks: lowest point {} m",
                object.kind,
                object.variant,
                lo.y
            );
        }
    }
}

#[test]
fn neighboring_room_furniture_and_conference_seats_fit() {
    for seed in 0..512 {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Conference, 1.0, 0).unwrap();
        let neighbor: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.neighbor && o.solid)
            .collect();
        for (i, object) in neighbor.iter().enumerate() {
            let (lo, hi) = object.bounds();
            assert!(lo.x >= -scene.room_size.x * 0.5 + 0.299);
            assert!(hi.x <= scene.room_size.x * 0.5 - 0.299);
            assert!(lo.z >= scene.room_size.z * 0.5 + 0.299);
            assert!(hi.z <= scene.room_size.z * 0.5 + scene.adjoining_space().max_depth() - 0.299);
            for other in neighbor.iter().skip(i + 1) {
                let (a, b) = other.bounds();
                assert!(
                    !(lo.x < b.x && hi.x > a.x && lo.z < b.z && hi.z > a.z),
                    "seed {seed}: neighboring {:?} overlaps {:?}",
                    object.kind,
                    other.kind
                );
            }
        }
        // Programs sample occupancy, dimensions and multiple work zones; a fixed
        // legacy table-length -> eight seats formula is no longer the contract.
        // A continuously mixed lounge area can supply a coffee table instead.
        validate_layout(&scene).unwrap();
        let table = scene
            .objects
            .iter()
            .find(|o| {
                matches!(
                    o.kind,
                    ObjectKind::Table | ObjectKind::Desk | ObjectKind::CoffeeTable
                ) && !o.neighbor
            })
            .unwrap();
        for prop in scene.objects.iter().filter(|o| o.support.is_some()) {
            assert!(scene.prop_clear(prop, &scene.objects[prop.support.unwrap()], 0.0));
        }
        for laptop in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Laptop && o.support == Some(table.id))
        {
            let facing = Quat::from_rotation_y(laptop.yaw) * Vec3::Z;
            let Some(seat_id) = laptop.interaction_target else {
                continue;
            };
            let seat = &scene.objects[seat_id];
            assert_eq!(seat.interaction_target, laptop.support);
            let direction = (seat.position - laptop.position).with_y(0.0).normalize();
            assert!(
                facing.dot(direction) > 0.95,
                "screen does not face its seated user"
            );
        }
    }
}

#[test]
fn loaded_manifests_reject_pillars_neighbor_overlaps_and_bad_supports() {
    let baseline = IndoorManifest::generate(3, IndoorLayout::Conference, 0.65, 0).unwrap();
    let mut scene = baseline.clone();
    let object = scene
        .objects
        .iter_mut()
        .find(|o| o.kind == ObjectKind::Plant && !o.neighbor)
        .unwrap();
    scene.column_width = 0.42;
    object.size = Vec3::new(0.08, 1.0, 0.08);
    object.yaw = 0.0;
    object.position = Vec3::new(
        -scene.room_size.x * 0.5 + 0.35,
        0.0,
        -scene.room_size.z * 0.5 + 0.35,
    );
    assert!(
        validate_layout(&scene).is_err(),
        "loaded furniture intersects a pillar"
    );
    let (furnished_bay, neighbor) = (0..16)
        .find_map(|seed| {
            // Inserting an object into an occupied archive also shifts the disjoint
            // human ID range. Isolate the intended neighboring-furniture violation.
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.)
                    .unwrap();
            let id = scene.objects.iter().find(|o| o.solid && o.neighbor)?.id;
            Some((scene, id))
        })
        .expect("fixture has furniture in the adjoining bay");
    validate_layout(&furnished_bay).unwrap();
    let mut scene = furnished_bay.clone();
    let mut duplicate = scene.objects[neighbor].clone();
    duplicate.id = scene.objects.len();
    scene.objects.push(duplicate);
    let error = validate_layout(&scene).unwrap_err();
    assert!(error.contains("neighbor furniture overlap"), "{error}");
    let mut scene = furnished_bay;
    scene.objects[neighbor].position.z =
        scene.room_size.z * 0.5 + scene.adjoining_space().max_depth();
    assert!(
        validate_layout(&scene).is_err(),
        "loaded neighboring furniture leaves the room"
    );
    let mut scene = baseline;
    let prop = scene
        .objects
        .iter_mut()
        .find(|o| o.support.is_some())
        .unwrap();
    prop.neighbor = !prop.neighbor;
    assert!(
        validate_layout(&scene).is_err(),
        "support room flag mismatch went undetected"
    );
}

#[test]
fn trajectory_rejects_supported_props_and_midpath_view_obstruction() {
    let mut scene = IndoorManifest::generate(0, IndoorLayout::Conference, 0.5, 0).unwrap();
    scene.humans.clear();
    scene.program = None;
    scene.floor_plan = super::floorplan::FloorPlan::OpenHall;
    let mut obstacle = scene.objects[0].clone();
    obstacle.id = 0;
    obstacle.kind = ObjectKind::Monitor;
    obstacle.position = Vec3::new(0.0, 0.75, 0.0);
    obstacle.size = Vec3::new(0.4, 0.5, 0.1);
    obstacle.solid = false;
    obstacle.support = Some(1);
    scene.objects = vec![obstacle];
    assert!(
        !scene.camera_clear(Vec3::new(0.0, 1.2, 0.0)),
        "supported monitors must block cameras"
    );

    scene.objects[0].position = Vec3::new(0.0, 1.05, -0.75);
    scene.objects[0].size = Vec3::new(0.05, 0.3, 0.05);
    let start = Vec3::new(-0.6, 1.2, 0.0);
    let end = Vec3::new(0.6, 1.2, 0.0);
    let target = Vec3::new(0.0, 1.2, -3.0);
    assert!(scene.camera_path_clear(start, end));
    assert!(scene.camera_view_clear(start, target));
    assert!(scene.camera_view_clear(end, target));
    assert!(!scene.camera_trajectory_clear(start, end, target));
}

#[test]
fn trajectory_validation_matches_runtime_poses_and_covers_metric_baselines() {
    let mut range = [f32::INFINITY, 0.0_f32];
    for seed in 0..96 {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.8, 4).unwrap();
        for camera in &scene.cameras {
            let length = camera.start.distance(camera.end);
            range[0] = range[0].min(length);
            range[1] = range[1].max(length);
            let mut runtime = camera.runtime_trajectory();
            for step in 0..=16 {
                let t = step as f32 / 16.0;
                let actual = runtime.sample(t);
                let checked = camera.transform_at(t);
                assert!(actual.translation.distance(checked.translation) < 1e-6);
                assert!(actual.rotation.dot(checked.rotation).abs() > 1.0 - 1e-6);
                assert!(scene.camera_clear(actual.translation));
                assert!(scene.camera_view_clear(
                    actual.translation,
                    actual.translation + actual.rotation * Vec3::NEG_Z * 2.0
                ));
                assert!(
                    super::cameras::horizon_roll_radians(actual.rotation)
                        .is_none_or(|r| r.abs().to_degrees()
                            <= scene.camera_settings.roll.max_degrees + 0.01),
                    "camera horizon exceeds configured automatic roll bounds"
                );
            }
        }
    }
    assert!(
        range[0] < 0.21 && range[1] > 1.1,
        "trajectory baseline distribution collapsed: {range:?}"
    );
}

#[test]
fn books_expose_the_paper_edges_between_the_covers() {
    use super::{envelope::ray_triangle, materials::Surface, objects};
    for kind in [ObjectKind::Books, ObjectKind::Notebook] {
        for seed in 0..16 {
            let object = objects::audit::fixture(kind, seed);
            let assembly = objects::build_object(&object);
            let triangles: Vec<_> = assembly
                .parts
                .iter()
                .flat_map(|((surface, _), g)| {
                    g.indices.as_chunks::<3>().0.iter().map(move |tri| {
                        (
                            *surface,
                            tri.map(|i| Vec3::from_array(g.positions[i as usize])),
                        )
                    })
                })
                .collect();
            // Aim at an actual fore-edge. Open notebooks and offset stacks have
            // different heights and do not necessarily intersect a central ray.
            let distance = 2. * object.size.length();
            let exposed = triangles.iter().any(|&(surface, [a, b, c])| {
                let normal = (b - a).cross(c - a).normalize_or_zero();
                if surface != Surface::Paper || normal.x < 0.7 || normal.y.abs() > 0.2 {
                    return false;
                }
                let origin = (a + b + c) / 3. + normal * distance;
                triangles
                    .iter()
                    .filter_map(|(s, t)| ray_triangle(origin, -normal, *t).map(|d| (d, s)))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .is_some_and(|(d, s)| *s == Surface::Paper && (d - distance).abs() < 0.0001)
            });
            assert!(exposed, "{kind:?} {seed}: no exposed paper fore-edge");
        }
    }
}

#[test]
#[ignore = "bounded 40,000-scene distribution qualification; run explicitly for releases"]
fn broad_density_sweep_is_valid() {
    for density in [0.0, 0.35, 0.65, 1.0] {
        let report = audit(0, 10_000, 4, density);
        assert!(
            report.invalid_seeds.is_empty(),
            "density {density}: {:?}",
            report.invalid_seeds
        );
        assert_eq!(report.layout_counts.values().sum::<usize>(), 10_000);
        println!(
            "density={density}: 10000 seeds, 40000 cameras, zero invalid scenes; layouts={:?}",
            report.layout_counts
        );
    }
}

#[test]
fn dataset_metrics_preserve_denominators_heatmap_mass_and_camera_calibration() {
    use crate::camera::PerspectiveSampler;
    use bevy::camera::CameraProjection;
    let directory =
        std::env::temp_dir().join(format!("zeroverse-indoor-metrics-{}", std::process::id()));
    let scenes = 40;
    let cameras = 3;
    let (width, height) = (641, 479);
    let report = super::metrics::export_metrics(
        0,
        scenes,
        cameras,
        0.65,
        IndoorLayout::Mixed,
        width,
        height,
        &directory,
    )
    .unwrap();
    assert_eq!(
        report.object_counts_per_scene.len(),
        2 * (ObjectKind::ALL.len() + 1)
    );
    for counts in report.object_counts_per_scene.values() {
        assert_eq!(
            counts.values().sum::<usize>(),
            scenes,
            "absent kinds must count as zero scenes"
        );
    }
    assert_eq!(report.object_counts_per_scene["neighbor/Sofa"][&0], scenes);
    // Neighbor seating is admitted only when it clears the sampled door travel.
    assert_eq!(
        report.object_counts_per_scene["neighbor/Chair"]
            .values()
            .sum::<usize>(),
        scenes
    );
    for (key, counts) in &report.object_counts_by_layout {
        let layout = key.split('/').next().unwrap();
        assert_eq!(
            counts.values().sum::<usize>(),
            report.categories["layout"][layout],
            "by-layout count denominator"
        );
    }
    for (key, cells) in &report.placement_heatmaps {
        assert_eq!(cells.len(), report.heatmap_grid_size.pow(2));
        let expected = match key.as_str() {
            "camera_start" | "camera_end" => scenes * cameras,
            "camera_path" => scenes * cameras * 33,
            _ => report.object_counts_per_scene[key]
                .iter()
                .map(|(count, scenes)| count * scenes)
                .sum(),
        };
        assert_eq!(
            cells.iter().sum::<usize>(),
            expected,
            "lost heatmap mass for {key}"
        );
    }
    assert_eq!(report.numeric["room_width_m"].count, scenes);
    assert_eq!(report.numeric["fy_pixels"].count, scenes * cameras);
    assert_eq!(
        report.numeric["wall_composition_prior_span_fraction"].count,
        scenes
    );
    let supports = &report.categories["table_support"];
    let count = |key: &str| supports.get(key).copied().unwrap_or(0);
    let measured = |key: &str| report.numeric.get(key).map_or(0, |d| d.count);
    assert_eq!(
        measured("table_pedestal_radius_fraction"),
        count("2") + count("7")
    );
    assert_eq!(measured("table_pedestal_base_aspect"), count("2"));
    assert_eq!(
        report.categories["accepted_workspace_arrangement"]
            .values()
            .sum::<usize>(),
        measured("workspace_monitor_count"),
        "realized workspace categories and counts need the same denominator"
    );
    for distribution in report.numeric.values() {
        assert_eq!(
            distribution.bin_counts.iter().sum::<usize>(),
            distribution.count
        );
    }
    let csv = std::fs::read_to_string(directory.join("cameras.csv")).unwrap();
    assert_eq!(csv.lines().count(), scenes * cameras + 1);
    for line in csv.lines().skip(1) {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 24);
        assert_eq!(fields[23], "pinhole");
        let number = |i: usize| fields[i].parse::<f32>().unwrap();
        let mut projection = PerspectiveSampler::exact(number(12)).sample();
        projection.update(width as f32, height as f32);
        let clip = projection.get_clip_from_view();
        let fx = clip.x_axis.x * width as f32 * 0.5;
        let fy = clip.y_axis.y * height as f32 * 0.5;
        assert!((number(14) - fx).abs() < 0.001);
        assert!((number(15) - fy).abs() < 0.001);
        assert_eq!(number(16), width as f32 * 0.5);
        assert_eq!(number(17), height as f32 * 0.5);
        assert_eq!(number(18), projection.near);
        assert_eq!(number(19), projection.far);
    }
    for (seeds, cameras, density, width, height) in [
        (0, 3, 0.65, 641, 479),
        (1, 257, 0.65, 641, 479),
        (1, 3, f32::NAN, 641, 479),
        (1, 3, 1.1, 641, 479),
        (1, 3, 0.65, 0, 479),
        (1, 3, 0.65, 641, 0),
    ] {
        assert!(super::metrics::export_metrics(
            0,
            seeds,
            cameras,
            density,
            IndoorLayout::Mixed,
            width,
            height,
            &directory
        )
        .is_err());
    }
    std::fs::remove_dir_all(directory).unwrap();
}

pub(super) fn point_triangle_distance_squared(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let projected = point - n * ((point - a).dot(n) / n.length_squared());
    let ap = projected - a;
    let denominator = ab.dot(ab) * ac.dot(ac) - ab.dot(ac).powi(2);
    if denominator > 1e-16 {
        let u = (ac.dot(ac) * ap.dot(ab) - ab.dot(ac) * ap.dot(ac)) / denominator;
        let v = (ab.dot(ab) * ap.dot(ac) - ab.dot(ac) * ap.dot(ab)) / denominator;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
            return point.distance_squared(projected);
        }
    }
    [(a, b), (b, c), (c, a)]
        .into_iter()
        .map(|(start, end)| {
            let delta = end - start;
            let t = ((point - start).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            point.distance_squared(start + delta * t)
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn actual_architecture_preserves_door_opening_and_camera_clearance() {
    for seed in 0..32 {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 1.0, 4).unwrap();
        let architecture = super::architecture::architecture(&scene);
        let triangles: Vec<_> = architecture
            .parts
            .values()
            .flat_map(|geometry| {
                geometry.indices.as_chunks::<3>().0.iter().map(|indices| {
                    let a = Vec3::from_array(geometry.positions[indices[0] as usize]);
                    let b = Vec3::from_array(geometry.positions[indices[1] as usize]);
                    let c = Vec3::from_array(geometry.positions[indices[2] as usize]);
                    (a, b, c, a.min(b).min(c), a.max(b).max(c))
                })
            })
            .collect();
        let clear = |point: Vec3, radius: f32| {
            triangles.iter().all(|&(a, b, c, lo, hi)| {
                let nearest = point.clamp(lo, hi);
                nearest.distance_squared(point) >= radius * radius
                    || point_triangle_distance_squared(point, a, b, c) >= radius * radius
            })
        };
        for camera in &scene.cameras {
            for step in 0..=16 {
                let position = camera.transform_at(step as f32 / 16.0).translation;
                let nearest = || {
                    architecture
                        .parts
                        .iter()
                        .flat_map(|((surface, label), g)| {
                            g.indices.as_chunks::<3>().0.iter().map(move |t| {
                                let p =
                                    [t[0], t[1], t[2]].map(|i| Vec3::from(g.positions[i as usize]));
                                (
                                    point_triangle_distance_squared(position, p[0], p[1], p[2]),
                                    surface,
                                    label,
                                )
                            })
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                };
                assert!(
                    clear(position, CAMERA_CLEARANCE - 0.001),
                    "seed {seed}: actual architectural geometry violates camera clearance at {position:?}: nearest {:?}",
                    nearest()
                );
            }
        }
        for x in [-0.4, 0.0, 0.4] {
            for y in [0.30, 1.1, scene.entry_height() - 0.12] {
                for z in [-0.25, 0.0, 0.25, 0.9] {
                    let point = Vec3::new(scene.door_x + x, y, scene.room_size.z * 0.5 + z);
                    if !clear(point, 0.05) {
                        assert!(
                            scene
                                .door_installations()
                                .iter()
                                .flat_map(|d| d.obstacles())
                                .any(|(lo, hi)| point.cmpge(lo - Vec3::splat(0.05)).all()
                                    && point.cmple(hi + Vec3::splat(0.05)).all()),
                            "seed {seed}: doorway obstructed by geometry outside the door collision contract at {point:?}"
                        );
                    }
                }
            }
        }
        let luminaire = super::architecture::fixture_positions(&scene)[0];
        // A large ring has empty space at its centre. Probe the real emitting
        // surface rather than assuming every luminaire is a filled rectangle.
        let fixture = super::architecture::fixtures::geometry(&scene, 0, luminaire);
        let g = &fixture
            .parts
            .iter()
            .find(|((surface, _), _)| *surface == super::materials::Surface::Light)
            .unwrap()
            .1;
        let unsafe_position = g.indices[..3]
            .iter()
            .map(|&i| Vec3::from_array(g.positions[i as usize]))
            .sum::<Vec3>()
            / 3.
            - Vec3::Y * 0.04;
        assert!(!clear(unsafe_position, CAMERA_CLEARANCE));
        assert!(
            !scene.camera_clear(unsafe_position),
            "nominal camera checks missed a suspended lamp"
        );
    }
}

fn check_everyday_poses(poses: &[super::humans::HumanPoseKind]) {
    use super::humans::HumanPoseKind;
    let expected_poses = [
        HumanPoseKind::SeatedWorking,
        HumanPoseKind::SeatedListening,
        HumanPoseKind::SeatedTalking,
        HumanPoseKind::StandingRelaxed,
        HumanPoseKind::StandingPresenting,
        HumanPoseKind::StandingConversation,
        HumanPoseKind::StandingReading,
        HumanPoseKind::StandingWalking,
        HumanPoseKind::StandingPreparing,
    ];
    // Mixed includes recreation programs. Their exercise poses have their own
    // station/contact checks and may appear alongside the everyday poses.
    assert!(
        expected_poses.iter().all(|pose| poses.contains(pose)),
        "{poses:?}"
    );
}

#[test]
fn people_are_deterministic_diverse_supported_and_inside_collision_envelopes() {
    use super::humans::{build_human, cloth_finish, HumanSurface, HUMAN_BONE_NAMES};
    use super::objects::bags;
    use std::collections::BTreeSet;
    let mut poses = Vec::new();
    let mut outfits = BTreeSet::new();
    let mut skin = BTreeSet::new();
    let mut hair = BTreeSet::new();
    let mut counts = [0_usize; 3];
    let mut neighbor_count = 0;
    let mut fabric = [[0usize; 4]; 2];
    let mut paired = [0usize; 4];
    let mut bands = 0usize;
    for seed in 0..128 {
        let empty =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 2, 0.0).unwrap();
        assert!(empty.humans.is_empty());
        let shelf_products = |s: &IndoorManifest| {
            s.objects
                .iter()
                .filter(|o| s.support_plane(o) == Some(SupportPlane::LowerShelf))
                .map(|o| {
                    let table = &s.objects[o.support.unwrap()];
                    assert!(
                        s.prop_clear(o, table, 0.01),
                        "seed {seed}, shelf item {}",
                        o.id
                    );
                    (
                        (table.seed, o.seed),
                        (o.kind, o.variant, o.size, o.finish_seed),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let original_stock = shelf_products(&empty);
        let mut seat_lot = std::collections::BTreeMap::new();
        for (index, density) in [0.0, 0.25, 1.0].into_iter().enumerate() {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 2, density)
                    .unwrap();
            // Lower bays are stocked after chairs and occupants settle. An
            // admitted item can change position while retaining its product.
            for (key, product) in shelf_products(&scene) {
                if let Some(original) = original_stock.get(&key) {
                    assert_eq!(&product, original, "seed {seed}, shelf product {key:?}");
                }
            }
            // An occupied seat can move the same bag to the floor or leave
            // no space for it. Check the product across every admitted pair.
            // Ordinary floor bags are still part of the fixed comparison.
            for o in scene.objects.iter().filter(|o| bags::seat_belonging(o)) {
                assert_eq!(bags::on_seat(o), o.support.is_some());
                assert_eq!(o.variant & bags::BESIDE_SEAT != 0, o.support.is_none());
                let product = (
                    o.size,
                    o.variant & !(bags::ON_SEAT | bags::BESIDE_SEAT),
                    o.finish_seed,
                );
                if let Some(original) = seat_lot.insert(o.seed, product) {
                    assert_eq!(product, original, "seed {seed}, bag {}", o.seed);
                }
            }
            // The fixed furnishing stream precedes occupancy. Routes, loose
            // details and service installations must fit the final occupants.
            let furniture = |s: &IndoorManifest| {
                let printer_stand = s.objects.windows(2).find(|pair| {
                    matches!(
                        pair[0].kind,
                        ObjectKind::DrawerUnit | ObjectKind::MobileCart
                    ) && pair[1].kind == ObjectKind::Printer
                        && pair[1].support == Some(pair[0].id)
                });
                s.objects
                    .iter()
                    .filter(|o| {
                        if bags::seat_belonging(o)
                            || s.support_plane(o) == Some(SupportPlane::LowerShelf)
                        {
                            return false;
                        }
                        if printer_stand
                            .is_some_and(|pair| o.id == pair[0].id || o.id == pair[1].id)
                        {
                            return false;
                        }
                        match o.kind {
                            ObjectKind::Cable
                            | ObjectKind::FloorOutlet
                            | ObjectKind::Thermostat
                            | ObjectKind::VideoBar
                            | ObjectKind::FireExtinguisher
                            | ObjectKind::CeilingMicrophoneArray
                            | ObjectKind::TableMicrophoneArray => false,
                            ObjectKind::Rug => {
                                super::objects::floor::rug::entry::Stock::of(o).is_none()
                                    && s.rug_supports.iter().any(|rug| rug.object == o.id)
                            }
                            ObjectKind::Flatware => o
                                .support
                                .is_none_or(|id| s.objects[id].kind != ObjectKind::KitchenCounter),
                            _ => true,
                        }
                    })
                    .cloned()
                    .collect::<Vec<_>>()
            };
            assert!(scene.objects.iter().enumerate().all(|(i, o)| o.id == i));
            let (actual_furniture, original_furniture) = (furniture(&scene), furniture(&empty));
            if actual_furniture.len() != original_furniture.len() {
                let missing = |from: &[IndoorObject], other: &[IndoorObject]| {
                    from.iter()
                        .filter(|o| !other.iter().any(|p| (p.kind, p.seed) == (o.kind, o.seed)))
                        .map(|o| (o.kind, o.seed))
                        .collect::<Vec<_>>()
                };
                panic!(
                    "seed {seed}, {:?}, people {density}: added {:?}, omitted {:?}",
                    scene.layout,
                    missing(&actual_furniture, &original_furniture),
                    missing(&original_furniture, &actual_furniture)
                );
            }
            for (actual, original) in actual_furniture.iter().zip(&original_furniture) {
                let mut actual = actual.clone();
                // Occupancy changes insertion clearance and the screen's user
                // direction, while identities, geometry and other props retain
                // their independent furniture/material random streams.
                if actual.kind == ObjectKind::Chair && actual.interaction_target.is_some() {
                    actual.position = original.position;
                    actual.yaw = original.yaw;
                } else if actual.kind == ObjectKind::ConferenceCamera {
                    // The seated audience determines which display or wall
                    // has a usable sightline. Keep both physical mount checks.
                    assert!(scene.conference_camera_mounted(&actual));
                    assert!(empty.conference_camera_mounted(original));
                    actual.position = original.position;
                    actual.yaw = original.yaw;
                } else if matches!(actual.kind, ObjectKind::Laptop | ObjectKind::Monitor) {
                    actual.yaw = original.yaw;
                } else if actual.kind == ObjectKind::DeskFan
                    && (actual.interaction_target.is_some()
                        || original.interaction_target.is_some())
                {
                    actual.yaw = original.yaw;
                    actual.interaction_target = original.interaction_target;
                }
                // Late installations shift subsequent vector indices. Keep
                // every product in order and compare its support and target.
                actual.id = original.id;
                assert_eq!(
                    &actual, original,
                    "seed {seed}, people {density}: occupancy perturbed unrelated furnishings"
                );
            }
            // These installations use the final room. The camera bar needs a
            // sightline to the seated audience, and the extinguisher needs an
            // accessible operating position. A microphone samples from final
            // seat locations and can switch mounts when a table is occupied.
            // When the same installation fits, its product must stay fixed.
            for kind in [
                ObjectKind::VideoBar,
                ObjectKind::FireExtinguisher,
                ObjectKind::CeilingMicrophoneArray,
                ObjectKind::TableMicrophoneArray,
            ] {
                let product = |s: &IndoorManifest| {
                    s.objects
                        .iter()
                        .find(|o| o.kind == kind)
                        .map(|o| (o.seed, o.size, o.finish_seed))
                };
                if let (Some(actual), Some(original)) = (product(&scene), product(&empty)) {
                    assert_eq!(actual, original, "seed {seed}, people {density}, {kind:?}");
                }
            }
            // A wall controller can also lose its standing position.
            let thermostat = |s: &IndoorManifest| {
                s.objects
                    .iter()
                    .find(|o| o.kind == ObjectKind::Thermostat)
                    .map(|o| (o.seed, o.variant, o.size, o.finish_seed))
            };
            if let (Some(actual), Some(expected)) = (thermostat(&scene), thermostat(&empty)) {
                assert_eq!(actual, expected, "seed {seed}, people {density}");
            }
            for (i, human) in scene.humans.iter().enumerate() {
                assert_eq!(human.id, scene.objects.len() + i);
            }
            validate_layout(&scene).unwrap();
            counts[index] += scene.humans.len();
            for human in &scene.humans {
                assert_eq!(human.joints.len(), HUMAN_BONE_NAMES.len());
                if !poses.contains(&human.pose) {
                    poses.push(human.pose);
                }
                outfits.insert(format!("{:?}", human.outfit));
                skin.insert(human.skin_tone);
                hair.insert(human.hairstyle);
                neighbor_count += usize::from(human.neighbor);
                if density == 1. {
                    // Audit the worn materials after room placement, including
                    // wardrobe changes for equipment users. A solid dye alone
                    // cannot tell a knit from a plain woven garment.
                    let mut mapped = 0;
                    for (i, part) in [HumanSurface::Top, HumanSurface::Trousers]
                        .into_iter()
                        .enumerate()
                    {
                        let knit = human.uses_knit(part);
                        let dyed = !human.solid_cloth(part);
                        assert_eq!(cloth_finish(human, part).is_some(), !knit && dyed);
                        let slot = 2 * usize::from(knit) + usize::from(dyed);
                        fabric[i][slot] += 1;
                        mapped |= usize::from(dyed) << i;
                    }
                    paired[mapped] += 1;
                    let garment = &human.appearance.as_ref().unwrap().garment;
                    bands += usize::from(garment.legwear.is_some_and(|w| w.waistband_m.is_some()));
                }
                let saddle = matches!(
                    human.exercise_support(),
                    Some(super::humans::exercise::ExerciseSupport::Cycle { .. })
                );
                assert_eq!(human.pose.seated(), human.chair.is_some() || saddle);
                assert!(!(human.chair.is_some() && saddle));
                let (lo, hi) = build_human(human).bounds();
                assert!(
                    lo.cmpge(human.bounds_min - Vec3::splat(0.001)).all()
                        && hi.cmple(human.bounds_max + Vec3::splat(0.001)).all(),
                    "human actual geometry exceeds collision envelope seed={seed} pose={:?} actual={lo:?} {hi:?} planned={:?} {:?}",
                    human.pose,
                    human.bounds_min,
                    human.bounds_max
                );
                let support = human.foot_support_height();
                assert!(
                    (-0.001..=0.02).contains(&(lo.y - support)),
                    "seed {seed}: shoes at {}, floor or stool rail at {support}",
                    lo.y
                );
            }
        }
    }
    assert!(
        counts[1] > 128 && counts[2] > counts[1],
        "human population collapsed: {counts:?}"
    );
    check_everyday_poses(&poses);
    assert_eq!(outfits.len(), 6);
    assert_eq!(skin.len(), 8);
    assert_eq!(hair.len(), super::humans::hair::HairStyle::ALL.len());
    assert!(neighbor_count > 50, "neighbor chair occupancy disappeared");
    eprintln!("Full occupancy, solid and mapped weave / solid and mapped knit by layer {fabric:?}, albedo maps on neither / top / trousers / both {paired:?}, waistbands {bands}");
    assert!(fabric.into_iter().flatten().all(|n| n > 0));
    assert!(paired.iter().all(|&n| n > 10) && bands > 10);
    eprintln!(
        "128-seed human counts at densities 0/.25/1: {counts:?}; neighbor instances={neighbor_count}"
    );
    let a = IndoorManifest::generate_with_humans(78, IndoorLayout::Mixed, 0.65, 2, 1.0).unwrap();
    let b = IndoorManifest::generate_with_humans(78, IndoorLayout::Mixed, 0.65, 8, 1.0).unwrap();
    assert_eq!(a.humans, b.humans);
    assert_eq!(a.cameras.len(), 2);
    assert_eq!(b.cameras.len(), 8);
    validate_layout(&a).unwrap();
    validate_layout(&b).unwrap();
    assert_eq!(
        a,
        IndoorManifest::generate_with_humans(78, IndoorLayout::Mixed, 0.65, 2, 1.0).unwrap()
    );
    assert!(
        IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.5, 2, f32::NAN).is_err()
    );
}

/// Floor, foot rail and exercise stations have different contact heights.
/// Compare the lowest dressed vertex with the intended support in actor space.
fn check_foot_contact(seed: u64, human: &super::humans::IndoorHuman, lo: Vec3) {
    let expected = human.foot_support_height();
    assert!(
        (lo.y - expected).abs() <= 0.003,
        "foot support seed={seed} id={} pose={:?} expected={expected} min={lo:?}",
        human.id,
        human.pose
    );
}

#[test]
fn elevated_shoes_touch_their_support_in_a_furnished_room() {
    let seed = 1;
    let room = IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0., 4, 1.).unwrap();
    let mut elevated = 0;
    for human in &room.humans {
        let height = human.foot_support_height();
        if height > 0.02 {
            let (lo, _) = super::humans::build_human(human).bounds();
            check_foot_contact(seed, human, lo);
            assert!(
                human.exercise_support().is_some()
                    || human
                        .pose_program
                        .as_ref()
                        .is_some_and(|p| p.stool_support.is_some())
            );
            println!(
                "SUPPORT {seed} {:?} id={} pose={:?} expected={height:.5} observed={:.5}",
                room.layout, human.id, human.pose, lo.y
            );
            elevated += 1;
        }
    }
    assert!(elevated > 0);
}

#[test]
#[ignore = "bounded 4096-scene full-occupancy geometry qualification"]
fn broad_full_human_occupancy_preserves_geometry_and_layout() {
    use super::humans::{build_human, HumanOutfit};
    use std::collections::{BTreeMap, BTreeSet};
    let mut failures = Vec::new();
    let mut poses = Vec::new();
    let mut outfits = BTreeSet::new();
    let mut skin = BTreeSet::new();
    let mut hair = BTreeSet::new();
    let mut total_vertices = 0_usize;
    let mut total_triangles = 0_usize;
    for density in [0.0, 0.35, 0.65, 1.0] {
        let mut layouts = BTreeMap::<String, usize>::new();
        let mut people = 0;
        let mut neighbors = 0;
        let mut min_people = usize::MAX;
        let mut max_people = 0;
        for seed in 0..1024 {
            if seed % 128 == 0 {
                println!(
                    "furniture density {density} through {seed} rooms, {people} dressed people"
                );
            }
            let scene = match IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::Mixed,
                density,
                4,
                1.0,
            ) {
                Ok(scene) => scene,
                Err(error) => {
                    eprintln!("failed generation seed={seed} density={density}: {error}");
                    failures.push((seed, density, error.to_string()));
                    continue;
                }
            };
            if let Err(error) = validate_layout(&scene) {
                eprintln!("invalid layout seed={seed} density={density}: {error}");
                failures.push((seed, density, error));
            }
            *layouts.entry(format!("{:?}", scene.layout)).or_default() += 1;
            people += scene.humans.len();
            min_people = min_people.min(scene.humans.len());
            max_people = max_people.max(scene.humans.len());
            for human in &scene.humans {
                if !poses.contains(&human.pose) {
                    poses.push(human.pose);
                }
                outfits.insert(format!("{:?}", human.outfit));
                skin.insert(human.skin_tone);
                hair.insert(human.hairstyle);
                neighbors += usize::from(human.neighbor);
                let assembly = build_human(human);
                let (lo, hi) = assembly.bounds();
                assert!(
                    lo.cmpge(human.bounds_min - Vec3::splat(0.001)).all()
                        && hi.cmple(human.bounds_max + Vec3::splat(0.001)).all(),
                    "human geometry outside placement envelope seed={seed} density={density} id={} pose={:?} actual={lo:?}..{hi:?} bounds={:?}..{:?}",
                    human.id, human.pose, human.bounds_min,human.bounds_max
                );
                check_foot_contact(seed, human, lo);
                for geometry in assembly.parts.values() {
                    assert_eq!(geometry.positions.len(), geometry.normals.len());
                    assert_eq!(geometry.positions.len(), geometry.uvs.len());
                    assert_eq!(geometry.indices.len() % 3, 0);
                    assert!(geometry
                        .indices
                        .iter()
                        .all(|i| (*i as usize) < geometry.positions.len()));
                    assert!(geometry
                        .positions
                        .iter()
                        .all(|p| Vec3::from_array(*p).is_finite()));
                    assert!(geometry.normals.iter().all(|n| {
                        let n = Vec3::from_array(*n);
                        n.is_finite() && (n.length_squared() - 1.0).abs() < 0.001
                    }));
                    total_vertices += geometry.positions.len();
                    total_triangles += geometry.indices.len() / 3;
                }
            }
        }
        assert_eq!(layouts.len(), IndoorLayout::PROFILES.len());
        assert!(
            people > 4096 && neighbors > 128,
            "full occupancy collapsed: people={people} neighboring={neighbors}"
        );
        println!(
            "full human density=1 furniture_density={density}: scenes=1024 cameras=4096 people={people} neighbor_people={neighbors} per_scene_min={min_people} per_scene_max={max_people} layouts={layouts:?}"
        );
    }
    assert!(
        failures.is_empty(),
        "invalid occupied layouts: {failures:?}"
    );
    check_everyday_poses(&poses);
    assert_eq!(
        outfits,
        [
            HumanOutfit::Shirt,
            HumanOutfit::Knitwear,
            HumanOutfit::Blazer,
            HumanOutfit::Tee,
            HumanOutfit::Polo,
            HumanOutfit::Cardigan,
        ]
        .map(|outfit| format!("{outfit:?}"))
        .into_iter()
        .collect::<BTreeSet<_>>()
    );
    assert_eq!(skin, (0..8_u8).collect::<BTreeSet<_>>());
    assert_eq!(
        hair,
        (0..super::humans::hair::HairStyle::ALL.len() as u8).collect::<BTreeSet<_>>()
    );
    println!(
        "full occupancy geometry: vertices={total_vertices} triangles={total_triangles}; poses={poses:?}, outfits={outfits:?}, skin_tones={skin:?}, hairstyles={hair:?}"
    );
}

#[test]
fn furniture_programs_have_bounded_geometry_and_varied_parameters() {
    use std::collections::BTreeSet;
    let mut plans = BTreeSet::new();
    let mut designs = BTreeSet::new();
    let mut chairs = BTreeSet::new();
    let mut laptops = BTreeSet::new();
    let mut angles = Vec::new();
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.8, 2, 0.0).unwrap();
        validate_layout(&scene).unwrap();
        let program = scene.program.as_ref().unwrap();
        plans.insert(program.partitions.len());
        designs.insert((
            (program.fixture_size.x * 10.0) as u32,
            (program.fixture_size.y * 10.0) as u32,
        ));
        for o in scene
            .objects
            .iter()
            .filter(|o| matches!(o.kind, ObjectKind::Chair | ObjectKind::Laptop))
        {
            if o.kind == ObjectKind::Chair {
                chairs.insert(o.variant);
            } else {
                laptops.insert(o.variant);
                angles.push(super::objects::computers::lid_angle(o));
            }
            let (lo, hi) = super::objects::build_object(o).bounds();
            assert!(
                lo.x >= -o.size.x * 0.5 - 0.005 && hi.x <= o.size.x * 0.5 + 0.005,
                "width envelope seed={seed} kind={:?} variant={} {lo:?} {hi:?}",
                o.kind,
                o.variant
            );
            assert!(
                lo.z >= -o.size.z * 0.5 - 0.005 && hi.z <= o.size.z * 0.5 + 0.005,
                "depth envelope seed={seed} kind={:?} variant={} {lo:?} {hi:?}",
                o.kind,
                o.variant
            );
            assert!(lo.y >= -0.001 && hi.y <= o.size.y + 0.025);
        }
    }
    assert!(plans.len() >= 4);
    assert!(designs.len() >= 24);
    assert_eq!(
        chairs,
        (0..super::objects::chairs::FAMILIES)
            // Writing tablet, folding audience and ensemble seats.
            .chain([10, 11, super::objects::chairs::ENSEMBLE_CHAIR])
            .collect()
    );
    assert_eq!(laptops.len(), 4);
    assert!(angles.iter().copied().fold(f32::INFINITY, f32::min) < 1.6);
    assert!(angles.iter().copied().fold(f32::NEG_INFINITY, f32::max) > 2.15);
}

#[test]
fn dressed_staged_humans_have_finite_geometry_and_material_parts() {
    for seed in [0, 1, 13, 34] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.35, 0, 0.7).unwrap();
        crate::human_motion::planning::prepare_scene(
            &mut scene,
            &crate::human_motion::HumanMotionConfig {
                fraction: 1.0,
                locomotion_fraction: 1.0,
                max_actors: 16,
                ..default()
            },
        )
        .unwrap();
        for h in &scene.humans {
            let assembly = super::humans::build_human(h);
            for (surface, g) in assembly.parts {
                for (index, (p, n)) in g.positions.iter().zip(&g.normals).enumerate() {
                    assert!(
                        Vec3::from_array(*p).is_finite()
                            && Vec3::from_array(*n).is_finite()
                            && Vec3::from_array(*n).length_squared() > 0.99,
                        "seed={seed}, human={}, surface={surface:?}, vertex={index}, p={p:?}, n={n:?}",
                        h.id
                    );
                }
            }
        }
    }
}

#[cfg(feature = "viewer")]
#[test]
fn editor_intrinsics_survive_room_regeneration() {
    use super::position_editor;
    use crate::camera::{EditorCameraMarker, ProcessedEditorCameraMarker};
    use crate::{app::BevyZeroverseConfig, scene::ZeroverseSceneType};
    use bevy::ecs::system::RunSystemOnce;
    let mut app = App::new();
    app.insert_resource(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..default()
    });
    let camera = app
        .world_mut()
        .spawn((
            EditorCameraMarker::default(),
            ProcessedEditorCameraMarker,
            bevy::camera_controller::pan_orbit_camera::prelude::PanOrbitCamera::default(),
            Transform::IDENTITY,
            Projection::Perspective(PerspectiveProjection {
                fov: 0.92,
                near: 0.13,
                far: 131.0,
                aspect_ratio: 1.71,
                ..default()
            }),
        ))
        .id();
    for seed in [0, 13, 42] {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.4, 1, 0.0).unwrap();
        app.insert_resource(scene);
        app.world_mut().run_system_once(position_editor).unwrap();
        let Projection::Perspective(p) = app.world().get::<Projection>(camera).unwrap() else {
            panic!()
        };
        assert_eq!(
            (p.fov, p.near, p.far, p.aspect_ratio),
            (0.92, 0.13, 131.0, 1.71)
        );
        assert_ne!(
            app.world().get::<Transform>(camera).unwrap().translation,
            Vec3::ZERO
        );
    }
}

#[test]
fn backless_stools_survive_placement_and_have_no_back_geometry() {
    let mut seats = 0;
    let mut stools = 0;
    let mut rooms = 0;
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.0).unwrap();
        let mut found = false;
        for chair in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && !o.neighbor)
        {
            seats += 1;
            if super::objects::chairs::is_backless(chair) {
                stools += 1;
                found = true;
                let (_, hi) = super::objects::build_object(chair).bounds();
                let seat = super::objects::chairs::stool::parameters(chair).seat_height_m;
                assert!(
                    (seat - 0.001..=seat + 0.008).contains(&hi.y),
                    "seat at {seat}, top {hi:?}"
                );
            }
        }
        rooms += usize::from(found);
    }
    println!("128 primary rooms: {stools}/{seats} backless seats in {rooms} rooms");
    assert!(stools as f32 / seats as f32 > 0.10);
    assert!(rooms > 40);
}
#[test]
fn indexed_capture_reset_repeats_the_requested_seed() {
    let mut world = bevy::prelude::World::new();
    world.insert_resource(crate::app::BevyZeroverseConfig::default());
    world.insert_resource(super::IndoorSequence {
        configured_seed: Some(41),
        base_seed: Some(41),
        index: 7,
    });
    for _ in 0..2 {
        super::reset_indoor_sequence(&mut world, 41);
        assert_eq!(
            world
                .resource::<crate::app::BevyZeroverseConfig>()
                .indoor_seed,
            Some(41)
        );
        let sequence = world.resource::<super::IndoorSequence>();
        assert_eq!(sequence.index, 0);
        assert_eq!(sequence.base_seed, None);
        assert_eq!(sequence.configured_seed, None);
        world.resource_mut::<super::IndoorSequence>().index = 1;
    }
}

#[cfg(feature = "viewer")]
#[test]
fn editor_prefers_room_cameras_and_preserves_ceiling_orientation() {
    use crate::camera::{EditorCameraMarker, ProcessedEditorCameraMarker};
    use bevy::ecs::system::RunSystemOnce;
    let mut scene =
        IndoorManifest::generate_with_humans(6, IndoorLayout::Mixed, 0.4, 1, 0.).unwrap();
    let room = scene.cameras[0].clone();
    let mut mounted = room.clone();
    let rotation = Transform::IDENTITY
        .looking_to(Vec3::NEG_Y, Vec3::Z)
        .rotation
        * Quat::from_rotation_z(0.8);
    mounted.ceiling_mount = Some(super::cameras::ceiling::CeilingCameraMount {
        surface: Vec3::new(0., 3., 0.),
        inward_normal: Vec3::NEG_Y,
        rotation,
        standoff_m: 0.2,
        body_radius_m: 0.055,
    });
    mounted.start = Vec3::new(0., 2.8, 0.);
    mounted.end = mounted.start;
    mounted.target = mounted.start + Vec3::NEG_Y * 2.;
    mounted.motion = None;
    let mut app = App::new();
    app.insert_resource(crate::app::BevyZeroverseConfig {
        scene_type: crate::scene::ZeroverseSceneType::ProceduralIndoor,
        ..default()
    });
    let editor = app
        .world_mut()
        .spawn((
            EditorCameraMarker::default(),
            ProcessedEditorCameraMarker,
            bevy::camera_controller::pan_orbit_camera::prelude::PanOrbitCamera::default(),
            Transform::IDENTITY,
        ))
        .id();
    scene.world_yaw = 0.6;
    let augmentation = Quat::from_rotation_y(scene.world_yaw);
    scene.cameras = vec![mounted.clone(), room.clone()];
    app.insert_resource(scene.clone());
    app.world_mut()
        .run_system_once(super::position_editor)
        .unwrap();
    assert!(
        app.world()
            .get::<Transform>(editor)
            .unwrap()
            .translation
            .distance(augmentation * room.start)
            < 1e-6
    );
    scene.cameras = vec![mounted.clone()];
    scene.seed += 1;
    app.insert_resource(scene);
    app.world_mut()
        .run_system_once(super::position_editor)
        .unwrap();
    let pose = app.world().get::<Transform>(editor).unwrap();
    assert!(pose.rotation.is_finite());
    assert!(pose.rotation.abs_diff_eq(augmentation * rotation, 1e-6));
    assert!(pose.translation.distance(augmentation * mounted.start) < 1e-6);
}
