//! Material selection, asset ownership and native/cooperative installation.
use super::*;
use crate::scene::procedural_indoor::photometry::source_color;

pub struct IndoorMaterials {
    pub(super) glazing: std::collections::BTreeMap<u64, Handle<StandardMaterial>>,
    pub reflections: Vec<reflections::ReflectionVolume>,
    pub(crate) gpu_bakes: gpu::Requests,
    pub(super) gpu_environment: bool,
    pub(super) handles: Vec<Handle<StandardMaterial>>,
    pub cloth: Handle<StandardMaterial>,
    pub skin: Handle<StandardMaterial>,
    pub(crate) portraits: Box<human::PortraitMaps>,
    pub hair: Handle<StandardMaterial>,
    pub coiled_hair: Handle<StandardMaterial>,
    pub(crate) curl_groups: Handle<StandardMaterial>,
    pub knit: Handle<StandardMaterial>,
    pub(super) light_variants: Vec<Handle<StandardMaterial>>,
    pub(super) object_emitters:
        std::collections::BTreeMap<(usize, usize), Handle<StandardMaterial>>,
    pub(super) sky: Handle<StandardMaterial>,
    exterior_light: Option<bevy::mesh::MeshTag>,
    installed_floor: Option<flooring::patina::InstalledFloor>,
    pub(crate) sky_field: super::super::sky::SkyField,
    pub(crate) variants: std::collections::BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
    pub environment: EnvironmentMapLight,
}

/// Texture parents and finish slots referenced by a prepared scene. Keep all
/// base material handles addressable; only synthesis of unused images is skipped.
pub(crate) struct MaterialSelection {
    pub surfaces: std::collections::BTreeSet<Surface>,
    pub finishes: std::collections::BTreeSet<(Surface, usize)>,
    /// Parts which resolve to the base slot, plus templates cloned by people.
    pub direct_surfaces: std::collections::BTreeSet<Surface>,
}

impl MaterialSelection {
    pub(in super::super) fn select_part(&mut self, surface: Surface, label: &str) {
        self.surfaces.insert(surface);
        if let Some(slot) = finish_slot(surface, label).filter(|&s| registered_finish(surface, s)) {
            self.select_finish(surface, slot);
        } else {
            self.direct_surfaces.insert(surface);
        }
        if surface == Surface::Floor && label == "floor" {
            self.finishes.insert(flooring::patina::FINISH);
        }
    }

    pub(in super::super) fn select_finish(&mut self, surface: Surface, slot: usize) {
        self.finishes.insert((surface, slot));
        if let Some(stock) = garment_stock::parent(surface, slot)
            .or_else(|| sport::stock_parent(surface, slot))
            .or_else(|| mat_stock::ink::parent(surface, slot))
            .or_else(|| polymer::parent(surface, slot))
        {
            self.finishes.insert((surface, stock));
        }
    }

    pub(super) fn omits_parent_maps(&self, scene: &IndoorManifest, surface: Surface) -> bool {
        // Only a stock map set (or the custom artwork atlas) would have
        // applied a unit roughness multiplier. Scalar parents such as glass,
        // ink and drinks retain their own optical properties even when all
        // visible parts have independent finishes.
        if (!surface.has_procedural_maps() && surface != Surface::Art)
            || scene.program.is_none()
            || !self.surfaces.contains(&surface)
            || self.direct_surfaces.contains(&surface)
        {
            return false;
        }
        let mut replacements = false;
        for &(s, slot) in &self.finishes {
            if s != surface {
                continue;
            }
            // The entry for the shared undyed stock determines its required maps.
            if garment_stock::parent(surface, slot).is_some()
                || sport::stock_parent(surface, slot).is_some()
                || polymer::parent(surface, slot).is_some()
            {
                continue;
            }
            // Each picture supplies its own full colour, normal and ORM
            // maps, including slot zero. Unresolved slots still fall back.
            if surface == Surface::Art && slot < variants::CONTENT_COUNT {
                replacements = true;
                continue;
            }
            // These stock programs supply their own complete optical response.
            if (scene.generator_version >= paper::packing::VERSION
                && (surface, slot) == (Surface::Plastic, paper::packing::FILM))
                || (scene.generator_version >= exterior::ground::VERSION
                    && exterior::ground::supports(surface, slot))
                || (scene.generator_version
                    >= super::super::architecture::outdoors::ELEVATION_VERSION
                    && exterior::independent_finish(surface, slot))
                || sport::supports(surface, slot)
                || art::studies::supports(surface, slot)
                || canvas_stock::supports(surface, slot)
                || cutting_mat::supports(surface, slot)
                || entry_mat::supports(surface, slot)
                || mat_stock::supports(surface, slot)
                || strength::supports(surface, slot)
                || roast::supports(surface, slot)
                || baking::supports(surface, slot)
                || glass::carboy::supports(surface, slot)
                || glass::mirror::supports(surface, slot)
                || coated_stock::supports(surface, slot)
                || drum_stock::supports(surface, slot)
                || acoustic_tile::supports(surface, slot)
                || speaker::supports(surface, slot)
                || (scene.generator_version >= broth::INTRODUCED
                    && matches!(
                        (surface, slot),
                        (Surface::Ceramic, broth::SLOT) | (Surface::Paper, broth::HERB_SLOT)
                    ))
                || coffee_beans::supports(surface, slot)
                || cork::supports(surface, slot)
                || potting::supports(surface, slot)
                || sprinkler::supports(surface, slot)
                || structural_steel::supports(surface, slot)
                || appliance_panel::supports(surface, slot)
                || point_of_sale::supports(surface, slot)
                || paper::floor_guide::supports(surface, slot)
                || paper::extinguisher::supports(surface, slot)
                || paper::menus::supports(surface, slot)
                || paper::room_signs::supports(surface, slot)
                || paper::notices::supports(surface, slot)
                || clock_face::supports(surface, slot)
                || projection_cloth::supports(surface, slot)
                || table_linen::supports(surface, slot)
                || tissue_stock::supports(surface, slot)
                || masonry::supports(surface, slot)
                || cup_board::supports(surface, slot)
                || flask::supports(surface, slot)
                || package_print::supports(surface, slot)
                || bin_film::supports(surface, slot)
                || input_housing::supports(surface, slot)
                || keycaps::supports(surface, slot)
                || cooktop::supports(surface, slot)
                || worktop_finish::supports(surface, slot)
            {
                replacements = true;
                continue;
            }
            // Unresolved slots fall back to the base material. Structure zero
            // also inherits its maps; only nonzero groups replace all four.
            if !variants::supports(surface)
                || slot >= variants::COUNT
                || slot % variants::structure_count(surface) == 0
            {
                return false;
            }
            replacements = true;
        }
        replacements
    }

    pub(super) fn needs_maps(&self, scene: &IndoorManifest, surface: Surface) -> bool {
        self.surfaces.contains(&surface) && !self.omits_parent_maps(scene, surface)
    }
}

impl IndoorMaterials {
    /// Both direct and staged meshes must use the same optical coordinates.
    /// The sky is also exterior geometry, but samples a directional map.
    pub(in super::super) fn shading_tag(
        &self,
        sky: bool,
        exterior: bool,
        material: &Handle<StandardMaterial>,
    ) -> Option<bevy::mesh::MeshTag> {
        if sky {
            Some(super::super::architecture::background::SKY_TAG)
        } else if exterior {
            self.exterior_light.clone()
        } else {
            self.installed_floor
                .as_ref()
                .filter(|floor| floor.material == *material)
                .map(|floor| floor.tag.clone())
        }
    }

    pub(crate) fn ceiling_emitter(&self, index: usize) -> Option<&Handle<StandardMaterial>> {
        self.light_variants.get(index)
    }
    pub(crate) fn object_emitter(&self, id: usize) -> Option<&Handle<StandardMaterial>> {
        self.object_emitters.get(&(id, 0))
    }

    /// Build just the material programs referenced by `(surface, part label)`.
    /// Useful for object/material studies. Whole-scene generation already uses
    /// the equivalent selection from its prepared geometry, including people.
    /// Handles for unused base surfaces remain addressable but have no maps.
    pub fn build_for_parts<'a>(
        scene: &IndoorManifest,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
        parts: impl IntoIterator<Item = (Surface, &'a str)>,
    ) -> Self {
        let mut selection = MaterialSelection {
            surfaces: Default::default(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        for (surface, label) in parts {
            selection.select_part(surface, label);
        }
        let mut result = Self::build_with_selection(
            scene,
            super::super::IndoorQuality::Auto,
            images,
            materials,
            Some(&selection),
            false,
        );
        // Internal staged preparation supplies its transport/environment later.
        // This public standalone helper must return usable cubemaps, like build;
        // the default image handles resolve to D2 textures and cannot be bound
        // as an EnvironmentMapLight on a camera.
        let transport =
            super::super::gi::BakeScene::from_manifest(scene, &result, materials, images);
        result.build_environment(scene, &ProbeTrace::new(scene, &transport), images);
        result
    }

    pub fn get(&self, surface: Surface) -> Handle<StandardMaterial> {
        self.handles[surface as usize].clone()
    }

    pub fn for_part(&self, surface: Surface, label: &str) -> Handle<StandardMaterial> {
        // Only this chart is in the main installation's metric UV frame.
        // Refit bays, risers and upper decks can all use the same stock.
        if surface == Surface::Floor && label == "floor" {
            if let Some(floor) = &self.installed_floor {
                return floor.material.clone();
            }
        }
        if let Some(handle) = label
            .rsplit_once("#glazing")
            .and_then(|(_, key)| key.split('#').next()?.parse::<u64>().ok())
            .and_then(|key| self.glazing.get(&key))
        {
            return handle.clone();
        }
        if label == "sky#exterior" {
            return self.sky.clone();
        }
        if let Some(material) =
            finish_slot(surface, label).and_then(|i| self.variants.get(&(surface, i)))
        {
            return material.clone();
        }
        if surface == Surface::Light {
            if let Some(material) =
                emitters::source_key(label).and_then(|id| self.object_emitters.get(&id))
            {
                return material.clone();
            }
            if let Some(material) = label
                .strip_prefix("lamp#")
                .and_then(|s| s.parse::<usize>().ok())
                .and_then(|i| self.light_variants.get(i))
            {
                return material.clone();
            }
        }
        self.get(surface)
    }

    pub fn build(
        scene: &IndoorManifest,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
    ) -> Self {
        Self::build_with_quality(scene, super::super::IndoorQuality::Auto, images, materials)
    }

    pub fn build_with_quality(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
    ) -> Self {
        Self::build_with_selection(scene, quality, images, materials, None, false)
    }

    pub(super) fn build_with_selection(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
        selection: Option<&MaterialSelection>,
        gpu: bool,
    ) -> Self {
        Self::build_fitted(scene, quality, images, materials, selection, None, gpu)
    }

    fn build_fitted(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
        selection: Option<&MaterialSelection>,
        groom_lines: Option<&super::super::humans::grooming::GroomLines>,
        gpu: bool,
    ) -> Self {
        let definitions = definitions(scene);
        // Generate immutable maps on a bounded pool; asset insertion remains ordered.
        // Wasm uses the identical serial function and produces the same pixels.
        let prepare = |definition: &Definition| {
            selection
                .is_none_or(|s| s.needs_maps(scene, definition.0))
                .then(|| prepare_map(scene, definition, gpu))
                .flatten()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let prepared = {
            super::super::preparation::workers::pool().scope(|scope| {
                for definition in &definitions {
                    let prepare = &prepare;
                    scope.spawn(async move { prepare(definition) });
                }
            })
        };
        #[cfg(target_arch = "wasm32")]
        let prepared: Vec<_> = definitions.iter().map(prepare).collect();
        // This compatibility API remains synchronous on every target. Only
        // the staged async browser path below opts into event-loop yields.
        bevy::tasks::block_on(Self::insert_prepared(
            scene,
            quality,
            images,
            materials,
            definitions,
            prepared,
            selection,
            groom_lines,
            gpu,
            gpu::MapSchedule::Inline,
        ))
        .expect("inline material construction does not dispatch worker jobs")
    }

    pub async fn build_async(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
    ) -> Self {
        Self::build_async_with_selection(scene, quality, images, materials, None, None, false)
            .await
            .expect("standalone material construction does not dispatch worker jobs")
    }

    pub(crate) async fn build_async_with_selection(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
        selection: Option<&MaterialSelection>,
        groom_lines: Option<&super::super::humans::grooming::GroomLines>,
        gpu: bool,
    ) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::build_fitted(
                scene,
                quality,
                images,
                materials,
                selection,
                groom_lines,
                gpu,
            ))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let schedule = if selection.is_some() {
                gpu::MapSchedule::Worker
            } else {
                gpu::MapSchedule::Cooperative
            };
            let definitions = definitions(scene);
            let mut maps = Vec::with_capacity(definitions.len());
            for definition in &definitions {
                super::super::preparation::cooperate().await;
                let (surface, _, roughness, _, _) = *definition;
                let map = if !surface.has_procedural_maps()
                    || selection.is_some_and(|s| !s.needs_maps(scene, surface))
                {
                    None
                } else if schedule == gpu::MapSchedule::Cooperative {
                    prepare_map(scene, definition, gpu)
                } else if let Some(p) = &scene.program {
                    Some(
                        gpu::Maps::scheduled(
                            &p.materials[surface as usize],
                            scene.floor_style,
                            gpu,
                            schedule,
                        )
                        .await?,
                    )
                } else {
                    Some(gpu::Maps::Cpu(Box::new(
                        super::browser_maps::prepare(
                            surface,
                            scene.floor_style,
                            scene.material_seed(),
                            roughness,
                            None,
                        )
                        .await?,
                    )))
                };
                maps.push(map);
            }
            Self::insert_prepared(
                scene,
                quality,
                images,
                materials,
                definitions,
                maps,
                selection,
                groom_lines,
                gpu,
                schedule,
            )
            .await
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn insert_prepared(
        scene: &IndoorManifest,
        quality: super::super::IndoorQuality,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        materials: &mut impl super::super::preparation::AssetStore<StandardMaterial>,
        definitions: [Definition; 36],
        prepared: Vec<Option<gpu::Maps>>,
        selection: Option<&MaterialSelection>,
        groom_lines: Option<&super::super::humans::grooming::GroomLines>,
        gpu: bool,
        schedule: gpu::MapSchedule,
    ) -> Result<Self, String> {
        let cooperative = schedule != gpu::MapSchedule::Inline;
        let fixture_positions = super::super::architecture::fixture_positions(scene);
        let mut handles = Vec::new();
        let mut installed_floor = None;
        let mut gpu_bakes = gpu::Requests::default();
        for ((surface, rgb, roughness, metallic, period), maps) in
            definitions.into_iter().zip(prepared)
        {
            let mut mat = StandardMaterial {
                base_color: Color::srgb(rgb[0], rgb[1], rgb[2]),
                perceptual_roughness: roughness,
                metallic,
                reflectance: 0.5,
                uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(1.0 / period)),
                ..default()
            };
            if let Some(program) = &scene.program {
                if program.materials[surface as usize].absolute_color(scene.floor_style) {
                    mat.base_color = Color::WHITE;
                }
                mat.uv_transform = bevy::math::Affine2::from_scale(
                    program.materials[surface as usize].period_uv().recip(),
                );
                program.materials[surface as usize].apply_pbr(&mut mat);
                if surface == Surface::Floor && scene.floor_style == 0 {
                    if let Some(w) = &program.materials[surface as usize].wood {
                        w.apply(&mut mat);
                    }
                }
            }
            if let Some(maps) = maps {
                let [color, normal, data] = maps.insert(images, &mut gpu_bakes);
                mat.base_color_texture = Some(color);
                mat.normal_map_texture = Some(normal);
                if scene.program.is_some()
                    || matches!(
                        surface,
                        Surface::Fabric | Surface::FabricAlt | Surface::Leather
                    )
                    || surface == Surface::Floor && scene.floor_style == 1
                {
                    mat.occlusion_texture = Some(data.clone());
                }
                mat.metallic_roughness_texture = Some(data);
                mat.perceptual_roughness = 1.0;
            } else if selection.is_some_and(|s| s.omits_parent_maps(scene, surface)) {
                // Nonzero structure variants replace every texture, but clone
                // the parent's PBR scalars. Retain the map insertion's scalar
                // effect without synthesizing images which no part samples.
                mat.perceptual_roughness = 1.0;
            }
            if matches!(
                surface,
                Surface::Fabric
                    | Surface::FabricAlt
                    | Surface::Leaf
                    | Surface::LeafLight
                    | Surface::LeafVariegated
            ) {
                mat.cull_mode = None;
                mat.double_sided = true;
            }
            match surface {
                Surface::Glass | Surface::GlassInterior => {
                    glass::GlassRecipe::sample(scene.material_seed(), surface)
                        .apply(&mut mat, quality);
                }
                Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated => {
                    if scene.program.is_none() {
                        mat.diffuse_transmission = 0.06;
                    }
                    // The blade atlas remains 0..1 despite its metric derivative reference.
                    mat.uv_transform = bevy::math::Affine2::IDENTITY;
                }
                Surface::Screen if selection.is_none_or(|s| s.surfaces.contains(&surface)) => {
                    screens::apply(scene.material_seed(), false, &mut mat, images);
                }
                Surface::Whiteboard if selection.is_none_or(|s| s.surfaces.contains(&surface)) => {
                    boards::apply(scene.material_seed(), &mut mat, images);
                }
                Surface::Art if selection.is_none_or(|s| s.needs_maps(scene, surface)) => {
                    art::apply(
                        scene.material_seed(),
                        scene.generator_version,
                        &mut mat,
                        images,
                    );
                }
                Surface::Television if selection.is_none_or(|s| s.surfaces.contains(&surface)) => {
                    screens::apply_tv(scene.material_seed(), &mut mat, images);
                }
                Surface::PhoneScreen if selection.is_none_or(|s| s.surfaces.contains(&surface)) => {
                    screens::apply(scene.material_seed(), true, &mut mat, images);
                }
                // Each selected print variant supplies its own complete color chart.
                // Its cloned PBR template still retains the stock normal and roughness maps.
                Surface::PrintedPaper
                    if selection.is_none_or(|s| s.direct_surfaces.contains(&surface)) =>
                {
                    paper::apply(scene.material_seed(), &mut mat, images);
                }
                Surface::ContainerGlass | Surface::Liquid => {
                    mat.base_color = Color::srgb(0.94, 0.985, 0.99);
                    mat.ior = if surface == Surface::Liquid {
                        1.333
                    } else {
                        1.47
                    };
                    mat.perceptual_roughness = 0.06;
                    mat.thickness = if surface == Surface::Liquid {
                        0.025
                    } else {
                        0.0012
                    };
                    mat.attenuation_distance = 1.0;
                    mat.attenuation_color = Color::srgb(0.91, 0.98, 0.985);
                    if quality.specular_transmission() {
                        mat.specular_transmission = 0.94;
                    } else {
                        mat.alpha_mode = AlphaMode::Blend;
                        mat.base_color = mat.base_color.with_alpha(0.18);
                    }
                }
                Surface::Chrome => {
                    // Micron scratches belong in the scattering distribution.
                    // RGBA8 cannot resolve their tiny slopes: its two nearest
                    // codes instead introduce artificial orange-peel facets.
                    mat.normal_map_texture = None;
                    // Rougher finishes are brushed; polished chrome is nearly isotropic.
                    mat.anisotropy_strength = ((roughness - 0.08) * 3.0).clamp(0.0, 0.48);
                }
                Surface::Wood | Surface::WoodEdge | Surface::Ceramic => {
                    if scene.program.is_none() {
                        mat.clearcoat = if roughness < 0.46 { 0.32 } else { 0.08 };
                        mat.clearcoat_perceptual_roughness = (roughness * 0.55).max(0.09);
                    }
                }
                Surface::Leather => {
                    if scene.program.is_none() {
                        mat.clearcoat = 0.10;
                        mat.clearcoat_perceptual_roughness = 0.32;
                    }
                }
                Surface::Light => {
                    let c = scene.illuminant_model().untinted_srgb(scene.light_kelvin);
                    let c = source_color(scene, c).to_linear();
                    let luminance =
                        super::super::architecture::fixture_lumens(scene, &fixture_positions)
                            / (std::f32::consts::PI
                                * super::super::architecture::fixtures::emitting_area(scene));
                    mat.emissive = LinearRgba::new(
                        c.red * luminance,
                        c.green * luminance,
                        c.blue * luminance,
                        1.0,
                    );
                    mat.emissive_exposure_weight = 1.0;
                }
                _ => (),
            }
            response::conformal_coat(&mut mat);
            if surface == Surface::Floor
                && mat.occlusion_texture.is_some()
                && selection.is_none_or(|s| s.finishes.contains(&flooring::patina::FINISH))
            {
                installed_floor = flooring::patina::install(scene, &mat, images, materials);
            }
            handles.push(materials.add(mat));
            if cooperative {
                super::super::preparation::cooperate().await;
            }
        }
        let environment = EnvironmentMapLight {
            intensity: scene.domain().map_or_else(
                || match scene.lighting {
                    LightingMood::Daylight => 95.0,
                    LightingMood::Overcast => 80.0,
                    LightingMood::Evening => 45.0,
                },
                |d| d.photometry.environment_intensity,
            ),
            ..default()
        };
        // Keep the visible emitter/reference export consistent with each direct-light proxy.
        let light_variants = fixture_positions
            .iter()
            .enumerate()
            .map(|(i, &position)| {
                let area = super::super::architecture::fixtures::emitting_area_at(scene, position);
                let (color, lumens) =
                    super::super::architecture::fixture_photometry_at(scene, i, &fixture_positions);
                let c = source_color(scene, color).to_linear();
                let mut material = materials
                    .get(&handles[Surface::Light as usize])
                    .unwrap()
                    .clone();
                let luminance = lumens / (std::f32::consts::PI * area);
                material.emissive = LinearRgba::new(
                    c.red * luminance,
                    c.green * luminance,
                    c.blue * luminance,
                    1.0,
                );
                materials.add(material)
            })
            .collect();
        let object_emitters = emitters::build(scene, &handles[Surface::Light as usize], materials);
        let mut variants = variants::build(
            scene,
            &handles,
            images,
            materials,
            selection.map(|s| &s.finishes),
            gpu,
            &mut gpu_bakes,
            schedule,
        )
        .await?;
        polymer::install(scene, materials, selection, &mut variants);
        garment_stock::install(scene, materials, selection, &mut variants);
        drinkware::install(scene, &handles, materials, selection, &mut variants);
        paper::packing::install(scene, &handles, materials, selection, &mut variants);
        variants.extend(kitchen::build(
            scene,
            &handles,
            images,
            materials,
            selection.map(|s| &s.finishes),
        ));
        handset::install(scene, materials, selection, &mut variants);
        input_housing::install(scene, images, materials, selection, &mut variants);
        keycaps::install(scene, images, materials, selection, &mut variants);
        cooktop::install(scene, images, materials, selection, &mut variants);
        worktop_finish::install(scene, images, materials, selection, &mut variants);
        exterior::ground::install(scene, images, materials, selection, &mut variants);
        variants.extend(exterior::build(
            scene,
            &handles,
            images,
            materials,
            selection.map(|s| &s.finishes),
        ));
        variants.extend(signals::build(scene, materials, selection));
        sprinkler::install(scene, materials, selection, &mut variants);
        structural_steel::install(scene, materials, selection, &mut variants);
        sport::install(scene, materials, selection, &mut variants);
        art::studies::install(
            scene,
            images,
            materials,
            selection,
            &mut variants,
            cooperative,
        )
        .await;
        canvas_stock::install(scene, images, materials, selection, &mut variants);
        cutting_mat::install(scene, images, materials, selection, &mut variants);
        entry_mat::install(scene, images, materials, selection, &mut variants);
        mat_stock::install(scene, images, materials, selection, &mut variants);
        strength::install(scene, images, materials, selection, &mut variants);
        roast::install(scene, images, materials, selection, &mut variants);
        glass::mirror::install(scene, materials, selection, &mut variants);
        glass::carboy::install(scene, quality, materials, selection, &mut variants);
        glass::tableware::install(scene, quality, materials, selection, &mut variants);
        glass::display::install(scene, quality, materials, selection, &mut variants);
        glass::door::install(scene, quality, materials, selection, &mut variants);
        variants.extend(supplies::build(scene, &handles, materials, selection));
        coated_stock::install(scene, materials, selection, &mut variants);
        flask::install(scene, images, materials, selection, &mut variants);
        package_print::install(scene, images, materials, selection, &mut variants);
        cup_board::install(scene, images, materials, selection, &mut variants);
        coffee_beans::install(scene, images, materials, selection, &mut variants);
        cork::install(scene, images, materials, selection, &mut variants);
        mat_stock::ink::install(scene, materials, selection, &mut variants);
        potting::install(scene, images, materials, selection, &mut variants);
        appliance_panel::install(scene, images, materials, selection, &mut variants);
        point_of_sale::install(scene, images, materials, selection, &mut variants);
        paper::floor_guide::install(scene, images, materials, selection, &mut variants);
        paper::menus::install(scene, images, materials, selection, &mut variants);
        paper::room_signs::install(scene, images, materials, selection, &mut variants);
        paper::notices::install(scene, images, materials, selection, &mut variants);
        paper::extinguisher::install(scene, images, materials, selection, &mut variants);
        printer_lcd::install(scene, images, materials, selection, &mut variants);
        clock_face::install(scene, images, materials, selection, &mut variants);
        projection_cloth::install(scene, images, materials, selection, &mut variants);
        table_linen::install(scene, images, materials, selection, &mut variants);
        tissue_stock::install(scene, images, materials, selection, &mut variants);
        masonry::install(scene, images, materials, selection, &mut variants);
        speaker::install(scene, images, materials, selection, &mut variants);
        drum_stock::install(scene, images, materials, selection, &mut variants);
        acoustic_tile::install(scene, images, materials, selection, &mut variants);
        bin_film::install(scene, materials, selection, &mut variants);
        window_textile::install(scene, &handles, materials, selection, &mut variants);
        let cloth_template = materials
            .get(&handles[Surface::Fabric as usize])
            .unwrap()
            .clone();
        let groups = human::coiled::worn_turns(&scene.humans);
        let legacy_coils = scene
            .humans
            .iter()
            .any(|h| h.coiled_fibre_style().is_some() && h.worn_curl_groups().is_none());
        let needs_coils = groups.is_some() || legacy_coils;
        let needs_straight = selection.is_none()
            || scene.humans.iter().any(|h| {
                h.hairstyle != super::super::humans::hair::HairStyle::Bald as u8
                    && h.coiled_fibre_style().is_none()
                    && h.worn_clipper().is_none()
            });
        let [cloth, skin, straight_hair] = if selection.is_none() || !scene.humans.is_empty() {
            human::maps(
                scene.material_seed(),
                cloth_template,
                if !needs_straight {
                    human::HairDetail::Absent
                } else if !scene.humans.is_empty()
                    && scene.humans.iter().all(|h| h.portrait_detail().is_some())
                {
                    human::HairDetail::Combed
                } else {
                    human::HairDetail::Original
                },
                if scene.humans.iter().all(|h| h.portrait().is_some()) {
                    human::SkinDetail::Portrait
                } else {
                    human::SkinDetail::Legacy
                },
                images,
                materials,
            )
        } else {
            // No actor refers to these templates. Aliases preserve the handle
            // contract without paying for skin and hair atlases in empty rooms.
            std::array::from_fn(|_| handles[Surface::Fabric as usize].clone())
        };
        let [coiled_hair, curl_groups] = human::coiled::templates(
            scene.material_seed(),
            legacy_coils,
            groups,
            &straight_hair,
            images,
            materials,
        );
        let hair = if needs_coils && !needs_straight {
            coiled_hair.clone()
        } else {
            straight_hair
        };
        if cooperative {
            super::super::preparation::cooperate().await;
        }
        let knit = if scene.humans.iter().any(|h| h.wears_knit()) {
            human::knit(
                scene.material_seed(),
                images,
                materials,
                gpu,
                &mut gpu_bakes,
            )
        } else {
            cloth.clone()
        };
        for (slot, pair) in rugs::build(
            scene,
            &handles[Surface::FabricAlt as usize],
            images,
            materials,
            gpu,
            &mut gpu_bakes,
            schedule,
        )
        .await?
        {
            for (binding, handle) in pair.into_iter().enumerate() {
                variants.insert(
                    (Surface::FabricAlt, rugs::finish_slot(slot, binding != 0)),
                    handle,
                );
            }
        }
        let (sky_material, sky_field) =
            super::super::architecture::background::material(scene, images);
        let mut result = Self {
            glazing: glazing::build(scene, quality, images, materials),
            reflections: Vec::new(),
            sky: materials.add(sky_material),
            exterior_light: super::super::shading::exterior::daylight(scene),
            installed_floor,
            sky_field,
            handles,
            gpu_bakes,
            gpu_environment: gpu,
            light_variants,
            object_emitters,
            environment,
            cloth,
            skin,
            portraits: human::PortraitMaps::install(scene, images, groom_lines),
            hair,
            coiled_hair,
            curl_groups,
            knit,
            variants,
        };
        // The staged production path supplies its already-built geometry/BVH.
        // Standalone callers receive the same scene-derived environment here.
        if selection.is_none() {
            let transport =
                super::super::gi::BakeScene::from_manifest(scene, &result, materials, images);
            #[cfg(not(target_arch = "wasm32"))]
            result.build_environment(scene, &ProbeTrace::new(scene, &transport), images);
            #[cfg(target_arch = "wasm32")]
            if cooperative {
                result
                    .build_environment_async(scene, &transport, images)
                    .await;
            } else {
                result.build_environment(scene, &ProbeTrace::new(scene, &transport), images);
            }
        }
        Ok(result)
    }

    pub(crate) fn build_environment(
        &mut self,
        scene: &IndoorManifest,
        trace: &ProbeTrace<'_>,
        images: &mut impl super::super::preparation::AssetStore<Image>,
    ) {
        let transport = trace.transport;
        let plans = reflections::plans(scene, transport);
        let origins: Vec<_> = std::iter::once(transport.reflection_origin(scene))
            .chain(plans.iter().map(|p| p.translation))
            .collect();
        let mut maps = environment::insert_many(
            trace,
            &origins,
            images,
            &mut self.gpu_bakes,
            self.gpu_environment,
        )
        .into_iter();
        let [diffuse, specular] = maps.next().expect("global reflection map");
        self.environment = EnvironmentMapLight {
            diffuse_map: diffuse,
            specular_map: specular,
            // Maps store linear cd/m², rather than clipped RGB scaled by a prior.
            intensity: 1.,
            rotation: Quat::from_rotation_y(scene.world_yaw),
            ..default()
        };
        self.reflections = plans
            .into_iter()
            .zip(maps)
            .map(|(plan, maps)| reflections::bind(plan, maps))
            .collect();
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) async fn build_environment_async(
        &mut self,
        scene: &IndoorManifest,
        transport: &super::super::gi::BakeScene,
        images: &mut impl super::super::preparation::AssetStore<Image>,
    ) {
        let [diffuse, specular] = if self.gpu_environment {
            let pixels = environment::cooperative::trace_async(scene, transport).await;
            environment::gpu::prepare(pixels, scene.generator_version, images, &mut self.gpu_bakes)
        } else {
            environment::build_async(scene, transport)
                .await
                .map(|image| images.add(image))
        };
        self.environment = EnvironmentMapLight {
            diffuse_map: diffuse,
            specular_map: specular,
            intensity: 1.,
            rotation: Quat::from_rotation_y(scene.world_yaw),
            ..default()
        };
        // The browser uses the global probe, without binding-array volumes.
        self.reflections.clear();
    }
}

/// Whether a numbered finish is supported for a surface, including dedicated
/// kitchen, exterior and safety-sign bindings. This is the same registry used
/// by consumed-map selection and transport; callers need not duplicate limits.
pub fn registered_finish(surface: Surface, slot: usize) -> bool {
    (variants::supports(surface) && slot < variants::count(surface))
        || garment_stock::parent(surface, slot).is_some()
        || exterior::supports(surface, slot)
        || exterior::ground::supports(surface, slot)
        || signals::supports(surface, slot)
        || sprinkler::supports(surface, slot)
        || structural_steel::supports(surface, slot)
        || sport::supports(surface, slot)
        || art::studies::supports(surface, slot)
        || canvas_stock::supports(surface, slot)
        || cutting_mat::supports(surface, slot)
        || entry_mat::supports(surface, slot)
        || mat_stock::supports(surface, slot)
        || strength::supports(surface, slot)
        || roast::supports(surface, slot)
        || baking::supports(surface, slot)
        || glass::mirror::supports(surface, slot)
        || glass::carboy::supports(surface, slot)
        || glass::tableware::supports(surface, slot)
        || glass::display::supports(surface, slot)
        || glass::door::supports(surface, slot)
        || handset::supports(surface, slot)
        || input_housing::supports(surface, slot)
        || keycaps::supports(surface, slot)
        || cooktop::supports(surface, slot)
        || worktop_finish::supports(surface, slot)
        || supplies::supports(surface, slot)
        || window_textile::supports(surface, slot)
        || drinkware::supports(surface, slot)
        || paper::packing::supports(surface, slot)
        || coated_stock::supports(surface, slot)
        || drum_stock::supports(surface, slot)
        || acoustic_tile::supports(surface, slot)
        || speaker::supports(surface, slot)
        || (surface == Surface::Ink && slot == produce_skin::SLOT)
        || coffee_beans::supports(surface, slot)
        || cork::supports(surface, slot)
        || appliance_panel::supports(surface, slot)
        || point_of_sale::supports(surface, slot)
        || printer_lcd::supports(surface, slot)
        || paper::floor_guide::supports(surface, slot)
        || paper::extinguisher::supports(surface, slot)
        || paper::menus::supports(surface, slot)
        || paper::room_signs::supports(surface, slot)
        || paper::notices::supports(surface, slot)
        || clock_face::supports(surface, slot)
        || projection_cloth::supports(surface, slot)
        || table_linen::supports(surface, slot)
        || tissue_stock::supports(surface, slot)
        || potting::supports(surface, slot)
        || masonry::supports(surface, slot)
        || cup_board::supports(surface, slot)
        || flask::supports(surface, slot)
        || package_print::supports(surface, slot)
        || polymer::parent(surface, slot).is_some()
        || bin_film::supports(surface, slot)
        || matches!(
            (surface, slot),
            (Surface::Ceramic, 100..=102 | 105)
                | (Surface::Terracotta, 103 | 106)
                | (Surface::Paper, 104 | broth::HERB_SLOT)
        )
}
/// Shared by raster material resolution and symbolic diffuse-transport binding.
pub(crate) fn finish_slot(surface: Surface, label: &str) -> Option<usize> {
    if surface == Surface::FabricAlt {
        if let Some((slot, binding)) = rugs::key(label) {
            return Some(rugs::finish_slot(slot, binding));
        }
    }
    label
        .rsplit_once("#finish")
        .and_then(|(_, s)| s.split('#').next()?.parse::<usize>().ok())
}
