use bevy::{
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    post_process::bloom::Bloom,
    prelude::*,
    render::{render_resource::Face, view::Msaa},
};
use bevy_args::{Deserialize, Serialize, ValueEnum};

#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::primitive::process_primitives;

mod annotation_material;
pub mod anti_alias;
#[cfg(any(
    target_arch = "wasm32",
    all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod cluster_cache;
pub mod co_visibility;
pub mod color;
pub mod depth;
pub mod glass;
pub mod ground_truth;
mod human_mesh;
pub mod lighting;
mod material_aliases;
pub mod normal;
pub mod optical_flow;
pub mod position;
mod preview_shadows;
mod raster_order;
pub mod residency;
pub mod semantic;
pub mod sensor;
pub mod ssaa;
#[cfg(any(
    target_arch = "wasm32",
    all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod upload;
#[cfg(any(
    target_arch = "wasm32",
    test,
    all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod webgpu_mesh;

/// Upload through queue staging instead of CPU-writing a mapped device-local
/// allocation. Large mapped-at-creation copies can stall on discrete GPUs.
pub(crate) fn upload_buffer(
    device: &bevy::render::renderer::RenderDevice,
    queue: &bevy::render::renderer::RenderQueue,
    descriptor: &bevy::render::render_resource::BufferInitDescriptor<'_>,
) -> bevy::render::render_resource::Buffer {
    use bevy::render::render_resource::{BufferDescriptor, BufferUsages};
    // All callers upload aligned shader structs, vertices or u32 indices.
    assert_eq!(descriptor.contents.len() % 4, 0);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: descriptor.label,
        size: descriptor.contents.len().max(4) as u64,
        usage: descriptor.usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !descriptor.contents.is_empty() {
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
        {
            let mut mapped = queue
                .write_buffer_with(
                    &buffer,
                    0,
                    std::num::NonZeroU64::new(descriptor.contents.len() as u64).unwrap(),
                )
                .expect("aligned upload buffer");
            upload::copy_upload(mapped.slice(..), descriptor.contents);
        }
        #[cfg(not(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64")))]
        queue.write_buffer(&buffer, 0, descriptor.contents);
    }
    buffer
}

#[derive(
    Debug, Default, Clone, PartialEq, Serialize, Deserialize, Reflect, Resource, ValueEnum,
)]
#[reflect(Resource)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
pub enum RenderMode {
    #[default]
    Color,
    Depth,
    MotionVectors,
    Normal,
    OpticalFlow,
    Position,
    Semantic,
    CoVisibility,
}

impl RenderMode {
    pub fn is_flow(&self) -> bool {
        matches!(self, Self::OpticalFlow | Self::MotionVectors)
    }

    pub fn bloom(&self) -> Option<Bloom> {
        match self {
            // The coarsest mips can spread a bright opening across almost
            // the whole attachment. Adjacent fisheye faces then disagree on
            // the same ray. Keep the near halo and taper the wide scatter
            // for every projection. Indoor lighting installs its own preset.
            RenderMode::Color => Some(Bloom {
                high_pass_frequency: 0.30,
                ..Bloom::NATURAL
            }),
            _ => None,
        }
    }

    pub fn dither(&self) -> DebandDither {
        match self {
            RenderMode::Color => DebandDither::default(),
            _ => DebandDither::Disabled,
        }
    }

    pub fn msaa(&self) -> Msaa {
        Msaa::Off
    }

    pub fn tonemapping(&self) -> Tonemapping {
        match self {
            RenderMode::Color => color::RgbTonemapping::Auto.resolve(false),
            _ => Tonemapping::None,
        }
    }
}

/// Editor overlays must never enter dataset geometry or annotation materials.
#[derive(Component)]
pub(crate) struct RenderOnlyOverlay;

#[derive(Debug, Default)]
pub struct RenderPlugin;

impl Plugin for RenderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RenderMode>();
        app.register_type::<RenderMode>();
        app.register_type::<glass::AnnotationGlass>();

        app.add_plugins(depth::DepthPlugin);
        app.add_plugins(normal::NormalPlugin);
        app.add_plugins(optical_flow::OpticalFlowPlugin);
        app.add_plugins(position::PositionPlugin);
        app.add_plugins(semantic::SemanticPlugin);
        app.add_plugins(residency::RenderResidencyPlugin);
        app.add_plugins(ground_truth::GroundTruthPlugin);
        app.add_plugins(co_visibility::CoVisibilityPlugin);
        app.add_plugins(ssaa::SsaaPlugin);

        // TODO: add wireframe depth, pbr disable, normals
        app.add_systems(
            Update,
            (
                apply_render_modes,
                auto_disable_pbr_material::<depth::Depth>,
                auto_disable_pbr_material::<normal::Normal>,
                auto_disable_pbr_material::<optical_flow::OpticalFlow>,
                auto_disable_pbr_material::<position::Position>,
                auto_disable_pbr_material::<semantic::Semantic>,
                enable_pbr_material,
                glass::preview,
            )
                .chain()
                .after(process_primitives),
        );
    }

    fn finish(&self, app: &mut App) {
        human_mesh::install(app);
        material_aliases::install(app);
        preview_shadows::install(app);
        raster_order::install(app);
        #[cfg(target_arch = "wasm32")]
        {
            upload::install(app);
            webgpu_mesh::install(app);
        }
        // GPU clustering appends lights with atomics, so floating point lighting
        // accumulation can vary between identical captures. Use the same stable
        // light assignment in interactive and dataset views, including WebGPU.
        // Our scenes have few lights; shading, shadows and GI still run on GPU.
        if let Some(mut settings) = app
            .world_mut()
            .get_resource_mut::<bevy::light::cluster::GlobalClusterSettings>()
        {
            settings.gpu_clustering = None;
        }
        #[cfg(all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            upload::install(app);
            if app
                .world()
                .get_resource::<bevy::render::renderer::RenderAdapterInfo>()
                .is_some_and(|a| a.vendor == 0x10de && a.backend == wgpu::Backend::Vulkan)
            {
                webgpu_mesh::install(app);
            }
        }
        #[cfg(any(
            target_arch = "wasm32",
            all(
                target_os = "linux",
                target_env = "gnu",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )
        ))]
        cluster_cache::install(app);
    }
}

#[derive(Component, Default, Debug, Reflect)]
pub struct DisabledPbrMaterial {
    #[reflect(ignore)]
    pub cull_mode: Option<Face>,
    pub double_sided: bool,
    pub material: Handle<StandardMaterial>,
}

impl DisabledPbrMaterial {
    pub(crate) fn annotation_key(&self) -> Vec<u32> {
        vec![
            match self.cull_mode {
                None => 0,
                Some(Face::Front) => 1,
                Some(Face::Back) => 2,
            },
            self.double_sided as u32,
        ]
    }
}

#[derive(Component, Default, Debug, Reflect)]
pub struct EnablePbrMaterial;

#[allow(clippy::type_complexity)]
pub fn auto_disable_pbr_material<T: Component>(
    mut commands: Commands,
    mut disabled_materials: Query<
        (Entity, &MeshMaterial3d<StandardMaterial>),
        (With<T>, Without<DisabledPbrMaterial>),
    >,
    standard_materials: Res<Assets<StandardMaterial>>,
) {
    for (entity, disabled_material_handle) in disabled_materials.iter_mut() {
        let disabled_material = standard_materials.get(&disabled_material_handle.0).unwrap();

        commands
            .entity(entity)
            .insert(DisabledPbrMaterial {
                cull_mode: disabled_material.cull_mode,
                double_sided: disabled_material.double_sided,
                material: disabled_material_handle.0.clone(),
            })
            .remove::<EnablePbrMaterial>()
            .remove::<MeshMaterial3d<StandardMaterial>>();
    }
}

pub(crate) fn enable_pbr_material(
    mut commands: Commands,
    mut enabled_materials: Query<(Entity, &DisabledPbrMaterial), With<EnablePbrMaterial>>,
) {
    for (entity, disabled_material) in enabled_materials.iter_mut() {
        commands
            .entity(entity)
            .insert(MeshMaterial3d(disabled_material.material.clone()))
            .remove::<DisabledPbrMaterial>()
            .remove::<EnablePbrMaterial>();
    }
}

pub(crate) fn apply_render_modes(
    mut commands: Commands,
    render_mode: Res<RenderMode>,
    meshes: Query<Entity, (With<Mesh3d>, Without<RenderOnlyOverlay>)>,
    new_meshes: Query<Entity, (Added<Mesh3d>, Without<RenderOnlyOverlay>)>,
) {
    let insert_render_mode_flag = |commands: &mut Commands, entity: Entity| match *render_mode {
        RenderMode::Color | RenderMode::CoVisibility => {
            commands.entity(entity).insert(EnablePbrMaterial);
        }
        RenderMode::Depth => {
            commands.entity(entity).insert(depth::Depth);
        }
        RenderMode::Normal => {
            commands.entity(entity).insert(normal::Normal);
        }
        RenderMode::OpticalFlow | RenderMode::MotionVectors => {
            commands.entity(entity).insert(optical_flow::OpticalFlow);
        }
        RenderMode::Position => {
            commands.entity(entity).insert(position::Position);
        }
        RenderMode::Semantic => {
            commands.entity(entity).insert(semantic::Semantic);
        }
    };

    if render_mode.is_changed() {
        for entity in meshes.iter() {
            commands
                .entity(entity)
                .remove::<depth::Depth>()
                .remove::<normal::Normal>()
                .remove::<optical_flow::OpticalFlow>()
                .remove::<position::Position>()
                .remove::<semantic::Semantic>();

            insert_render_mode_flag(&mut commands, entity);
        }
    } else {
        // Added meshes are already included in a full mode change.
        for entity in new_meshes.iter() {
            insert_render_mode_flag(&mut commands, entity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_and_capture_use_the_same_stable_light_assignment() {
        use bevy::light::cluster::{GlobalClusterGpuSettings, GlobalClusterSettings};
        for image_copiers in [false, true] {
            let mut app = App::new();
            app.insert_resource(crate::app::BevyZeroverseConfig {
                image_copiers,
                ..default()
            });
            app.insert_resource(GlobalClusterSettings {
                supports_storage_buffers: true,
                clustered_decals_are_usable: true,
                gpu_clustering: Some(GlobalClusterGpuSettings {
                    initial_z_slice_list_capacity: 4096,
                    initial_index_list_capacity: 65536,
                }),
                max_uniform_buffer_clusterable_objects: 256,
                view_cluster_bindings_max_indices: 16384,
            });
            RenderPlugin.finish(&mut app);
            let settings = app.world().resource::<GlobalClusterSettings>();
            assert!(settings.gpu_clustering.is_none());
            assert!(settings.supports_storage_buffers);
            assert!(settings.clustered_decals_are_usable);
        }
    }
    use bevy::{shape::Sphere, MinimalPlugins};

    #[test]
    fn annotation_materials_are_specialized_in_the_frame_they_are_created() {
        use bevy::{asset::AssetPlugin, pbr::EntitiesNeedingSpecialization, shader::Shader};
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()));
        app.init_asset::<Mesh>();
        app.init_asset::<StandardMaterial>();
        app.init_asset::<Shader>();
        app.insert_resource(crate::app::BevyZeroverseConfig::default());
        app.add_plugins((
            depth::DepthPlugin,
            normal::NormalPlugin,
            position::PositionPlugin,
            semantic::SemanticPlugin,
            optical_flow::OpticalFlowPlugin,
        ));
        app.world_mut().spawn(crate::scene::SceneAabb {
            min: Vec3::splat(-1.0),
            max: Vec3::ONE,
        });
        let mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Cuboid::default());
        let pbr = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let mut previous = Vec::new();
        for _ in 0..3 {
            for entity in previous.drain(..) {
                app.world_mut().despawn(entity);
            }
            let mut spawn = || {
                app.world_mut()
                    .spawn((
                        Mesh3d(mesh.clone()),
                        DisabledPbrMaterial {
                            cull_mode: None,
                            double_sided: true,
                            material: pbr.clone(),
                        },
                    ))
                    .id()
            };
            let entities = [spawn(), spawn(), spawn(), spawn(), spawn()];
            app.world_mut().entity_mut(entities[0]).insert(depth::Depth);
            app.world_mut()
                .entity_mut(entities[1])
                .insert(normal::Normal);
            app.world_mut()
                .entity_mut(entities[2])
                .insert(position::Position);
            app.world_mut()
                .entity_mut(entities[3])
                .insert((semantic::Semantic, semantic::SemanticLabel::Chair));
            app.world_mut()
                .entity_mut(entities[4])
                .insert(optical_flow::OpticalFlow);
            app.update();
            macro_rules! tracked {
                ($material:ty, $index:expr) => {
                    assert!(
                        app.world()
                            .resource::<EntitiesNeedingSpecialization<$material>>()
                            .changed
                            .contains(&entities[$index]),
                        "annotation material reached extraction before specialization tracking"
                    );
                };
            }
            tracked!(depth::DepthMaterial, 0);
            tracked!(normal::NormalMaterial, 1);
            tracked!(position::PositionMaterial, 2);
            tracked!(semantic::SemanticMaterial, 3);
            tracked!(optical_flow::OpticalFlowMaterial, 4);
            // Regeneration must reuse these five equivalent materials rather
            // than allocating one per mesh, which destroys instancing.
            assert_eq!(
                app.world().resource::<Assets<depth::DepthMaterial>>().len(),
                1
            );
            assert_eq!(
                app.world()
                    .resource::<Assets<normal::NormalMaterial>>()
                    .len(),
                1
            );
            assert_eq!(
                app.world()
                    .resource::<Assets<position::PositionMaterial>>()
                    .len(),
                1
            );
            assert_eq!(
                app.world()
                    .resource::<Assets<semantic::SemanticMaterial>>()
                    .len(),
                1
            );
            assert_eq!(
                app.world()
                    .resource::<Assets<optical_flow::OpticalFlowMaterial>>()
                    .len(),
                1
            );
            previous.extend(entities);
        }
    }

    #[test]
    fn color_to_normal_back_to_color_restores_materials_same_frame() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);

        app.insert_resource(RenderMode::Color);
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(Assets::<normal::NormalMaterial>::default());

        app.add_systems(
            Update,
            (
                apply_render_modes,
                auto_disable_pbr_material::<normal::Normal>,
                enable_pbr_material,
            )
                .chain(),
        );
        app.add_systems(PostUpdate, normal::apply_normal_material);

        let mesh_handle = {
            let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
            meshes.add(Mesh::from(Sphere::default()))
        };
        let material_handle = {
            let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
            materials.add(StandardMaterial::default())
        };

        let entity = app
            .world_mut()
            .spawn((Mesh3d(mesh_handle), MeshMaterial3d(material_handle)))
            .id();

        // Enter normal render mode.
        {
            let mut mode = app.world_mut().resource_mut::<RenderMode>();
            *mode = RenderMode::Normal;
        }
        app.update();

        {
            let world = app.world();
            let entity_ref = world.entity(entity);
            assert!(entity_ref.contains::<normal::Normal>());
            assert!(entity_ref.contains::<DisabledPbrMaterial>());
            assert!(entity_ref.contains::<MeshMaterial3d<normal::NormalMaterial>>());
            assert!(!entity_ref.contains::<MeshMaterial3d<StandardMaterial>>());
        }

        // Return to color render mode and ensure the standard material comes back immediately.
        {
            let mut mode = app.world_mut().resource_mut::<RenderMode>();
            *mode = RenderMode::Color;
        }
        app.update();

        let world = app.world();
        let entity_ref = world.entity(entity);
        assert!(!entity_ref.contains::<normal::Normal>());
        assert!(!entity_ref.contains::<DisabledPbrMaterial>());
        assert!(entity_ref.contains::<MeshMaterial3d<StandardMaterial>>());
        assert!(!entity_ref.contains::<MeshMaterial3d<normal::NormalMaterial>>());
    }
}
