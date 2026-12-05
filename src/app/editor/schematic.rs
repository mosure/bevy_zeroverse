//! Studio panel adapter for the public, offscreen GPU schematic.
use super::*;
use crate::annotation::schematic::{
    gpu::{SchematicCapturePlugin, SchematicExposure, SchematicRenderer, SchematicSource, FORMAT},
    Overlay, RenderOptions,
};
use bevy::render::{
    render_asset::RenderAssets,
    renderer::{RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
    texture::GpuImage,
    Extract, ExtractSchedule, RenderApp,
};
use std::sync::Arc;
#[derive(Component)]
pub(super) struct SchematicView;
/// Predictions for the schematic and editor camera overlays. Label camera
/// predictions with their capture ID (e.g. `Pred C7`) to match its solid glyph.
#[derive(Resource, Default)]
pub struct Predictions(pub Overlay);
struct Request {
    exposure: SchematicExposure,
    options: RenderOptions,
    overlay: Overlay,
    image: Handle<Image>,
}
#[derive(Resource, Default)]
pub(super) struct Preview {
    node: Option<Entity>,
    output: Option<(Handle<Image>, [u32; 2])>,
    request: Option<Arc<Request>>,
}
impl Preview {
    fn clear(&mut self, commands: &mut Commands) {
        if let Some(e) = self.node.take() {
            commands.entity(e).despawn();
        }
        self.output = None;
        self.request = None;
    }
}
pub(super) fn install(app: &mut App) {
    if !app.is_plugin_added::<SchematicCapturePlugin>() {
        app.add_plugins(SchematicCapturePlugin);
    }
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<Work>()
            .add_systems(ExtractSchedule, extract)
            .add_systems(
                RenderGraph,
                draw.before(bevy::core_pipeline::schedule::camera_driver)
                    .in_set(RenderGraphSystems::Render),
            );
    }
}
#[derive(Resource, Default)]
struct Work {
    request: Option<Arc<Request>>,
    last: Option<Arc<Request>>,
    renderer: Option<SchematicRenderer>,
}
fn extract(mut work: ResMut<Work>, preview: Extract<Res<Preview>>) {
    work.request.clone_from(&preview.request);
}
fn draw(
    mut work: ResMut<Work>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let Some(req) = work.request.clone() else {
        work.last = None;
        work.renderer = None;
        return;
    };
    if work
        .last
        .as_ref()
        .is_some_and(|last| Arc::ptr_eq(last, &req))
    {
        return;
    }
    let Some(image) = images.get(req.image.id()) else {
        return;
    };
    let renderer = work
        .renderer
        .get_or_insert_with(|| SchematicRenderer::new(device.wgpu_device(), &queue));
    if let Err(e) = renderer.render_to(&image.texture, &req.exposure, &req.options, &req.overlay) {
        warn!("schematic: {e}");
    }
    work.last = Some(req);
}
#[allow(clippy::too_many_arguments)]
pub(super) fn update(
    mut commands: Commands,
    config: Res<BevyZeroverseConfig>,
    editor: Res<EditorState>,
    predictions: Res<Predictions>,
    mut preview: ResMut<Preview>,
    mut source: SchematicSource,
    mut images: ResMut<Assets<Image>>,
    assets: Res<AssetServer>,
    windows: Query<&Window, With<bevy::window::PrimaryWindow>>,
) {
    if !config.room_schematic || config.headless {
        preview.clear(&mut commands);
        return;
    }
    if config.scene_type != ZeroverseSceneType::ProceduralIndoor {
        if preview.output.is_some() {
            preview.clear(&mut commands);
        }
        if preview.node.is_none() {
            let message = commands.spawn((
                SchematicView,
                Node { align_items: AlignItems::Center, justify_content: JustifyContent::Center, ..default() },
                BackgroundColor(Color::srgb(0.06, 0.09, 0.10)), ZIndex(1)
            )).with_children(|panel| {
                panel.spawn((
                    Text::new("Room schematic requires a Procedural Indoor scene.\nChoose Scene → Procedural Indoor, then Apply."),
                    TextColor(INK),
                    TextFont { font: assets.load(bevy::feathers::constants::fonts::REGULAR).into(), font_size: 18.0.into(), ..default() },
                ));
            }).id();
            preview.node = Some(message);
        }
        return;
    }
    let Ok(exposure) = source.capture(0) else {
        preview.clear(&mut commands);
        return;
    };
    let (width, height) = windows.single().map_or((1024., 768.), |w| {
        let insets = shell::Insets::for_view(&editor.view, w);
        (
            (w.width() - insets.left).max(128.),
            (w.height() - insets.top - insets.bottom).max(128.),
        )
    });
    let scale = (1600.0_f32 / width).min(1200. / height).min(1.);
    let options = RenderOptions {
        width: (width * scale).max(128.) as u32,
        height: (height * scale).max(128.) as u32,
        camera_gizmo_scale: config.schematic_camera_gizmo_scale,
        ..default()
    };
    if preview.request.as_ref().is_some_and(|r| {
        r.options == options && r.overlay == predictions.0 && r.exposure.same_drawing(&exposure)
    }) {
        return;
    }
    let size = [options.width, options.height];
    if preview.output.as_ref().is_none_or(|(_, old)| *old != size) {
        preview.clear(&mut commands);
        // The schematic pass clears and fills this allocation before Studio samples it.
        let mut target = Image::new_uninit(
            wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            wgpu::TextureDimension::D2,
            FORMAT,
            default(),
        );
        target.texture_descriptor.usage =
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let image = images.add(target);
        preview.node = Some(
            commands
                .spawn((
                    SchematicView,
                    Node::default(),
                    ImageNode::new(image.clone()),
                    Name::new("Studio room schematic"),
                    ZIndex(1),
                ))
                .id(),
        );
        preview.output = Some((image, size));
    }
    preview.request = Some(Arc::new(Request {
        exposure,
        options,
        overlay: predictions.0.clone(),
        image: preview.output.as_ref().unwrap().0.clone(),
    }));
}
