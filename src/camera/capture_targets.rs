//! Reuse compatible attachments by capture index across sequential rooms.
//! Readbacks require a retired copier. An automated viewer can retain its last
//! displayed image even when Studio opens during a fullscreen handoff.
use super::*;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    resolution: UVec2,
    copy: bool,
    specialize: bool,
    #[cfg(not(target_arch = "wasm32"))]
    geometry: bool,
    #[cfg(not(target_arch = "wasm32"))]
    flow: bool,
    #[cfg(not(target_arch = "wasm32"))]
    visibility: bool,
}
impl Key {
    fn new(args: &BevyZeroverseConfig, resolution: UVec2) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        // Match SamplerState. A nonempty output list supersedes the initial
        // preview mode. A stale flow preview must not allocate geometry for RGB.
        let modes = if args.render_modes.is_empty() {
            std::slice::from_ref(&args.render_mode)
        } else {
            &args.render_modes
        };
        #[cfg(not(target_arch = "wasm32"))]
        let flow = modes.iter().any(RenderMode::is_flow);
        #[cfg(not(target_arch = "wasm32"))]
        let visibility = modes.contains(&RenderMode::CoVisibility);
        Self {
            resolution,
            copy: args.image_copiers,
            specialize: args.headless
                && args.image_copiers
                && !args.editor
                && args.scene_type != ZeroverseSceneType::Custom,
            #[cfg(not(target_arch = "wasm32"))]
            geometry: cfg!(not(target_arch = "wasm32"))
                && args.image_copiers
                && (flow
                    || visibility
                    || (args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
                        && modes.iter().any(|mode| *mode != RenderMode::Color))),
            #[cfg(not(target_arch = "wasm32"))]
            flow,
            #[cfg(not(target_arch = "wasm32"))]
            visibility,
        }
    }
}

#[derive(Clone)]
pub(super) struct Targets {
    pub color: Handle<Image>,
    pub ssaa: Option<crate::render::ssaa::SsaaCamera>,
    pub copier: Option<io::image_copy::ImageCopier>,
    #[cfg(not(target_arch = "wasm32"))]
    pub geometry: Option<crate::render::ground_truth::GroundTruthCamera>,
}
impl Targets {
    fn color_image(size: Extent3d, label: &'static str) -> Image {
        Image {
            // Render attachments are cleared by their camera. No CPU zero-fill
            // or redundant initial texture upload is needed.
            data: None,
            texture_descriptor: TextureDescriptor {
                label: Some(label),
                size,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Float,
                mip_level_count: 1,
                sample_count: 1,
                usage: TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            },
            ..default()
        }
    }

    fn new(key: Key, images: &mut Assets<Image>, device: &RenderDevice) -> Self {
        let size = Extent3d {
            width: key.resolution.x,
            height: key.resolution.y,
            depth_or_array_layers: 1,
        };
        let color = images.add(Self::color_image(size, "bevy_zeroverse_camera_target"));
        #[allow(unused_mut)]
        let mut planes = vec![color.clone()];
        #[cfg(not(target_arch = "wasm32"))]
        let geometry = key.geometry.then(|| {
            let mut gt =
                crate::render::ground_truth::GroundTruthCamera::new(images, key.resolution);
            planes.extend([gt.world_depth.clone(), gt.normal_semantic.clone()]);
            if key.flow {
                planes.push(gt.enable_flow(images));
            }
            if key.visibility {
                planes.push(gt.enable_co_visibility(images, key.resolution));
            }
            gt
        });
        Self {
            color,
            ssaa: None,
            copier: key.copy.then(|| {
                io::image_copy::ImageCopier::for_targets(
                    planes,
                    size,
                    TextureFormat::Rgba32Float,
                    device,
                )
            }),
            #[cfg(not(target_arch = "wasm32"))]
            geometry,
        }
    }

    /// The copier and numeric planes are sized in output pixels. A change in
    /// RGB sampling density only needs a new high-resolution color attachment.
    fn set_raster(&mut self, factor: Option<u32>, resolution: UVec2, images: &mut Assets<Image>) {
        if self.ssaa.as_ref().map(|ssaa| ssaa.factor) == factor {
            return;
        }
        let output = self
            .ssaa
            .take()
            .map(|ssaa| ssaa.output)
            .unwrap_or_else(|| self.color.clone());
        if let Some(factor) = factor {
            let size = Extent3d {
                width: resolution.x * factor,
                height: resolution.y * factor,
                depth_or_array_layers: 1,
            };
            self.color = images.add(Self::color_image(
                size,
                "bevy_zeroverse_supersampled_target",
            ));
            self.ssaa = Some(crate::render::ssaa::SsaaCamera::new(
                self.color.clone(),
                output,
                resolution,
                factor,
            ));
        } else {
            self.color = output;
        }
    }

    fn recycled(&self) -> Option<Self> {
        Some(Self {
            color: self.color.clone(),
            ssaa: self.ssaa.as_ref().map(|ssaa| ssaa.recycled()),
            copier: match &self.copier {
                Some(copier) => Some(copier.recycled()?),
                None => None,
            },
            #[cfg(not(target_arch = "wasm32"))]
            geometry: self.geometry.as_ref().map(|gt| gt.recycled()),
        })
    }
}

struct Entry {
    key: Key,
    owner: Entity,
    targets: Targets,
}

#[derive(Resource, Default)]
pub(super) struct CaptureTargets {
    bank: HashMap<usize, Entry>,
    // Automated RGB previews alternate between two banks. The grid can
    // still sample the last complete room while its successor is drawing.
    displayed: HashMap<usize, Entry>,
}
impl CaptureTargets {
    fn reusable(args: &BevyZeroverseConfig, index: usize) -> bool {
        index < args.num_cameras
            && ((cfg!(not(target_arch = "wasm32")) && args.headless && args.image_copiers)
                || (!args.headless
                    && !args.image_copiers
                    && args.regenerate_ms > 0
                    && args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor))
    }
    pub fn retain(&mut self, args: &BevyZeroverseConfig) {
        self.bank.retain(|index, _| Self::reusable(args, *index));
        self.displayed.retain(|index, _| {
            args.kiosk && !args.image_copiers && args.camera_grid && Self::reusable(args, *index)
        });
    }

    #[cfg(feature = "viewer")]
    pub fn protect_preview(&mut self, mut sources: impl Iterator<Item = Entity>) {
        // Use the actual tile owners. A superseded or failed candidate
        // never reached the grid, so its bank is still safe to recycle.
        // Seeds can repeat on Apply and are not attachment identities.
        if sources.any(|source| self.bank.values().any(|entry| entry.owner == source)) {
            std::mem::swap(&mut self.bank, &mut self.displayed);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn acquire(
        &mut self,
        owner: Entity,
        index: Option<&CaptureCameraIndex>,
        sensor: bool,
        resolution: UVec2,
        ssaa_factor: u32,
        args: &BevyZeroverseConfig,
        live_entities: &Query<()>,
        images: &mut Assets<Image>,
        device: &RenderDevice,
    ) -> Targets {
        let key = Key::new(args, resolution);
        let slot = index
            .filter(|index| Self::reusable(args, index.0))
            .map(|index| index.0);
        // The Camera component is inserted through deferred commands. The owner
        // entity already exists while other cameras in this update acquire targets.
        let recycled = slot.and_then(|index| {
            let compatible = |entry: &Entry| {
                entry.key == key
                    && !live_entities.contains(entry.owner)
                    && entry.targets.copier.as_ref().is_none_or(|c| c.idle())
            };
            // Keep the O(1) stable-slot path. If the aspect bank permutes, swap
            // retired slots so neither compatible allocation is discarded.
            let donor = if self.bank.get(&index).is_some_and(compatible) {
                index
            } else {
                self.bank
                    .iter()
                    .find(|(_, entry)| compatible(entry))
                    .map(|(k, _)| *k)?
            };
            let targets = self.bank.get(&donor)?.targets.recycled()?;
            if donor != index {
                self.bank.remove(&donor);
                if let Some(displaced) = self.bank.remove(&index) {
                    self.bank.insert(donor, displaced);
                }
            }
            Some(targets)
        });
        let mut targets = recycled.unwrap_or_else(|| Targets::new(key, images, device));
        let raster = (ssaa_factor > 1 || sensor).then_some(ssaa_factor);
        targets.set_raster(raster, resolution, images);
        if let Some(index) = slot {
            self.bank.insert(
                index,
                Entry {
                    key,
                    owner,
                    targets: targets.clone(),
                },
            );
        }
        targets
    }
}

/// The lens resolve performs the 2x box itself. There is no subsequent
/// sensor pass or full-resolution intermediate in this case.
#[derive(Component)]
pub(super) struct AngularBox;

#[derive(Debug, PartialEq, Eq)]
enum Raster {
    // Bevy's unblended HDR blit reads an RGBA16F main attachment with
    // a non-filtering sampler. Its exact values fit in the same format.
    Hdr,
    // The angular warp interpolates in f32 before the sensor pass.
    Linear,
    AngularBox,
}

fn raster(angular: bool, sensor: bool, factor: u32) -> Raster {
    match (angular, sensor, factor) {
        (false, _, _) => Raster::Hdr,
        (true, false, 2) => Raster::AngularBox,
        _ => Raster::Linear,
    }
}

/// Applications may revise the lens between logical allocation and optical
/// setup. Finalize only owned, newly installed capture intermediates, before
/// extraction can allocate them on the device. Never change the public output,
/// the copier or any numeric attachment.
#[allow(clippy::type_complexity)]
pub(super) fn specialize(
    mut commands: Commands,
    mut pool: ResMut<CaptureTargets>,
    mut images: ResMut<Assets<Image>>,
    mut cameras: Query<
        (
            Entity,
            &CaptureCameraIndex,
            &ZeroverseCamera,
            &crate::render::ssaa::SsaaCamera,
            Has<crate::render::sensor::CameraSensorProfile>,
            &mut RenderTarget,
        ),
        (
            Added<crate::render::ssaa::SsaaCamera>,
            With<Hdr>,
            With<io::image_copy::ImageCopier>,
        ),
    >,
) {
    for (entity, index, camera, ssaa, sensor, mut target) in &mut cameras {
        let Some(entry) = pool.bank.get_mut(&index.0) else {
            continue;
        };
        let RenderTarget::Image(target) = &mut *target else {
            continue;
        };
        if !entry.key.specialize
            || entry.owner != entity
            || entry.targets.color != ssaa.source
            || target.handle != ssaa.source
            || entry
                .targets
                .ssaa
                .as_ref()
                .is_none_or(|s| s.output != ssaa.output || s.factor != ssaa.factor)
        {
            continue;
        }
        let format = match raster(camera.fisheye.is_some(), sensor, ssaa.factor) {
            Raster::AngularBox => {
                // Release the temporary asset before the render world sees it.
                // Keep only the reusable final target in the pool.
                entry
                    .targets
                    .set_raster(None, ssaa.output_size, &mut images);
                images.remove(ssaa.source.id());
                target.handle = ssaa.output.clone();
                commands
                    .entity(entity)
                    .remove::<crate::render::ssaa::SsaaCamera>()
                    .insert(AngularBox);
                continue;
            }
            Raster::Hdr => TextureFormat::Rgba16Float,
            Raster::Linear => TextureFormat::Rgba32Float,
        };
        // An aspect-bank slot can switch optical model between rooms.
        if images
            .get(&ssaa.source)
            .is_some_and(|i| i.texture_descriptor.format != format)
        {
            images
                .get_mut(&ssaa.source)
                .unwrap()
                .texture_descriptor
                .format = format;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn capture_outputs_determine_whether_a_geometry_or_flow_consumer_exists() {
        let mut config = BevyZeroverseConfig {
            headless: true,
            image_copiers: true,
            editor: false,
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            render_mode: RenderMode::OpticalFlow,
            ..default()
        };
        for (modes, expected) in [
            (vec![], (true, true, false)),
            (vec![RenderMode::Color], (false, false, false)),
            (vec![RenderMode::Depth], (true, false, false)),
            (vec![RenderMode::MotionVectors], (true, true, false)),
            (vec![RenderMode::CoVisibility], (true, false, true)),
        ] {
            config.render_modes = modes;
            let key = Key::new(&config, UVec2::splat(256));
            assert_eq!((key.geometry, key.flow, key.visibility), expected);
        }
    }

    #[test]
    fn a_recycled_slot_tracks_the_final_lens_without_changing_its_output() {
        use crate::render::{sensor::SensorArtifactSettings, ssaa::SsaaCamera};
        let config = BevyZeroverseConfig {
            headless: true,
            editor: false,
            image_copiers: true,
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            ..default()
        };
        let size = UVec2::new(141, 93);
        let mut images = Assets::default();
        let output = images.add(Targets::color_image(
            Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            "output",
        ));
        let mut targets = Targets {
            color: output.clone(),
            ssaa: None,
            copier: Some(io::image_copy::ImageCopier::test_idle()),
            #[cfg(not(target_arch = "wasm32"))]
            geometry: None,
        };
        let key = Key::new(&config, size);
        let mut app = App::new();
        app.insert_resource(config)
            .insert_resource(images)
            .init_resource::<CaptureTargets>()
            .add_systems(Update, specialize);
        let lens = lens::LensSampling {
            probability: 1.,
            ..default()
        }
        .sample(97, 0)
        .unwrap();
        let profile = SensorArtifactSettings {
            probability: 1.,
            ..default()
        }
        .profile(97, 0)
        .unwrap();
        // Use one logical slot across changes in optical model, artifact
        // capability (including masked exposures), and SSAA density.
        for (angular, sensor, factor, path) in [
            (false, true, 2, Raster::Hdr),
            (true, true, 2, Raster::Linear),
            (false, false, 2, Raster::Hdr),
            (true, false, 2, Raster::AngularBox),
            (true, false, 3, Raster::Linear),
            (true, false, 4, Raster::Linear),
            (true, true, 1, Raster::Linear),
            (false, true, 1, Raster::Hdr),
        ] {
            targets.set_raster(Some(factor), size, &mut app.world_mut().resource_mut());
            let source = targets.color.clone();
            let mut camera = app.world_mut().spawn((
                CaptureCameraIndex(0),
                ZeroverseCamera {
                    fisheye: angular.then_some(lens),
                    ..default()
                },
                targets.ssaa.clone().unwrap(),
                targets.copier.clone().unwrap(),
                Hdr,
                RenderTarget::Image(ImageRenderTarget::from(source.clone())),
            ));
            if sensor {
                camera.insert(profile);
            }
            let owner = camera.id();
            app.world_mut()
                .resource_mut::<CaptureTargets>()
                .bank
                .insert(
                    0,
                    Entry {
                        key,
                        owner,
                        targets,
                    },
                );
            app.update();
            let entity = app.world().entity(owner);
            let images = app.world().resource::<Assets<Image>>();
            let RenderTarget::Image(target) = entity.get::<RenderTarget>().unwrap() else {
                panic!()
            };
            assert_eq!(
                images.get(&output).unwrap().texture_descriptor.format,
                TextureFormat::Rgba32Float
            );
            assert_eq!(entity.contains::<AngularBox>(), path == Raster::AngularBox);
            if path == Raster::AngularBox {
                assert_eq!(target.handle, output);
                assert!(images.get(&source).is_none());
                assert!(!entity.contains::<SsaaCamera>());
            } else {
                assert_eq!(target.handle, source);
                let raster = images.get(&source).unwrap();
                assert_eq!(raster.size(), size * factor);
                assert_eq!(
                    raster.texture_descriptor.format,
                    if path == Raster::Hdr {
                        TextureFormat::Rgba16Float
                    } else {
                        TextureFormat::Rgba32Float
                    }
                );
                assert_eq!(entity.get::<SsaaCamera>().unwrap().output, output);
            }
            app.world_mut().despawn(owner);
            let pool = app.world().resource::<CaptureTargets>();
            targets = pool.bank[&0].targets.recycled().unwrap();
            assert_eq!(targets.ssaa.is_none(), path == Raster::AngularBox);
        }
    }

    #[test]
    fn automated_presentation_reuses_indexed_outputs_without_cpu_copiers() {
        let mut args = BevyZeroverseConfig {
            headless: false,
            image_copiers: false,
            regenerate_ms: 1000,
            num_cameras: 2,
            scene_type: crate::scene::ZeroverseSceneType::ProceduralIndoor,
            ..default()
        };
        assert!(CaptureTargets::reusable(&args, 1));
        assert!(!CaptureTargets::reusable(&args, 2));
        let mut images = Assets::<Image>::default();
        let output = images.add(Image::default());
        let mut targets = Targets {
            color: output.clone(),
            ssaa: None,
            copier: None,
            #[cfg(not(target_arch = "wasm32"))]
            geometry: None,
        };
        targets.set_raster(Some(2), UVec2::splat(64), &mut images);
        let next = targets.recycled().unwrap();
        assert_eq!(next.color, targets.color);
        assert_eq!(next.ssaa.unwrap().output, output);
        assert!(next.copier.is_none());
        args.regenerate_ms = 0;
        assert!(!CaptureTargets::reusable(&args, 0));
    }

    #[cfg(feature = "viewer")]
    #[test]
    fn only_a_displayed_preview_rotates_the_two_banks() {
        let mut args = BevyZeroverseConfig {
            headless: false,
            image_copiers: false,
            camera_grid: true,
            kiosk: true,
            regenerate_ms: 1000,
            num_cameras: 2,
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            ..default()
        };
        let mut pool = CaptureTargets::default();
        let mut world = World::default();
        let mut images = Assets::<Image>::default();
        let old = [(); 2].map(|_| world.spawn_empty().id());
        let pending = [(); 2].map(|_| world.spawn_empty().id());
        let mut entry = |owner| Entry {
            owner,
            key: Key::new(&args, UVec2::splat(64)),
            targets: Targets {
                color: images.add(Image::default()),
                ssaa: None,
                copier: None,
                #[cfg(not(target_arch = "wasm32"))]
                geometry: None,
            },
        };
        for (i, owner) in old.into_iter().enumerate() {
            pool.bank.insert(i, entry(owner));
        }
        pool.protect_preview(old.into_iter());
        assert!(pool.bank.is_empty());
        for (i, owner) in pending.into_iter().enumerate() {
            pool.bank.insert(i, entry(owner));
            assert_ne!(
                pool.bank[&i].targets.color,
                pool.displayed[&i].targets.color
            );
        }
        // Another Next before the pending room draws cannot expose the old bank.
        pool.protect_preview(old.into_iter());
        assert_eq!(pool.displayed[&1].owner, old[1]);
        assert_eq!(pool.bank[&0].owner, pending[0]);
        pool.protect_preview(pending.into_iter().rev());
        assert_eq!(pool.displayed[&0].owner, pending[0]);
        assert_eq!(pool.bank[&1].owner, old[1]);
        args.num_cameras = 1;
        pool.retain(&args);
        assert_eq!((pool.bank.len(), pool.displayed.len()), (1, 1));
        args.regenerate_ms = 0;
        pool.retain(&args);
        assert!(pool.bank.is_empty() && pool.displayed.is_empty());
    }

    #[test]
    fn changing_rgb_density_preserves_the_resolved_color_and_geometric_planes() {
        let mut images = Assets::<Image>::default();
        let resolution = UVec2::new(160, 96);
        let output = images.add(Image::default());
        let mut targets = Targets {
            color: output.clone(),
            ssaa: None,
            copier: Some(io::image_copy::ImageCopier::test_idle()),
            #[cfg(not(target_arch = "wasm32"))]
            geometry: Some(crate::render::ground_truth::GroundTruthCamera::new(
                &mut images,
                resolution,
            )),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let planes = {
            let gt = targets.geometry.as_ref().unwrap();
            (gt.world_depth.id(), gt.normal_semantic.id())
        };
        for factor in [Some(2), Some(4), Some(3), Some(1), None, Some(2)] {
            targets = targets.recycled().expect("completed camera is reusable");
            targets.set_raster(factor, resolution, &mut images);
            if let Some(scale) = factor {
                let ssaa = targets.ssaa.as_ref().unwrap();
                assert_eq!(ssaa.output, output);
                assert_eq!(ssaa.output_size, resolution);
                assert_eq!(ssaa.source, targets.color);
                assert_eq!(ssaa.factor, scale);
                assert_eq!(
                    images.get(&targets.color).unwrap().size(),
                    resolution * scale
                );
            } else {
                assert!(targets.ssaa.is_none());
                assert_eq!(targets.color, output);
            }
            let existing = targets.color.id();
            targets.set_raster(factor, resolution, &mut images);
            assert_eq!(existing, targets.color.id());
            #[cfg(not(target_arch = "wasm32"))]
            {
                let gt = targets.geometry.as_ref().unwrap();
                assert_eq!(planes, (gt.world_depth.id(), gt.normal_semantic.id()));
            }
        }
    }
}
