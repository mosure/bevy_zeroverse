//! Convert consumed native geometry planes into the established dataset layout.
//! Source allocations are reused; scalar equations and error checks stay exact.
use super::View;
use crate::{app::BevyZeroverseConfig, render::RenderMode, scene::SceneAabb};
use bevy::prelude::*;

/// CPU position, depth, semantic and normal alpha all use the world-depth
/// hit mask. Optical flow and co-visibility have their own validity channels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Readback {
    base: [bool; 3],
    flow: bool,
    visibility: bool,
}

impl Readback {
    pub(super) fn for_modes(modes: &[RenderMode]) -> Self {
        let labels = modes.contains(&RenderMode::Normal) || modes.contains(&RenderMode::Semantic);
        let geometry =
            labels || modes.contains(&RenderMode::Depth) || modes.contains(&RenderMode::Position);
        Self {
            base: [modes.contains(&RenderMode::Color), geometry, labels],
            flow: modes.iter().any(RenderMode::is_flow),
            visibility: modes.contains(&RenderMode::CoVisibility),
        }
    }

    /// A four-plane bank can end in either flow or co-visibility. Count alone
    /// must never reinterpret one as the other. Check the actual target handles.
    pub(super) fn matches(
        self,
        sources: &[Handle<Image>],
        camera: Option<&crate::render::ground_truth::GroundTruthCamera>,
    ) -> bool {
        let Some(camera) = camera else {
            // Custom three-plane renderers can provide their own geometry.
            return sources.len() == 3 && !self.flow && !self.visibility;
        };
        (!self.flow || camera.flow.is_some())
            && (!self.visibility || camera.co_visibility.is_some())
            && sources
                .iter()
                .skip(1)
                .eq([&camera.world_depth, &camera.normal_semantic]
                    .into_iter()
                    .chain(camera.flow.as_ref())
                    .chain(camera.co_visibility.as_ref().map(|v| &v.image)))
    }

    /// After the three fixed planes, flow is always first if available and
    /// co-visibility is always last. The copier treats an empty list as all.
    pub(super) fn indices(self, available: usize) -> Vec<usize> {
        if self.base == [true; 3]
            && available == 3 + usize::from(self.flow) + usize::from(self.visibility)
        {
            return Vec::new();
        }
        (0..3)
            .filter(|&index| self.base[index])
            .chain(self.flow.then_some(3))
            .chain(self.visibility.then_some(available - 1))
            .collect()
    }

    /// Flow and co-visibility have already been removed from the tail.
    /// Expand exact geometry into the dataset layout, reusing consumed storage.
    pub(super) fn unpack(
        self,
        view: &mut View,
        planes: Vec<Vec<u8>>,
        modes: &[RenderMode],
        aabb: &SceneAabb,
        config: &BevyZeroverseConfig,
    ) -> Result<(), String> {
        if planes.len() != self.base.iter().filter(|&&enabled| enabled).count()
            || planes
                .iter()
                .any(|p| p.len() != planes[0].len() || p.len() % 16 != 0)
        {
            return Err("malformed float32 geometry attachments".into());
        }
        let mut planes = planes.into_iter();
        let [color, mut world_depth, mut normal_semantic] = self.base.map(|enabled| {
            if enabled {
                planes.next().unwrap()
            } else {
                Vec::new()
            }
        });
        if modes.contains(&RenderMode::Color) {
            view.color = color;
        }
        if !self.base[1] {
            return Ok(());
        }
        let count = world_depth.len();
        let depth_enabled = modes.contains(&RenderMode::Depth);
        let normal_enabled = modes.contains(&RenderMode::Normal);
        let position_enabled = modes.contains(&RenderMode::Position);
        let semantic_enabled = modes.contains(&RenderMode::Semantic);
        // Position and normals overwrite their consumed source planes after each
        // original pixel is read. Depth can own world_depth when position is absent.
        // Only two separate allocations are needed when all annotations are requested.
        for (enabled, output) in [
            (depth_enabled && position_enabled, &mut view.depth),
            (semantic_enabled, &mut view.semantic),
        ] {
            if enabled {
                output.clear();
                output.reserve(count);
            }
        }
        let range = (aabb.max - aabb.min).max(Vec3::splat(1e-5));
        let camera_position = Mat4::from_cols_array_2d(&view.world_from_view)
            .w_axis
            .truncate();
        let append = |target: &mut Vec<u8>, values: [f32; 4]| {
            target.extend_from_slice(bytemuck::cast_slice(&values));
        };
        let palette: [Option<[f32; 4]>; crate::render::semantic::SemanticLabel::ALL.len() + 1] =
            std::array::from_fn(|id| {
                crate::render::ground_truth::semantic_label(id as u32)
                    .map(|label| label.color().to_linear().to_f32_array())
            });
        let mut normals = normal_semantic.as_chunks_mut::<16>().0.iter_mut();
        for (pixel_index, wd) in world_depth.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let ns = normals.next();
            let read = |pixel: &[u8]| {
                std::array::from_fn::<f32, 4, _>(|i| {
                    f32::from_ne_bytes(pixel[i * 4..i * 4 + 4].try_into().unwrap())
                })
            };
            let w = read(wd);
            let n = ns.as_deref().map_or([0.; 4], |pixel| read(pixel));
            if w.iter().chain(n.iter()).any(|v| !v.is_finite()) {
                error!(
                    "Invalid annotation pixel {pixel_index} at time {}, calibration {:?}, world/depth {w:?}, normal/class {n:?}",
                    view.time, view.calibration
                );
                return Err("non-finite float32 ground truth".into());
            }
            let hit = w[3] > 0.0;
            let alpha = if hit { 1.0 } else { 0.0 };
            if depth_enabled {
                let d = if config.z_depth {
                    w[3]
                } else {
                    (Vec3::new(w[0], w[1], w[2]) - camera_position).length()
                };
                let rgb = match config.depth_format {
                    crate::render::depth::DepthFormat::Linear => [d; 3],
                    crate::render::depth::DepthFormat::Normalized => [d / view.far; 3],
                    crate::render::depth::DepthFormat::Turbo => {
                        crate::render::depth::turbo_depth_rgb(d, view.far)
                    }
                    crate::render::depth::DepthFormat::Colorized => {
                        let z = (view.near / w[3].max(view.near)).clamp(0.0, 1.0);
                        let smooth = |x: f32| {
                            let t = x.clamp(0.0, 1.0);
                            t * t * (3.0 - 2.0 * t)
                        };
                        [
                            smooth(2.0 * z - 1.0),
                            1.0 - (z - 0.5).abs() * 2.0,
                            1.0 - smooth(2.0 * z),
                        ]
                    }
                };
                let depth = if hit {
                    [rgb[0], rgb[1], rgb[2], alpha]
                } else {
                    [0.0; 4]
                };
                if position_enabled {
                    append(&mut view.depth, depth);
                } else {
                    wd.copy_from_slice(bytemuck::bytes_of(&depth));
                }
            }
            if normal_enabled {
                ns.expect("normal output requires the normal plane")
                    .copy_from_slice(bytemuck::bytes_of(&[n[0], n[1], n[2], alpha]));
            }
            if position_enabled {
                // Context remains visible beyond the reconstruction region. Do not
                // collapse its positions onto the crop boundary: decoding must still
                // agree with depth and camera projection for every valid hit.
                let p = (Vec3::new(w[0], w[1], w[2]) - aabb.min) / range;
                let position = if hit {
                    [p.x, p.y, p.z, alpha]
                } else {
                    [0.0; 4]
                };
                wd.copy_from_slice(bytemuck::bytes_of(&position));
            }
            if semantic_enabled {
                let rgb = if hit {
                    if n[3].fract() != 0.0 {
                        return Err("fractional geometry semantic ID".into());
                    }
                    palette
                        .get(n[3] as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| format!("unknown geometry semantic ID {}", n[3]))?
                } else {
                    [0.0; 4]
                };
                append(&mut view.semantic, [rgb[0], rgb[1], rgb[2], alpha]);
            }
        }
        if position_enabled {
            view.position = world_depth;
        } else if depth_enabled {
            view.depth = world_depth;
        }
        if normal_enabled {
            view.normal = normal_semantic;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn unpack_ground_truth(
    view: &mut View,
    planes: Vec<Vec<u8>>,
    modes: &[RenderMode],
    aabb: &SceneAabb,
    config: &BevyZeroverseConfig,
) -> Result<(), String> {
    Readback {
        base: [true; 3],
        flow: false,
        visibility: false,
    }
    .unpack(view, planes, modes, aabb, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Historical scalar path is retained as a byte oracle. It allocates each
    // output separately and never mutates its source planes.
    /// Expand exact geometry attachments into the established dataset plane format.
    /// World position and axial depth are reconstructed from the same raster sample.
    fn append_only_reference(
        view: &mut View,
        planes: Vec<Vec<u8>>,
        modes: &[RenderMode],
        aabb: &SceneAabb,
        config: &BevyZeroverseConfig,
    ) -> Result<(), String> {
        if planes.len() != 3
            || planes
                .iter()
                .any(|p| p.len() != planes[0].len() || p.len() % 16 != 0)
        {
            return Err("malformed float32 geometry attachments".into());
        }
        let mut planes = planes.into_iter();
        let color = planes.next().unwrap();
        let world_depth = planes.next().unwrap();
        let normal_semantic = planes.next().unwrap();
        if modes.contains(&RenderMode::Color) {
            view.color = color;
        }
        let count = world_depth.len();
        for (mode, output) in [
            (RenderMode::Depth, &mut view.depth),
            (RenderMode::Normal, &mut view.normal),
            (RenderMode::Position, &mut view.position),
            (RenderMode::Semantic, &mut view.semantic),
        ] {
            if modes.contains(&mode) {
                output.clear();
                output.reserve(count);
            }
        }
        let range = (aabb.max - aabb.min).max(Vec3::splat(1e-5));
        let camera_position = Mat4::from_cols_array_2d(&view.world_from_view)
            .w_axis
            .truncate();
        let append = |target: &mut Vec<u8>, values: [f32; 4]| {
            target.extend_from_slice(bytemuck::cast_slice(&values));
        };
        let depth_enabled = modes.contains(&RenderMode::Depth);
        let normal_enabled = modes.contains(&RenderMode::Normal);
        let position_enabled = modes.contains(&RenderMode::Position);
        let semantic_enabled = modes.contains(&RenderMode::Semantic);
        let palette: [Option<[f32; 4]>; crate::render::semantic::SemanticLabel::ALL.len() + 1] =
            std::array::from_fn(|id| {
                crate::render::ground_truth::semantic_label(id as u32)
                    .map(|label| label.color().to_linear().to_f32_array())
            });
        for (wd, ns) in world_depth
            .as_chunks::<16>()
            .0
            .iter()
            .zip(normal_semantic.as_chunks::<16>().0.iter())
        {
            let read = |pixel: &[u8]| {
                std::array::from_fn::<f32, 4, _>(|i| {
                    f32::from_ne_bytes(pixel[i * 4..i * 4 + 4].try_into().unwrap())
                })
            };
            let w = read(wd);
            let n = read(ns);
            if w.iter().chain(n.iter()).any(|v| !v.is_finite()) {
                return Err("non-finite float32 ground truth".into());
            }
            let hit = w[3] > 0.0;
            let alpha = if hit { 1.0 } else { 0.0 };
            if depth_enabled {
                let d = if config.z_depth {
                    w[3]
                } else {
                    (Vec3::new(w[0], w[1], w[2]) - camera_position).length()
                };
                let rgb = match config.depth_format {
                    crate::render::depth::DepthFormat::Linear => [d; 3],
                    crate::render::depth::DepthFormat::Normalized => [d / view.far; 3],
                    crate::render::depth::DepthFormat::Turbo => {
                        crate::render::depth::turbo_depth_rgb(d, view.far)
                    }
                    crate::render::depth::DepthFormat::Colorized => {
                        let z = (view.near / w[3].max(view.near)).clamp(0.0, 1.0);
                        let smooth = |x: f32| {
                            let t = x.clamp(0.0, 1.0);
                            t * t * (3.0 - 2.0 * t)
                        };
                        [
                            smooth(2.0 * z - 1.0),
                            1.0 - (z - 0.5).abs() * 2.0,
                            1.0 - smooth(2.0 * z),
                        ]
                    }
                };
                append(
                    &mut view.depth,
                    if hit {
                        [rgb[0], rgb[1], rgb[2], alpha]
                    } else {
                        [0.0; 4]
                    },
                );
            }
            if normal_enabled {
                append(&mut view.normal, [n[0], n[1], n[2], alpha]);
            }
            if position_enabled {
                // Context remains visible beyond the reconstruction region. Do not
                // collapse its positions onto the crop boundary: decoding must still
                // agree with depth and camera projection for every valid hit.
                let p = (Vec3::new(w[0], w[1], w[2]) - aabb.min) / range;
                append(
                    &mut view.position,
                    if hit {
                        [p.x, p.y, p.z, alpha]
                    } else {
                        [0.0; 4]
                    },
                );
            }
            if semantic_enabled {
                let rgb = if hit {
                    if n[3].fract() != 0.0 {
                        return Err("fractional geometry semantic ID".into());
                    }
                    palette
                        .get(n[3] as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| format!("unknown geometry semantic ID {}", n[3]))?
                } else {
                    [0.0; 4]
                };
                append(&mut view.semantic, [rgb[0], rgb[1], rgb[2], alpha]);
            }
        }
        Ok(())
    }

    fn planes() -> Vec<Vec<u8>> {
        let hits = [
            [0.0_f32, 1., -2., 2.],
            [-8., 2., -10., 10.],
            [8., 7., -8., 8.],
            [-0., 0., -0., 0.],
            [1., -1., 0.5, -1.],
        ];
        let normals = [
            [0.5_f32, 1., 0.5, 1.],
            [1., 0.5, 0.5, 2.],
            [
                -0.,
                0.5,
                0.5,
                crate::render::ground_truth::semantic_id(
                    &crate::render::semantic::SemanticLabel::Plant,
                ) as f32,
            ],
            [-0., 0., 0.5, 0.],
            [0., -0., 0.5, 0.],
        ];
        vec![
            (0..hits.len() * 16).map(|i| i as u8).collect(),
            bytemuck::cast_slice(&hits).to_vec(),
            bytemuck::cast_slice(&normals).to_vec(),
        ]
    }

    fn view() -> View {
        View {
            color: vec![3, 5, 7],
            depth: vec![11, 13],
            normal: vec![17],
            position: vec![19, 23],
            semantic: vec![29, 31],
            world_from_view: Mat4::from_translation(Vec3::new(1., 2., 3.)).to_cols_array_2d(),
            near: 0.1,
            far: 50.,
            ..default()
        }
    }

    #[test]
    fn equal_sized_flow_and_visibility_banks_are_not_interchangeable() {
        use crate::render::ground_truth::GroundTruthCamera;
        let mut images = Assets::default();
        for flow in [false, true] {
            for visibility in [false, true] {
                let mut camera = GroundTruthCamera::new(&mut images, UVec2::ONE);
                let mut sources = vec![
                    Handle::default(),
                    camera.world_depth.clone(),
                    camera.normal_semantic.clone(),
                ];
                if flow {
                    sources.push(camera.enable_flow(&mut images));
                }
                if visibility {
                    sources.push(camera.enable_co_visibility(&mut images, UVec2::ONE));
                }
                let depth = Readback::for_modes(&[RenderMode::Position, RenderMode::Depth]);
                let normal = Readback::for_modes(&[RenderMode::Semantic]);
                let motion =
                    Readback::for_modes(&[RenderMode::MotionVectors, RenderMode::OpticalFlow]);
                let overlap = Readback::for_modes(&[RenderMode::CoVisibility]);
                assert!(depth.matches(&sources, Some(&camera)));
                assert_eq!(depth.indices(sources.len()), [1]);
                assert_eq!(normal.indices(sources.len()), [1, 2]);
                assert_eq!(motion.matches(&sources, Some(&camera)), flow);
                assert_eq!(overlap.matches(&sources, Some(&camera)), visibility);
                if flow {
                    assert_eq!(motion.indices(sources.len()), [3]);
                }
                if visibility {
                    assert_eq!(overlap.indices(sources.len()), [3 + usize::from(flow)]);
                }
                sources.swap(1, 2);
                assert!(!depth.matches(&sources, Some(&camera)));
            }
        }
    }

    #[test]
    fn compact_geometry_rejects_missing_malformed_and_nonfinite_required_data() {
        let aabb = SceneAabb {
            min: -Vec3::ONE,
            max: Vec3::ONE,
        };
        let modes = [RenderMode::Depth];
        let plan = Readback::for_modes(&modes);
        let mut invalid = vec![0; 16];
        invalid[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
        for bad in [
            vec![],
            vec![vec![0; 15]],
            vec![vec![0; 16]; 2],
            vec![invalid],
        ] {
            assert!(plan
                .unpack(&mut view(), bad, &modes, &aabb, &default())
                .is_err());
        }
    }

    #[test]
    fn every_taxonomy_class_decodes_to_its_exact_render_palette() {
        for label in crate::render::semantic::SemanticLabel::ALL {
            let wd = [0_f32, 0., -2., 2.];
            let ns = [
                0.5_f32,
                1.,
                0.5,
                crate::render::ground_truth::semantic_id(label) as f32,
            ];
            let mut output = view();
            unpack_ground_truth(
                &mut output,
                vec![
                    vec![0; 16],
                    bytemuck::cast_slice(&wd).to_vec(),
                    bytemuck::cast_slice(&ns).to_vec(),
                ],
                &[RenderMode::Semantic],
                &SceneAabb {
                    min: -Vec3::ONE,
                    max: Vec3::ONE,
                },
                &default(),
            )
            .unwrap();
            assert_eq!(
                output.semantic,
                bytemuck::cast_slice::<f32, u8>(&label.color().to_linear().to_f32_array()),
                "{}",
                label.as_str()
            );
        }
    }

    #[test]
    fn reused_ground_truth_matches_scalar_bytes_for_every_mode_subset() {
        let aabb = SceneAabb {
            min: Vec3::new(-2., 0., -3.),
            max: Vec3::new(2., 4., 3.),
        };
        let available = [
            RenderMode::Color,
            RenderMode::Depth,
            RenderMode::Normal,
            RenderMode::Position,
            RenderMode::Semantic,
        ];
        for bits in 0..1usize << available.len() {
            let modes: Vec<_> = available
                .iter()
                .enumerate()
                .filter(|(i, _)| bits & (1 << i) != 0)
                .map(|(_, mode)| mode.clone())
                .collect();
            for z_depth in [false, true] {
                for depth_format in [
                    crate::render::depth::DepthFormat::Linear,
                    crate::render::depth::DepthFormat::Normalized,
                    crate::render::depth::DepthFormat::Colorized,
                    crate::render::depth::DepthFormat::Turbo,
                ] {
                    let config = BevyZeroverseConfig {
                        z_depth,
                        depth_format,
                        ..default()
                    };
                    for source in [planes(), vec![vec![], vec![], vec![]]] {
                        let mut expected = view();
                        let mut actual = expected.clone();
                        let reference = append_only_reference(
                            &mut expected,
                            source.clone(),
                            &modes,
                            &aabb,
                            &config,
                        );
                        let plan = Readback::for_modes(&modes);
                        let indices = plan.indices(3);
                        let compact = if indices.is_empty() && !modes.is_empty() {
                            source.clone()
                        } else {
                            indices.into_iter().map(|i| source[i].clone()).collect()
                        };
                        let mut selected = view();
                        assert_eq!(
                            plan.unpack(&mut selected, compact, &modes, &aabb, &config),
                            reference
                        );
                        assert_eq!(selected, expected, "selected outputs differ at bits={bits}");
                        let reused =
                            unpack_ground_truth(&mut actual, source, &modes, &aabb, &config);
                        assert_eq!(reused, reference);
                        assert_eq!(
                            actual, expected,
                            "bits={bits}, z_depth={z_depth}, depth={depth_format:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn output_ownership_reuses_consumed_geometry_allocations() {
        let aabb = SceneAabb {
            min: -Vec3::ONE,
            max: Vec3::ONE,
        };
        for position in [false, true] {
            let source = planes();
            let world_pointer = source[1].as_ptr();
            let normal_pointer = source[2].as_ptr();
            let mut modes = vec![RenderMode::Depth, RenderMode::Normal];
            if position {
                modes.push(RenderMode::Position);
            }
            let mut actual = view();
            unpack_ground_truth(&mut actual, source, &modes, &aabb, &default()).unwrap();
            assert_eq!(
                if position {
                    actual.position.as_ptr()
                } else {
                    actual.depth.as_ptr()
                },
                world_pointer
            );
            assert_eq!(actual.normal.as_ptr(), normal_pointer);
        }
    }

    #[test]
    fn malformed_and_nonfinite_ground_truth_keep_their_rejection_contract() {
        let aabb = SceneAabb {
            min: -Vec3::ONE,
            max: Vec3::ONE,
        };
        let modes = [
            RenderMode::Depth,
            RenderMode::Normal,
            RenderMode::Position,
            RenderMode::Semantic,
        ];
        let mut invalid = vec![
            vec![],
            vec![vec![0; 16]; 2],
            vec![vec![0; 17]; 3],
            vec![vec![0; 16], vec![0; 16], vec![0; 15]],
        ];
        for (plane, pixel, field, value) in [
            (1, 0, 0, f32::NAN),
            (2, 3, 2, f32::INFINITY),
            (2, 0, 3, 0.5),
            (2, 0, 3, 0.),
            (
                2,
                0,
                3,
                crate::render::semantic::SemanticLabel::ALL.len() as f32 + 1.,
            ),
        ] {
            let mut source = planes();
            let offset = pixel * 16 + field * 4;
            source[plane][offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            invalid.push(source);
        }
        for source in invalid {
            let expected =
                append_only_reference(&mut view(), source.clone(), &modes, &aabb, &default());
            let actual = unpack_ground_truth(&mut view(), source, &modes, &aabb, &default());
            assert!(expected.is_err());
            assert_eq!(actual, expected);
        }
        // Unsupported semantic IDs are checked only when semantic output is
        // requested; all finite channels are still checked for RGB-only capture.
        let mut source = planes();
        source[2][12..16].copy_from_slice(
            &(crate::render::semantic::SemanticLabel::ALL.len() as f32 + 1.).to_ne_bytes(),
        );
        assert!(
            unpack_ground_truth(&mut view(), source, &[RenderMode::Color], &aabb, &default())
                .is_ok()
        );
    }
}
