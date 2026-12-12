use std::{
    borrow::Cow,
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as ContextExt, Result, anyhow, ensure};
use bytemuck::cast_slice;
use safetensors::{Dtype, SafeTensors, serialize, tensor::TensorView};
use serde_json;

pub(crate) mod native;

use crate::{compression::Compression, dataset::ZeroverseSample};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorCodec {
    #[default]
    Jpeg,
    Raw,
}

#[allow(clippy::type_complexity)]
type OvoxelTuple = ([u32; 3], [u8; 3], u8, [u8; 4], u16);

pub(crate) struct TensorData {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl TensorData {
    pub(crate) fn new(
        name: impl Into<String>,
        dtype: Dtype,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            data,
        }
    }
}

#[allow(dead_code)]
struct OvoxelTensorData {
    coords: Vec<u32>,
    dual: Vec<u8>,
    intersected: Vec<u8>,
    base_color: Vec<u8>,
    semantic: Vec<u16>,
    semantic_label_offsets: Vec<i64>,
    semantic_labels: Vec<u8>,
    offsets: Vec<i64>,
    resolution: Vec<u32>,
    aabb: Vec<f32>,
    batch: usize,
}

fn coords_sorted(coords: &[[u32; 3]]) -> bool {
    coords.windows(2).all(|w| w[0] <= w[1])
}

fn decode_ovoxel_coords(tensor: &TensorView<'_>) -> Option<Vec<[u32; 3]>> {
    match tensor.dtype() {
        Dtype::U8 => {
            let raw: &[[u8; 3]] = cast_slice(tensor.data());
            let mut out = Vec::with_capacity(raw.len());
            for coord in raw {
                out.push([coord[0] as u32, coord[1] as u32, coord[2] as u32]);
            }
            Some(out)
        }
        Dtype::U16 => {
            let raw: &[[u16; 3]] = cast_slice(tensor.data());
            let mut out = Vec::with_capacity(raw.len());
            for coord in raw {
                out.push([coord[0] as u32, coord[1] as u32, coord[2] as u32]);
            }
            Some(out)
        }
        Dtype::U32 => {
            let raw: &[[u32; 3]] = cast_slice(tensor.data());
            Some(raw.to_vec())
        }
        _ => None,
    }
}

fn decode_ovoxel_semantics(tensor: Option<&TensorView<'_>>, default_len: usize) -> Vec<u16> {
    let Some(tensor) = tensor else {
        return vec![0; default_len];
    };
    match tensor.dtype() {
        Dtype::U8 => {
            let raw: &[u8] = cast_slice(tensor.data());
            raw.iter().map(|v| *v as u16).collect()
        }
        Dtype::U16 => {
            let raw: &[u16] = cast_slice(tensor.data());
            raw.to_vec()
        }
        _ => vec![0; default_len],
    }
}

pub(crate) fn build_tensor_views<'a>(
    tensors: &'a [TensorData],
) -> Result<Vec<(&'a str, TensorView<'a>)>> {
    let mut views = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let view = TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.data)?;
        views.push((tensor.name.as_str(), view));
    }
    Ok(views)
}

#[allow(dead_code)]
fn push_ovoxel_tensors(tensors: &mut Vec<TensorData>, data: OvoxelTensorData) -> Result<()> {
    let OvoxelTensorData {
        coords,
        dual,
        intersected,
        base_color,
        semantic,
        semantic_label_offsets,
        semantic_labels,
        offsets,
        resolution,
        aabb,
        batch,
    } = data;

    let dual_len = dual.len();
    let coords_len = coords.len();
    let max_coord = coords.iter().copied().max().unwrap_or(0);
    let coord_dtype = if max_coord <= u8::MAX as u32 {
        Dtype::U8
    } else if max_coord <= u16::MAX as u32 {
        Dtype::U16
    } else {
        Dtype::U32
    };
    let coord_bytes = match coord_dtype {
        Dtype::U8 => coords.iter().map(|v| *v as u8).collect(),
        Dtype::U16 => {
            let coords_u16: Vec<u16> = coords.iter().map(|v| *v as u16).collect();
            cast_slice(&coords_u16).to_vec()
        }
        Dtype::U32 => cast_slice(&coords).to_vec(),
        _ => Vec::new(),
    };
    let max_semantic = semantic.iter().copied().max().unwrap_or(0);
    anyhow::ensure!(
        max_semantic < 256,
        "ovoxel semantic id {} exceeds u8 range",
        max_semantic
    );
    let semantic_u8: Vec<u8> = semantic.iter().map(|s| *s as u8).collect();

    tensors.push(TensorData {
        name: "ovoxel_coords".to_string(),
        dtype: coord_dtype,
        shape: vec![coords_len / 3, 3],
        data: coord_bytes,
    });
    tensors.push(TensorData {
        name: "ovoxel_dual_vertices".to_string(),
        dtype: Dtype::U8,
        shape: vec![dual_len / 3, 3],
        data: dual,
    });
    tensors.push(TensorData {
        name: "ovoxel_intersected".to_string(),
        dtype: Dtype::U8,
        shape: vec![intersected.len()],
        data: intersected,
    });
    tensors.push(TensorData {
        name: "ovoxel_base_color".to_string(),
        dtype: Dtype::U8,
        shape: vec![base_color.len() / 4, 4],
        data: base_color,
    });
    tensors.push(TensorData {
        name: "ovoxel_semantic".to_string(),
        dtype: Dtype::U8,
        shape: vec![semantic_u8.len()],
        data: semantic_u8,
    });
    tensors.push(TensorData {
        name: "ovoxel_semantic_label_offsets".to_string(),
        dtype: Dtype::I64,
        shape: vec![batch, 2],
        data: cast_slice(&semantic_label_offsets).to_vec(),
    });
    tensors.push(TensorData {
        name: "ovoxel_semantic_labels".to_string(),
        dtype: Dtype::U8,
        shape: vec![semantic_labels.len()],
        data: semantic_labels,
    });
    tensors.push(TensorData {
        name: "ovoxel_offsets".to_string(),
        dtype: Dtype::I64,
        shape: vec![batch, 2],
        data: cast_slice(&offsets).to_vec(),
    });
    tensors.push(TensorData {
        name: "ovoxel_resolution".to_string(),
        dtype: Dtype::U32,
        shape: vec![batch],
        data: cast_slice(&resolution).to_vec(),
    });
    tensors.push(TensorData {
        name: "ovoxel_aabb".to_string(),
        dtype: Dtype::F32,
        shape: vec![batch, 2, 3],
        data: cast_slice(&aabb).to_vec(),
    });
    Ok(())
}

/// Borrow native packed float32 capture planes. Legacy byte/pitched inputs are
/// converted into owned storage, preserving the existing dataset contract.
pub(crate) fn decode_rgba_bytes(bytes: &[u8], width: u32, height: u32) -> Result<Cow<'_, [f32]>> {
    if bytes.is_empty() {
        return Ok(Cow::Borrowed(&[]));
    }

    let pixels = width as usize * height as usize;
    let expected_u8 = pixels * 4;
    let expected_f32 = expected_u8 * 4;

    if bytes.len() == expected_f32 {
        return Ok(match bytemuck::try_cast_slice(bytes) {
            Ok(floats) => Cow::Borrowed(floats),
            Err(_) => Cow::Owned(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|value| f32::from_ne_bytes(*value))
                    .collect(),
            ),
        });
    }

    if bytes.len() == expected_u8 {
        return Ok(Cow::Owned(
            bytes.iter().map(|b| *b as f32 / 255.0).collect(),
        ));
    }

    let height_usize = height as usize;
    if height_usize > 0 && bytes.len().checked_rem(height_usize) == Some(0) {
        let row_bytes = bytes.len() / height_usize;

        // Handle pitched float rows (e.g. GPU copies aligned to 256 bytes).
        let float_row = width as usize * 4 * 4;
        if row_bytes >= float_row && row_bytes.checked_rem(4) == Some(0) {
            let mut out = Vec::with_capacity(pixels * 4);
            for row in 0..height_usize {
                let start = row * row_bytes;
                let end = start + float_row;
                let slice = &bytes[start..end];
                // Pitched legacy rows may begin at an unaligned byte offset.
                out.extend(
                    slice
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|value| f32::from_ne_bytes(*value)),
                );
            }
            if out.len() == pixels * 4 {
                return Ok(Cow::Owned(out));
            }
        }

        // Handle pitched u8 rows.
        let u8_row = width as usize * 4;
        if row_bytes >= u8_row {
            let mut out = Vec::with_capacity(pixels * 4);
            for row in 0..height_usize {
                let start = row * row_bytes;
                let end = start + u8_row;
                let slice = &bytes[start..end];
                out.extend(slice.iter().map(|b| *b as f32 / 255.0));
            }
            if out.len() == pixels * 4 {
                return Ok(Cow::Owned(out));
            }
        }
    }

    Err(anyhow!(
        "unexpected rgba byte length {} for {}x{}",
        bytes.len(),
        width,
        height
    ))
}

pub(crate) fn encode_jpeg_from_rgba_f32(rgba: &[f32], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for chunk in rgba.as_chunks::<4>().0.iter() {
        for c in chunk.iter().take(3) {
            let v = c.clamp(0.0, 1.0);
            rgb.push((v * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    let image =
        image::RgbImage::from_raw(width, height, rgb).context("failed to build rgb image")?;
    let mut buf = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 75);
    encoder.encode_image(&image)?;
    Ok(buf)
}

pub(crate) fn decode_jpeg_to_rgba_f32(bytes: &[u8]) -> Result<(u32, u32, Vec<f32>)> {
    let dyn_img = image::load_from_memory(bytes)?;
    let rgb = dyn_img.to_rgb8();
    let (width, height) = rgb.dimensions();
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for chunk in rgb.into_raw().as_chunks::<3>().0.iter() {
        for c in chunk {
            out.push(*c as f32 / 255.0);
        }
        out.push(1.0); // alpha
    }
    Ok((width, height, out))
}

pub(crate) fn normalize_hdr_image_tonemap(
    data: &mut [f32],
    steps: usize,
    view_dim: usize,
    height: usize,
    width: usize,
    channels: usize,
) {
    if data.is_empty() || channels == 0 {
        return;
    }

    let stride_view = height * width * channels;
    let stride_step = view_dim * stride_view;

    for v in data.iter_mut() {
        *v = *v / (1.0 + *v);
    }

    let mut min_vals = vec![f32::INFINITY; steps * channels];
    let mut max_vals = vec![f32::NEG_INFINITY; steps * channels];

    for t in 0..steps {
        for v in 0..view_dim {
            let base = t * stride_step + v * stride_view;
            let slice = &data[base..base + stride_view];
            for i in 0..(height * width) {
                for c in 0..channels {
                    let val = slice[i * channels + c];
                    let idx = t * channels + c;
                    if val < min_vals[idx] {
                        min_vals[idx] = val;
                    }
                    if val > max_vals[idx] {
                        max_vals[idx] = val;
                    }
                }
            }
        }
    }

    for t in 0..steps {
        for v in 0..view_dim {
            let base = t * stride_step + v * stride_view;
            let slice = &mut data[base..base + stride_view];
            for i in 0..(height * width) {
                for c in 0..channels {
                    let idx = t * channels + c;
                    let range = (max_vals[idx] - min_vals[idx]).max(1e-8);
                    let val = slice[i * channels + c];
                    slice[i * channels + c] = (val - min_vals[idx]) / range;
                }
            }
        }
    }
}

pub fn save_chunk(
    samples: &[ZeroverseSample],
    output_dir: impl AsRef<Path>,
    chunk_index: usize,
    compression: Compression,
    width: u32,
    height: u32,
    export_ovoxel: bool,
) -> Result<PathBuf> {
    save_chunk_with_codec(
        samples,
        output_dir,
        chunk_index,
        compression,
        width,
        height,
        export_ovoxel,
        ColorCodec::Jpeg,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn save_chunk_with_codec(
    samples: &[ZeroverseSample],
    output_dir: impl AsRef<Path>,
    chunk_index: usize,
    compression: Compression,
    width: u32,
    height: u32,
    export_ovoxel: bool,
    color_codec: ColorCodec,
) -> Result<PathBuf> {
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;

    let file_name = format!("{chunk_index:06}.{}", compression.extension());
    let path = output_dir.join(file_name);
    anyhow::ensure!(
        !path.exists(),
        "refusing to overwrite existing chunk {}",
        path.display()
    );

    let b = samples.len();
    anyhow::ensure!(b > 0, "cannot write an empty chunk");
    let first = &samples[0];
    anyhow::ensure!(
        first.view_dim > 0
            && !first.views.is_empty()
            && first.views.len().is_multiple_of(first.view_dim as usize),
        "sample views must contain complete camera/timestep groups"
    );
    anyhow::ensure!(
        samples
            .iter()
            .all(|sample| sample.view_dim == first.view_dim
                && sample.views.len() == first.views.len()),
        "every sample in a chunk must have identical camera/timestep dimensions"
    );
    for (name, channel) in [
        ("color", 0),
        ("depth", 1),
        ("normal", 2),
        ("semantic", 3),
        ("position", 4),
        ("optical_flow", 5),
        ("motion_vectors", 6),
        ("co_visibility", 7),
    ] {
        let present: Vec<bool> = samples
            .iter()
            .flat_map(|sample| &sample.views)
            .map(|view| {
                ![
                    &view.color,
                    &view.depth,
                    &view.normal,
                    &view.semantic,
                    &view.position,
                    &view.optical_flow,
                    &view.motion_vectors,
                    &view.co_visibility,
                ][channel]
                    .is_empty()
            })
            .collect();
        anyhow::ensure!(
            present.iter().all(|value| *value == present[0]),
            "{name} must be present for every view or absent for every view"
        );
    }
    let view_dim = samples
        .first()
        .map(|s| s.view_dim as usize)
        .unwrap_or(0)
        .max(1);
    let steps = samples
        .first()
        .map(|s| s.views.len() / view_dim)
        .unwrap_or(0)
        .max(1);

    let native = crate::calibration::native_formats(samples);
    let fallback = [width, height];
    let [width, height] = if native {
        first.views[0].image_size(fallback)
    } else {
        fallback
    };
    let mixed = native
        && samples
            .iter()
            .flat_map(|s| &s.views)
            .any(|v| v.image_size(fallback) != [width, height]);
    let color_shape: [i64; 6] = [
        b as i64,
        steps as i64,
        view_dim as i64,
        height as i64,
        width as i64,
        3,
    ];

    let mut tensors: Vec<TensorData> = Vec::new();
    tensors.extend(crate::calibration::encode(
        samples,
        &[b, steps, view_dim],
        (!mixed).then_some([width, height]),
    )?);
    tensors.push(TensorData {
        name: "annotation_precision".into(),
        dtype: Dtype::U8,
        shape: vec![samples.len()],
        data: samples
            .iter()
            .map(|sample| match sample.annotation_precision {
                bevy_zeroverse::sample::AnnotationPrecision::Float16Hdr => 0,
                bevy_zeroverse::sample::AnnotationPrecision::Float32Geometry => 1,
            })
            .collect(),
    });
    tensors.push(TensorData {
        name: "annotation_glass".into(),
        dtype: Dtype::U8,
        shape: vec![samples.len()],
        data: samples
            .iter()
            .map(|s| match s.annotation_glass {
                bevy_zeroverse::render::glass::AnnotationGlass::Surface => 0,
                bevy_zeroverse::render::glass::AnnotationGlass::Through => 1,
            })
            .collect(),
    });
    for (i, sample) in samples.iter().enumerate() {
        if let Some(sampling) = &sample.sampling {
            sampling.validate().map_err(anyhow::Error::msg)?;
            let data = serde_json::to_vec(sampling)?;
            tensors.push(TensorData {
                name: format!("capture_sampling_{i}"),
                dtype: Dtype::U8,
                shape: vec![data.len()],
                data,
            });
        }
        if let Some(metadata) = &sample.indoor_render_metadata {
            let data = serde_json::to_vec(metadata)?;
            tensors.push(TensorData {
                name: format!("indoor_render_metadata_{i}"),
                dtype: Dtype::U8,
                shape: vec![data.len()],
                data,
            });
        }
        if let Some(manifest) = &sample.indoor {
            let data = serde_json::to_vec(manifest)?;
            tensors.push(TensorData {
                name: format!("indoor_manifest_{i}"),
                dtype: Dtype::U8,
                shape: vec![data.len()],
                data,
            });
        }
    }
    let encodings: Vec<u8> = samples
        .iter()
        .map(|s| {
            if s.color_encoding == bevy_zeroverse::render::color::ColorEncoding::Legacy {
                0
            } else if s.color_encoding == bevy_zeroverse::render::color::ColorEncoding::LinearHdr
                && color_codec == ColorCodec::Raw
            {
                3
            } else {
                2
            }
        })
        .collect();
    tensors.push(TensorData {
        name: "color_encoding".into(),
        dtype: Dtype::U8,
        shape: vec![encodings.len()],
        data: encodings,
    });

    let mut color_entries: Vec<(String, Vec<u8>)> = Vec::new();

    let view_count = steps * view_dim;
    let pixel_count = (height * width) as usize;
    let total_views = b * view_count;
    let mut raw_color: Option<Vec<f32>> = None;
    let mut depth: Option<Vec<f32>> = None;
    let mut normal: Option<Vec<f32>> = None;
    let mut semantic: Option<Vec<f32>> = None;
    let mut position: Option<Vec<f32>> = None;
    let mut world_from_view: Vec<f32> = Vec::new();
    let mut fovy = Vec::new();
    let mut near = Vec::new();
    let mut far = Vec::new();
    let mut time = Vec::new();
    let mut aabb: Vec<f32> = Vec::new();
    // O-Voxel accumulation (batched with offsets)
    let mut ov_coords: Vec<u32> = Vec::new();
    let mut ov_dual: Vec<u8> = Vec::new();
    let mut ov_intersect: Vec<u8> = Vec::new();
    let mut ov_base: Vec<u8> = Vec::new();
    let mut ov_semantic: Vec<u16> = Vec::new();
    let mut ov_semantic_label_offsets: Vec<i64> = Vec::with_capacity(samples.len() * 2);
    let mut ov_semantic_labels: Vec<u8> = Vec::new();
    let mut ov_offsets: Vec<i64> = Vec::with_capacity(samples.len() * 2);
    let mut ov_resolution: Vec<u32> = Vec::with_capacity(samples.len());
    let mut ov_aabb: Vec<f32> = Vec::with_capacity(samples.len() * 6);
    // Object OBB accumulation
    let mut class_to_idx: HashMap<String, i64> = HashMap::new();
    let mut class_names: Vec<String> = Vec::new();
    let mut max_obbs = 0usize;
    for sample in samples.iter() {
        max_obbs = max_obbs.max(sample.object_obbs.len());
        for obb in &sample.object_obbs {
            if !class_to_idx.contains_key(&obb.class_name) {
                let idx = class_to_idx.len() as i64;
                class_to_idx.insert(obb.class_name.clone(), idx);
                class_names.push(obb.class_name.clone());
            }
        }
    }

    let mut obb_center: Vec<f32> = vec![0.0; b * max_obbs * 3];
    let mut obb_scale: Vec<f32> = vec![0.0; b * max_obbs * 3];
    let mut obb_rotation: Vec<f32> = vec![0.0; b * max_obbs * 4];
    let mut obb_class_idx: Vec<i64> = vec![-1; b * max_obbs];
    let mut obb_instance_ids: Vec<i64> = vec![-1; b * max_obbs];

    // Human pose accumulation
    let mut max_humans = 0usize;
    let mut bone_count = 0usize;
    let mut bone_names: Vec<String> = Vec::new();
    let mut bone_parents: Vec<i64> = Vec::new();
    let pose_steps = steps;
    for sample in samples.iter() {
        bone_count = bone_count.max(sample.human_bone_names.len());
        for step in &sample.human_pose_steps {
            max_humans = max_humans.max(step.len());
            for pose in step {
                bone_count = bone_count.max(pose.bone_positions.len());
                bone_count = bone_count.max(pose.bone_rotations.len());
            }
        }
        if bone_names.is_empty() && !sample.human_bone_names.is_empty() {
            bone_names = sample.human_bone_names.clone();
            bone_parents = sample.human_bone_parents.clone();
        }
    }
    if bone_count < bone_names.len() {
        bone_count = bone_names.len();
    }

    let mut pose_positions: Vec<f32> = vec![0.0; b * pose_steps * max_humans * bone_count * 3];
    let mut pose_rotations: Vec<f32> = vec![0.0; b * pose_steps * max_humans * bone_count * 4];

    for (sample_idx, sample) in samples.iter().enumerate() {
        assert_eq!(
            sample.views.len(),
            view_dim * steps,
            "sample views len mismatch expected view_dim*steps"
        );

        let mut sample_color: Option<Vec<f32>> = None;

        for (local_idx, view) in sample.views.iter().enumerate() {
            let t = local_idx / view_dim;
            let v = local_idx % view_dim;

            if !mixed {
                if !view.color.is_empty() {
                    let rgba_f32 = decode_rgba_bytes(&view.color, width, height)
                        .context("failed to parse color")?;
                    let pixel_count = (height * width) as usize;
                    let (color_buf, base) = if color_codec == ColorCodec::Raw {
                        (
                            raw_color
                                .get_or_insert_with(|| vec![0.0; total_views * pixel_count * 3]),
                            (sample_idx * view_count + local_idx) * pixel_count * 3,
                        )
                    } else {
                        (
                            sample_color
                                .get_or_insert_with(|| vec![0.0; view_count * pixel_count * 3]),
                            local_idx * pixel_count * 3,
                        )
                    };
                    for i in 0..pixel_count {
                        let src = i * 4;
                        let dst = base + i * 3;
                        color_buf[dst] = rgba_f32[src];
                        color_buf[dst + 1] = rgba_f32[src + 1];
                        color_buf[dst + 2] = rgba_f32[src + 2];
                    }
                }

                if !view.depth.is_empty() {
                    let rgba = decode_rgba_bytes(&view.depth, width, height)
                        .context("failed to parse depth")?;
                    let depth_buf =
                        depth.get_or_insert_with(|| vec![0.0; total_views * pixel_count]);
                    let base = (sample_idx * view_count + t * view_dim + v) * pixel_count;
                    for (i, chunk) in rgba.as_chunks::<4>().0.iter().enumerate() {
                        depth_buf[base + i] = chunk[0];
                    }
                }

                if !view.normal.is_empty() {
                    let rgba = decode_rgba_bytes(&view.normal, width, height)
                        .context("failed to parse normal")?;
                    let normal_buf =
                        normal.get_or_insert_with(|| vec![0.0; total_views * pixel_count * 3]);
                    let base = (sample_idx * view_count + t * view_dim + v) * pixel_count * 3;
                    for (i, chunk) in rgba.as_chunks::<4>().0.iter().enumerate() {
                        let dst = base + i * 3;
                        normal_buf[dst] = chunk[0];
                        normal_buf[dst + 1] = chunk[1];
                        normal_buf[dst + 2] = chunk[2];
                    }
                }

                if !view.semantic.is_empty() {
                    let rgba = decode_rgba_bytes(&view.semantic, width, height)
                        .context("failed to parse semantic")?;
                    let semantic_buf =
                        semantic.get_or_insert_with(|| vec![0.0; total_views * pixel_count * 3]);
                    let base = (sample_idx * view_count + t * view_dim + v) * pixel_count * 3;
                    for (i, chunk) in rgba.as_chunks::<4>().0.iter().enumerate() {
                        let dst = base + i * 3;
                        semantic_buf[dst] = chunk[0];
                        semantic_buf[dst + 1] = chunk[1];
                        semantic_buf[dst + 2] = chunk[2];
                    }
                }

                if !view.position.is_empty() {
                    let rgba = decode_rgba_bytes(&view.position, width, height)
                        .context("failed to parse position")?;
                    let position_buf =
                        position.get_or_insert_with(|| vec![0.0; total_views * pixel_count * 3]);
                    let base = (sample_idx * view_count + t * view_dim + v) * pixel_count * 3;
                    for (i, chunk) in rgba.as_chunks::<4>().0.iter().enumerate() {
                        let dst = base + i * 3;
                        position_buf[dst] = chunk[0];
                        position_buf[dst + 1] = chunk[1];
                        position_buf[dst + 2] = chunk[2];
                    }
                }
            }
            world_from_view.extend_from_slice(cast_slice(&view.world_from_view));
            fovy.push(view.fovy);
            near.push(view.near);
            far.push(view.far);
            time.push(view.time);
        }

        let color = if color_codec == ColorCodec::Raw {
            let start = sample_idx * view_count * pixel_count * 3;
            raw_color
                .as_mut()
                .map(|raw| &mut raw[start..start + view_count * pixel_count * 3])
        } else {
            sample_color.as_deref_mut()
        };
        if let Some(color) = color {
            match sample.color_encoding {
                bevy_zeroverse::render::color::ColorEncoding::Legacy => {
                    normalize_hdr_image_tonemap(
                        color,
                        steps,
                        view_dim,
                        height as usize,
                        width as usize,
                        3,
                    );
                }
                bevy_zeroverse::render::color::ColorEncoding::LinearHdr
                    if color_codec == ColorCodec::Raw => {}
                bevy_zeroverse::render::color::ColorEncoding::TonemappedLinear
                | bevy_zeroverse::render::color::ColorEncoding::LinearHdr => color
                    .iter_mut()
                    .for_each(|v| *v = bevy_zeroverse::render::color::linear_to_srgb(*v)),
                bevy_zeroverse::render::color::ColorEncoding::Srgb => (),
            }

            if color_codec == ColorCodec::Jpeg {
                let pixel_count = (height * width) as usize;
                for local_idx in 0..(view_dim * steps) {
                    let base = local_idx * pixel_count * 3;
                    let mut rgba = Vec::with_capacity(pixel_count * 4);
                    for i in 0..pixel_count {
                        let src = base + i * 3;
                        rgba.extend_from_slice(&[color[src], color[src + 1], color[src + 2], 1.0]);
                    }

                    let global_idx = sample_idx * view_dim * steps + local_idx;
                    let jpg = encode_jpeg_from_rgba_f32(&rgba, width, height)?;
                    color_entries.push((format!("color_jpg_{global_idx}"), jpg));
                }
            }
        }

        aabb.extend_from_slice(cast_slice(&sample.aabb));

        if export_ovoxel {
            if let Some(ref ov) = sample.ovoxel {
                let start = (ov_coords.len() / 3) as i64;
                debug_assert_eq!(ov.coords.len(), ov.dual_vertices.len());
                debug_assert_eq!(ov.coords.len(), ov.intersected.len());
                debug_assert_eq!(ov.coords.len(), ov.base_color.len());
                debug_assert_eq!(ov.coords.len(), ov.semantics.len());
                anyhow::ensure!(
                    ov.semantic_labels.len() < 256,
                    "ovoxel semantic label count {} exceeds u8 range",
                    ov.semantic_labels.len()
                );
                let max_semantic = ov.semantics.iter().copied().max().unwrap_or(0);
                anyhow::ensure!(
                    max_semantic < 256,
                    "ovoxel semantic id {} exceeds u8 range",
                    max_semantic
                );

                if coords_sorted(&ov.coords) {
                    let len = ov.coords.len() as i64;
                    ov_offsets.extend_from_slice(&[start, len]);

                    ov_coords.reserve(ov.coords.len() * 3);
                    ov_dual.reserve(ov.dual_vertices.len() * 3);
                    ov_intersect.reserve(ov.intersected.len());
                    ov_base.reserve(ov.base_color.len() * 4);
                    ov_semantic.reserve(ov.semantics.len());

                    for c in &ov.coords {
                        ov_coords.extend_from_slice(c);
                    }
                    for d in &ov.dual_vertices {
                        ov_dual.extend_from_slice(d);
                    }
                    ov_intersect.extend_from_slice(&ov.intersected);
                    for bc in &ov.base_color {
                        ov_base.extend_from_slice(bc);
                    }
                    ov_semantic.extend_from_slice(&ov.semantics);
                } else {
                    let mut zipped: Vec<OvoxelTuple> = ov
                        .coords
                        .iter()
                        .zip(ov.dual_vertices.iter())
                        .zip(ov.intersected.iter())
                        .zip(ov.base_color.iter())
                        .zip(ov.semantics.iter())
                        .map(|((((c, d), i), bc), s)| (*c, *d, *i, *bc, *s))
                        .collect();
                    zipped.sort_unstable_by_key(|a| a.0);

                    let len = zipped.len() as i64;
                    ov_offsets.extend_from_slice(&[start, len]);

                    ov_coords.reserve(zipped.len() * 3);
                    ov_dual.reserve(zipped.len() * 3);
                    ov_intersect.reserve(zipped.len());
                    ov_base.reserve(zipped.len() * 4);
                    ov_semantic.reserve(zipped.len());

                    for (c, d, i, bc, s) in zipped {
                        ov_coords.extend_from_slice(&c);
                        ov_dual.extend_from_slice(&d);
                        ov_intersect.push(i);
                        ov_base.extend_from_slice(&bc);
                        ov_semantic.push(s);
                    }
                }

                ov_resolution.push(ov.resolution);
                for row in ov.aabb {
                    ov_aabb.extend_from_slice(&row);
                }

                let label_bytes = serde_json::to_vec(&ov.semantic_labels).unwrap_or_default();
                let lbl_start = ov_semantic_labels.len() as i64;
                let lbl_len = label_bytes.len() as i64;
                ov_semantic_label_offsets.extend_from_slice(&[lbl_start, lbl_len]);
                ov_semantic_labels.extend(label_bytes);
            } else {
                // Keep alignment with placeholder offsets and metadata.
                ov_offsets.extend_from_slice(&[(ov_coords.len() / 3) as i64, 0]);
                ov_resolution.push(0);
                ov_aabb.extend_from_slice(&[0.0; 6]);
                ov_semantic_label_offsets.extend_from_slice(&[ov_semantic_labels.len() as i64, 0]);
            }
        }

        if max_obbs > 0 {
            for (local_idx, obb) in sample.object_obbs.iter().take(max_obbs).enumerate() {
                let base = sample_idx * max_obbs + local_idx;
                let c_base = base * 3;
                let r_base = base * 4;

                obb_instance_ids[base] = obb.instance_id.unwrap_or(-1);
                obb_center[c_base..c_base + 3].copy_from_slice(&obb.center);
                obb_scale[c_base..c_base + 3].copy_from_slice(&obb.scale);
                obb_rotation[r_base..r_base + 4].copy_from_slice(&obb.rotation);

                if let Some(idx) = class_to_idx.get(&obb.class_name) {
                    obb_class_idx[base] = *idx;
                }
            }
        }

        if max_humans > 0 && bone_count > 0 {
            for step in 0..pose_steps {
                let step_poses = sample
                    .human_pose_steps
                    .get(step)
                    .map(|poses| poses.as_slice())
                    .unwrap_or(&[]);
                for (human_idx, pose) in step_poses.iter().take(max_humans).enumerate() {
                    for (bone_idx, position) in
                        pose.bone_positions.iter().take(bone_count).enumerate()
                    {
                        let base = (((sample_idx * pose_steps + step) * max_humans + human_idx)
                            * bone_count
                            + bone_idx)
                            * 3;
                        pose_positions[base..base + 3].copy_from_slice(position);
                    }
                    for (bone_idx, rotation) in
                        pose.bone_rotations.iter().take(bone_count).enumerate()
                    {
                        let base = (((sample_idx * pose_steps + step) * max_humans + human_idx)
                            * bone_count
                            + bone_idx)
                            * 4;
                        pose_rotations[base..base + 4].copy_from_slice(rotation);
                    }
                }
            }
        }
    }

    if mixed {
        tensors.extend(native::encode(samples, [b, steps, view_dim], color_codec)?);
    } else {
        tensors.push(TensorData {
            name: "color_shape".to_string(),
            dtype: Dtype::I64,
            shape: vec![6],
            data: cast_slice(&color_shape).to_vec(),
        });
    }
    let push_tensor = |name: &'static str,
                       data: Vec<f32>,
                       channels: usize,
                       tensors: &mut Vec<TensorData>|
     -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let shape = [
            b,
            steps,
            view_dim,
            height as usize,
            width as usize,
            channels,
        ]
        .to_vec();
        tensors.push(TensorData {
            name: name.to_string(),
            dtype: Dtype::F32,
            shape,
            data: cast_slice(&data).to_vec(),
        });
        Ok(())
    };

    if let Some(color) = raw_color {
        push_tensor("color", color, 3, &mut tensors)?;
    }
    if let Some(depth) = depth {
        push_tensor("depth", depth, 1, &mut tensors)?;
    }
    if let Some(normal) = normal {
        push_tensor("normal", normal, 3, &mut tensors)?;
    }
    if let Some(semantic) = semantic {
        push_tensor("semantic", semantic, 3, &mut tensors)?;
    }
    if !mixed {
        tensors.extend(crate::flow::encode(
            samples,
            [b, steps, view_dim, height as usize, width as usize],
        )?);
        tensors.extend(crate::co_visibility::encode(
            samples,
            [b, steps, view_dim, height as usize, width as usize],
        )?);
    }
    if let Some(position) = position {
        push_tensor("position", position, 3, &mut tensors)?;
    }
    if !aabb.is_empty() {
        tensors.push(TensorData {
            name: "aabb".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, 2, 3],
            data: cast_slice(&aabb).to_vec(),
        });
    }

    if max_obbs > 0 {
        let class_bytes = serde_json::to_vec(&class_names)?;

        tensors.push(TensorData {
            name: "object_obb_center".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, max_obbs, 3],
            data: cast_slice(&obb_center).to_vec(),
        });
        tensors.push(TensorData {
            name: "object_obb_scale".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, max_obbs, 3],
            data: cast_slice(&obb_scale).to_vec(),
        });
        tensors.push(TensorData {
            name: "object_obb_rotation".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, max_obbs, 4],
            data: cast_slice(&obb_rotation).to_vec(),
        });
        tensors.push(TensorData {
            name: "object_obb_instance_ids".into(),
            dtype: Dtype::I64,
            shape: vec![b, max_obbs],
            data: cast_slice(&obb_instance_ids).to_vec(),
        });
        tensors.push(TensorData {
            name: "object_obb_class_idx".to_string(),
            dtype: Dtype::I64,
            shape: vec![b, max_obbs],
            data: cast_slice(&obb_class_idx).to_vec(),
        });
        tensors.push(TensorData {
            name: "object_obb_class_names".to_string(),
            dtype: Dtype::U8,
            shape: vec![class_bytes.len()],
            data: class_bytes,
        });
    }

    let human_counts: Vec<i64> = samples
        .iter()
        .map(|sample| sample.human_pose_steps.first().map_or(0, Vec::len) as i64)
        .collect();
    tensors.push(TensorData {
        name: "human_count".into(),
        dtype: Dtype::I64,
        shape: vec![b],
        data: cast_slice(&human_counts).to_vec(),
    });
    if max_humans > 0 {
        let mut ids = vec![-1_i64; b * max_humans];
        for (sample_idx, sample) in samples.iter().enumerate() {
            for i in 0..human_counts[sample_idx] as usize {
                ids[sample_idx * max_humans + i] = sample
                    .human_instance_ids
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| {
                        sample
                            .indoor
                            .as_ref()
                            .and_then(|scene| scene.humans.get(i))
                            .map_or(i as i64, |human| human.id as i64)
                    });
            }
        }
        tensors.push(TensorData {
            name: "human_instance_ids".into(),
            dtype: Dtype::I64,
            shape: vec![b, max_humans],
            data: cast_slice(&ids).to_vec(),
        });
    }

    if max_humans > 0 && bone_count > 0 {
        tensors.push(TensorData {
            name: "human_pose_position".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, pose_steps, max_humans, bone_count, 3],
            data: cast_slice(&pose_positions).to_vec(),
        });
        tensors.push(TensorData {
            name: "human_pose_rotation".to_string(),
            dtype: Dtype::F32,
            shape: vec![b, pose_steps, max_humans, bone_count, 4],
            data: cast_slice(&pose_rotations).to_vec(),
        });

        if !bone_names.is_empty() {
            let name_bytes = serde_json::to_vec(&bone_names)?;
            tensors.push(TensorData {
                name: "human_pose_bone_names".to_string(),
                dtype: Dtype::U8,
                shape: vec![name_bytes.len()],
                data: name_bytes,
            });
        }
        if !bone_parents.is_empty() {
            tensors.push(TensorData {
                name: "human_pose_bone_parents".to_string(),
                dtype: Dtype::I64,
                shape: vec![bone_parents.len()],
                data: cast_slice(&bone_parents).to_vec(),
            });
        }
    }

    if !world_from_view.is_empty() {
        let shape = [b, steps, view_dim, 4, 4].to_vec();
        tensors.push(TensorData {
            name: "world_from_view".to_string(),
            dtype: Dtype::F32,
            shape,
            data: cast_slice(&world_from_view).to_vec(),
        });
    }

    for (name, data) in [
        ("fovy", &fovy),
        ("near", &near),
        ("far", &far),
        ("time", &time),
    ] {
        if data.is_empty() {
            continue;
        }
        let shape = [b, steps, view_dim, 1].to_vec();
        tensors.push(TensorData {
            name: name.to_string(),
            dtype: Dtype::F32,
            shape,
            data: cast_slice(data).to_vec(),
        });
    }

    if export_ovoxel {
        push_ovoxel_tensors(
            &mut tensors,
            OvoxelTensorData {
                coords: ov_coords,
                dual: ov_dual,
                intersected: ov_intersect,
                base_color: ov_base,
                semantic: ov_semantic,
                semantic_label_offsets: ov_semantic_label_offsets,
                semantic_labels: ov_semantic_labels,
                offsets: ov_offsets,
                resolution: ov_resolution,
                aabb: ov_aabb,
                batch: b,
            },
        )?;
    }

    for (name, data) in color_entries {
        tensors.push(TensorData {
            name,
            dtype: Dtype::U8,
            shape: vec![data.len()],
            data,
        });
    }

    let views = build_tensor_views(&tensors)?;
    let serialized = serialize(views, None)?;
    let compressed = compression.compress_owned(serialized)?;
    let staging = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging)?;
    std::io::Write::write_all(&mut file, &compressed)?;
    file.sync_all()?;
    // Publishing a hard link is atomic and refuses to overwrite another producer's output.
    fs::hard_link(&staging, &path)?;
    fs::remove_file(staging)?;
    Ok(path)
}

pub fn load_chunk(path: impl AsRef<Path>) -> Result<Vec<ZeroverseSample>> {
    let path = path.as_ref();
    let data = fs::read(path).with_context(|| format!("failed to read chunk {:?}", path))?;
    let compression = path
        .extension()
        .and_then(|ext| ext.to_str())
        .and_then(|ext| ext.split('.').next_back())
        .map(Compression::from_extension)
        .unwrap_or_default();

    let decompressed = compression
        .decompress_owned(data)
        .with_context(|| format!("failed to decompress chunk {:?}", path))?;

    let tensors = SafeTensors::deserialize(&decompressed)?;

    let mut class_names: Vec<String> = Vec::new();
    if let Ok(class_tensor) = tensors.tensor("object_obb_class_names") {
        let bytes: Vec<u8> = cast_slice(class_tensor.data()).to_vec();
        if let Ok(names) = serde_json::from_slice::<Vec<String>>(&bytes) {
            class_names = names;
        }
    }
    let mut bone_names: Vec<String> = Vec::new();
    if let Ok(name_tensor) = tensors.tensor("human_pose_bone_names") {
        let bytes: Vec<u8> = cast_slice(name_tensor.data()).to_vec();
        if let Ok(names) = serde_json::from_slice::<Vec<String>>(&bytes) {
            bone_names = names;
        }
    }
    let mut bone_parents: Vec<i64> = Vec::new();
    if let Ok(parent_tensor) = tensors.tensor("human_pose_bone_parents") {
        let parents: &[i64] = cast_slice(parent_tensor.data());
        bone_parents = parents.to_vec();
    }

    let native = native::header(&tensors)?;
    let color_shape: [i64; 6] = {
        if let Some(([b, t, v], _)) = native {
            [b as i64, t as i64, v as i64, 1, 1, 3]
        } else if let Ok(tensor) = tensors.tensor("color_shape") {
            anyhow::ensure!(
                tensor.dtype() == Dtype::I64 && tensor.data().len() == 48,
                "invalid color shape metadata"
            );
            let mut out = [0i64; 6];
            out.copy_from_slice(cast_slice(tensor.data()));
            out
        } else {
            let tensor = tensors
                .tensor("color")
                .context("chunk needs color_shape metadata or a raw color tensor")?;
            anyhow::ensure!(
                tensor.shape().len() == 6,
                "raw color tensor must be [batch, steps, cameras, height, width, channels]"
            );
            std::array::from_fn(|index| tensor.shape()[index] as i64)
        }
    };
    anyhow::ensure!(
        color_shape.iter().all(|dimension| *dimension > 0) && color_shape[5] == 3,
        "invalid capture shape"
    );

    let b = color_shape[0] as usize;
    let steps = color_shape[1] as usize;
    let view_dim = color_shape[2] as usize;
    let height = color_shape[3] as usize;
    let width = color_shape[4] as usize;
    for (name, channels) in [
        ("color", 3),
        ("depth", 1),
        ("normal", 3),
        ("semantic", 3),
        ("position", 3),
    ] {
        if let Ok(tensor) = tensors.tensor(name) {
            anyhow::ensure!(
                tensor.dtype() == Dtype::F32
                    && tensor.shape() == [b, steps, view_dim, height, width, channels],
                "{name} tensor shape or dtype disagrees with capture metadata"
            );
        }
    }

    let mut samples = vec![
        ZeroverseSample {
            views: vec![bevy_zeroverse::sample::View::default(); view_dim * steps],
            view_dim: view_dim as u32,
            aabb: [[0.0; 3]; 2],
            object_obbs: Vec::new(),
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: Vec::new(),
            human_bone_names: bone_names.clone(),
            human_bone_parents: bone_parents.clone(),
            ovoxel: None,
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
        };
        b
    ];

    for key in tensors.names() {
        if let Some(index) = key.strip_prefix("capture_sampling_") {
            let index: usize = index.parse().context("invalid capture sampling index")?;
            let sample = samples
                .get_mut(index)
                .context("capture sampling index out of bounds")?;
            let sampling: bevy_zeroverse::render::ssaa::CaptureSampling =
                serde_json::from_slice(tensors.tensor(key)?.data())?;
            sampling.validate().map_err(anyhow::Error::msg)?;
            sample.sampling = Some(sampling);
            continue;
        }
        if let Some(index) = key.strip_prefix("indoor_render_metadata_") {
            let index: usize = index
                .parse()
                .context("invalid indoor render metadata index")?;
            let sample = samples
                .get_mut(index)
                .context("indoor render metadata index out of bounds")?;
            sample.indoor_render_metadata = Some(
                serde_json::from_slice(tensors.tensor(key)?.data())
                    .context("invalid indoor render metadata JSON")?,
            );
            continue;
        }
        if let Some(index) = key.strip_prefix("indoor_manifest_") {
            let index: usize = index.parse().context("invalid indoor manifest index")?;
            let sample = samples
                .get_mut(index)
                .context("indoor manifest index out of bounds")?;
            sample.indoor = Some(
                serde_json::from_slice(tensors.tensor(key)?.data())
                    .context("invalid indoor manifest JSON")?,
            );
            continue;
        }

        if key.starts_with("color_jpg_") {
            let idx: usize = key.trim_start_matches("color_jpg_").parse().unwrap_or(0);
            let tensor = tensors.tensor(key)?;
            let (_, _, rgba) = decode_jpeg_to_rgba_f32(tensor.data())?;
            let sample_idx = idx / (view_dim * steps);
            let local = idx % (view_dim * steps);
            samples[sample_idx].views[local].color = cast_slice(&rgba).to_vec();
            continue;
        }
    }

    if let Ok(tensor) = tensors.tensor("annotation_glass") {
        anyhow::ensure!(
            tensor.dtype() == Dtype::U8 && tensor.shape() == [samples.len()],
            "invalid annotation glass metadata"
        );
        for (sample, &value) in samples.iter_mut().zip(tensor.data()) {
            sample.annotation_glass = match value {
                0 => bevy_zeroverse::render::glass::AnnotationGlass::Surface,
                1 => bevy_zeroverse::render::glass::AnnotationGlass::Through,
                _ => anyhow::bail!("unknown annotation glass policy {value}"),
            };
        }
    }
    if let Ok(tensor) = tensors.tensor("annotation_precision") {
        anyhow::ensure!(
            tensor.dtype() == Dtype::U8 && tensor.data().len() == samples.len(),
            "invalid annotation precision metadata"
        );
        for (sample, &precision) in samples.iter_mut().zip(tensor.data()) {
            sample.annotation_precision = match precision {
                0 => bevy_zeroverse::sample::AnnotationPrecision::Float16Hdr,
                1 => bevy_zeroverse::sample::AnnotationPrecision::Float32Geometry,
                _ => anyhow::bail!("unknown annotation precision {precision}"),
            };
        }
    }
    if let Ok(tensor) = tensors.tensor("color_encoding") {
        anyhow::ensure!(
            tensor.data().len() == samples.len(),
            "invalid color encoding count"
        );
        for (sample, &encoding) in samples.iter_mut().zip(tensor.data()) {
            sample.color_encoding = match encoding {
                0 => bevy_zeroverse::render::color::ColorEncoding::Legacy,
                2 => bevy_zeroverse::render::color::ColorEncoding::Srgb,
                3 => bevy_zeroverse::render::color::ColorEncoding::LinearHdr,
                _ => anyhow::bail!("unsupported stored color encoding {encoding}"),
            };
        }
    }
    let mut fill_tensor =
        |name: &str,
         channels: usize,
         setter: &mut dyn FnMut(&mut bevy_zeroverse::sample::View, &[f32])| {
            if let Ok(tensor) = tensors.tensor(name) {
                let data: &[f32] = cast_slice(tensor.data());
                for (b_idx, sample) in samples.iter_mut().enumerate().take(b) {
                    for t in 0..steps {
                        for v in 0..view_dim {
                            let idx =
                                (((b_idx * steps + t) * view_dim + v) * height * width * channels)
                                    as usize;
                            let slice = &data[idx..idx + height * width * channels];
                            let view_idx = t * view_dim + v;
                            setter(&mut sample.views[view_idx], slice);
                        }
                    }
                }
            }
        };

    fill_tensor("color", 3, &mut |view, data| {
        let rgba: Vec<f32> = data
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 1.0])
            .collect();
        view.color = cast_slice(&rgba).to_vec();
    });

    fill_tensor("depth", 1, &mut |view, data| {
        // expand depth to RGBA (store in depth buffer)
        let mut rgba = Vec::with_capacity(data.len() * 4);
        for d in data {
            rgba.extend_from_slice(&[*d; 4]);
        }
        view.depth = cast_slice(&rgba).to_vec();
    });

    fill_tensor("normal", 3, &mut |view, data| {
        let mut rgba = Vec::with_capacity(data.len() / 3 * 4);
        for chunk in data.as_chunks::<3>().0.iter() {
            let w = chunk[0];
            rgba.extend_from_slice(chunk);
            rgba.push(w);
        }
        view.normal = cast_slice(&rgba).to_vec();
    });

    fill_tensor("semantic", 3, &mut |view, data| {
        let mut rgba = Vec::with_capacity(data.len() / 3 * 4);
        for chunk in data.as_chunks::<3>().0.iter() {
            let w = chunk[0];
            rgba.extend_from_slice(chunk);
            rgba.push(w);
        }
        view.semantic = cast_slice(&rgba).to_vec();
    });

    fill_tensor("position", 3, &mut |view, data| {
        let mut rgba = Vec::with_capacity(data.len() / 3 * 4);
        for chunk in data.as_chunks::<3>().0.iter() {
            let w = chunk[0];
            rgba.extend_from_slice(chunk);
            rgba.push(w);
        }
        view.position = cast_slice(&rgba).to_vec();
    });

    if let Ok(tensor) = tensors.tensor("world_from_view") {
        let data: &[f32] = cast_slice(tensor.data());
        for (b_idx, sample) in samples.iter_mut().enumerate().take(b) {
            for t in 0..steps {
                for v in 0..view_dim {
                    let idx = ((b_idx * steps + t) * view_dim + v) * 16;
                    let slice = &data[idx..idx + 16];
                    let mut mat = [[0.0f32; 4]; 4];
                    for r in 0..4 {
                        for c in 0..4 {
                            mat[r][c] = slice[r * 4 + c];
                        }
                    }
                    let view_idx = t * view_dim + v;
                    sample.views[view_idx].world_from_view = mat;
                }
            }
        }
    }

    if let Ok(tensor) = tensors.tensor("aabb") {
        let data: &[f32] = cast_slice(tensor.data());
        for (b_idx, sample) in samples.iter_mut().enumerate().take(b) {
            let start = b_idx * 6;
            let slice = &data[start..start + 6];
            sample.aabb = [
                [slice[0], slice[1], slice[2]],
                [slice[3], slice[4], slice[5]],
            ];
        }
    }

    let has_per_sample_ovoxel = tensors
        .names()
        .iter()
        .any(|n| n.starts_with("ovoxel_coords_"));
    if has_per_sample_ovoxel {
        for (idx, sample) in samples.iter_mut().enumerate().take(b) {
            let suffix = format!("{idx:06}");
            let names = |prefix: &str| format!("{prefix}{suffix}");
            let coords = if let Ok(t) = tensors.tensor(&names("ovoxel_coords_")) {
                t
            } else {
                continue;
            };
            let dual = if let Ok(t) = tensors.tensor(&names("ovoxel_dual_vertices_")) {
                t
            } else {
                continue;
            };
            let intersected = if let Ok(t) = tensors.tensor(&names("ovoxel_intersected_")) {
                t
            } else {
                continue;
            };
            let base = if let Ok(t) = tensors.tensor(&names("ovoxel_base_color_")) {
                t
            } else {
                continue;
            };
            let semantic = if let Ok(t) = tensors.tensor(&names("ovoxel_semantic_")) {
                t
            } else {
                continue;
            };
            let semantic_labels = if let Ok(t) = tensors.tensor(&names("ovoxel_semantic_labels_")) {
                t
            } else {
                continue;
            };
            let res = if let Ok(t) = tensors.tensor(&names("ovoxel_resolution_")) {
                t
            } else {
                continue;
            };
            let aabb = if let Ok(t) = tensors.tensor(&names("ovoxel_aabb_")) {
                t
            } else {
                continue;
            };

            let coords = match decode_ovoxel_coords(&coords) {
                Some(coords) => coords,
                None => continue,
            };
            let dual: &[[u8; 3]] = cast_slice(dual.data());
            let base: &[[u8; 4]] = cast_slice(base.data());
            let intersect_data: &[u8] = cast_slice(intersected.data());
            let semantic_data = decode_ovoxel_semantics(Some(&semantic), coords.len());
            let res: &[u32] = cast_slice(res.data());
            let aabb_data: &[[[f32; 3]; 2]] = cast_slice(aabb.data());
            if coords.is_empty() {
                continue;
            }
            let mut slice: Vec<OvoxelTuple> = coords
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    (
                        *c,
                        dual.get(i).copied().unwrap_or([0, 0, 0]),
                        intersect_data.get(i).copied().unwrap_or(0),
                        base.get(i).copied().unwrap_or([0, 0, 0, 0]),
                        semantic_data.get(i).copied().unwrap_or(0),
                    )
                })
                .collect();
            slice.sort_by_key(|a| a.0);

            let palette: Vec<String> = serde_json::from_slice(semantic_labels.data())
                .unwrap_or_else(|_| vec!["unlabeled".into()]);

            let mut ov = bevy_zeroverse::sample::OvoxelSample {
                coords: Vec::with_capacity(slice.len()),
                dual_vertices: Vec::with_capacity(slice.len()),
                intersected: Vec::with_capacity(slice.len()),
                base_color: Vec::with_capacity(slice.len()),
                semantics: Vec::with_capacity(slice.len()),
                semantic_labels: palette,
                resolution: *res.first().unwrap_or(&0),
                aabb: *aabb_data.first().unwrap_or(&[[0.0; 3]; 2]),
            };
            for (c, d, inter, bc, s) in slice.into_iter() {
                ov.coords.push(c);
                ov.dual_vertices.push(d);
                ov.intersected.push(inter);
                ov.base_color.push(bc);
                ov.semantics.push(s);
            }
            sample.ovoxel = Some(ov);
        }
    } else if let (
        Ok(coords),
        Ok(dual),
        Ok(intersected),
        Ok(base),
        Ok(semantic),
        Ok(semantic_offsets),
        Ok(semantic_labels),
        Ok(offsets),
        Ok(res),
        Ok(aabb),
    ) = (
        tensors.tensor("ovoxel_coords"),
        tensors.tensor("ovoxel_dual_vertices"),
        tensors.tensor("ovoxel_intersected"),
        tensors.tensor("ovoxel_base_color"),
        tensors.tensor("ovoxel_semantic"),
        tensors.tensor("ovoxel_semantic_label_offsets"),
        tensors.tensor("ovoxel_semantic_labels"),
        tensors.tensor("ovoxel_offsets"),
        tensors.tensor("ovoxel_resolution"),
        tensors.tensor("ovoxel_aabb"),
    ) && let Some(coords) = decode_ovoxel_coords(&coords)
    {
        let dual: &[[u8; 3]] = cast_slice(dual.data());
        let base: &[[u8; 4]] = cast_slice(base.data());
        let semantic_data = decode_ovoxel_semantics(Some(&semantic), coords.len());
        let offsets: &[[i64; 2]] = cast_slice(offsets.data());
        let res: &[u32] = cast_slice(res.data());
        let aabb_data: &[[[f32; 3]; 2]] = cast_slice(aabb.data());
        let intersect_data: &[u8] = cast_slice(intersected.data());
        let semantic_label_offsets: &[[i64; 2]] = cast_slice(semantic_offsets.data());
        let semantic_label_blob: &[u8] = semantic_labels.data();

        for (idx, sample) in samples.iter_mut().enumerate().take(b) {
            let off = offsets.get(idx).cloned().unwrap_or([0, 0]);
            let start = off[0].max(0) as usize;
            let len = off[1].max(0) as usize;
            if start >= coords.len() || len == 0 {
                continue;
            }
            let end = (start + len).min(coords.len());
            let mut slice: Vec<OvoxelTuple> = Vec::with_capacity(end - start);
            for (i, coord) in coords.iter().enumerate().skip(start).take(end - start) {
                slice.push((
                    *coord,
                    dual.get(i).copied().unwrap_or([0, 0, 0]),
                    intersect_data.get(i).copied().unwrap_or(0),
                    base.get(i).copied().unwrap_or([0, 0, 0, 0]),
                    semantic_data.get(i).copied().unwrap_or(0),
                ));
            }
            slice.sort_by_key(|a| a.0);

            let label_off = semantic_label_offsets.get(idx).cloned().unwrap_or([0, 0]);
            let lbl_start = label_off[0].max(0) as usize;
            let lbl_len = label_off[1].max(0) as usize;
            let end_lbl = (lbl_start + lbl_len).min(semantic_label_blob.len());
            let mut palette: Vec<String> = if lbl_start >= semantic_label_blob.len() || lbl_len == 0
            {
                Vec::new()
            } else {
                serde_json::from_slice(&semantic_label_blob[lbl_start..end_lbl]).unwrap_or_default()
            };
            if palette.is_empty() {
                palette.push("unlabeled".to_string());
            }

            let mut ov = bevy_zeroverse::sample::OvoxelSample {
                coords: Vec::with_capacity(slice.len()),
                dual_vertices: Vec::with_capacity(slice.len()),
                intersected: Vec::with_capacity(slice.len()),
                base_color: Vec::with_capacity(slice.len()),
                semantics: Vec::with_capacity(slice.len()),
                semantic_labels: palette,
                resolution: *res.get(idx).unwrap_or(&0),
                aabb: *aabb_data.get(idx).unwrap_or(&[[0.0; 3]; 2]),
            };
            for (c, d, inter, bc, s) in slice.into_iter() {
                ov.coords.push(c);
                ov.dual_vertices.push(d);
                ov.intersected.push(inter);
                ov.base_color.push(bc);
                ov.semantics.push(s);
            }
            sample.ovoxel = Some(ov);
        }
    }

    if let (Ok(center), Ok(scale), Ok(rotation), Ok(class_idx)) = (
        tensors.tensor("object_obb_center"),
        tensors.tensor("object_obb_scale"),
        tensors.tensor("object_obb_rotation"),
        tensors.tensor("object_obb_class_idx"),
    ) {
        let centers: &[f32] = cast_slice(center.data());
        let scales: &[f32] = cast_slice(scale.data());
        let rotations: &[f32] = cast_slice(rotation.data());
        let class_ids: &[i64] = cast_slice(class_idx.data());

        let max_obbs = center.shape().get(1).copied().unwrap_or(0);
        let instance_tensor = tensors.tensor("object_obb_instance_ids").ok();
        let instance_ids: Option<&[i64]> = if let Some(tensor) = instance_tensor.as_ref() {
            ensure!(
                tensor.dtype() == Dtype::I64 && tensor.shape() == [b, max_obbs],
                "invalid OBB instance IDs"
            );
            Some(cast_slice(tensor.data()))
        } else {
            None
        };

        for (b_idx, sample) in samples.iter_mut().enumerate().take(b) {
            let base_center = b_idx * max_obbs * 3;
            let base_rot = b_idx * max_obbs * 4;
            let base_class = b_idx * max_obbs;

            for i in 0..max_obbs {
                let cls = class_ids[base_class + i];
                if cls < 0 {
                    continue;
                }

                let c_idx = base_center + i * 3;
                let r_idx = base_rot + i * 4;

                let class_name = class_names
                    .get(cls as usize)
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_string());

                sample
                    .object_obbs
                    .push(bevy_zeroverse::sample::ObjectObbSample {
                        instance_id: instance_ids
                            .and_then(|ids| ids.get(base_class + i).copied())
                            .filter(|id| *id >= 0),
                        center: [centers[c_idx], centers[c_idx + 1], centers[c_idx + 2]],
                        scale: [scales[c_idx], scales[c_idx + 1], scales[c_idx + 2]],
                        rotation: [
                            rotations[r_idx],
                            rotations[r_idx + 1],
                            rotations[r_idx + 2],
                            rotations[r_idx + 3],
                        ],
                        class_name,
                    });
            }
        }
    }

    if let (Ok(position), Ok(rotation)) = (
        tensors.tensor("human_pose_position"),
        tensors.tensor("human_pose_rotation"),
    ) {
        let positions: &[f32] = cast_slice(position.data());
        let rotations: &[f32] = cast_slice(rotation.data());
        let shape = position.shape();
        let (pose_steps, max_humans, bone_count, has_steps) = match shape.len() {
            5 => (
                shape.get(1).copied().unwrap_or(1),
                shape.get(2).copied().unwrap_or(0),
                shape.get(3).copied().unwrap_or(0),
                true,
            ),
            4 => (
                1,
                shape.get(1).copied().unwrap_or(0),
                shape.get(2).copied().unwrap_or(0),
                false,
            ),
            _ => (0, 0, 0, false),
        };

        let stored_counts = tensors.tensor("human_count").ok();
        let human_counts: Option<&[i64]> = if let Some(tensor) = stored_counts.as_ref() {
            ensure!(
                tensor.dtype() == Dtype::I64 && tensor.shape() == [b],
                "invalid human_count metadata"
            );
            Some(cast_slice(tensor.data()))
        } else {
            None
        };
        for (sample_idx, sample) in samples.iter_mut().enumerate().take(b) {
            let count = human_counts.map_or_else(
                || {
                    sample
                        .indoor
                        .as_ref()
                        .map_or(max_humans as i64, |scene| scene.humans.len() as i64)
                },
                |counts| counts[sample_idx],
            );
            ensure!(
                count >= 0 && count as usize <= max_humans,
                "human_count exceeds pose tensor"
            );
            sample.human_instance_ids = if let Ok(tensor) = tensors.tensor("human_instance_ids") {
                ensure!(
                    tensor.dtype() == Dtype::I64 && tensor.shape() == [b, max_humans],
                    "invalid human_instance_ids metadata"
                );
                let ids: &[i64] = cast_slice(tensor.data());
                ids[sample_idx * max_humans..sample_idx * max_humans + count as usize].to_vec()
            } else {
                (0..count).collect()
            };
            let mut step_poses = Vec::with_capacity(pose_steps);
            for step in 0..pose_steps {
                let mut poses = Vec::with_capacity(max_humans);
                for human_idx in 0..count as usize {
                    let mut bone_positions = Vec::with_capacity(bone_count);
                    let mut bone_rotations = Vec::with_capacity(bone_count);

                    for bone_idx in 0..bone_count {
                        let base = if has_steps {
                            (((sample_idx * pose_steps + step) * max_humans + human_idx)
                                * bone_count
                                + bone_idx)
                                * 3
                        } else {
                            ((sample_idx * max_humans + human_idx) * bone_count + bone_idx) * 3
                        };
                        let pos = if base + 2 < positions.len() {
                            [positions[base], positions[base + 1], positions[base + 2]]
                        } else {
                            [0.0; 3]
                        };
                        bone_positions.push(pos);

                        let r_base = if has_steps {
                            (((sample_idx * pose_steps + step) * max_humans + human_idx)
                                * bone_count
                                + bone_idx)
                                * 4
                        } else {
                            ((sample_idx * max_humans + human_idx) * bone_count + bone_idx) * 4
                        };
                        let rot = if r_base + 3 < rotations.len() {
                            [
                                rotations[r_base],
                                rotations[r_base + 1],
                                rotations[r_base + 2],
                                rotations[r_base + 3],
                            ]
                        } else {
                            [0.0; 4]
                        };
                        bone_rotations.push(rot);
                    }

                    poses.push(bevy_zeroverse::sample::HumanPoseSample {
                        bone_positions,
                        bone_rotations,
                    });
                }

                step_poses.push(poses);
            }

            sample.human_poses = step_poses.first().cloned().unwrap_or_default();
            sample.human_pose_steps = step_poses;
        }
    }

    fn set_fovy(v: &mut bevy_zeroverse::sample::View, x: f32) {
        v.fovy = x;
    }
    fn set_near(v: &mut bevy_zeroverse::sample::View, x: f32) {
        v.near = x;
    }
    fn set_far(v: &mut bevy_zeroverse::sample::View, x: f32) {
        v.far = x;
    }
    fn set_time(v: &mut bevy_zeroverse::sample::View, x: f32) {
        v.time = x;
    }

    type ViewSetter = fn(&mut bevy_zeroverse::sample::View, f32);
    let scalar_fields: [(&str, ViewSetter); 4] = [
        ("fovy", set_fovy),
        ("near", set_near),
        ("far", set_far),
        ("time", set_time),
    ];

    for (name, setter) in scalar_fields {
        if let Ok(tensor) = tensors.tensor(name) {
            let data: &[f32] = cast_slice(tensor.data());
            for (b_idx, sample) in samples.iter_mut().enumerate().take(b) {
                for t in 0..steps {
                    for v in 0..view_dim {
                        let idx = (b_idx * steps + t) * view_dim + v;
                        let view_idx = t * view_dim + v;
                        setter(&mut sample.views[view_idx], data[idx]);
                    }
                }
            }
        }
    }

    crate::flow::decode(&tensors, &mut samples, [b, steps, view_dim, height, width])?;
    crate::calibration::decode(
        &tensors,
        &mut samples,
        &[b, steps, view_dim],
        native.is_none().then_some([width as u32, height as u32]),
    )?;
    for sample in &samples {
        crate::calibration::validate_bank(sample)?;
    }
    if let Some((_, mask)) = native {
        native::decode(&tensors, &mut samples, mask)?;
    }
    crate::co_visibility::decode(&tensors, &mut samples, [b, steps, view_dim, height, width])?;
    Ok(samples)
}

pub fn discover_chunks(root: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let mut files: Vec<_> = fs::read_dir(root)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|p| {
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                ext.ends_with("lz4") || ext.ends_with("zst") || ext.ends_with("safetensors")
            } else {
                false
            }
        })
        .collect();
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_zeroverse::sample::ObjectObbSample;
    use tempfile::tempdir;

    #[test]
    fn packed_float32_decode_borrows_and_preserves_every_bit() {
        let values = [
            0.1f32,
            -0.0,
            f32::MAX,
            1.,
            -2.,
            0.5,
            f32::NAN,
            f32::INFINITY,
        ];
        let bytes = cast_slice(&values);
        let decoded = decode_rgba_bytes(bytes, 2, 1).unwrap();
        assert!(matches!(decoded, Cow::Borrowed(_)));
        assert_eq!(decoded.as_ptr(), values.as_ptr());
        assert_eq!(cast_slice::<_, u8>(&decoded), bytes);

        let mut unaligned = vec![0; bytes.len() + 4];
        let offset = (0..4)
            .find(|offset| !(unaligned.as_ptr() as usize + offset).is_multiple_of(4))
            .unwrap();
        unaligned[offset..offset + bytes.len()].copy_from_slice(bytes);
        let decoded = decode_rgba_bytes(&unaligned[offset..offset + bytes.len()], 2, 1).unwrap();
        assert!(matches!(decoded, Cow::Owned(_)));
        assert_eq!(cast_slice::<_, u8>(&decoded), bytes);
    }

    #[test]
    fn legacy_pitched_and_byte_planes_keep_the_same_values() {
        let bytes = [0u8, 64, 128, 255, 255, 128, 64, 0];
        let expected: Vec<f32> = bytes.iter().map(|value| *value as f32 / 255.).collect();
        assert_eq!(&*decode_rgba_bytes(&bytes, 1, 2).unwrap(), expected);
        let pitched_bytes = [0u8, 64, 128, 255, 17, 17, 255, 128, 64, 0, 19, 19];
        assert_eq!(&*decode_rgba_bytes(&pitched_bytes, 1, 2).unwrap(), expected);

        let values = [0.1f32, 0.2, 0.3, 1., 0.4, 0.5, 0.6, 1.];
        let mut pitched = Vec::new();
        for pixel in values.as_chunks::<4>().0 {
            pitched.extend_from_slice(cast_slice(pixel));
            pitched.extend_from_slice(&[99; 4]);
        }
        assert_eq!(&*decode_rgba_bytes(&pitched, 1, 2).unwrap(), values);
        assert!(decode_rgba_bytes(&[1u8; 3], 1, 1).is_err());
    }

    #[test]
    fn raw_color_packing_preserves_sample_timestep_and_camera_order() {
        use bevy_zeroverse::{render::color::ColorEncoding, sample::View};
        let mut expected = Vec::new();
        let samples: Vec<_> = [ColorEncoding::Srgb, ColorEncoding::TonemappedLinear]
            .into_iter()
            .enumerate()
            .map(|(sample_index, encoding)| {
                let views = (0..6)
                    .map(|view_index| {
                        let value = 0.03 * (sample_index * 6 + view_index + 1) as f32;
                        let channel = if encoding == ColorEncoding::TonemappedLinear {
                            bevy_zeroverse::render::color::linear_to_srgb(value)
                        } else {
                            value
                        };
                        expected.extend_from_slice(&[channel; 18]);
                        View {
                            color: cast_slice(&[value; 24]).to_vec(),
                            fovy: 1.0,
                            near: 0.1,
                            far: 20.0,
                            ..Default::default()
                        }
                    })
                    .collect();
                ZeroverseSample {
                    view_dim: 3,
                    views,
                    color_encoding: encoding,
                    ..Default::default()
                }
            })
            .collect();
        let directory = tempdir().unwrap();
        let path = save_chunk_with_codec(
            &samples,
            directory.path(),
            0,
            Compression::None,
            3,
            2,
            false,
            ColorCodec::Raw,
        )
        .unwrap();
        let bytes = fs::read(path).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let color = tensors.tensor("color").unwrap();
        assert_eq!(color.shape(), [2, 2, 3, 2, 3, 3]);
        assert_eq!(color.data(), cast_slice::<_, u8>(&expected));
    }

    fn sample_with_obb(class_name: &str) -> ZeroverseSample {
        ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![bevy_zeroverse::sample::View::default()],
            view_dim: 1,
            aabb: [[0.0; 3]; 2],
            object_obbs: vec![ObjectObbSample {
                instance_id: Some(314),
                center: [1.0, 2.0, 3.0],
                scale: [4.0, 5.0, 6.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                class_name: class_name.to_string(),
            }],
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: Vec::new(),
            human_bone_names: Vec::new(),
            human_bone_parents: Vec::new(),
            ovoxel: None,
        }
    }

    fn sample_with_ovoxel() -> ZeroverseSample {
        ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![bevy_zeroverse::sample::View::default()],
            view_dim: 1,
            aabb: [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
            object_obbs: vec![],
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: Vec::new(),
            human_bone_names: Vec::new(),
            human_bone_parents: Vec::new(),
            ovoxel: Some(bevy_zeroverse::sample::OvoxelSample {
                coords: vec![[2, 0, 0], [1, 0, 0]],
                dual_vertices: vec![[1, 2, 3], [4, 5, 6]],
                intersected: vec![3, 1],
                base_color: vec![[10, 20, 30, 40], [50, 60, 70, 80]],
                semantics: vec![2, 1],
                semantic_labels: vec![
                    "unlabeled".to_string(),
                    "chair".to_string(),
                    "table".to_string(),
                ],
                resolution: 16,
                aabb: [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            }),
        }
    }

    fn sample_with_single_ovoxel() -> ZeroverseSample {
        ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![bevy_zeroverse::sample::View::default()],
            view_dim: 1,
            aabb: [[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]],
            object_obbs: vec![],
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: Vec::new(),
            human_bone_names: Vec::new(),
            human_bone_parents: Vec::new(),
            ovoxel: Some(bevy_zeroverse::sample::OvoxelSample {
                coords: vec![[5, 0, 0]],
                dual_vertices: vec![[7, 8, 9]],
                intersected: vec![4],
                base_color: vec![[90, 100, 110, 120]],
                semantics: vec![9],
                semantic_labels: vec!["unlabeled".to_string(), "lamp".to_string()],
                resolution: 32,
                aabb: [[-0.75, -0.75, -0.75], [0.75, 0.75, 0.75]],
            }),
        }
    }

    #[test]
    fn chunk_dataset_preserves_glass_policy_and_reports_missing_files() {
        use burn::data::dataset::Dataset;
        let tmp = tempdir().unwrap();
        let mut sample = sample_with_obb("chair");
        sample.annotation_glass = bevy_zeroverse::render::glass::AnnotationGlass::Through;
        let path = save_chunk(&[sample], tmp.path(), 0, Compression::None, 1, 1, false).unwrap();
        let samples = load_chunk(&path).unwrap();
        assert_eq!(
            samples[0].annotation_glass,
            bevy_zeroverse::render::glass::AnnotationGlass::Through
        );
        let dataset = crate::dataset::ChunkDataset::from_dir(tmp.path()).unwrap();
        fs::remove_file(path).unwrap();
        assert!(dataset.get(0).is_err());
        assert!(std::panic::catch_unwind(|| dataset.get(1)).is_err());
    }

    #[test]
    fn chunk_roundtrips_sampling_and_rejects_unknown_policy() {
        let dir = tempdir().unwrap();
        let mut sample = sample_with_obb("chair");
        sample.sampling = Some(bevy_zeroverse::render::ssaa::CaptureSampling {
            schema_version: 1,
            ssaa_factor: 3,
        });
        let path = save_chunk_with_codec(
            std::slice::from_ref(&sample),
            dir.path(),
            0,
            Compression::None,
            1,
            1,
            false,
            ColorCodec::Raw,
        )
        .unwrap();
        assert_eq!(load_chunk(&path).unwrap()[0].sampling, sample.sampling);
        sample.sampling.as_mut().unwrap().ssaa_factor = 0;
        assert!(
            save_chunk_with_codec(
                &[sample],
                dir.path(),
                1,
                Compression::None,
                1,
                1,
                false,
                ColorCodec::Raw
            )
            .is_err()
        );
    }

    #[test]
    fn chunk_roundtrips_object_obbs_without_metadata() {
        let tmp = tempdir().unwrap();
        let path = save_chunk(
            &[sample_with_obb("chair")],
            tmp.path(),
            0,
            Compression::None,
            1,
            1,
            true,
        )
        .unwrap();

        // Ensure class names are stored as a tensor
        let raw = std::fs::read(&path).unwrap();
        let tensors = SafeTensors::deserialize(&raw).unwrap();
        assert!(tensors.tensor("object_obb_class_names").is_ok());
        let class_bytes: &[u8] =
            cast_slice(tensors.tensor("object_obb_class_names").unwrap().data());
        let class_names: Vec<String> = serde_json::from_slice(class_bytes).unwrap();
        assert!(class_names.contains(&"chair".to_string()));

        let loaded = load_chunk(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let obb = loaded[0].object_obbs.first().expect("obb should roundtrip");
        assert_eq!(obb.instance_id, Some(314));
        assert_eq!(obb.class_name, "chair");
        assert_eq!(obb.center, [1.0, 2.0, 3.0]);
        assert_eq!(obb.scale, [4.0, 5.0, 6.0]);
        assert_eq!(obb.rotation, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn chunk_roundtrips_multistep_pose() {
        let tmp = tempdir().unwrap();
        let pose_step0_a = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        };
        let pose_step0_b = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        };
        let pose_step1_a = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[2.0, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0]],
        };
        let pose_step1_b = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[3.0, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0]],
        };
        let sample = ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![bevy_zeroverse::sample::View::default(); 2],
            view_dim: 1,
            aabb: [[0.0; 3]; 2],
            object_obbs: Vec::new(),
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: vec![
                vec![pose_step0_a, pose_step0_b],
                vec![pose_step1_a, pose_step1_b],
            ],
            human_bone_names: vec!["root".to_string(), "spine".to_string()],
            human_bone_parents: vec![-1, 0],
            ovoxel: None,
        };

        let path = save_chunk(&[sample], tmp.path(), 0, Compression::None, 1, 1, false).unwrap();
        let raw = std::fs::read(&path).unwrap();
        let tensors = SafeTensors::deserialize(&raw).unwrap();

        let pose_shape = tensors
            .tensor("human_pose_position")
            .expect("pose position tensor missing")
            .shape()
            .to_vec();
        assert_eq!(pose_shape, vec![1, 2, 2, 2, 3]);

        let loaded = load_chunk(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let sample = &loaded[0];
        assert_eq!(sample.human_pose_steps.len(), 2);
        assert_eq!(sample.human_pose_steps[0].len(), 2);
        assert_eq!(sample.human_pose_steps[1].len(), 2);
        assert_eq!(sample.human_poses.len(), 2);
    }

    #[test]
    fn chunk_roundtrips_ovoxel_sorted() {
        let tmp = tempdir().unwrap();
        let path = save_chunk(
            &[sample_with_ovoxel()],
            tmp.path(),
            0,
            Compression::None,
            1,
            1,
            true,
        )
        .unwrap();

        let loaded = load_chunk(&path).unwrap();
        let ov = loaded[0].ovoxel.as_ref().expect("ovoxel should roundtrip");
        // should be sorted by coords (1 before 2)
        assert_eq!(ov.coords, vec![[1, 0, 0], [2, 0, 0]]);
        assert_eq!(ov.dual_vertices.len(), 2);
        assert_eq!(ov.intersected, vec![1, 3]);
        assert_eq!(ov.base_color[0], [50, 60, 70, 80]); // corresponding to sorted order
        assert_eq!(ov.semantics, vec![1, 2]);
        assert!(ov.semantic_labels.contains(&"chair".to_string()));
        assert_eq!(ov.resolution, 16);
        assert_eq!(ov.aabb, [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]);
    }

    #[test]
    fn chunk_writes_ovoxel_tensors_with_offsets() {
        let tmp = tempdir().unwrap();
        let path = save_chunk(
            &[sample_with_ovoxel(), sample_with_single_ovoxel()],
            tmp.path(),
            0,
            Compression::None,
            1,
            1,
            true,
        )
        .unwrap();

        let raw = std::fs::read(&path).unwrap();
        let tensors = SafeTensors::deserialize(&raw).unwrap();
        assert!(tensors.tensor("ovoxel_coords").is_ok());
        assert!(tensors.tensor("ovoxel_offsets").is_ok());
        assert!(tensors.tensor("ovoxel_resolution").is_ok());
        assert!(tensors.tensor("ovoxel_aabb").is_ok());

        let offsets: &[[i64; 2]] = cast_slice(tensors.tensor("ovoxel_offsets").unwrap().data());
        assert_eq!(offsets, &[[0, 2], [2, 1]]);

        let loaded = load_chunk(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        let ov = loaded[1]
            .ovoxel
            .as_ref()
            .expect("second ov should roundtrip");
        assert_eq!(ov.coords, vec![[5, 0, 0]]);
        assert_eq!(ov.dual_vertices, vec![[7, 8, 9]]);
        assert_eq!(ov.intersected, vec![4]);
        assert_eq!(ov.base_color, vec![[90, 100, 110, 120]]);
        assert_eq!(ov.semantics, vec![9]);
        assert_eq!(
            ov.semantic_labels,
            vec!["unlabeled".to_string(), "lamp".to_string()]
        );
        assert_eq!(ov.resolution, 32);
        assert_eq!(ov.aabb, [[-0.75, -0.75, -0.75], [0.75, 0.75, 0.75]]);
    }
}
