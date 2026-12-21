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
mod read;

use crate::{compression::Compression, dataset::ZeroverseSample};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorCodec {
    #[default]
    Jpeg,
    Raw,
}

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

pub(crate) fn decode_jpeg(bytes: &[u8], expected: [u32; 2]) -> Result<Vec<u8>> {
    use image::ImageDecoder;
    let decoder = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(bytes))?;
    let (w, h) = decoder.dimensions();
    ensure!(
        [w, h] == expected,
        "JPEG dimensions {w}×{h} differ from {expected:?}"
    );
    let rgb = image::DynamicImage::from_decoder(decoder)?.into_rgb8();
    let mut out = Vec::with_capacity(w as usize * h as usize * 16);
    for pixel in rgb.as_raw().as_chunks::<3>().0 {
        let [r, g, b] = pixel.map(|c| c as f32 / 255.);
        out.extend_from_slice(bytemuck::bytes_of(&[r, g, b, 1.]));
    }
    Ok(out)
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
    let crate::archive::write::Grid {
        cameras: view_dim,
        steps,
        size: [width, height],
        mixed,
    } = crate::archive::write::validate(samples, [width, height], export_ovoxel)?;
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
    let mut position = None;
    let mut position_valid = Vec::new();
    let mut world_from_view: Vec<f32> = Vec::new();
    let mut fovy = Vec::new();
    let mut near = Vec::new();
    let mut far = Vec::new();
    let mut time = Vec::new();
    let mut aabb: Vec<f32> = Vec::new();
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
                    let xyz = position
                        .get_or_insert_with(|| Vec::with_capacity(total_views * pixel_count * 3));
                    if position_valid.is_empty() {
                        position_valid.reserve(total_views * pixel_count);
                    }
                    crate::archive::position::pack(&rgba, xyz, &mut position_valid)?;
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
    if position.is_some() {
        tensors.push(TensorData::new(
            "position_valid",
            Dtype::U8,
            vec![b, steps, view_dim, height as usize, width as usize, 1],
            position_valid,
        ));
    }
    // Retain the original contiguous float buffers. TensorView borrows
    // their bytes until serialization completes.
    let planes = [
        ("color", raw_color, 3),
        ("depth", depth, 1),
        ("normal", normal, 3),
        ("semantic", semantic, 3),
        ("position", position, 3),
    ];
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
        crate::archive::voxels::encode(samples, crate::archive::Layout::Batch(b), &mut tensors)?;
    }

    for (name, data) in color_entries {
        tensors.push(TensorData {
            name,
            dtype: Dtype::U8,
            shape: vec![data.len()],
            data,
        });
    }

    let mut views = build_tensor_views(&tensors)?;
    for (name, data, channels) in &planes {
        if let Some(values) = data {
            let shape = vec![
                b,
                steps,
                view_dim,
                height as usize,
                width as usize,
                *channels,
            ];
            views.push((
                *name,
                TensorView::new(Dtype::F32, shape, cast_slice(values))?,
            ));
        }
    }
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::PermissionsExt;
        tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o666))
            .tempfile_in(output_dir)?
    };
    #[cfg(not(unix))]
    let mut file = tempfile::NamedTempFile::new_in(output_dir)?;
    match compression {
        Compression::None => safetensors::serialize_to_file(views, None, file.path())?,
        _ => {
            let serialized = serialize(views, None)?;
            // Release all packed planes before opening the compression workspace.
            drop((tensors, planes));
            compression.write(&serialized, &mut file)?;
        }
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(&path)?;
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

    read::decode(&SafeTensors::deserialize(&decompressed)?)
        .with_context(|| format!("failed to decode chunk {}", path.display()))
}

pub fn discover_chunks(root: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(root)? {
        // Skipping an unreadable directory entry would shift dataset indices.
        let entry = entry?;
        let path = entry.path();
        if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("lz4" | "zst" | "safetensors")
        ) {
            let kind = entry.file_type()?;
            if kind.is_file() || (kind.is_symlink() && path.metadata()?.is_file()) {
                files.push(path);
            }
        }
    }
    crate::archive::sort_indexed(&mut files);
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
