use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as ContextExt, Result};
use burn::data::dataset::{Dataset, DatasetError};
use ndarray::{ArrayView2, ArrayView3};
use safetensors::{Dtype, SafeTensors, serialize};
use serde_json;

use crate::{
    chunk::{
        TensorData, build_tensor_views, decode_rgba_bytes, encode_jpeg_from_rgba_f32,
        normalize_hdr_image_tonemap,
    },
    dataset::ZeroverseSample,
};

mod planes;

const META_FILE: &str = "meta.safetensors";

pub struct FsDataset {
    sample_dirs: Vec<PathBuf>,
}

impl FsDataset {
    pub fn from_dir(root: impl AsRef<Path>) -> Result<Self> {
        let mut sample_dirs = Vec::new();
        for entry in fs::read_dir(root.as_ref())? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !entry.file_type()?.is_dir() || name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            if name.parse::<usize>().is_ok() {
                anyhow::ensure!(
                    path.join(META_FILE).is_file(),
                    "incomplete indexed sample directory {}",
                    path.display()
                );
            }
            if path.join(META_FILE).is_file() {
                sample_dirs.push(path);
            }
        }

        crate::archive::sort_indexed(&mut sample_dirs);
        Ok(Self { sample_dirs })
    }
}

impl Dataset<ZeroverseSample> for FsDataset {
    fn len(&self) -> usize {
        self.sample_dirs.len()
    }

    fn get(&self, index: usize) -> Result<ZeroverseSample, DatasetError> {
        assert!(
            index < self.sample_dirs.len(),
            "filesystem dataset index out of bounds"
        );
        load_sample_dir(&self.sample_dirs[index])
            .map_err(|err| DatasetError::new(std::io::Error::other(err)))
    }
}

fn tone_map(data: &[f32], channels: usize) -> Vec<f32> {
    if data.is_empty() || channels == 0 {
        return Vec::new();
    }

    let channels = channels.min(4);
    let mut tonemapped = Vec::with_capacity(data.len());
    for v in data {
        tonemapped.push(v / (1.0 + v));
    }

    let mut min = vec![f32::INFINITY; channels];
    let mut max = vec![f32::NEG_INFINITY; channels];
    for chunk in tonemapped.chunks_exact(channels) {
        for c in 0..channels {
            min[c] = min[c].min(chunk[c]);
            max[c] = max[c].max(chunk[c]);
        }
    }

    let mut normalized = Vec::with_capacity(data.len());
    for chunk in tonemapped.chunks_exact(channels) {
        for c in 0..channels {
            let range = (max[c] - min[c]).max(1e-8);
            normalized.push((chunk[c] - min[c]) / range);
        }
    }
    normalized
}

fn rgba_from_plane(data: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() / channels.max(1) * 4);
    match channels {
        1 => {
            for v in data {
                out.extend_from_slice(&[*v, *v, *v, 1.0]);
            }
        }
        3 => {
            for chunk in data.as_chunks::<3>().0.iter() {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 1.0]);
            }
        }
        4 => out.extend_from_slice(data),
        _ => {}
    }
    out
}

fn write_npz(
    path: &Path,
    key: &str,
    data: &[f32],
    height: usize,
    width: usize,
    channels: usize,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }

    let file = fs::File::create(path)?;
    let mut npz = ndarray_npy::NpzWriter::new(file);

    match channels {
        1 => {
            let array = ArrayView2::from_shape((height, width), data)
                .context("failed to build 2d array for npz")?;
            npz.add_array(key, &array)?;
        }
        3 => {
            let array = ArrayView3::from_shape((height, width, 3), data)
                .context("failed to build 3d array for npz")?;
            npz.add_array(key, &array)?;
        }
        4 => {
            let array = ArrayView3::from_shape((height, width, 4), data)
                .context("failed to build 4d array for npz")?;
            npz.add_array(key, &array)?;
        }
        _ => anyhow::bail!("unsupported channel count {channels} for npz write"),
    }

    npz.finish()?;
    Ok(())
}

pub fn load_sample_dir(dir: impl AsRef<Path>) -> Result<ZeroverseSample> {
    let dir = dir.as_ref();
    let files = planes::Planes::scan(dir)?;
    let (steps, view_dim) = files.grid()?;
    let mut sample = ZeroverseSample {
        views: vec![Default::default(); steps * view_dim],
        view_dim: view_dim.try_into()?,
        ..Default::default()
    };

    let render_metadata = dir.join("render_metadata.json");
    let sampling = dir.join("capture_sampling.json");
    if sampling.exists() {
        let policy: bevy_zeroverse::render::ssaa::CaptureSampling =
            serde_json::from_slice(&fs::read(sampling)?)?;
        policy.validate().map_err(anyhow::Error::msg)?;
        sample.sampling = Some(policy);
    }
    let co_visibility_metadata = dir.join("co_visibility_metadata.json");
    if co_visibility_metadata.exists() {
        let metadata = serde_json::from_slice(&fs::read(co_visibility_metadata)?)?;
        bevy_zeroverse::render::co_visibility::validate_metadata(&metadata, view_dim)
            .map_err(anyhow::Error::msg)?;
        sample.co_visibility_metadata = Some(metadata);
    }
    let provenance = dir.join("indoor_render_metadata.json");
    if provenance.exists() {
        sample.indoor_render_metadata = Some(serde_json::from_slice(&fs::read(provenance)?)?);
    }
    let glass_metadata = dir.join("annotation_glass.json");
    if glass_metadata.exists() {
        sample.annotation_glass = serde_json::from_slice(&fs::read(glass_metadata)?)?;
    }
    let precision_metadata = dir.join("annotation_precision.json");
    if precision_metadata.exists() {
        sample.annotation_precision = serde_json::from_slice(&fs::read(precision_metadata)?)?;
    }
    if render_metadata.exists() {
        let (encoding, indoor) = serde_json::from_slice(&fs::read(render_metadata)?)?;
        sample.color_encoding = encoding;
        sample.indoor = indoor;
    }
    anyhow::ensure!(
        files.has("co_visibility") == sample.co_visibility_metadata.is_some(),
        "co-visibility images and metadata must be present together"
    );
    if files.has("optical_flow") || files.has("motion_vectors") {
        crate::flow::validate_metadata(&fs::read(dir.join("flow_metadata.json"))?)?;
    }
    let data = fs::read(dir.join(META_FILE))?;
    let tensors = SafeTensors::deserialize(&data)?;
    let samples = std::slice::from_mut(&mut sample);
    crate::archive::metadata(
        &tensors,
        samples,
        crate::archive::Layout::Directory,
        steps,
        view_dim,
    )?;
    crate::calibration::decode(&tensors, samples, &[steps, view_dim], None)?;
    crate::calibration::validate_bank(&sample)?;
    let fallback = if sample.views[0].calibration.is_some() {
        sample.views[0].image_size([0, 0])
    } else {
        files.dimensions()?
    };
    let mut has_validity = None;
    for (i, view) in sample.views.iter_mut().enumerate() {
        let [width, height] = view.image_size(fallback);
        bevy_zeroverse_capture::formats::CameraExtent { width, height }
            .validate()
            .map_err(anyhow::Error::msg)?;
        let valid = files.load(view, i / view_dim, i % view_dim, [width, height], view_dim)?;
        anyhow::ensure!(
            *has_validity.get_or_insert(valid) == valid,
            "partial position validity grid"
        );
    }

    // Legacy O-voxel files used an independent safetensors archive.
    let ov_path = dir.join("ovoxel.vxz");
    if sample.ovoxel.is_none() && ov_path.exists() {
        let bytes = fs::read(ov_path)?;
        crate::archive::legacy_voxels(&SafeTensors::deserialize(&bytes)?, &mut sample)?;
    }

    Ok(sample)
}

pub fn save_sample_to_fs(
    sample: &ZeroverseSample,
    output_dir: impl AsRef<Path>,
    sample_idx: usize,
    width: u32,
    height: u32,
    export_ovoxel: bool,
) -> Result<PathBuf> {
    save_sample_to_fs_with_codec(
        sample,
        output_dir,
        sample_idx,
        width,
        height,
        export_ovoxel,
        crate::chunk::ColorCodec::Jpeg,
    )
}

pub fn save_sample_to_fs_with_codec(
    sample: &ZeroverseSample,
    output_dir: impl AsRef<Path>,
    sample_idx: usize,
    width: u32,
    height: u32,
    export_ovoxel: bool,
    color_codec: crate::chunk::ColorCodec,
) -> Result<PathBuf> {
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;
    let final_dir = output_dir.join(format!("{sample_idx:06}"));
    anyhow::ensure!(
        !final_dir.exists(),
        "refusing to overwrite existing sample {}",
        final_dir.display()
    );
    let crate::archive::write::Grid {
        cameras: view_dim,
        steps,
        size: [width, height],
        mixed,
    } = crate::archive::write::validate(
        std::slice::from_ref(sample),
        [width, height],
        export_ovoxel,
    )?;
    anyhow::ensure!(
        crate::archive::write::planes(&sample.views[0])
            .iter()
            .any(|p| !p.is_empty()),
        "filesystem samples require at least one captured plane"
    );
    let staging = tempfile::Builder::new()
        .prefix(&format!(".{sample_idx:06}.tmp-"))
        .tempdir_in(output_dir)?;
    let scene_dir = staging.path();
    if let Some(sampling) = &sample.sampling {
        sampling.validate().map_err(anyhow::Error::msg)?;
        fs::write(
            scene_dir.join("capture_sampling.json"),
            serde_json::to_vec(sampling)?,
        )?;
    }
    let stored_encoding = match sample.color_encoding {
        bevy_zeroverse::render::color::ColorEncoding::Legacy => sample.color_encoding,
        bevy_zeroverse::render::color::ColorEncoding::LinearHdr
            if color_codec == crate::chunk::ColorCodec::Raw =>
        {
            sample.color_encoding
        }
        _ => bevy_zeroverse::render::color::ColorEncoding::Srgb,
    };
    if let Some(provenance) = &sample.indoor_render_metadata {
        fs::write(
            scene_dir.join("indoor_render_metadata.json"),
            serde_json::to_vec(provenance)?,
        )?;
    }
    fs::write(
        scene_dir.join("render_metadata.json"),
        serde_json::to_vec_pretty(&(stored_encoding, &sample.indoor))?,
    )?;
    fs::write(
        scene_dir.join("annotation_glass.json"),
        serde_json::to_vec(&sample.annotation_glass)?,
    )?;
    fs::write(
        scene_dir.join("annotation_precision.json"),
        serde_json::to_vec(&sample.annotation_precision)?,
    )?;

    if !sample.views[0].co_visibility.is_empty() {
        let metadata = sample
            .co_visibility_metadata
            .as_ref()
            .context("missing co-visibility metadata")?;
        bevy_zeroverse::render::co_visibility::validate_metadata(metadata, view_dim)
            .map_err(anyhow::Error::msg)?;
        fs::write(
            scene_dir.join("co_visibility_metadata.json"),
            serde_json::to_vec_pretty(metadata)?,
        )?;
    }

    let pixel_count = (height * width) as usize;
    let mut color_tensor: Option<Vec<f32>> = sample
        .views
        .iter()
        .any(|v| !mixed && !v.color.is_empty())
        .then(|| vec![0.0; steps * view_dim * pixel_count * 3]);
    if sample
        .views
        .iter()
        .any(|v| !v.optical_flow.is_empty() || !v.motion_vectors.is_empty())
    {
        fs::write(
            scene_dir.join("flow_metadata.json"),
            serde_json::to_vec_pretty(&bevy_zeroverse::render::optical_flow::annotation_metadata())?,
        )?;
    }

    for t in 0..steps {
        for v in 0..view_dim {
            let idx = t * view_dim + v;
            let view = &sample.views[idx];
            let [width, height] = view.image_size([width, height]);
            let pixel_count = width as usize * height as usize;
            if mixed && !view.color.is_empty() {
                let rgb = crate::chunk::native::rgb(
                    view,
                    [width, height],
                    sample.color_encoding,
                    color_codec,
                )?;
                save_rgb(
                    scene_dir,
                    t,
                    v,
                    [width, height],
                    &rgb,
                    stored_encoding,
                    color_codec,
                )?;
            }

            if !view.co_visibility.is_empty() {
                crate::co_visibility::save_view(
                    scene_dir,
                    view,
                    t,
                    v,
                    [height as usize, width as usize],
                    view_dim,
                )?;
            }

            if let Some(color_buf) = color_tensor.as_mut()
                && !view.color.is_empty()
            {
                let rgba = decode_rgba_bytes(&view.color, width, height)?;
                let base = (t * view_dim + v) * pixel_count * 3;
                for i in 0..pixel_count {
                    let src = i * 4;
                    let dst = base + i * 3;
                    color_buf[dst] = rgba[src];
                    color_buf[dst + 1] = rgba[src + 1];
                    color_buf[dst + 2] = rgba[src + 2];
                }
            }

            for (name, bytes) in [
                ("optical_flow", &view.optical_flow),
                ("motion_vectors", &view.motion_vectors),
            ] {
                if bytes.is_empty() {
                    continue;
                }
                crate::flow::validate(bytes, pixel_count)?;
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| bytemuck::pod_read_unaligned(bytes))
                    .collect();
                write_npz(
                    &scene_dir.join(format!("{name}_{t:03}_{v:02}.npz")),
                    name,
                    &values,
                    height as usize,
                    width as usize,
                    4,
                )?;
            }

            if !view.depth.is_empty() {
                let depth_rgba = decode_rgba_bytes(&view.depth, width, height)?;
                let depth_plane: Vec<f32> =
                    depth_rgba.as_chunks::<4>().0.iter().map(|c| c[0]).collect();
                write_npz(
                    &scene_dir.join(format!("depth_{t:03}_{v:02}.npz")),
                    "depth",
                    &depth_plane,
                    height as usize,
                    width as usize,
                    1,
                )?;

                let mapped = tone_map(&depth_plane, 1);
                let rgba = rgba_from_plane(&mapped, 1);
                let jpg = encode_jpeg_from_rgba_f32(&rgba, width, height)?;
                fs::write(scene_dir.join(format!("depth_{t:03}_{v:02}.jpg")), jpg)?;
            }

            if !view.normal.is_empty() {
                let normal_rgba = decode_rgba_bytes(&view.normal, width, height)?;
                let normal_plane: Vec<f32> = normal_rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect();
                write_npz(
                    &scene_dir.join(format!("normal_{t:03}_{v:02}.npz")),
                    "normal",
                    &normal_plane,
                    height as usize,
                    width as usize,
                    3,
                )?;

                let mapped = tone_map(&normal_plane, 3);
                let rgba = rgba_from_plane(&mapped, 3);
                let jpg = encode_jpeg_from_rgba_f32(&rgba, width, height)?;
                fs::write(scene_dir.join(format!("normal_{t:03}_{v:02}.jpg")), jpg)?;
            }

            if !view.semantic.is_empty() {
                let semantic_rgba = decode_rgba_bytes(&view.semantic, width, height)?;
                let plane: Vec<f32> = semantic_rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                write_npz(
                    &scene_dir.join(format!("semantic_{t:03}_{v:02}.npz")),
                    "semantic",
                    &plane,
                    height as usize,
                    width as usize,
                    3,
                )?;
                // Palette previews are lossless PNG; float32 NPZ is authoritative for labels.
                let preview: Vec<u8> = plane
                    .iter()
                    .map(|v| {
                        (bevy_zeroverse::render::color::linear_to_srgb(*v) * 255.0).round() as u8
                    })
                    .collect();
                image::save_buffer(
                    scene_dir.join(format!("semantic_{t:03}_{v:02}.png")),
                    &preview,
                    width,
                    height,
                    image::ColorType::Rgb8,
                )?;
            }

            if !view.position.is_empty() {
                let pos_rgba = decode_rgba_bytes(&view.position, width, height)?;
                let mut position_plane = Vec::new();
                let mut valid = Vec::new();
                crate::archive::position::pack(&pos_rgba, &mut position_plane, &mut valid)?;
                let path = scene_dir.join(format!("position_{t:03}_{v:02}.npz"));
                let mut npz = ndarray_npy::NpzWriter::new(fs::File::create(path)?);
                let shape = |c| (height as usize, width as usize, c);
                npz.add_array(
                    "position",
                    &ArrayView3::from_shape(shape(3), &position_plane)?,
                )?;
                npz.add_array("position_valid", &ArrayView3::from_shape(shape(1), &valid)?)?;
                npz.finish()?;

                let mapped = tone_map(&position_plane, 3);
                let rgba = rgba_from_plane(&mapped, 3);
                let jpg = encode_jpeg_from_rgba_f32(&rgba, width, height)?;
                fs::write(scene_dir.join(format!("position_{t:03}_{v:02}.jpg")), jpg)?;
            }
        }
    }

    if let Some(mut color_buf) = color_tensor {
        match sample.color_encoding {
            bevy_zeroverse::render::color::ColorEncoding::Legacy => {
                normalize_hdr_image_tonemap(
                    &mut color_buf,
                    steps,
                    view_dim,
                    height as usize,
                    width as usize,
                    3,
                );
            }
            bevy_zeroverse::render::color::ColorEncoding::LinearHdr
                if color_codec == crate::chunk::ColorCodec::Raw => {}
            bevy_zeroverse::render::color::ColorEncoding::TonemappedLinear
            | bevy_zeroverse::render::color::ColorEncoding::LinearHdr => color_buf
                .iter_mut()
                .for_each(|v| *v = bevy_zeroverse::render::color::linear_to_srgb(*v)),
            bevy_zeroverse::render::color::ColorEncoding::Srgb => (),
        }
        for t in 0..steps {
            for v in 0..view_dim {
                let base = (t * view_dim + v) * pixel_count * 3;
                save_rgb(
                    scene_dir,
                    t,
                    v,
                    [width, height],
                    &color_buf[base..base + pixel_count * 3],
                    stored_encoding,
                    color_codec,
                )?;
            }
        }
    }

    // Object OBB tensors (unpadded per-sample).
    let mut class_to_idx: HashMap<String, i64> = HashMap::new();
    let mut class_names: Vec<String> = Vec::new();
    for obb in &sample.object_obbs {
        if !class_to_idx.contains_key(&obb.class_name) {
            let idx = class_to_idx.len() as i64;
            class_to_idx.insert(obb.class_name.clone(), idx);
            class_names.push(obb.class_name.clone());
        }
    }
    let obb_count = sample.object_obbs.len();
    let mut obb_center = Vec::with_capacity(obb_count * 3);
    let mut obb_scale = Vec::with_capacity(obb_count * 3);
    let mut obb_rotation = Vec::with_capacity(obb_count * 4);
    let mut obb_class_idx = Vec::with_capacity(obb_count);
    let mut obb_instance_ids = Vec::with_capacity(obb_count);
    for obb in &sample.object_obbs {
        obb_instance_ids.push(obb.instance_id.unwrap_or(-1));
        obb_center.extend_from_slice(&obb.center);
        obb_scale.extend_from_slice(&obb.scale);
        obb_rotation.extend_from_slice(&obb.rotation);
        obb_class_idx.push(*class_to_idx.get(&obb.class_name).unwrap_or(&-1));
    }

    let mut tensors: Vec<TensorData> = Vec::new();
    let human_count = sample.human_pose_steps.first().map_or(0, Vec::len);
    tensors.push(TensorData::new(
        "human_count",
        Dtype::I64,
        vec![],
        bytemuck::cast_slice(&[human_count as i64]).to_vec(),
    ));
    let human_ids: Vec<i64> = (0..human_count)
        .map(|i| {
            sample
                .human_instance_ids
                .get(i)
                .copied()
                .unwrap_or_else(|| {
                    sample
                        .indoor
                        .as_ref()
                        .and_then(|scene| scene.humans.get(i))
                        .map_or(i as i64, |human| human.id as i64)
                })
        })
        .collect();
    tensors.push(TensorData::new(
        "human_instance_ids",
        Dtype::I64,
        vec![human_count],
        bytemuck::cast_slice(&human_ids).to_vec(),
    ));

    let mut world_from_view = Vec::with_capacity(steps * view_dim * 16);
    let mut fovy = Vec::with_capacity(steps * view_dim);
    let mut near = Vec::with_capacity(steps * view_dim);
    let mut far = Vec::with_capacity(steps * view_dim);
    let mut time = Vec::with_capacity(steps * view_dim);

    for t in 0..steps {
        for v in 0..view_dim {
            let idx = t * view_dim + v;
            let view = &sample.views[idx];
            for row in view.world_from_view {
                world_from_view.extend_from_slice(&row);
            }
            fovy.push(view.fovy);
            near.push(view.near);
            far.push(view.far);
            time.push(view.time);
        }
    }

    let leak_tensor = |name: &'static str,
                       shape: Vec<usize>,
                       data: Vec<f32>,
                       tensors: &mut Vec<TensorData>|
     -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        tensors.push(TensorData::new(
            name,
            Dtype::F32,
            shape,
            bytemuck::cast_slice(&data).to_vec(),
        ));
        Ok(())
    };

    leak_tensor(
        "world_from_view",
        vec![steps, view_dim, 4, 4],
        world_from_view,
        &mut tensors,
    )?;
    leak_tensor("fovy", vec![steps, view_dim, 1], fovy, &mut tensors)?;
    leak_tensor("near", vec![steps, view_dim, 1], near, &mut tensors)?;
    leak_tensor("far", vec![steps, view_dim, 1], far, &mut tensors)?;
    leak_tensor("time", vec![steps, view_dim, 1], time, &mut tensors)?;

    tensors.push(TensorData::new(
        "aabb",
        Dtype::F32,
        vec![2, 3],
        bytemuck::cast_slice(&sample.aabb).to_vec(),
    ));

    if !obb_center.is_empty() {
        let class_bytes = serde_json::to_vec(&class_names)?;

        tensors.push(TensorData::new(
            "object_obb_center",
            Dtype::F32,
            vec![obb_count, 3],
            bytemuck::cast_slice(&obb_center).to_vec(),
        ));
        tensors.push(TensorData::new(
            "object_obb_scale",
            Dtype::F32,
            vec![obb_count, 3],
            bytemuck::cast_slice(&obb_scale).to_vec(),
        ));
        tensors.push(TensorData::new(
            "object_obb_rotation",
            Dtype::F32,
            vec![obb_count, 4],
            bytemuck::cast_slice(&obb_rotation).to_vec(),
        ));
        tensors.push(TensorData::new(
            "object_obb_instance_ids",
            Dtype::I64,
            vec![obb_count],
            bytemuck::cast_slice(&obb_instance_ids).to_vec(),
        ));
        tensors.push(TensorData::new(
            "object_obb_class_idx",
            Dtype::I64,
            vec![obb_count],
            bytemuck::cast_slice(&obb_class_idx).to_vec(),
        ));
        tensors.push(TensorData::new(
            "object_obb_class_names",
            Dtype::U8,
            vec![class_bytes.len()],
            class_bytes,
        ));
    }

    if !sample.human_pose_steps.is_empty() {
        let pose_steps = steps;
        let mut max_humans = 0usize;
        let mut bone_count = sample.human_bone_names.len();
        for step in &sample.human_pose_steps {
            max_humans = max_humans.max(step.len());
            for pose in step {
                bone_count = bone_count.max(pose.bone_positions.len());
                bone_count = bone_count.max(pose.bone_rotations.len());
            }
        }

        if bone_count > 0 && max_humans > 0 {
            let mut pose_positions = vec![0.0; pose_steps * max_humans * bone_count * 3];
            let mut pose_rotations = vec![0.0; pose_steps * max_humans * bone_count * 4];
            for step in 0..pose_steps {
                let step_poses = sample
                    .human_pose_steps
                    .get(step)
                    .map(|poses| poses.as_slice())
                    .unwrap_or(&[]);
                for (human_idx, pose) in step_poses.iter().take(max_humans).enumerate() {
                    for bone_idx in 0..bone_count {
                        let base = ((step * max_humans + human_idx) * bone_count + bone_idx) * 3;
                        if let Some(pos) = pose.bone_positions.get(bone_idx) {
                            pose_positions[base..base + 3].copy_from_slice(pos);
                        }

                        let r_base = ((step * max_humans + human_idx) * bone_count + bone_idx) * 4;
                        if let Some(rot) = pose.bone_rotations.get(bone_idx) {
                            pose_rotations[r_base..r_base + 4].copy_from_slice(rot);
                        }
                    }
                }
            }

            tensors.push(TensorData::new(
                "human_pose_position",
                Dtype::F32,
                vec![pose_steps, max_humans, bone_count, 3],
                bytemuck::cast_slice(&pose_positions).to_vec(),
            ));
            tensors.push(TensorData::new(
                "human_pose_rotation",
                Dtype::F32,
                vec![pose_steps, max_humans, bone_count, 4],
                bytemuck::cast_slice(&pose_rotations).to_vec(),
            ));

            if !sample.human_bone_names.is_empty() {
                let name_bytes = serde_json::to_vec(&sample.human_bone_names)?;
                tensors.push(TensorData::new(
                    "human_pose_bone_names",
                    Dtype::U8,
                    vec![name_bytes.len()],
                    name_bytes,
                ));
            }
            if !sample.human_bone_parents.is_empty() {
                tensors.push(TensorData::new(
                    "human_pose_bone_parents",
                    Dtype::I64,
                    vec![sample.human_bone_parents.len()],
                    bytemuck::cast_slice(&sample.human_bone_parents).to_vec(),
                ));
            }
        }
    }

    if export_ovoxel && sample.ovoxel.is_some() {
        crate::archive::voxels::encode(
            std::slice::from_ref(sample),
            crate::archive::Layout::Directory,
            &mut tensors,
        )?;
    }

    tensors.extend(crate::calibration::encode(
        std::slice::from_ref(sample),
        &[steps, view_dim],
        (!mixed).then_some([width, height]),
    )?);
    let views = build_tensor_views(&tensors)?;
    let meta = serialize(views, None)?;
    fs::write(scene_dir.join(META_FILE), meta)?;

    fs::rename(scene_dir, &final_dir)?;
    // The directory was moved. Disarm cleanup of its former name.
    let _ = staging.keep();
    Ok(final_dir)
}

fn save_rgb(
    scene_dir: &Path,
    t: usize,
    v: usize,
    [width, height]: [u32; 2],
    rgb: &[f32],
    stored_encoding: bevy_zeroverse::render::color::ColorEncoding,
    color_codec: crate::chunk::ColorCodec,
) -> Result<()> {
    let pixel_count = width as usize * height as usize;
    if color_codec == crate::chunk::ColorCodec::Raw {
        write_npz(
            &scene_dir.join(format!("color_{t:03}_{v:02}.npz")),
            "color",
            rgb,
            height as usize,
            width as usize,
            3,
        )?;
    }
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for i in 0..pixel_count {
        let src = i * 3;
        let rgb = [rgb[src], rgb[src + 1], rgb[src + 2]];
        if stored_encoding == bevy_zeroverse::render::color::ColorEncoding::LinearHdr {
            rgba.extend(rgb.map(bevy_zeroverse::render::color::linear_to_srgb));
        } else {
            rgba.extend(rgb);
        }
        rgba.push(1.0);
    }
    let jpg = encode_jpeg_from_rgba_f32(&rgba, width, height)?;
    fs::write(scene_dir.join(format!("color_{t:03}_{v:02}.jpg")), jpg)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_zeroverse::sample::{ObjectObbSample, View};
    use tempfile::tempdir;

    fn sample_with_color_and_obb() -> ZeroverseSample {
        let color: Vec<u8> = bytemuck::cast_slice(&[1.0f32, 0.5f32, 0.25f32, 1.0f32]).to_vec();
        ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![View {
                semantic: Vec::new(),
                color,
                ..Default::default()
            }],
            view_dim: 1,
            aabb: [[0.0; 3]; 2],
            object_obbs: vec![ObjectObbSample {
                instance_id: Some(314),
                center: [0.0, 1.0, 2.0],
                scale: [1.0, 2.0, 3.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                class_name: "table".to_string(),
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
        let color: Vec<u8> = bytemuck::cast_slice(&[0.2f32, 0.3f32, 0.4f32, 1.0f32]).to_vec();
        ZeroverseSample {
            indoor: None,
            indoor_render_metadata: None,
            sampling: None,
            co_visibility_metadata: None,
            annotation_precision: Default::default(),
            annotation_glass: Default::default(),
            color_encoding: Default::default(),
            views: vec![View {
                semantic: Vec::new(),
                color,
                ..Default::default()
            }],
            view_dim: 1,
            aabb: [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
            object_obbs: vec![],
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: Vec::new(),
            human_bone_names: Vec::new(),
            human_bone_parents: Vec::new(),
            ovoxel: Some(bevy_zeroverse::sample::OvoxelSample {
                coords: vec![[3, 0, 0], [1, 0, 0]],
                dual_vertices: vec![[9, 9, 9], [1, 2, 3]],
                intersected: vec![7, 1],
                base_color: vec![[100, 110, 120, 130], [10, 20, 30, 40]],
                semantics: vec![5, 1],
                semantic_labels: vec![
                    "unlabeled".to_string(),
                    "chair".to_string(),
                    "plant".to_string(),
                ],
                resolution: 8,
                aabb: [[-0.25, -0.25, -0.25], [0.25, 0.25, 0.25]],
            }),
        }
    }

    #[test]
    fn single_step_preserves_each_camera_matrix_and_exposure_parameters() {
        let tmp = tempdir().unwrap();
        let mut sample = sample_with_color_and_obb();
        sample.view_dim = 3;
        sample.views.resize(3, sample.views[0].clone());
        for (i, view) in sample.views.iter_mut().enumerate() {
            let x = (i + 1) as f32;
            view.world_from_view = [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [x, x + 1., -x, 1.],
            ];
            view.fovy = x * 0.5;
            view.near = x * 0.1;
            view.far = 20. + x;
            view.time = 0.25;
        }
        let path = save_sample_to_fs(&sample, tmp.path(), 0, 1, 1, false).unwrap();
        let loaded = load_sample_dir(path).unwrap();
        assert_eq!(loaded.view_dim, 3);
        for (expected, actual) in sample.views.iter().zip(&loaded.views) {
            assert_eq!(expected.world_from_view, actual.world_from_view);
            assert_eq!(expected.fovy, actual.fovy);
            assert_eq!(expected.near, actual.near);
            assert_eq!(expected.far, actual.far);
            assert_eq!(expected.time, actual.time);
        }
    }

    #[test]
    fn filesystem_dataset_preserves_glass_policy_and_reports_missing_files() {
        use burn::data::dataset::Dataset;
        let tmp = tempdir().unwrap();
        let mut sample = sample_with_color_and_obb();
        sample.annotation_glass = bevy_zeroverse::render::glass::AnnotationGlass::Through;
        let directory = save_sample_to_fs(&sample, tmp.path(), 0, 1, 1, false).unwrap();
        let dataset = FsDataset::from_dir(tmp.path()).unwrap();
        assert_eq!(
            dataset.get(0).unwrap().annotation_glass,
            sample.annotation_glass
        );
        fs::remove_dir_all(directory).unwrap();
        assert!(dataset.get(0).is_err());
        assert!(std::panic::catch_unwind(|| dataset.get(1)).is_err());
    }

    #[test]
    fn fs_roundtrips_sampling_and_rejects_unknown_policy() {
        let dir = tempdir().unwrap();
        let mut sample = sample_with_color_and_obb();
        sample.sampling = Some(bevy_zeroverse::render::ssaa::CaptureSampling {
            schema_version: 1,
            ssaa_factor: 2,
        });
        let path = save_sample_to_fs_with_codec(
            &sample,
            dir.path(),
            0,
            1,
            1,
            false,
            crate::chunk::ColorCodec::Raw,
        )
        .unwrap();
        assert_eq!(load_sample_dir(&path).unwrap().sampling, sample.sampling);
        fs::write(
            path.join("capture_sampling.json"),
            br#"{"schema_version":1,"ssaa_factor":0}"#,
        )
        .unwrap();
        assert!(load_sample_dir(&path).is_err());
    }

    #[test]
    fn fs_roundtrips_object_obbs_without_metadata() {
        let tmp = tempdir().unwrap();
        let sample = sample_with_color_and_obb();
        let scene_dir =
            save_sample_to_fs(&sample, tmp.path(), 0, 1, 1, false).expect("save should succeed");

        let meta_path = scene_dir.join("meta.safetensors");
        let meta_bytes = std::fs::read(&meta_path).unwrap();
        let tensors = SafeTensors::deserialize(&meta_bytes).unwrap();
        assert!(tensors.tensor("object_obb_class_names").is_ok());

        let loaded = load_sample_dir(scene_dir).expect("load should succeed");
        assert_eq!(loaded.object_obbs.len(), 1);
        let obb = &loaded.object_obbs[0];
        assert_eq!(obb.instance_id, Some(314));
        assert_eq!(obb.class_name, "table");
        assert_eq!(obb.center, [0.0, 1.0, 2.0]);
        assert_eq!(obb.scale, [1.0, 2.0, 3.0]);
        assert_eq!(obb.rotation, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn fs_roundtrips_ovoxel() {
        let tmp = tempdir().unwrap();
        let sample = sample_with_ovoxel();
        let scene_dir =
            save_sample_to_fs(&sample, tmp.path(), 0, 1, 1, true).expect("save should succeed");
        assert!(
            !scene_dir.join("ovoxel.vxz").exists(),
            "fs output should store ovoxel data in meta.safetensors"
        );
        let meta_bytes = std::fs::read(scene_dir.join("meta.safetensors")).unwrap();
        let tensors = SafeTensors::deserialize(&meta_bytes).unwrap();
        assert!(tensors.tensor("ovoxel_coords").is_ok());
        assert!(tensors.tensor("ovoxel_dual_vertices").is_ok());
        assert!(tensors.tensor("ovoxel_semantic_labels").is_ok());

        let loaded = load_sample_dir(scene_dir).expect("load should succeed");
        let ov = loaded.ovoxel.expect("ovoxel should roundtrip");
        assert_eq!(ov.resolution, 8);
        assert_eq!(ov.coords, vec![[1, 0, 0], [3, 0, 0]]);
        assert_eq!(ov.dual_vertices[0], [1, 2, 3]);
        assert_eq!(ov.intersected, vec![1, 7]);
        assert_eq!(ov.base_color[0], [10, 20, 30, 40]);
        assert_eq!(ov.semantics, vec![1, 5]);
        assert!(ov.semantic_labels.contains(&"chair".to_string()));
        assert_eq!(ov.aabb, [[-0.25, -0.25, -0.25], [0.25, 0.25, 0.25]]);
    }

    #[test]
    fn fs_roundtrips_multistep_pose() {
        let tmp = tempdir().unwrap();
        let color: Vec<u8> = bytemuck::cast_slice(&[0.1f32, 0.2f32, 0.3f32, 1.0f32]).to_vec();
        let views = vec![
            View {
                semantic: Vec::new(),
                color: color.clone(),
                ..Default::default()
            },
            View {
                semantic: Vec::new(),
                color,
                ..Default::default()
            },
        ];
        let pose_step0_a = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        };
        let pose_step0_b = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]],
            bone_rotations: vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        };
        let pose_step1 = bevy_zeroverse::sample::HumanPoseSample {
            bone_positions: vec![[2.0, 0.0, 0.0]],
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
            views,
            view_dim: 1,
            aabb: [[0.0; 3]; 2],
            object_obbs: Vec::new(),
            human_instance_ids: Vec::new(),
            human_poses: Vec::new(),
            human_pose_steps: vec![
                vec![pose_step0_a, pose_step0_b],
                vec![pose_step1.clone(), pose_step1],
            ],
            human_bone_names: vec!["root".to_string(), "spine".to_string()],
            human_bone_parents: vec![-1, 0],
            ovoxel: None,
        };

        let scene_dir =
            save_sample_to_fs(&sample, tmp.path(), 0, 1, 1, false).expect("save should succeed");
        let meta_bytes = std::fs::read(scene_dir.join("meta.safetensors")).unwrap();
        let tensors = SafeTensors::deserialize(&meta_bytes).unwrap();
        let pose_shape = tensors
            .tensor("human_pose_position")
            .expect("pose position tensor missing")
            .shape()
            .to_vec();
        assert_eq!(pose_shape, vec![2, 2, 2, 3]);

        let loaded = load_sample_dir(scene_dir).expect("load should succeed");
        assert_eq!(loaded.human_pose_steps.len(), 2);
        assert_eq!(loaded.human_pose_steps[0].len(), 2);
        assert_eq!(loaded.human_pose_steps[1].len(), 2);
    }
}
