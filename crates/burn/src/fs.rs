use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as ContextExt, Result};
use burn::data::dataset::{Dataset, DatasetError};
use ndarray::{Array2, Array3, ArrayD};
use ndarray_npy::NpzReader;
use safetensors::{Dtype, SafeTensors, serialize, tensor::TensorView};
use serde_json;

#[allow(clippy::type_complexity)]
type OvoxelTuple = ([u32; 3], [u8; 3], u8, [u8; 4], u16);

use crate::{
    chunk::{
        TensorData, build_tensor_views, decode_jpeg_to_rgba_f32, decode_rgba_bytes,
        encode_jpeg_from_rgba_f32, normalize_hdr_image_tonemap,
    },
    dataset::ZeroverseSample,
};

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

        sample_dirs.sort();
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
            let array = Array2::from_shape_vec((height, width), data.to_vec())
                .context("failed to build 2d array for npz")?;
            npz.add_array(key, &array)?;
        }
        3 => {
            let array = Array3::from_shape_vec((height, width, 3), data.to_vec())
                .context("failed to build 3d array for npz")?;
            npz.add_array(key, &array)?;
        }
        4 => {
            let array = Array3::from_shape_vec((height, width, 4), data.to_vec())
                .context("failed to build 4d array for npz")?;
            npz.add_array(key, &array)?;
        }
        _ => anyhow::bail!("unsupported channel count {channels} for npz write"),
    }

    npz.finish()?;
    Ok(())
}

fn parse_indices(stem: &str, prefix: &str) -> Option<(usize, usize)> {
    if !stem.starts_with(prefix) {
        return None;
    }
    let suffix = &stem[prefix.len()..];
    let mut parts = suffix.split('_');
    let timestep: usize = parts.next()?.parse().ok()?;
    let view: usize = parts.next()?.parse().ok()?;
    Some((timestep, view))
}

fn collect_color_files(dir: &Path) -> Result<Vec<(usize, usize, PathBuf)>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext_ok = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.eq_ignore_ascii_case("jpg") || s.eq_ignore_ascii_case("jpeg"))
            .unwrap_or(false);
        if !ext_ok {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if let Some((t, v)) = parse_indices(stem, "color_") {
            entries.push((t, v, path));
        }
    }
    entries.sort_by_key(|(t, v, _)| (*t, *v));
    Ok(entries)
}

fn load_npz_array(path: &Path, key: &str) -> Result<Option<(Vec<f32>, Vec<usize>)>> {
    if !path.exists() {
        return Ok(None);
    }
    let file = fs::File::open(path)?;
    let mut reader = NpzReader::new(file)?;
    let array: ArrayD<f32> = reader.by_name(key)?;
    let shape = array.shape().to_vec();
    let (data, _offset) = array.into_raw_vec_and_offset();
    Ok(Some((data, shape)))
}

fn reshape_plane(
    data: Vec<f32>,
    shape: &[usize],
    height: usize,
    width: usize,
    expected_channels: usize,
) -> Option<Vec<f32>> {
    let target_len = height * width * expected_channels.max(1);
    if expected_channels > 0 && data.len() == target_len {
        return Some(data);
    }

    match expected_channels {
        1 => {
            if data.len() == width {
                let mut out = Vec::with_capacity(target_len);
                for _ in 0..height {
                    out.extend_from_slice(&data);
                }
                return Some(out);
            }
            if data.len() == height * width {
                return Some(data);
            }
        }
        3 | 4 => {
            if data.len() == height * width {
                let mut out = Vec::with_capacity(target_len);
                for v in data {
                    for _ in 0..expected_channels {
                        out.push(v);
                    }
                }
                return Some(out);
            }
            if data.len() == width * expected_channels {
                let mut out = Vec::with_capacity(target_len);
                for _ in 0..height {
                    out.extend_from_slice(&data);
                }
                return Some(out);
            }
        }
        _ => {}
    }

    eprintln!(
        "could not coerce npz data (shape {:?}, len {}) to {}x{}x{}",
        shape,
        data.len(),
        height,
        width,
        expected_channels
    );
    None
}

fn fill_plane_from_npz(
    dir: &Path,
    key: &str,
    timestep: usize,
    view: usize,
    height: usize,
    width: usize,
    expected_channels: usize,
) -> Result<Option<Vec<f32>>> {
    let file = dir.join(format!("{key}_{timestep:03}_{view:02}.npz"));
    let Some((data, shape)) = load_npz_array(&file, key)? else {
        return Ok(None);
    };
    if shape.len() >= 3
        || (expected_channels == 1 && shape.len() == 2 && data.len() == height * width)
    {
        anyhow::ensure!(
            shape[..2] == [height, width],
            "native raster dimensions in {} disagree with camera calibration",
            file.display()
        );
    }
    let plane = reshape_plane(data, &shape, height, width, expected_channels)
        .with_context(|| format!("invalid plane dimensions in {}", file.display()))?;
    anyhow::ensure!(
        plane.iter().all(|value| value.is_finite()),
        "non-finite values in {}",
        file.display()
    );
    Ok(Some(plane))
}

fn decode_color(bytes: &[u8], expected_width: u32, expected_height: u32) -> Result<Vec<f32>> {
    let (w, h, rgba) = decode_jpeg_to_rgba_f32(bytes)?;
    if w != expected_width || h != expected_height {
        anyhow::bail!(
            "color image dimensions mismatch: expected {}x{}, got {}x{}",
            expected_width,
            expected_height,
            w,
            h
        );
    }
    Ok(rgba)
}

struct MetaFields {
    world_from_view: Vec<[[f32; 4]; 4]>,
    fovy: Vec<f32>,
    near: Vec<f32>,
    far: Vec<f32>,
    time: Vec<f32>,
    aabb: [[f32; 3]; 2],
    object_obbs: Vec<bevy_zeroverse::sample::ObjectObbSample>,
    human_instance_ids: Vec<i64>,
    human_poses: Vec<bevy_zeroverse::sample::HumanPoseSample>,
    human_pose_steps: Vec<Vec<bevy_zeroverse::sample::HumanPoseSample>>,
    human_bone_names: Vec<String>,
    human_bone_parents: Vec<i64>,
    ovoxel: Option<bevy_zeroverse::sample::OvoxelSample>,
}

fn decode_ovoxel_coords(tensor: &TensorView<'_>) -> Option<Vec<[u32; 3]>> {
    match tensor.dtype() {
        Dtype::U8 => {
            let raw: &[[u8; 3]] = bytemuck::cast_slice(tensor.data());
            let mut out = Vec::with_capacity(raw.len());
            for coord in raw {
                out.push([coord[0] as u32, coord[1] as u32, coord[2] as u32]);
            }
            Some(out)
        }
        Dtype::U16 => {
            let raw: &[[u16; 3]] = bytemuck::cast_slice(tensor.data());
            let mut out = Vec::with_capacity(raw.len());
            for coord in raw {
                out.push([coord[0] as u32, coord[1] as u32, coord[2] as u32]);
            }
            Some(out)
        }
        Dtype::U32 => {
            let raw: &[[u32; 3]] = bytemuck::cast_slice(tensor.data());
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
            let raw: &[u8] = bytemuck::cast_slice(tensor.data());
            raw.iter().map(|v| *v as u16).collect()
        }
        Dtype::U16 => {
            let raw: &[u16] = bytemuck::cast_slice(tensor.data());
            raw.to_vec()
        }
        _ => vec![0; default_len],
    }
}

fn parse_ovoxel_from_tensors(
    tensors: &SafeTensors,
) -> Option<bevy_zeroverse::sample::OvoxelSample> {
    let (Ok(coords), Ok(dual), Ok(intersected), Ok(base), Ok(res), Ok(aabb), Ok(semantic_labels)) = (
        tensors.tensor("ovoxel_coords"),
        tensors.tensor("ovoxel_dual_vertices"),
        tensors.tensor("ovoxel_intersected"),
        tensors.tensor("ovoxel_base_color"),
        tensors.tensor("ovoxel_resolution"),
        tensors.tensor("ovoxel_aabb"),
        tensors.tensor("ovoxel_semantic_labels"),
    ) else {
        return None;
    };

    let coords = decode_ovoxel_coords(&coords)?;
    let dual: &[[u8; 3]] = bytemuck::cast_slice(dual.data());
    let base: &[[u8; 4]] = bytemuck::cast_slice(base.data());
    let res: &[u32] = bytemuck::cast_slice(res.data());
    let aabb_data: &[[[f32; 3]; 2]] = bytemuck::cast_slice(aabb.data());
    let intersect_data: &[u8] = bytemuck::cast_slice(intersected.data());
    let semantic_tensor = tensors.tensor("ovoxel_semantic").ok();
    let semantics = decode_ovoxel_semantics(semantic_tensor.as_ref(), coords.len());
    let semantic_labels: Vec<String> =
        serde_json::from_slice(semantic_labels.data()).unwrap_or_else(|_| vec!["unlabeled".into()]);

    if coords.is_empty() {
        return None;
    }

    let mut zipped: Vec<OvoxelTuple> = coords
        .iter()
        .enumerate()
        .map(|(i, c)| {
            (
                *c,
                dual.get(i).copied().unwrap_or([0, 0, 0]),
                intersect_data.get(i).copied().unwrap_or(0),
                base.get(i).copied().unwrap_or([0, 0, 0, 0]),
                semantics.get(i).copied().unwrap_or(0),
            )
        })
        .collect();
    zipped.sort_by_key(|a| a.0);

    let mut ov = bevy_zeroverse::sample::OvoxelSample {
        coords: Vec::with_capacity(zipped.len()),
        dual_vertices: Vec::with_capacity(zipped.len()),
        intersected: Vec::with_capacity(zipped.len()),
        base_color: Vec::with_capacity(zipped.len()),
        semantics: Vec::with_capacity(zipped.len()),
        semantic_labels,
        resolution: *res.first().unwrap_or(&0),
        aabb: *aabb_data.first().unwrap_or(&[[0.0; 3]; 2]),
    };
    for (c, d, inter, bc, s) in zipped.into_iter() {
        ov.coords.push(c);
        ov.dual_vertices.push(d);
        ov.intersected.push(inter);
        ov.base_color.push(bc);
        ov.semantics.push(s);
    }
    Some(ov)
}

fn load_meta(dir: &Path, steps: usize, view_dim: usize) -> Result<MetaFields> {
    let meta_path = dir.join(META_FILE);
    let data = fs::read(&meta_path).with_context(|| format!("failed to read {:?}", meta_path))?;
    let tensors = SafeTensors::deserialize(&data)?;
    let mut class_names: Vec<String> = Vec::new();
    if let Ok(class_tensor) = tensors.tensor("object_obb_class_names") {
        let bytes: Vec<u8> = bytemuck::cast_slice(class_tensor.data()).to_vec();
        if let Ok(names) = serde_json::from_slice::<Vec<String>>(&bytes) {
            class_names = names;
        }
    }
    let mut human_bone_names: Vec<String> = Vec::new();
    if let Ok(name_tensor) = tensors.tensor("human_pose_bone_names") {
        let bytes: Vec<u8> = bytemuck::cast_slice(name_tensor.data()).to_vec();
        if let Ok(names) = serde_json::from_slice::<Vec<String>>(&bytes) {
            human_bone_names = names;
        }
    }
    let mut human_bone_parents: Vec<i64> = Vec::new();
    if let Ok(parent_tensor) = tensors.tensor("human_pose_bone_parents") {
        let parents: &[i64] = bytemuck::cast_slice(parent_tensor.data());
        human_bone_parents = parents.to_vec();
    }

    let default_len = steps * view_dim;
    let mut world_from_view = vec![[[0.0; 4]; 4]; default_len];
    let mut fovy = vec![0.0; default_len];
    let mut near = vec![0.0; default_len];
    let mut far = vec![0.0; default_len];
    let mut time = vec![0.0; default_len];
    let mut aabb = [[0.0; 3]; 2];
    let mut object_obbs = Vec::new();
    let mut human_poses = Vec::new();
    let mut human_pose_steps = Vec::new();

    if let Ok(tensor) = tensors.tensor("world_from_view") {
        let data: &[f32] = bytemuck::cast_slice(tensor.data());
        let shape = tensor.shape();
        let shape = if !shape.is_empty() && shape[0] == 1 {
            &shape[1..]
        } else {
            shape
        };

        if shape.len() == 4 {
            let (s, v) = (shape[0], shape[1]);
            for t in 0..s.min(steps) {
                for vi in 0..v.min(view_dim) {
                    let idx = (t * view_dim + vi).min(world_from_view.len() - 1);
                    let start = (t * v + vi) * 16;
                    if start + 16 > data.len() {
                        continue;
                    }
                    let mut mat = [[0.0f32; 4]; 4];
                    for r in 0..4 {
                        for c in 0..4 {
                            mat[r][c] = data[start + r * 4 + c];
                        }
                    }
                    world_from_view[idx] = mat;
                }
            }
        }
    }

    for (name, target) in [
        ("fovy", &mut fovy),
        ("near", &mut near),
        ("far", &mut far),
        ("time", &mut time),
    ] {
        if let Ok(tensor) = tensors.tensor(name) {
            let data: &[f32] = bytemuck::cast_slice(tensor.data());
            let shape = tensor.shape();
            let shape = if !shape.is_empty() && shape[0] == 1 {
                &shape[1..]
            } else {
                shape
            };

            let (s, v) = if shape.len() >= 2 {
                (shape[0], shape[1])
            } else {
                (steps, view_dim)
            };

            for t in 0..s.min(steps) {
                for vi in 0..v.min(view_dim) {
                    let idx = (t * view_dim + vi).min(target.len() - 1);
                    let data_idx = if shape.len() == 3 {
                        (t * v + vi) * shape[2]
                    } else {
                        t * v + vi
                    };
                    target[idx] = data.get(data_idx).cloned().unwrap_or(0.0);
                }
            }
        }
    }

    if let Ok(tensor) = tensors.tensor("aabb") {
        let data: &[f32] = bytemuck::cast_slice(tensor.data());
        if data.len() >= 6 {
            aabb = [[data[0], data[1], data[2]], [data[3], data[4], data[5]]];
        }
    }

    if let (Ok(center), Ok(scale), Ok(rotation), Ok(class_idx)) = (
        tensors.tensor("object_obb_center"),
        tensors.tensor("object_obb_scale"),
        tensors.tensor("object_obb_rotation"),
        tensors.tensor("object_obb_class_idx"),
    ) {
        let centers: &[f32] = bytemuck::cast_slice(center.data());
        let scales: &[f32] = bytemuck::cast_slice(scale.data());
        let rotations: &[f32] = bytemuck::cast_slice(rotation.data());
        let class_ids: &[i64] = bytemuck::cast_slice(class_idx.data());

        let count = center.shape().first().copied().unwrap_or(0);
        let instance_tensor = tensors.tensor("object_obb_instance_ids").ok();
        let instance_ids: Option<&[i64]> = if let Some(tensor) = instance_tensor.as_ref() {
            anyhow::ensure!(
                tensor.dtype() == Dtype::I64 && tensor.shape() == [count],
                "invalid OBB instance IDs"
            );
            Some(bytemuck::cast_slice(tensor.data()))
        } else {
            None
        };
        for i in 0..count {
            let cls = class_ids.get(i).copied().unwrap_or(-1);
            if cls < 0 {
                continue;
            }
            let c_idx = i * 3;
            let r_idx = i * 4;
            let class_name = class_names
                .get(cls as usize)
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());

            object_obbs.push(bevy_zeroverse::sample::ObjectObbSample {
                instance_id: instance_ids
                    .and_then(|ids| ids.get(i).copied())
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

    if let (Ok(position), Ok(rotation)) = (
        tensors.tensor("human_pose_position"),
        tensors.tensor("human_pose_rotation"),
    ) {
        let positions: &[f32] = bytemuck::cast_slice(position.data());
        let rotations: &[f32] = bytemuck::cast_slice(rotation.data());

        let shape = position.shape();
        let (pose_steps, human_count, bone_count, has_steps) = match shape.len() {
            4 => (
                shape.first().copied().unwrap_or(1),
                shape.get(1).copied().unwrap_or(0),
                shape.get(2).copied().unwrap_or(0),
                true,
            ),
            3 => (
                1,
                shape.first().copied().unwrap_or(0),
                shape.get(1).copied().unwrap_or(0),
                false,
            ),
            _ => (0, 0, 0, false),
        };

        for step in 0..pose_steps {
            let mut step_poses = Vec::with_capacity(human_count);
            for human_idx in 0..human_count {
                let mut bone_positions = Vec::with_capacity(bone_count);
                let mut bone_rotations = Vec::with_capacity(bone_count);

                for bone_idx in 0..bone_count {
                    let base = if has_steps {
                        ((step * human_count + human_idx) * bone_count + bone_idx) * 3
                    } else {
                        (human_idx * bone_count + bone_idx) * 3
                    };
                    let pos = if base + 2 < positions.len() {
                        [positions[base], positions[base + 1], positions[base + 2]]
                    } else {
                        [0.0; 3]
                    };
                    bone_positions.push(pos);

                    let r_base = if has_steps {
                        ((step * human_count + human_idx) * bone_count + bone_idx) * 4
                    } else {
                        (human_idx * bone_count + bone_idx) * 4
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

                step_poses.push(bevy_zeroverse::sample::HumanPoseSample {
                    bone_positions,
                    bone_rotations,
                });
            }

            human_pose_steps.push(step_poses);
        }

        human_poses = human_pose_steps.first().cloned().unwrap_or_default();
    }

    let human_instance_ids = if let Ok(tensor) = tensors.tensor("human_instance_ids") {
        anyhow::ensure!(
            tensor.dtype() == Dtype::I64 && tensor.shape() == [human_poses.len()],
            "invalid human instance IDs"
        );
        bytemuck::cast_slice::<u8, i64>(tensor.data()).to_vec()
    } else {
        Vec::new()
    };
    Ok(MetaFields {
        world_from_view,
        fovy,
        near,
        far,
        time,
        aabb,
        object_obbs,
        human_instance_ids,
        human_poses,
        human_pose_steps,
        human_bone_names,
        human_bone_parents,
        ovoxel: parse_ovoxel_from_tensors(&tensors),
    })
}

pub fn load_sample_dir(dir: impl AsRef<Path>) -> Result<ZeroverseSample> {
    let dir = dir.as_ref();
    let color_files = collect_color_files(dir)?;
    let mut captured_files = color_files.clone();
    let mut annotation_dimensions = None;
    if captured_files.is_empty() {
        for name in [
            "depth",
            "normal",
            "semantic",
            "position",
            "optical_flow",
            "motion_vectors",
            "co_visibility",
        ] {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().is_some_and(|extension| extension == "npz")
                    && let Some((t, v)) = path
                        .file_stem()
                        .and_then(|stem| stem.to_str())
                        .and_then(|stem| parse_indices(stem, &format!("{name}_")))
                {
                    let shape = if name == "co_visibility" {
                        let mut archive = ndarray_npy::NpzReader::new(std::fs::File::open(&path)?)?;
                        let array: ndarray::Array3<u16> = archive.by_name(name)?;
                        array.shape().to_vec()
                    } else {
                        load_npz_array(&path, name)?
                            .context("annotation plane missing")?
                            .1
                    };
                    anyhow::ensure!(
                        shape.len() >= 2,
                        "annotation image must have height/width dimensions"
                    );
                    annotation_dimensions = Some((shape[1] as u32, shape[0] as u32));
                    captured_files.push((t, v, path));
                }
            }
            if !captured_files.is_empty() {
                break;
            }
        }
    }
    anyhow::ensure!(
        !captured_files.is_empty(),
        "no captured image planes found in {}",
        dir.display()
    );
    let timesteps: BTreeSet<usize> = captured_files.iter().map(|(t, _, _)| *t).collect();
    let views: BTreeSet<usize> = captured_files.iter().map(|(_, v, _)| *v).collect();
    let steps = timesteps.len().max(1);
    let view_dim = views.len().max(1);

    if dir.join("co_visibility_metadata.json").exists() {
        anyhow::ensure!(
            timesteps.iter().copied().eq(0..steps) && views.iter().copied().eq(0..view_dim),
            "non-contiguous co-visibility camera/timestep set"
        );
        let bytes = fs::read(dir.join(META_FILE))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        anyhow::ensure!(
            tensors.tensor("fovy")?.shape() == [steps, view_dim, 1],
            "co-visibility image set differs from calibrated camera/timestep metadata"
        );
    }

    let mut color_map: BTreeMap<(usize, usize), PathBuf> = BTreeMap::new();
    for (t, v, path) in color_files {
        color_map.insert((t, v), path);
    }

    let (width, height) = if let Some(dimensions) = annotation_dimensions {
        dimensions
    } else {
        let first_color = color_map
            .values()
            .next()
            .context("no color paths after map build")?;
        let (width, height, _) = decode_jpeg_to_rgba_f32(&fs::read(first_color)?)?;
        (width, height)
    };

    let meta = load_meta(dir, steps, view_dim)?;

    let mut sample = ZeroverseSample {
        views: vec![Default::default(); steps * view_dim],
        view_dim: view_dim as u32,
        aabb: meta.aabb,
        object_obbs: meta.object_obbs,
        human_instance_ids: meta.human_instance_ids,
        human_poses: meta.human_poses,
        human_pose_steps: meta.human_pose_steps,
        human_bone_names: meta.human_bone_names,
        human_bone_parents: meta.human_bone_parents,
        ovoxel: meta.ovoxel.clone(),
        indoor: None,
        indoor_render_metadata: None,
        sampling: None,
        co_visibility_metadata: None,
        annotation_precision: Default::default(),
        annotation_glass: Default::default(),
        color_encoding: Default::default(),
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
    let timestep_list: Vec<usize> = timesteps.into_iter().collect();
    let view_list: Vec<usize> = views.into_iter().collect();

    let calibration_bytes = fs::read(dir.join(META_FILE))?;
    crate::calibration::decode(
        &SafeTensors::deserialize(&calibration_bytes)?,
        std::slice::from_mut(&mut sample),
        &[timestep_list.len(), view_dim],
        None,
    )?;
    crate::calibration::validate_bank(&sample)?;

    for (t_idx, t_val) in timestep_list.iter().enumerate() {
        for (v_idx, v_val) in view_list.iter().enumerate() {
            let idx = t_idx * view_dim + v_idx;
            let view = sample
                .views
                .get_mut(idx)
                .context("sample views indexing failed")?;

            let [width, height] = view.image_size([width, height]);
            view.world_from_view = meta
                .world_from_view
                .get(idx)
                .cloned()
                .unwrap_or([[0.0; 4]; 4]);
            view.fovy = *meta.fovy.get(idx).unwrap_or(&0.0);
            view.near = *meta.near.get(idx).unwrap_or(&0.0);
            view.far = *meta.far.get(idx).unwrap_or(&0.0);
            view.time = *meta.time.get(idx).unwrap_or(&0.0);

            if let Some(path) = color_map.get(&(*t_val, *v_val)) {
                let bytes = fs::read(path)?;
                let rgba = decode_color(&bytes, width, height)?;
                view.color = bytemuck::cast_slice(&rgba).to_vec();
            }
            if let Some(plane) = fill_plane_from_npz(
                dir,
                "color",
                *t_val,
                *v_val,
                height as usize,
                width as usize,
                3,
            )? {
                let rgba: Vec<f32> = plane
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 1.0])
                    .collect();
                view.color = bytemuck::cast_slice(&rgba).to_vec();
            }

            if let Some(depth_plane) = fill_plane_from_npz(
                dir,
                "depth",
                *t_val,
                *v_val,
                height as usize,
                width as usize,
                1,
            )? {
                let mut rgba = Vec::with_capacity(depth_plane.len() * 4);
                for d in depth_plane {
                    rgba.extend_from_slice(&[d, d, d, d]);
                }
                view.depth = bytemuck::cast_slice(&rgba).to_vec();
            }

            if let Some(normal_plane) = fill_plane_from_npz(
                dir,
                "normal",
                *t_val,
                *v_val,
                height as usize,
                width as usize,
                3,
            )? {
                let mut rgba = Vec::with_capacity(normal_plane.len() / 3 * 4);
                for chunk in normal_plane.as_chunks::<3>().0.iter() {
                    rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], chunk[0]]);
                }
                view.normal = bytemuck::cast_slice(&rgba).to_vec();
            }

            let semantic_path = dir.join(format!("semantic_{t_val:03}_{v_val:02}.jpg"));
            if let Some(plane) = fill_plane_from_npz(
                dir,
                "semantic",
                *t_val,
                *v_val,
                height as usize,
                width as usize,
                3,
            )? {
                let rgba: Vec<f32> = plane
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2], 1.0])
                    .collect();
                view.semantic = bytemuck::cast_slice(&rgba).to_vec();
            } else if semantic_path.exists() {
                let bytes = fs::read(&semantic_path)?;
                let (w, h, rgba) = decode_jpeg_to_rgba_f32(&bytes)?;
                if w == width && h == height {
                    view.semantic = bytemuck::cast_slice(&rgba).to_vec();
                }
            }

            if let Some(position_plane) = fill_plane_from_npz(
                dir,
                "position",
                *t_val,
                *v_val,
                height as usize,
                width as usize,
                3,
            )? {
                let mut rgba = Vec::with_capacity(position_plane.len() / 3 * 4);
                for chunk in position_plane.as_chunks::<3>().0.iter() {
                    rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], chunk[0]]);
                }
                view.position = bytemuck::cast_slice(&rgba).to_vec();
            }

            if let Some(plane) = crate::co_visibility::load_view(
                dir,
                *t_val,
                *v_val,
                [height as usize, width as usize],
                view_dim,
            )? {
                anyhow::ensure!(
                    sample.co_visibility_metadata.is_some(),
                    "missing co-visibility metadata"
                );
                view.co_visibility = plane;
            } else {
                anyhow::ensure!(
                    sample.co_visibility_metadata.is_none(),
                    "missing co-visibility view"
                );
            }
            for name in ["optical_flow", "motion_vectors"] {
                if let Some((plane, shape)) =
                    load_npz_array(&dir.join(format!("{name}_{t_val:03}_{v_val:02}.npz")), name)?
                {
                    anyhow::ensure!(
                        shape == [height as usize, width as usize, 4],
                        "flow NPZ must be H x W x 4"
                    );
                    let metadata: serde_json::Value =
                        serde_json::from_slice(&fs::read(dir.join("flow_metadata.json"))?)?;
                    anyhow::ensure!(
                        metadata["schema_version"] == 1,
                        "unknown numeric flow convention"
                    );
                    let bytes = bytemuck::cast_slice(&plane).to_vec();
                    crate::flow::validate(&bytes, height as usize * width as usize)?;
                    if name == "optical_flow" {
                        view.optical_flow = bytes;
                    } else {
                        view.motion_vectors = bytes;
                    }
                } else {
                    anyhow::ensure!(
                        !dir.join(format!("{name}_{t_val:03}_{v_val:02}.jpg"))
                            .exists(),
                        "legacy colored flow JPEG is a visualization, not optical-flow ground truth"
                    );
                }
            }
        }
    }

    // Legacy O-Voxel payload from ovxel.vxz
    if sample.ovoxel.is_none() {
        let ov_path = dir.join("ovoxel.vxz");
        if ov_path.exists()
            && let Ok(bytes) = fs::read(&ov_path)
            && let Ok(tensors) = SafeTensors::deserialize(&bytes)
        {
            sample.ovoxel = parse_ovoxel_from_tensors(&tensors);
        }
    }

    Ok(sample)
}

fn build_ovoxel_tensor_views(
    ov: &bevy_zeroverse::sample::OvoxelSample,
    tensors: &mut Vec<TensorData>,
) -> Result<()> {
    let semantics: Vec<u16> = if ov.semantics.len() == ov.coords.len() {
        ov.semantics.clone()
    } else {
        vec![0; ov.coords.len()]
    };

    let mut zipped: Vec<OvoxelTuple> = ov
        .coords
        .iter()
        .zip(ov.dual_vertices.iter())
        .zip(ov.intersected.iter())
        .zip(ov.base_color.iter())
        .zip(semantics.iter())
        .map(|((((c, d), i), bc), s)| (*c, *d, *i, *bc, *s))
        .collect();
    zipped.sort_by_key(|a| a.0);

    let mut coords: Vec<u32> = Vec::with_capacity(zipped.len() * 3);
    let mut dual: Vec<u8> = Vec::with_capacity(zipped.len() * 3);
    let mut intersected: Vec<u8> = Vec::with_capacity(zipped.len());
    let mut base_color: Vec<u8> = Vec::with_capacity(zipped.len() * 4);
    let mut semantic: Vec<u16> = Vec::with_capacity(zipped.len());
    for (c, d, i, bc, s) in zipped {
        coords.extend_from_slice(&c);
        dual.extend_from_slice(&d);
        intersected.push(i);
        base_color.extend_from_slice(&bc);
        semantic.push(s);
    }

    let semantic_bytes = serde_json::to_vec(&ov.semantic_labels)?;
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
            bytemuck::cast_slice(&coords_u16).to_vec()
        }
        Dtype::U32 => bytemuck::cast_slice(&coords).to_vec(),
        _ => Vec::new(),
    };
    let max_semantic = semantic.iter().copied().max().unwrap_or(0);
    anyhow::ensure!(
        ov.semantic_labels.len() < 256,
        "ovoxel semantic label count {} exceeds u8 range",
        ov.semantic_labels.len()
    );
    anyhow::ensure!(
        max_semantic < 256,
        "ovoxel semantic id {} exceeds u8 range",
        max_semantic
    );
    let semantic_u8: Vec<u8> = semantic.iter().map(|s| *s as u8).collect();

    tensors.push(TensorData::new(
        "ovoxel_coords",
        coord_dtype,
        vec![coords_len / 3, 3],
        coord_bytes,
    ));
    tensors.push(TensorData::new(
        "ovoxel_dual_vertices",
        Dtype::U8,
        vec![dual_len / 3, 3],
        dual,
    ));
    tensors.push(TensorData::new(
        "ovoxel_intersected",
        Dtype::U8,
        vec![intersected.len()],
        intersected,
    ));
    tensors.push(TensorData::new(
        "ovoxel_base_color",
        Dtype::U8,
        vec![base_color.len() / 4, 4],
        base_color,
    ));
    tensors.push(TensorData::new(
        "ovoxel_semantic",
        Dtype::U8,
        vec![semantic_u8.len()],
        semantic_u8,
    ));
    tensors.push(TensorData::new(
        "ovoxel_semantic_labels",
        Dtype::U8,
        vec![semantic_bytes.len()],
        semantic_bytes,
    ));
    tensors.push(TensorData::new(
        "ovoxel_resolution",
        Dtype::U32,
        vec![1],
        bytemuck::cast_slice(&[ov.resolution]).to_vec(),
    ));
    tensors.push(TensorData::new(
        "ovoxel_aabb",
        Dtype::F32,
        vec![1, 2, 3],
        bytemuck::cast_slice(&ov.aabb).to_vec(),
    ));

    Ok(())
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
    let scene_dir = output_dir.join(format!(".{sample_idx:06}.tmp-{}", std::process::id()));
    if let Some(sampling) = &sample.sampling {
        sampling.validate().map_err(anyhow::Error::msg)?;
    }
    fs::create_dir(&scene_dir)?;
    if let Some(sampling) = &sample.sampling {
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

    let view_dim = sample.view_dim as usize;
    anyhow::ensure!(view_dim > 0, "view_dim must be > 0");
    anyhow::ensure!(
        sample.views.len().checked_rem(view_dim) == Some(0),
        "view count must be a multiple of view_dim"
    );
    let steps = (sample.views.len() / view_dim).max(1);

    if sample.views.iter().any(|v| !v.co_visibility.is_empty()) {
        anyhow::ensure!(
            sample.views.iter().all(|v| !v.co_visibility.is_empty()),
            "co-visibility must be present for every view"
        );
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

    let native = crate::calibration::native_formats(std::slice::from_ref(sample));
    let [width, height] = if native {
        sample.views[0].image_size([width, height])
    } else {
        [width, height]
    };
    let mixed = native
        && sample
            .views
            .iter()
            .any(|v| v.image_size([width, height]) != [width, height]);
    let pixel_count = (height * width) as usize;
    let mut color_tensor: Option<Vec<f32>> = sample
        .views
        .iter()
        .any(|v| !mixed && !v.color.is_empty())
        .then(|| vec![0.0; steps * view_dim * pixel_count * 3]);
    for name in ["optical_flow", "motion_vectors"] {
        let presence: Vec<_> = sample
            .views
            .iter()
            .map(|v| {
                if name == "optical_flow" {
                    !v.optical_flow.is_empty()
                } else {
                    !v.motion_vectors.is_empty()
                }
            })
            .collect();
        anyhow::ensure!(
            presence.iter().all(|v| *v == presence[0]),
            "{name} must be present for every timestep/camera or absent throughout"
        );
    }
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
                    &scene_dir,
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
                    &scene_dir,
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
                let position_plane: Vec<f32> = pos_rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect();
                write_npz(
                    &scene_dir.join(format!("position_{t:03}_{v:02}.npz")),
                    "position",
                    &position_plane,
                    height as usize,
                    width as usize,
                    3,
                )?;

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
                    &scene_dir,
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

    if export_ovoxel && let Some(ref ov) = sample.ovoxel {
        build_ovoxel_tensor_views(ov, &mut tensors)?;
    }

    tensors.extend(crate::calibration::encode(
        std::slice::from_ref(sample),
        &[steps, view_dim],
        (!mixed).then_some([width, height]),
    )?);
    let views = build_tensor_views(&tensors)?;
    let meta = serialize(views, None)?;
    fs::write(scene_dir.join(META_FILE), meta)?;

    fs::rename(&scene_dir, &final_dir)?;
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
