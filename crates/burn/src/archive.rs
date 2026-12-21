//! Shared metadata reader for per-room files and batched safetensors.
//! The time axis can have length one in either layout. Infer batch axes
//! from the storage format and rank, never from the first extent alone.
use crate::dataset::ZeroverseSample;
use anyhow::{Context, Result, ensure};
use bevy_zeroverse::sample::View;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::borrow::Cow;

mod geometry;
pub(crate) mod position;
pub(crate) mod voxels;
pub(crate) mod write;

/// Six-digit padding is a minimum width. The millionth index must follow
/// 999999 in chunk readers, folder readers and resumed jobs alike.
pub(crate) fn sort_indexed(paths: &mut [std::path::PathBuf]) {
    fn index(path: &std::path::Path) -> Option<usize> {
        let prefix = path.file_name()?.to_str()?.split('.').next()?;
        if !prefix.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        prefix.parse().ok()
    }
    paths.sort_unstable_by(|a, b| {
        match (index(a), index(b)) {
            (Some(x), Some(y)) => x.cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
        .then_with(|| a.cmp(b))
    });
}

/// A directory stores one room without the leading batch axis.
#[derive(Clone, Copy)]
pub(crate) enum Layout {
    Directory,
    Batch(usize),
}

impl Layout {
    fn shape(self, tail: &[usize]) -> Vec<usize> {
        match self {
            Self::Directory => tail.to_vec(),
            Self::Batch(n) => [std::slice::from_ref(&n), tail].concat(),
        }
    }

    fn room_shape<'a>(self, shape: &'a [usize], name: &str) -> Result<&'a [usize]> {
        match self {
            Self::Directory => Ok(shape),
            Self::Batch(n) => shape
                .strip_prefix(&[n])
                .with_context(|| format!("invalid {name} batch dimension")),
        }
    }
}

/// Tensor payloads may begin at unaligned byte offsets. Keep the aligned
/// path zero-copy and handle other valid offsets without a panicking cast.
pub(crate) fn values<T: bytemuck::Pod>(bytes: &[u8]) -> Result<Cow<'_, [T]>> {
    if let Ok(slice) = bytemuck::try_cast_slice(bytes) {
        return Ok(Cow::Borrowed(slice));
    }
    let size = size_of::<T>();
    ensure!(
        size != 0 && bytes.len().is_multiple_of(size),
        "invalid tensor element size"
    );
    Ok(Cow::Owned(
        bytes
            .chunks_exact(size)
            .map(bytemuck::pod_read_unaligned)
            .collect(),
    ))
}

pub(crate) fn read<'a, T: bytemuck::Pod>(
    tensors: &SafeTensors<'a>,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<Cow<'a, [T]>> {
    let tensor = tensors.tensor(name)?;
    ensure!(
        tensor.dtype() == dtype && tensor.shape() == shape,
        "expected {name} {dtype:?} {shape:?}, got {:?} {:?}",
        tensor.dtype(),
        tensor.shape()
    );
    values(tensor.data())
}

pub(crate) fn metadata(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    layout: Layout,
    steps: usize,
    cameras: usize,
) -> Result<()> {
    // Older single-room files can have an explicit unit batch prefix for
    // camera fields. Check the complete shape, including any channel axis.
    let view_shape = |tensor: &TensorView<'_>, tail: &[usize]| {
        tensor.shape() == layout.shape(tail)
            || matches!(layout, Layout::Directory)
                && tensor.shape().strip_prefix(&[1]) == Some(tail)
    };
    if let Ok(tensor) = tensors.tensor("world_from_view") {
        ensure!(
            tensor.dtype() == Dtype::F32 && view_shape(&tensor, &[steps, cameras, 4, 4]),
            "invalid world_from_view camera grid"
        );
        let matrices = values::<[[f32; 4]; 4]>(tensor.data())?;
        for (view, matrix) in samples
            .iter_mut()
            .flat_map(|s| &mut s.views)
            .zip(matrices.iter())
        {
            view.world_from_view = *matrix;
        }
    }
    type Field = fn(&mut View) -> &mut f32;
    let fields: [(&str, Field); 4] = [
        ("fovy", |view| &mut view.fovy),
        ("near", |view| &mut view.near),
        ("far", |view| &mut view.far),
        ("time", |view| &mut view.time),
    ];
    for (name, field) in fields {
        if let Ok(tensor) = tensors.tensor(name) {
            ensure!(
                tensor.dtype() == Dtype::F32
                    && (view_shape(&tensor, &[steps, cameras, 1])
                        || view_shape(&tensor, &[steps, cameras])),
                "invalid {name} camera grid"
            );
            let scalars = values::<f32>(tensor.data())?;
            for (view, scalar) in samples
                .iter_mut()
                .flat_map(|s| &mut s.views)
                .zip(scalars.iter())
            {
                *field(view) = *scalar;
            }
        }
    }
    if tensors.tensor("aabb").is_ok() {
        let bounds = read::<[[f32; 3]; 2]>(tensors, "aabb", Dtype::F32, &layout.shape(&[2, 3]))?;
        for (sample, aabb) in samples.iter_mut().zip(bounds.iter()) {
            sample.aabb = *aabb;
        }
    }
    geometry::objects(tensors, samples, layout)?;
    geometry::poses(tensors, samples, layout, steps)?;
    voxels::decode(tensors, samples, layout)
}

/// Expand an already validated flat raster directly into a capture byte
/// buffer. Older three-channel vector planes used their first value for W.
pub(crate) enum Packing {
    Gray,
    Rgb,
    Vector,
    Rgba,
}
impl Packing {
    pub(crate) fn channels(&self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb | Self::Vector => 3,
            Self::Rgba => 4,
        }
    }

    pub(crate) fn expand(&self, data: &[f32]) -> Vec<u8> {
        if matches!(self, Self::Rgba) {
            return bytemuck::cast_slice(data).to_vec();
        }
        let mut bytes = vec![0u8; data.len() / self.channels() * 16];
        let pixels = bytes.as_chunks_mut::<16>().0;
        if matches!(self, Self::Gray) {
            for (pixel, &d) in pixels.iter_mut().zip(data) {
                *pixel = bytemuck::cast([d; 4]);
            }
        } else {
            for (pixel, &[r, g, b]) in pixels.iter_mut().zip(data.as_chunks::<3>().0) {
                let alpha = if matches!(self, Self::Rgb) { 1. } else { r };
                *pixel = bytemuck::cast([r, g, b, alpha]);
            }
        }
        bytes
    }
}

pub(crate) fn legacy_voxels(tensors: &SafeTensors<'_>, sample: &mut ZeroverseSample) -> Result<()> {
    voxels::decode(tensors, std::slice::from_mut(sample), Layout::Directory)
}
