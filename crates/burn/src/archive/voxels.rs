//! O-voxel archives have used separate per-room tensors and a packed
//! representation. Validate ranges before splitting the packed arrays.
mod write;
use super::{Layout, read, values};
use crate::dataset::ZeroverseSample;
use anyhow::{Context, Result, bail, ensure};
use bevy_zeroverse::sample::OvoxelSample;
use safetensors::{Dtype, SafeTensors};
use std::{borrow::Cow, ops::Range};
pub(crate) use write::encode;

pub(super) fn decode(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    layout: Layout,
) -> Result<()> {
    if tensors.tensor("ovoxel_coords").is_ok() {
        return load(tensors, samples, "", matches!(layout, Layout::Batch(_)));
    }
    if let Layout::Batch(_) = layout {
        for name in tensors.names() {
            let Some(index) = name.strip_prefix("ovoxel_coords_") else {
                continue;
            };
            let room = samples
                .get_mut(index.parse::<usize>()?)
                .context("invalid O-voxel room index")?;
            load(
                tensors,
                std::slice::from_mut(room),
                &format!("_{index}"),
                false,
            )?;
        }
    }
    Ok(())
}

fn offsets(
    tensors: &SafeTensors<'_>,
    name: &str,
    packed: bool,
    rooms: usize,
    limit: usize,
) -> Result<Vec<Range<usize>>> {
    if !packed {
        return Ok(std::iter::once(0..limit).collect());
    }
    let table = read::<[i64; 2]>(tensors, name, Dtype::I64, &[rooms, 2])?;
    let mut cursor = 0;
    let ranges: Vec<_> = table
        .iter()
        .map(|&[start, len]| {
            let start = usize::try_from(start)?;
            let end = start
                .checked_add(usize::try_from(len)?)
                .context("O-voxel offset overflow")?;
            ensure!(
                start == cursor && end <= limit,
                "invalid {name} range {start}..{end}"
            );
            cursor = end;
            Ok(start..end)
        })
        .collect::<Result<_>>()?;
    ensure!(cursor == limit, "unassigned data after {name}");
    Ok(ranges)
}

// Older PyTorch exporters used signed int32 for all three integer
// fields. A negative value is not a representable coordinate or label.
fn nonnegative(bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| i32::from_le_bytes(*v) >= 0),
        "negative O-voxel value"
    );
    Ok(())
}

fn load(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    suffix: &str,
    packed: bool,
) -> Result<()> {
    let name = |field: &str| format!("ovoxel_{field}{suffix}");
    let tensor = tensors.tensor(&name("coords"))?;
    let &[n, 3] = tensor.shape() else {
        bail!("invalid O-voxel coordinates");
    };
    let coords: Cow<'_, [[u32; 3]]> = match tensor.dtype() {
        Dtype::U8 => Cow::Owned(
            tensor
                .data()
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| c.map(u32::from))
                .collect(),
        ),
        Dtype::U16 => Cow::Owned(
            values::<[u16; 3]>(tensor.data())?
                .iter()
                .map(|c| c.map(u32::from))
                .collect(),
        ),
        Dtype::U32 => values(tensor.data())?,
        Dtype::I32 => {
            nonnegative(tensor.data())?;
            values(tensor.data())?
        }
        _ => bail!("invalid O-voxel coordinate type"),
    };
    let dual = read::<[u8; 3]>(tensors, &name("dual_vertices"), Dtype::U8, &[n, 3])?;
    let base = read::<[u8; 4]>(tensors, &name("base_color"), Dtype::U8, &[n, 4])?;
    let intersect = read::<u8>(tensors, &name("intersected"), Dtype::U8, &[n])?;
    let semantics = match tensors.tensor(&name("semantic")) {
        Ok(t) if t.dtype() == Dtype::U8 && t.shape() == [n] => {
            Cow::Owned(t.data().iter().copied().map(u16::from).collect::<Vec<_>>())
        }
        Ok(t) if t.dtype() == Dtype::I32 && t.shape() == [n] => Cow::Owned(
            t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u16::try_from(i32::from_le_bytes(*v)))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        Ok(_) => read::<u16>(tensors, &name("semantic"), Dtype::U16, &[n])?,
        Err(_) if !packed => Cow::Owned(vec![0; n]),
        Err(error) => return Err(error.into()),
    };
    let rooms = samples.len();
    let res = tensors.tensor(&name("resolution"))?;
    let bounds = tensors.tensor(&name("aabb"))?;
    ensure!(
        matches!(res.dtype(), Dtype::U32 | Dtype::I32)
            && (res.shape() == [rooms] || !packed && res.shape().is_empty()),
        "invalid O-voxel resolution"
    );
    ensure!(
        bounds.dtype() == Dtype::F32
            && (bounds.shape() == [rooms, 2, 3] || !packed && bounds.shape() == [2, 3]),
        "invalid O-voxel bounds"
    );
    if res.dtype() == Dtype::I32 {
        nonnegative(res.data())?;
    }
    let res = values::<u32>(res.data())?;
    let bounds = values::<[[f32; 3]; 2]>(bounds.data())?;
    let labels = tensors.tensor(&name("semantic_labels"))?;
    ensure!(
        labels.dtype() == Dtype::U8 && labels.shape().len() == 1,
        "invalid O-voxel labels"
    );
    let ranges = offsets(tensors, "ovoxel_offsets", packed, rooms, n)?;
    let palettes = offsets(
        tensors,
        "ovoxel_semantic_label_offsets",
        packed,
        rooms,
        labels.data().len(),
    )?;
    for (room, (sample, range)) in samples.iter_mut().zip(ranges).enumerate() {
        if range.is_empty() {
            continue;
        }
        let bytes = &labels.data()[palettes[room].clone()];
        let mut palette: Vec<String> = if bytes.is_empty() {
            Vec::new()
        } else {
            serde_json::from_slice(bytes)?
        };
        if palette.is_empty() {
            palette.push("unlabeled".into());
        }
        let mut out = OvoxelSample {
            semantic_labels: palette,
            resolution: res[room],
            aabb: bounds[room],
            ..Default::default()
        };
        // The current writer sorts once. Avoid sorting and allocating a
        // second full list of (coord, dual, intersection, color, label).
        if coords[range.clone()].is_sorted() {
            out.coords.extend_from_slice(&coords[range.clone()]);
            out.dual_vertices.extend_from_slice(&dual[range.clone()]);
            out.intersected.extend_from_slice(&intersect[range.clone()]);
            out.base_color.extend_from_slice(&base[range.clone()]);
            out.semantics.extend_from_slice(&semantics[range]);
        } else {
            let mut indices: Vec<_> = range.collect();
            indices.sort_by_key(|&i| coords[i]);
            for i in indices {
                out.coords.push(coords[i]);
                out.dual_vertices.push(dual[i]);
                out.intersected.push(intersect[i]);
                out.base_color.push(base[i]);
                out.semantics.push(semantics[i]);
            }
        }
        sample.ovoxel = Some(out);
    }
    Ok(())
}
