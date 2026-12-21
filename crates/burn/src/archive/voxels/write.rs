//! Write sparse attributes straight into the encoded buffers. A two-million
//! cell room otherwise needs an extra copy of every attribute just to sort
//! already ordered coordinates, plus a uint32 copy of the packed XYZ cells.
use crate::{archive::Layout, chunk::TensorData, dataset::ZeroverseSample};
use anyhow::{Context, Result};
use bytemuck::cast_slice;
use safetensors::Dtype;

fn width(max: u32) -> Dtype {
    match max {
        0..=255 => Dtype::U8,
        256..=65535 => Dtype::U16,
        _ => Dtype::U32,
    }
}

fn push_coord(out: &mut Vec<u8>, dtype: Dtype, xyz: [u32; 3]) {
    match dtype {
        Dtype::U8 => out.extend_from_slice(&xyz.map(|v| v as u8)),
        Dtype::U16 => out.extend_from_slice(cast_slice(&xyz.map(|v| v as u16))),
        _ => out.extend_from_slice(cast_slice(&xyz)),
    }
}

fn push_class(out: &mut Vec<u8>, dtype: Dtype, value: u16) {
    if dtype == Dtype::U8 {
        out.push(value as u8);
    } else {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// The common preflight has checked the five attribute counts for every room.
pub(crate) fn encode(
    samples: &[ZeroverseSample],
    layout: Layout,
    tensors: &mut Vec<TensorData>,
) -> Result<()> {
    let rooms = samples.len();
    let volumes = || samples.iter().filter_map(|s| s.ovoxel.as_ref());
    let mut n = 0usize;
    let mut max_coord = 0u32;
    let mut max_class = 0u16;
    for ov in volumes() {
        n = n
            .checked_add(ov.coords.len())
            .context("O-voxel count overflow")?;
        max_coord = max_coord.max(
            ov.coords
                .as_flattened()
                .iter()
                .copied()
                .max()
                .unwrap_or_default(),
        );
        max_class = max_class.max(ov.semantics.iter().copied().max().unwrap_or_default());
    }
    let coordinate = width(max_coord);
    let class = width(max_class.into());
    let capacity = |components: usize, dtype: Dtype| -> Result<usize> {
        n.checked_mul(components * dtype.bitsize() / 8)
            .filter(|&len| len <= isize::MAX as usize)
            .context("O-voxel byte count overflow")
    };
    let mut coords = Vec::with_capacity(capacity(3, coordinate)?);
    let mut color = Vec::with_capacity(capacity(4, Dtype::U8)?);
    let mut dual = Vec::with_capacity(3 * n);
    let mut edges = Vec::with_capacity(n);
    let mut semantics = Vec::with_capacity(capacity(1, class)?);
    let mut labels = Vec::new();
    let mut offsets = Vec::with_capacity(rooms);
    let mut palettes = Vec::with_capacity(rooms);
    let mut resolution = Vec::with_capacity(rooms);
    let mut bounds = Vec::with_capacity(rooms);
    for room in samples {
        let first = i64::try_from(edges.len())?;
        let palette = i64::try_from(labels.len())?;
        let Some(ov) = &room.ovoxel else {
            offsets.push([first, 0]);
            palettes.push([palette, 0]);
            resolution.push(0);
            bounds.push([[0.; 3]; 2]);
            continue;
        };
        offsets.push([first, ov.coords.len().try_into()?]);
        serde_json::to_writer(&mut labels, &ov.semantic_labels)?;
        palettes.push([palette, i64::try_from(labels.len())? - palette]);
        resolution.push(ov.resolution);
        bounds.push(ov.aabb);
        if ov.coords.is_sorted() {
            for &c in &ov.coords {
                push_coord(&mut coords, coordinate, c);
            }
            for &id in &ov.semantics {
                push_class(&mut semantics, class, id);
            }
            dual.extend_from_slice(ov.dual_vertices.as_flattened());
            edges.extend_from_slice(&ov.intersected);
            color.extend_from_slice(ov.base_color.as_flattened());
        } else {
            let mut order: Vec<_> = (0..ov.coords.len()).collect();
            order.sort_by_key(|&i| ov.coords[i]);
            for i in order {
                push_coord(&mut coords, coordinate, ov.coords[i]);
                push_class(&mut semantics, class, ov.semantics[i]);
                dual.extend_from_slice(&ov.dual_vertices[i]);
                edges.push(ov.intersected[i]);
                color.extend_from_slice(&ov.base_color[i]);
            }
        }
    }

    let mut add = |key: &str, dtype, shape, data| {
        tensors.push(TensorData::new(format!("ovoxel_{key}"), dtype, shape, data));
    };
    add("coords", coordinate, vec![n, 3], coords);
    add("dual_vertices", Dtype::U8, vec![n, 3], dual);
    add("intersected", Dtype::U8, vec![n], edges);
    add("base_color", Dtype::U8, vec![n, 4], color);
    add("semantic", class, vec![n], semantics);
    add("semantic_labels", Dtype::U8, vec![labels.len()], labels);
    add(
        "resolution",
        Dtype::U32,
        vec![rooms],
        cast_slice(&resolution).to_vec(),
    );
    add(
        "aabb",
        Dtype::F32,
        vec![rooms, 2, 3],
        cast_slice(&bounds).to_vec(),
    );
    if matches!(layout, Layout::Batch(_)) {
        add(
            "offsets",
            Dtype::I64,
            vec![rooms, 2],
            cast_slice(&offsets).to_vec(),
        );
        add(
            "semantic_label_offsets",
            Dtype::I64,
            vec![rooms, 2],
            cast_slice(&palettes).to_vec(),
        );
    }
    Ok(())
}
