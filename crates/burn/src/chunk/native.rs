//! Native-size archives retain the regular room/pose/calibration tensors. Each
//! image has a safetensors shape and byte range of its own, in timestep-major order.
use super::*;
use anyhow::ensure;
use bevy_zeroverse::{
    render::{
        co_visibility,
        color::{ColorEncoding, linear_to_srgb},
    },
    sample::View,
};

const HEADER: &str = "native_camera_shape_v1";
const PLANES: [&str; 8] = [
    "color",
    "depth",
    "normal",
    "semantic",
    "position",
    "optical_flow",
    "motion_vectors",
    "co_visibility",
];
const JPEG: u32 = 1 << 8;
fn planes(v: &View) -> [&[u8]; 8] {
    [
        &v.color,
        &v.depth,
        &v.normal,
        &v.semantic,
        &v.position,
        &v.optical_flow,
        &v.motion_vectors,
        &v.co_visibility,
    ]
}
fn name(room: usize, view: usize, plane: &str) -> String {
    format!("native_{room}_{view}_{plane}")
}
fn calibration_size(view: &View) -> Result<[u32; 2]> {
    let c = view
        .calibration
        .as_ref()
        .context("native camera missing calibration")?;
    Ok(c.image_size)
}
pub(crate) fn rgb(
    view: &View,
    [w, h]: [u32; 2],
    encoding: ColorEncoding,
    codec: ColorCodec,
) -> Result<Vec<f32>> {
    let source = decode_rgba_bytes(&view.color, w, h)?;
    let mut rgb: Vec<_> = source
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    match encoding {
        ColorEncoding::Srgb => {}
        ColorEncoding::LinearHdr if codec == ColorCodec::Raw => {}
        ColorEncoding::LinearHdr | ColorEncoding::TonemappedLinear => {
            rgb.iter_mut().for_each(|c| *c = linear_to_srgb(*c))
        }
        ColorEncoding::Legacy => {
            anyhow::bail!("native RGB archives require an explicit camera color encoding")
        }
    }
    Ok(rgb)
}
fn validate_annotation(
    id: usize,
    data: &[u8],
    pixels: usize,
    count: usize,
    slot: usize,
) -> Result<()> {
    match id {
        5 | 6 => crate::flow::validate(data, pixels)?,
        7 => {
            co_visibility::validate_plane(data, pixels, count, slot).map_err(anyhow::Error::msg)?
        }
        _ => {}
    }
    Ok(())
}
pub(super) fn encode(
    samples: &[ZeroverseSample],
    shape: [usize; 3],
    codec: ColorCodec,
) -> Result<Vec<TensorData>> {
    let mask = planes(&samples[0].views[0])
        .iter()
        .enumerate()
        .fold(0, |m, (i, p)| m | ((!p.is_empty()) as u32) << i);
    let flags = if codec == ColorCodec::Jpeg && mask & 1 != 0 {
        mask | JPEG
    } else {
        mask
    };
    let [b, t, c] = shape.map(u32::try_from);
    let header = [b?, t?, c?, flags];
    let mut tensors = vec![TensorData::new(
        HEADER,
        Dtype::U32,
        vec![4],
        cast_slice(&header).to_vec(),
    )];
    if mask & ((1 << 5) | (1 << 6)) != 0 {
        let bytes =
            serde_json::to_vec(&bevy_zeroverse::render::optical_flow::annotation_metadata())?;
        tensors.push(TensorData::new(
            "native_flow_metadata",
            Dtype::U8,
            vec![bytes.len()],
            bytes,
        ));
    }
    for (room, sample) in samples.iter().enumerate() {
        if mask & (1 << 7) != 0 {
            let meta = sample
                .co_visibility_metadata
                .as_ref()
                .context("missing co-visibility metadata")?;
            co_visibility::validate_metadata(meta, shape[2]).map_err(anyhow::Error::msg)?;
            let bytes = serde_json::to_vec(meta)?;
            tensors.push(TensorData::new(
                format!("co_visibility_metadata_{room}"),
                Dtype::U8,
                vec![bytes.len()],
                bytes,
            ));
        }
        for (i, view) in sample.views.iter().enumerate() {
            let [w, h] = calibration_size(view)?;
            let pixels = w as usize * h as usize;
            for (id, plane) in planes(view).into_iter().enumerate() {
                if plane.is_empty() {
                    continue;
                }
                let label = name(room, i, PLANES[id]);
                let tensor = if id == 0 {
                    let values = rgb(view, [w, h], sample.color_encoding, codec)?;
                    if codec == ColorCodec::Jpeg {
                        let rgba: Vec<_> = values
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .flat_map(|&[r, g, b]| [r, g, b, 1.])
                            .collect();
                        let bytes = encode_jpeg_from_rgba_f32(&rgba, w, h)?;
                        TensorData::new(label, Dtype::U8, vec![bytes.len()], bytes)
                    } else {
                        TensorData::new(
                            label,
                            Dtype::F32,
                            vec![h as usize, w as usize, 3],
                            cast_slice(&values).to_vec(),
                        )
                    }
                } else {
                    let rgba = decode_rgba_bytes(plane, w, h)?;
                    let bytes = cast_slice(&rgba);
                    validate_annotation(id, bytes, pixels, shape[2], i % shape[2])?;
                    TensorData::new(
                        label,
                        Dtype::F32,
                        vec![h as usize, w as usize, 4],
                        bytes.to_vec(),
                    )
                };
                tensors.push(tensor);
            }
        }
    }
    Ok(tensors)
}
pub(super) fn header(tensors: &SafeTensors<'_>) -> Result<Option<([usize; 3], u32)>> {
    let Ok(header) = tensors.tensor(HEADER) else {
        return Ok(None);
    };
    ensure!(
        header.dtype() == Dtype::U32
            && header.shape() == [4]
            && tensors.tensor("color_shape").is_err(),
        "invalid native archive header"
    );
    let ([rooms, steps, cameras, flags], []) = header.data().as_chunks::<4>() else {
        anyhow::bail!("invalid native archive header length");
    };
    let shape = [rooms, steps, cameras].map(|bytes| u32::from_le_bytes(*bytes) as usize);
    let flags = u32::from_le_bytes(*flags);
    let count = shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .context("view count overflow")?;
    ensure!(
        count > 0 && count == tensors.tensor("image_size")?.data().len() / 16 && flags < 512,
        "native archive view count or flags invalid"
    );
    Ok(Some((shape, flags)))
}
pub(super) fn decode(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    flags: u32,
) -> Result<()> {
    if flags & ((1 << 5) | (1 << 6)) != 0 {
        let bytes = tensors.tensor("native_flow_metadata")?;
        ensure!(
            serde_json::from_slice::<serde_json::Value>(bytes.data())?
                == bevy_zeroverse::render::optical_flow::annotation_metadata(),
            "unknown native archive flow convention"
        );
    }
    for (room, sample) in samples.iter_mut().enumerate() {
        let count = sample.view_dim as usize;
        if flags & (1 << 7) != 0 {
            let tensor = tensors.tensor(&format!("co_visibility_metadata_{room}"))?;
            let metadata = serde_json::from_slice(tensor.data())?;
            co_visibility::validate_metadata(&metadata, count).map_err(anyhow::Error::msg)?;
            sample.co_visibility_metadata = Some(metadata);
        }
        for (i, v) in sample.views.iter_mut().enumerate() {
            let [w, h] = calibration_size(v)?;
            let destinations = [
                &mut v.color,
                &mut v.depth,
                &mut v.normal,
                &mut v.semantic,
                &mut v.position,
                &mut v.optical_flow,
                &mut v.motion_vectors,
                &mut v.co_visibility,
            ];
            for (id, dest) in destinations.into_iter().enumerate() {
                if flags & (1 << id) == 0 {
                    continue;
                }
                let tensor = tensors.tensor(&name(room, i, PLANES[id]))?;
                if id == 0 && flags & JPEG != 0 {
                    ensure!(
                        tensor.dtype() == Dtype::U8 && tensor.shape() == [tensor.data().len()],
                        "invalid native JPEG"
                    );
                    let (width, height, rgba) = decode_jpeg_to_rgba_f32(tensor.data())?;
                    ensure!(
                        [width, height] == [w, h],
                        "native JPEG calibration mismatch"
                    );
                    *dest = cast_slice(&rgba).to_vec();
                } else {
                    let channels = if id == 0 { 3 } else { 4 };
                    ensure!(
                        tensor.dtype() == Dtype::F32
                            && tensor.shape() == [h as usize, w as usize, channels],
                        "native {0} dimensions differ from calibration",
                        PLANES[id]
                    );
                    if id == 0 {
                        dest.reserve(w as usize * h as usize * 16);
                        for rgb in tensor.data().as_chunks::<12>().0 {
                            dest.extend_from_slice(rgb);
                            dest.extend_from_slice(&1f32.to_le_bytes());
                        }
                    } else {
                        validate_annotation(
                            id,
                            tensor.data(),
                            w as usize * h as usize,
                            count,
                            i % count,
                        )?;
                        *dest = tensor.data().to_vec();
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_zeroverse::calibration::CameraCalibration;
    fn room(bank: [[u32; 2]; 3]) -> ZeroverseSample {
        let views = (0..6)
            .map(|i| {
                let [w, h] = bank[i % 3];
                let data: Vec<f32> = (0..w * h)
                    .flat_map(|p| [p as f32 / 300., i as f32 / 10., 0.4, 1.])
                    .collect();
                let color = cast_slice(&data).to_vec();
                View {
                    color,
                    calibration: Some(
                        CameraCalibration::centered_pinhole(w, h, 1., w as f32 / h as f32).unwrap(),
                    ),
                    trajectory_progress: Some((i / 3) as f32),
                    ..Default::default()
                }
            })
            .collect();
        ZeroverseSample {
            view_dim: 3,
            views,
            color_encoding: ColorEncoding::Srgb,
            ..Default::default()
        }
    }
    #[test]
    fn mixed_rooms_round_trip_without_padding_in_both_archive_formats() {
        let a = [[17, 8], [8, 17], [7, 7]];
        let b = [a[1], a[2], a[0]];
        let rooms = [room(a), room(b)];
        let dir = tempfile::tempdir().unwrap();
        for (i, codec) in [ColorCodec::Raw, ColorCodec::Jpeg].into_iter().enumerate() {
            let path = save_chunk_with_codec(
                &rooms,
                dir.path(),
                i,
                Compression::None,
                512,
                512,
                false,
                codec,
            )
            .unwrap();
            let bytes = fs::read(&path).unwrap();
            let tensors = SafeTensors::deserialize(&bytes).unwrap();
            assert!(tensors.tensor("color_shape").is_err());
            let loaded = load_chunk(path).unwrap();
            for (n, (expected, actual)) in rooms.iter().zip(&loaded).enumerate() {
                let path = crate::fs::save_sample_to_fs_with_codec(
                    expected,
                    dir.path(),
                    n + i * 2,
                    512,
                    512,
                    false,
                    codec,
                )
                .unwrap();
                let files = crate::fs::load_sample_dir(path).unwrap();
                for (j, (a, b)) in expected.views.iter().zip(&actual.views).enumerate() {
                    assert_eq!(a.calibration, b.calibration);
                    assert_eq!(files.views[j].color, b.color);
                    if codec == ColorCodec::Raw {
                        assert_eq!(a.color, b.color);
                        let [w, h] = a.image_size([0, 0]);
                        assert_eq!(
                            tensors.tensor(&name(n, j, "color")).unwrap().shape(),
                            [h as usize, w as usize, 3]
                        );
                    }
                }
            }
        }
        let mut invalid = room(a);
        invalid.views.swap(3, 4);
        assert!(
            save_chunk_with_codec(
                &[invalid],
                dir.path(),
                2,
                Compression::None,
                512,
                512,
                false,
                ColorCodec::Raw
            )
            .is_err()
        );
    }
}
