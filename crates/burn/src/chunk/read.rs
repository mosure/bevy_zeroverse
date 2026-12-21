//! Validate the capture grid before allocating rooms, then walk each
//! plane in its stored batch, time, camera order.
use super::{ZeroverseSample, native};
use crate::archive::{self, Packing};
use anyhow::{Context, Result, ensure};
use bevy_zeroverse::sample::View;
use safetensors::{Dtype, SafeTensors};

fn grid(tensors: &SafeTensors<'_>) -> Result<[usize; 5]> {
    let [rooms, steps, cameras, height, width, channels] = if let Ok(meta) =
        tensors.tensor("color_shape")
    {
        ensure!(
            meta.dtype() == Dtype::I64 && meta.shape() == [6],
            "invalid color shape metadata"
        );
        let mut dims = [0usize; 6];
        for (dimension, bytes) in dims.iter_mut().zip(meta.data().as_chunks::<8>().0) {
            *dimension =
                usize::try_from(i64::from_le_bytes(*bytes)).context("invalid color dimension")?;
        }
        dims
    } else {
        tensors
            .tensor("color")
            .context("chunk needs color_shape metadata or a raw color tensor")?
            .shape()
            .try_into()
            .context("raw color tensor must be [batch, steps, cameras, height, width, channels]")?
    };
    ensure!(channels == 3, "invalid color component count");
    bevy_zeroverse_capture::formats::CameraExtent {
        width: width.try_into()?,
        height: height.try_into()?,
    }
    .validate()
    .map_err(anyhow::Error::msg)?;
    Ok([rooms, steps, cameras, height, width])
}

fn count(tensors: &SafeTensors<'_>, [rooms, steps, cameras, ..]: [usize; 5]) -> Result<usize> {
    let n = rooms
        .checked_mul(steps)
        .and_then(|x| x.checked_mul(cameras))
        .context("view count overflow")?;
    ensure!(
        n > 0 && u32::try_from(cameras).is_ok() && n <= (isize::MAX as usize) / size_of::<View>(),
        "invalid capture shape"
    );
    // color_shape contains arbitrary i64s. Require actual per-view storage
    // even for annotation-only archives before trusting it for allocation.
    let backed = [
        "world_from_view",
        "fovy",
        "image_size",
        "color",
        "depth",
        "normal",
        "position",
        "semantic",
        "co_visibility",
        "optical_flow",
        "motion_vectors",
    ]
    .iter()
    .any(|name| {
        tensors
            .tensor(name)
            .is_ok_and(|t| t.shape().starts_with(&[rooms, steps, cameras]) && t.data().len() >= n)
    });
    ensure!(
        backed
            || tensors
                .names()
                .iter()
                .filter(|name| name.starts_with("color_jpg_"))
                .count()
                == n,
        "capture shape has no matching views"
    );
    Ok(n)
}

pub(super) fn decode(tensors: &SafeTensors<'_>) -> Result<Vec<ZeroverseSample>> {
    let native = native::header(tensors)?;
    let shape = match native {
        Some(([b, t, c], _)) => [b, t, c, 1, 1],
        None => grid(tensors)?,
    };
    let [b, steps, view_dim, height, width] = shape;
    let total = count(tensors, shape)?;
    let per_room = steps * view_dim;
    let mut samples = vec![
        ZeroverseSample {
            views: vec![View::default(); per_room],
            view_dim: view_dim as u32,
            ..Default::default()
        };
        b
    ];
    let mut jpeg_count = 0;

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

        if let Some(index) = key.strip_prefix("color_jpg_") {
            let idx: usize = index.parse().context("invalid JPEG index")?;
            ensure!(
                idx < total && native.is_none() && tensors.tensor("color").is_err(),
                "out-of-range or conflicting JPEG {key}"
            );
            let target = &mut samples[idx / per_room].views[idx % per_room].color;
            let tensor = tensors.tensor(key)?;
            ensure!(
                target.is_empty() && tensor.dtype() == Dtype::U8 && tensor.shape().len() == 1,
                "duplicate or invalid JPEG {key}"
            );
            *target = super::decode_jpeg(tensor.data(), [width as u32, height as u32])?;
            jpeg_count += 1;
        }
    }
    ensure!(
        jpeg_count == 0 || jpeg_count == total,
        "missing JPEG exposure"
    );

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
            tensor.dtype() == Dtype::U8 && tensor.shape() == [samples.len()],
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
    archive::metadata(
        tensors,
        &mut samples,
        archive::Layout::Batch(b),
        steps,
        view_dim,
    )?;
    if native.is_some() {
        for name in [
            "color",
            "depth",
            "normal",
            "semantic",
            "position",
            "position_valid",
        ] {
            ensure!(
                tensors.tensor(name).is_err(),
                "native camera chunk contains a dense {name} tensor"
            );
        }
    } else {
        dense_planes(tensors, &mut samples, shape)?;
    }
    crate::flow::decode(tensors, &mut samples, [b, steps, view_dim, height, width])?;
    crate::calibration::decode(
        tensors,
        &mut samples,
        &[b, steps, view_dim],
        native.is_none().then_some([width as u32, height as u32]),
    )?;
    for sample in &samples {
        crate::calibration::validate_bank(sample)?;
    }
    if let Some((_, mask)) = native {
        native::decode(tensors, &mut samples, mask)?;
    }
    crate::co_visibility::decode(tensors, &mut samples, [b, steps, view_dim, height, width])?;
    Ok(samples)
}

fn dense_planes(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    [b, steps, cameras, h, w]: [usize; 5],
) -> Result<()> {
    let pixels = w * h;
    let shape = |channels| [b, steps, cameras, h, w, channels];
    let mut expand =
        |name: &str, packing: Packing, plane: fn(&mut View) -> &mut Vec<u8>| -> Result<()> {
            if tensors.tensor(name).is_err() {
                return Ok(());
            }
            let channels = packing.channels();
            let data = archive::read::<f32>(tensors, name, Dtype::F32, &shape(channels))?;
            let views = samples.iter_mut().flat_map(|s| &mut s.views);
            for (view, values) in views.zip(data.chunks_exact(pixels * channels)) {
                *plane(view) = packing.expand(values);
            }
            Ok(())
        };
    expand("color", Packing::Rgb, |v| &mut v.color)?;
    expand("depth", Packing::Gray, |v| &mut v.depth)?;
    expand("normal", Packing::Vector, |v| &mut v.normal)?;
    expand("semantic", Packing::Vector, |v| &mut v.semantic)?;

    let valid = tensors
        .tensor("position_valid")
        .is_ok()
        .then(|| archive::read::<u8>(tensors, "position_valid", Dtype::U8, &shape(1)))
        .transpose()?;
    if valid.is_some() || tensors.tensor("position").is_ok() {
        let xyz = archive::read::<f32>(tensors, "position", Dtype::F32, &shape(3))?;
        let views = samples.iter_mut().flat_map(|s| &mut s.views);
        for (i, (view, values)) in views.zip(xyz.chunks_exact(pixels * 3)).enumerate() {
            let mask = valid.as_ref().map(|v| &v[i * pixels..(i + 1) * pixels]);
            view.position = archive::position::unpack(values, mask)?;
        }
    }
    Ok(())
}
