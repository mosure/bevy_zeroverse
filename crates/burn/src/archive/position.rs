//! Position is an affine coordinate in the reconstruction AABB. The X
//! component can be zero or negative for a hit. Store the independent
//! validity bit alongside XYZ, keeping the existing three-channel shape.
use anyhow::{Result, ensure};

fn check(pixel: [f32; 4]) -> Result<u8> {
    bevy_zeroverse::sample::checked_position_hit(pixel)
        .ok_or_else(|| anyhow::anyhow!("invalid position or hit alpha"))
}

pub(crate) fn validate_rgba(bytes: &[u8]) -> Result<()> {
    let (pixels, tail) = bytes.as_chunks::<16>();
    ensure!(tail.is_empty(), "incomplete position pixel");
    for pixel in pixels {
        check(bytemuck::cast(*pixel))?;
    }
    Ok(())
}

pub(crate) fn pack(rgba: &[f32], xyz: &mut Vec<f32>, valid: &mut Vec<u8>) -> Result<()> {
    let (pixels, tail) = rgba.as_chunks::<4>();
    ensure!(tail.is_empty(), "incomplete position pixel");
    xyz.reserve(pixels.len() * 3);
    valid.reserve(pixels.len());
    for &[x, y, z, w] in pixels {
        let hit = check([x, y, z, w])?;
        xyz.extend_from_slice(&[x, y, z]);
        valid.push(hit);
    }
    Ok(())
}

pub(crate) fn unpack(xyz: &[f32], valid: Option<&[u8]>) -> Result<Vec<u8>> {
    let (pixels, tail) = xyz.as_chunks::<3>();
    ensure!(
        tail.is_empty() && valid.is_none_or(|mask| mask.len() == pixels.len()),
        "position validity length differs from coordinate count"
    );
    let mut rgba = vec![0u8; pixels.len() * 16];
    for (i, (&[x, y, z], dest)) in pixels.iter().zip(rgba.as_chunks_mut::<16>().0).enumerate() {
        ensure!(
            x.is_finite() && y.is_finite() && z.is_finite(),
            "non-finite position"
        );
        let hit = if let Some(mask) = valid {
            ensure!(mask[i] <= 1, "position_valid must be binary");
            mask[i] as f32
        } else {
            // Old dense archives used an all-zero miss and discarded the
            // alpha channel. Hits exactly at the minimum corner are ambiguous.
            f32::from([x, y, z] != [0.; 3])
        };
        *dest = bytemuck::cast([x, y, z, hit]);
    }
    Ok(rgba)
}
