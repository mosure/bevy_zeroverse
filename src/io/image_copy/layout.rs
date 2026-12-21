//! Validate a single-layer attachment before allocating staging or recording
//! any copies. A smaller replacement texture can otherwise leave valid-looking
//! rows from a previous exposure in a recycled buffer.
use super::{Extent3d, TextureFormat};
use wgpu::TextureUsages;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    size: Extent3d,
    pub format: TextureFormat,
    pub row_bytes: usize,
    pub padded_row_bytes: usize,
    pub rows: usize,
}

impl Layout {
    pub(super) const EMPTY: Self = Self {
        size: Extent3d {
            width: 0,
            height: 0,
            depth_or_array_layers: 0,
        },
        format: TextureFormat::Rgba32Float,
        row_bytes: 0,
        padded_row_bytes: 0,
        rows: 0,
    };

    pub(super) fn new(
        size: Extent3d,
        format: TextureFormat,
        planes: usize,
        limits: &wgpu::Limits,
    ) -> Result<Self, String> {
        let (width, height) = (size.width, size.height);
        let limit = limits.max_texture_dimension_2d;
        if planes == 0
            || size.depth_or_array_layers != 1
            || !(1..=limit).contains(&width)
            || !(1..=limit).contains(&height)
        {
            return Err(format!("capture requires nonempty single-layer attachments within {limit}×{limit}, got {planes} × {size:?}"));
        }
        let (bw, bh) = format.block_dimensions();
        let block = format
            .block_copy_size(None)
            .ok_or_else(|| format!("cannot copy all aspects of capture format {format:?}"))?;
        if !width.is_multiple_of(bw) || !height.is_multiple_of(bh) {
            return Err(format!(
                "capture dimensions must be multiples of the {bw}×{bh} texel block"
            ));
        }
        let rows = (height / bh) as usize;
        let row_bytes = (width / bw)
            .checked_mul(block)
            .ok_or("capture row overflow")?;
        // wgpu's bytes_per_row is u32 even on a 64-bit host.
        let padded_row_bytes = row_bytes
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or("padded capture row overflow")? as usize;
        let bytes = padded_row_bytes
            .checked_mul(rows)
            .ok_or("capture plane overflow")?;
        bytes
            .checked_mul(planes)
            .ok_or("total capture storage overflow")?;
        // A view can split its attachments across buffers, but a single
        // plane must fit by itself, including all aligned row padding.
        if bytes as u64 > limits.max_buffer_size {
            return Err(format!(
                "one capture plane needs {bytes} bytes, exceeding the device buffer limit {}",
                limits.max_buffer_size
            ));
        }
        Ok(Self {
            size,
            format,
            row_bytes: row_bytes as usize,
            padded_row_bytes,
            rows,
        })
    }

    pub(super) fn check_source(
        self,
        size: Extent3d,
        format: TextureFormat,
        usage: TextureUsages,
        samples: u32,
    ) -> Result<(), String> {
        if size != self.size || format != self.format {
            return Err(format!(
                "capture source changed from {:?} {:?} to {size:?} {format:?}",
                self.size, self.format
            ));
        }
        if samples != 1 || !usage.contains(TextureUsages::COPY_SRC) {
            return Err("capture source requires COPY_SRC and a single resolved sample".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_plane_must_fit_including_row_padding_but_the_whole_bank_can_split() {
        let mut limits = wgpu::Limits {
            max_buffer_size: 1024,
            ..Default::default()
        };
        let size = Extent3d {
            width: 17,
            height: 2,
            depth_or_array_layers: 1,
        };
        let format = TextureFormat::Rgba32Float;
        let layout = Layout::new(size, format, 5, &limits).unwrap();
        assert_eq!(layout.row_bytes, 272);
        assert_eq!(layout.padded_row_bytes, 512);
        assert!(Layout::new(size, format, 0, &limits).is_err());
        assert!(Layout::new(size, format, usize::MAX, &limits).is_err());
        assert!(Layout::new(
            Extent3d {
                depth_or_array_layers: 2,
                ..size
            },
            format,
            1,
            &limits
        )
        .is_err());
        assert!(Layout::new(size, TextureFormat::Depth24Plus, 1, &limits).is_err());
        limits.max_buffer_size -= 1;
        assert!(Layout::new(size, format, 1, &limits).is_err());
    }

    #[test]
    fn padding_cannot_wrap_a_copy_stride() {
        let limits = wgpu::Limits {
            max_buffer_size: u64::MAX,
            max_texture_dimension_2d: u32::MAX,
            ..Default::default()
        };
        let size = Extent3d {
            width: u32::MAX / 16,
            height: 1,
            depth_or_array_layers: 1,
        };
        assert!(Layout::new(size, TextureFormat::Rgba32Float, 1, &limits).is_err());
    }

    #[test]
    fn stale_dimensions_equal_stride_reinterpretation_and_unresolved_sources_fail() {
        let size = Extent3d {
            width: 17,
            height: 2,
            depth_or_array_layers: 1,
        };
        let format = TextureFormat::Rgba32Float;
        let layout = Layout::new(size, format, 1, &Default::default()).unwrap();
        let copy = TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
        layout.check_source(size, format, copy, 1).unwrap();
        for width in [0, 16, 18, 32] {
            assert!(layout
                .check_source(Extent3d { width, ..size }, format, copy, 1)
                .is_err());
        }
        assert!(layout
            .check_source(size, TextureFormat::Rgba32Uint, copy, 1)
            .is_err());
        assert!(layout.check_source(size, format, copy, 4).is_err());
        assert!(layout
            .check_source(size, format, TextureUsages::COPY_DST, 1)
            .is_err());
    }
}
