use std::io::{self, Read, Write};

use anyhow::{Result, ensure};
use lz4_flex::frame::{FrameDecoder, FrameEncoder, FrameInfo};

// FrameDecoder treats UnexpectedEof between LZ4 blocks as a successful
// end of stream, including a missing end marker and checksum. Our files
// contain exactly one frame. Only its explicit end marker can end a read.
struct FrameInput<'a>(&'a [u8]);

impl Read for FrameInput<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if !bytes.is_empty() && self.0.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete LZ4 frame",
            ));
        }
        self.0.read(bytes)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Compression {
    #[default]
    None,
    Lz4 {
        level: u32,
    },
    Zstd {
        level: i32,
    },
}

impl Compression {
    pub fn extension(&self) -> &'static str {
        match self {
            Compression::None => "safetensors",
            Compression::Lz4 { .. } => "safetensors.lz4",
            Compression::Zstd { .. } => "safetensors.zst",
        }
    }

    pub fn compress(&self, data: &[u8]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.write(data, &mut bytes)?;
        Ok(bytes)
    }

    /// Stream output to the staging file without a second archive-sized allocation.
    pub(crate) fn write(&self, data: &[u8], mut dest: impl Write) -> Result<()> {
        match *self {
            Compression::None => dest.write_all(data)?,
            Compression::Lz4 { .. } => {
                let info = FrameInfo::default()
                    .content_size(Some(data.len() as u64))
                    .content_checksum(true);
                let mut encoder = FrameEncoder::with_frame_info(info, dest);
                encoder.write_all(data)?;
                encoder.finish()?;
            }
            Compression::Zstd { level } => {
                let mut encoder = zstd::Encoder::new(dest, level)?;
                encoder.set_pledged_src_size(Some(data.len() as u64))?;
                encoder.include_checksum(true)?;
                encoder.write_all(data)?;
                encoder.finish()?;
            }
        }
        Ok(())
    }

    pub fn decompress(&self, data: &[u8]) -> Result<Vec<u8>> {
        match *self {
            Compression::None => Ok(data.to_vec()),
            Compression::Lz4 { .. } => {
                let mut decoder = FrameDecoder::new(FrameInput(data));
                let mut out = Vec::new();
                decoder.read_to_end(&mut out)?;
                ensure!(decoder.into_inner().0.is_empty(), "trailing LZ4 data");
                Ok(out)
            }
            Compression::Zstd { .. } => {
                let mut decoder = zstd::Decoder::with_buffer(data)?.single_frame();
                let mut out = Vec::new();
                decoder.read_to_end(&mut out)?;
                ensure!(decoder.finish().is_empty(), "trailing Zstd data");
                Ok(out)
            }
        }
    }

    pub(crate) fn decompress_owned(&self, data: Vec<u8>) -> Result<Vec<u8>> {
        match self {
            Self::None => Ok(data),
            _ => self.decompress(&data),
        }
    }

    pub fn from_extension(ext: &str) -> Compression {
        match ext {
            "lz4" => Compression::Lz4 { level: 0 },
            "zst" => Compression::Zstd { level: 0 },
            _ => Compression::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncompressed_owned_archives_reuse_the_input_allocation() {
        let data = vec![3u8; 8192];
        let allocation = data.as_ptr();
        let decoded = Compression::None.decompress_owned(data).unwrap();
        assert_eq!(decoded.as_ptr(), allocation);
        assert_eq!(decoded, vec![3u8; 8192]);
    }

    #[test]
    fn streaming_compression_preserves_archive_bytes_for_every_codec() {
        let data: Vec<u8> = (0..16384).map(|value| (value % 251) as u8).collect();
        for codec in [
            Compression::None,
            Compression::Lz4 { level: 0 },
            Compression::Zstd { level: 3 },
        ] {
            let original = codec.compress(&data).unwrap();
            let mut owned = Vec::new();
            codec.write(&data, &mut owned).unwrap();
            assert_eq!(owned, original);
            assert_eq!(codec.decompress_owned(owned).unwrap(), data);
        }
    }

    #[test]
    fn compressed_archives_require_complete_frames_and_valid_checksums() {
        let data = vec![0x50; 1 << 19];
        for codec in [
            Compression::Lz4 { level: 0 },
            Compression::Zstd { level: 1 },
        ] {
            let mut frame = codec.compress(&data).unwrap();
            assert_eq!(codec.decompress(&frame).unwrap(), data);
            for n in 1..=8 {
                assert!(
                    codec.decompress(&frame[..frame.len() - n]).is_err(),
                    "{codec:?} lost {n} bytes"
                );
            }
            frame.push(1);
            assert!(codec.decompress(&frame).is_err());
            frame.pop();
            *frame.last_mut().unwrap() ^= 1;
            assert!(codec.decompress(&frame).is_err());
        }

        let mut legacy = FrameEncoder::new(Vec::new());
        legacy.write_all(&data).unwrap();
        let old = legacy.finish().unwrap();
        let codec = Compression::Lz4 { level: 0 };
        assert_eq!(codec.decompress(&old).unwrap(), data);
        assert!(codec.decompress(&old[..old.len() - 4]).is_err());
    }
}
