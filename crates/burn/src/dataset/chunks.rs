//! A chunk is decoded at most once per cache residency. Never clone the
//! other rooms' image planes, geometry or manifests when retrieving one.
use super::ZeroverseSample;
use crate::chunk::{discover_chunks, load_chunk};
use anyhow::{Context, Result, ensure};
use burn::data::dataset::{Dataset, DatasetError};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

struct Chunk {
    path: PathBuf,
    start: usize,
    end: usize,
}

#[derive(Default)]
struct Entry {
    // Serialize only loads for this chunk. An error leaves the entry
    // uninitialized and retryable. Discovered chunks are never empty.
    samples: Mutex<Vec<Arc<ZeroverseSample>>>,
}

/// Random access to a directory of Zeroverse chunks. Discovery validates
/// every archive. Reads keep the two most recently used chunks decoded.
pub struct ChunkDataset {
    chunks: Vec<Chunk>,
    total: usize,
    cache: Mutex<Vec<(usize, Arc<Entry>)>>,
}

impl ChunkDataset {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let mut chunks = Vec::new();
        let mut total = 0usize;
        for path in discover_chunks(dir)? {
            let len = load_chunk(&path)?.len();
            ensure!(len > 0, "empty chunk {}", path.display());
            let start = total;
            total = total.checked_add(len).context("dataset size overflow")?;
            chunks.push(Chunk {
                path,
                start,
                end: total,
            });
        }
        Ok(Self {
            chunks,
            total,
            cache: Mutex::default(),
        })
    }

    fn entry(&self, key: usize) -> Result<Arc<Entry>> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("chunk cache lock poisoned"))?;
        if let Some(i) = cache.iter().position(|(index, _)| *index == key) {
            let hit = cache.remove(i);
            let entry = Arc::clone(&hit.1);
            cache.push(hit);
            return Ok(entry);
        }
        let entry = Arc::new(Entry::default());
        let evicted = (cache.len() == 2).then(|| cache.remove(0));
        cache.push((key, Arc::clone(&entry)));
        // Decompressing a miss or dropping a large archive must not
        // serialize consumers reading a different cached chunk.
        drop(cache);
        drop(evicted);
        Ok(entry)
    }

    /// Borrow an immutable room through an owned reference. Keeping this
    /// reference after eviction retains only that room. Out-of-range indices
    /// return an error. Burn's Dataset::get returns an independent owned copy.
    pub fn get_shared(&self, index: usize) -> Result<Arc<ZeroverseSample>> {
        let key = self.chunks.partition_point(|chunk| chunk.end <= index);
        let chunk = self
            .chunks
            .get(key)
            .with_context(|| format!("chunk dataset index {index} out of bounds"))?;
        let entry = self.entry(key)?;
        let mut samples = entry
            .samples
            .lock()
            .map_err(|_| anyhow::anyhow!("chunk load lock poisoned"))?;
        if samples.is_empty() {
            let loaded = load_chunk(&chunk.path)?;
            ensure!(
                loaded.len() == chunk.end - chunk.start,
                "chunk size changed after discovery: {}",
                chunk.path.display()
            );
            *samples = loaded.into_iter().map(Arc::new).collect();
        }
        Ok(Arc::clone(&samples[index - chunk.start]))
    }
}

impl Dataset<ZeroverseSample> for ChunkDataset {
    fn len(&self) -> usize {
        self.total
    }

    fn get(&self, index: usize) -> Result<ZeroverseSample, DatasetError> {
        assert!(index < self.total, "chunk dataset index out of bounds");
        self.get_shared(index)
            .map(|sample| (*sample).clone())
            .map_err(|error| DatasetError::new(std::io::Error::other(error)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunk::{ColorCodec, save_chunk_with_codec},
        compression::Compression,
    };
    use bevy_zeroverse::{render::color::ColorEncoding, sample::View};
    use tempfile::tempdir;

    fn write(dir: &Path, chunk: usize, values: &[f32]) -> PathBuf {
        let samples: Vec<_> = values
            .iter()
            .map(|&value| ZeroverseSample {
                view_dim: 3,
                views: (0..3)
                    .map(|_| View {
                        color: bytemuck::cast_slice(&[value; 24]).to_vec(),
                        fovy: 1.,
                        near: 0.1,
                        far: 20.,
                        ..Default::default()
                    })
                    .collect(),
                color_encoding: ColorEncoding::Srgb,
                ..Default::default()
            })
            .collect();
        save_chunk_with_codec(
            &samples,
            dir,
            chunk,
            Compression::None,
            3,
            2,
            false,
            ColorCodec::Raw,
        )
        .unwrap()
    }

    fn value(sample: &ZeroverseSample) -> f32 {
        f32::from_le_bytes(sample.views[0].color[..4].try_into().unwrap())
    }

    #[test]
    fn uneven_chunks_keep_global_indices_and_only_evict_the_least_recent() {
        let dir = tempdir().unwrap();
        write(dir.path(), 0, &[0.25, 0.5]);
        write(dir.path(), 1, &[0.75]);
        write(dir.path(), 2, &[0.875, 1.]);
        let data = ChunkDataset::from_dir(dir.path()).unwrap();
        assert_eq!(data.len(), 5);
        let first = data.get_shared(0).unwrap();
        let borrowed = Arc::downgrade(&data.get_shared(2).unwrap());
        assert_eq!(value(&data.get(1).unwrap()), 0.5);
        assert!(borrowed.upgrade().is_some());
        assert_eq!(value(&data.get(3).unwrap()), 0.875);
        assert!(borrowed.upgrade().is_none());
        assert!(Arc::ptr_eq(&first, &data.get_shared(0).unwrap()));
        assert_eq!(value(&data.get(4).unwrap()), 1.);
        assert_eq!(value(&data.get(2).unwrap()), 0.75);
        assert_eq!(value(&first), 0.25);
        assert_eq!(Arc::strong_count(&first), 1);
        assert!(data.get_shared(5).is_err());
        assert!(data.get_shared(usize::MAX).is_err());
    }

    #[test]
    fn concurrent_misses_share_a_decoded_sample_and_burn_returns_an_owned_copy() {
        let dir = tempdir().unwrap();
        write(dir.path(), 0, &[0.5]);
        let data = ChunkDataset::from_dir(dir.path()).unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        data.get_shared(0).unwrap()
                    })
                })
                .collect();
            let samples: Vec<_> = readers.into_iter().map(|r| r.join().unwrap()).collect();
            assert!(
                samples
                    .iter()
                    .all(|sample| Arc::ptr_eq(sample, &samples[0]))
            );
            let mut owned = data.get(0).unwrap();
            owned.views[0].color.fill(0);
            assert_eq!(value(&samples[0]), 0.5);
        });
    }

    #[test]
    fn a_changed_chunk_cannot_shadow_its_neighbor_and_load_errors_are_retryable() {
        let dir = tempdir().unwrap();
        let path = write(dir.path(), 0, &[0.25]);
        write(dir.path(), 1, &[0.75]);
        let data = ChunkDataset::from_dir(dir.path()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(data.get(0).is_err());
        write(dir.path(), 0, &[0.25, 0.5]);
        assert!(data.get_shared(0).is_err());
        assert_eq!(value(&data.get(1).unwrap()), 0.75);
        std::fs::remove_file(&path).unwrap();
        write(dir.path(), 0, &[0.25]);
        assert_eq!(value(&data.get(0).unwrap()), 0.25);
    }
}
