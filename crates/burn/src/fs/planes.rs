//! Discover the time/camera grid once. A missing exposure must not shift
//! labels onto its neighbor. Prefer numeric planes over their previews.
use crate::{archive::Packing, chunk::decode_jpeg};
use anyhow::{Context, Result, ensure};
use bevy_zeroverse::sample::View;
use ndarray::ArrayD;
use ndarray_npy::NpzReader;
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    path::{Path, PathBuf},
};

type Files = BTreeMap<(usize, usize), PathBuf>;

#[derive(Default)]
pub(super) struct Planes {
    files: HashMap<&'static str, Files>,
}

impl Planes {
    pub(super) fn scan(dir: &Path) -> Result<Self> {
        let mut planes = Self::default();
        let mut previews: HashMap<&'static str, Files> = HashMap::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some((prefix, camera)) = stem.rsplit_once('_') else {
                continue;
            };
            let Some((name, step)) = prefix.rsplit_once('_') else {
                continue;
            };
            let Some((name, _)) = View::RASTER_MODES.into_iter().find(|(key, _)| *key == name)
            else {
                continue;
            };
            let (Ok(t), Ok(v)) = (step.parse::<usize>(), camera.parse::<usize>()) else {
                continue;
            };
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let bank = if ext == "npz" {
                &mut planes.files
            } else if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") {
                if !matches!(
                    name,
                    "color" | "semantic" | "optical_flow" | "motion_vectors"
                ) {
                    continue;
                }
                &mut previews
            } else {
                continue;
            };
            ensure!(
                bank.entry(name).or_default().insert((t, v), path).is_none(),
                "duplicate {name} file for timestep {t}, camera {v}"
            );
        }
        for (name, paths) in previews {
            if planes.has(name) {
                continue;
            }
            ensure!(
                matches!(name, "color" | "semantic"),
                "legacy colored flow JPEG is a visualization, not optical-flow ground truth"
            );
            planes.files.insert(name, paths);
        }
        ensure!(
            !planes.files.is_empty(),
            "no captured image planes found in {}",
            dir.display()
        );
        Ok(planes)
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.files.contains_key(name)
    }

    pub(super) fn get(&self, name: &str, t: usize, v: usize) -> Option<&Path> {
        self.files.get(name)?.get(&(t, v)).map(PathBuf::as_path)
    }

    pub(super) fn grid(&self) -> Result<(usize, usize)> {
        let all = || self.files.values().flat_map(|files| files.keys());
        let steps = all()
            .map(|key| key.0)
            .max()
            .and_then(|t| t.checked_add(1))
            .context("invalid time index")?;
        let cameras = all()
            .map(|key| key.1)
            .max()
            .and_then(|v| v.checked_add(1))
            .context("invalid camera index")?;
        let count = steps.checked_mul(cameras).context("camera grid overflow")?;
        for (name, files) in &self.files {
            ensure!(
                files.len() == count,
                "incomplete {name} camera grid, expected {steps}×{cameras} files"
            );
        }
        Ok((steps, cameras))
    }

    /// Used only when the archive doesn't supply per-view calibration.
    pub(super) fn dimensions(&self) -> Result<[u32; 2]> {
        for (name, _) in View::RASTER_MODES {
            let Some(path) = self.get(name, 0, 0) else {
                continue;
            };
            if path.extension().is_none_or(|s| s != "npz") {
                let (width, height) = image::image_dimensions(path)?;
                return Ok([width, height]);
            }
            let mut reader = NpzReader::new(File::open(path)?)?;
            let shape = if name == "co_visibility" {
                let array: ArrayD<u16> = reader.by_name(name)?;
                array.shape().to_vec()
            } else {
                let array: ArrayD<f32> = reader.by_name(name)?;
                array.shape().to_vec()
            };
            let &[height, width, ..] = shape.as_slice() else {
                anyhow::bail!("invalid {name} dimensions");
            };
            return Ok([width.try_into()?, height.try_into()?]);
        }
        anyhow::bail!("missing first view")
    }
}

impl Planes {
    pub(super) fn load(
        &self,
        view: &mut View,
        step: usize,
        camera: usize,
        size: [u32; 2],
        cameras: usize,
    ) -> Result<bool> {
        let mut has_validity = false;
        let [width, height] = size.map(|v| v as usize);
        for (name, dest, packing) in [
            ("color", &mut view.color, Packing::Rgb),
            ("depth", &mut view.depth, Packing::Gray),
            ("normal", &mut view.normal, Packing::Vector),
            ("position", &mut view.position, Packing::Vector),
            ("semantic", &mut view.semantic, Packing::Rgb),
            ("optical_flow", &mut view.optical_flow, Packing::Rgba),
            ("motion_vectors", &mut view.motion_vectors, Packing::Rgba),
        ] {
            let Some(path) = self.get(name, step, camera) else {
                continue;
            };
            if path.extension().is_none_or(|s| s != "npz") {
                *dest = decode_jpeg(&fs::read(path)?, size)?;
                continue;
            }
            let mut reader = NpzReader::new(File::open(path)?)?;
            let data: ArrayD<f32> = reader.by_name(name)?;
            ensure!(
                data.shape() == [height, width, packing.channels()]
                    || packing.channels() == 1 && data.shape() == [height, width],
                "invalid {name} shape {:?} for {width}×{height} in {}",
                data.shape(),
                path.display()
            );
            // NumPy may have stored the array in Fortran order.
            let data = data.as_standard_layout();
            let plane = data.as_slice().context("non-contiguous raster")?;
            ensure!(
                plane.iter().all(|v| v.is_finite()),
                "non-finite values in {}",
                path.display()
            );
            if name == "position" {
                has_validity = reader.names()?.iter().any(|name| name == "position_valid");
                let mask = if has_validity {
                    let data: ArrayD<u8> = reader.by_name("position_valid")?;
                    ensure!(
                        data.shape() == [height, width, 1],
                        "invalid position_valid shape"
                    );
                    Some(data)
                } else {
                    None
                };
                let mask = mask.as_ref().map(|m| m.as_standard_layout());
                *dest = crate::archive::position::unpack(
                    plane,
                    mask.as_ref()
                        .map(|m| m.as_slice().context("non-contiguous position_valid"))
                        .transpose()?,
                )?;
            } else {
                *dest = packing.expand(plane);
            }
            if matches!(packing, Packing::Rgba) {
                crate::flow::validate(dest, height * width)?;
            }
        }
        if let Some(path) = self.get("co_visibility", step, camera) {
            view.co_visibility =
                crate::co_visibility::load_view(path, camera, [height, width], cameras)?;
        }
        Ok(has_validity)
    }
}
