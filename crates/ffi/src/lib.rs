use bevy::prelude::*;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyList},
};

use ::bevy_zeroverse::{
    app::{BevyZeroverseConfig, OvoxelMode},
    camera::{Playback, PlaybackMode},
    render::RenderMode,
    sample as core_sample,
    sample::OvoxelSample,
    scene::ZeroverseSceneType,
};

mod dense;
mod engine;
pub use engine::{initialize, next, shutdown};

#[pyclass]
#[derive(Clone, Debug, Default)]
pub struct View {
    #[pyo3(get, set)]
    pub calibration: Option<String>,
    #[pyo3(get, set)]
    pub trajectory_progress: Option<f32>,
    #[pyo3(get, set)]
    pub time_seconds: Option<f32>,
    pub color: Vec<u8>,
    pub depth: Vec<u8>,
    pub normal: Vec<u8>,
    pub semantic: Vec<u8>,
    pub optical_flow: Vec<u8>,
    pub motion_vectors: Vec<u8>,
    pub co_visibility: Vec<u8>,
    pub position: Vec<u8>,

    #[pyo3(get, set)]
    pub world_from_view: [[f32; 4]; 4],

    #[pyo3(get, set)]
    pub fovy: f32,

    #[pyo3(get, set)]
    pub near: f32,

    #[pyo3(get, set)]
    pub far: f32,

    #[pyo3(get, set)]
    pub time: f32,
}

impl From<core_sample::View> for View {
    fn from(value: core_sample::View) -> Self {
        View {
            calibration: value
                .calibration
                .map(|c| serde_json::to_string(&c).expect("valid calibration")),
            trajectory_progress: value.trajectory_progress,
            time_seconds: value.time_seconds,
            color: value.color,
            depth: value.depth,
            normal: value.normal,
            semantic: value.semantic,
            optical_flow: value.optical_flow,
            motion_vectors: value.motion_vectors,
            co_visibility: value.co_visibility,
            position: value.position,
            world_from_view: value.world_from_view,
            fovy: value.fovy,
            near: value.near,
            far: value.far,
            time: value.time,
        }
    }
}

#[pymethods]
impl View {
    #[getter]
    fn color<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.color)
    }

    #[getter]
    fn depth<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.depth)
    }

    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.normal)
    }

    #[getter]
    fn semantic<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.semantic)
    }

    #[getter]
    fn optical_flow<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.optical_flow)
    }

    #[getter]
    fn motion_vectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.motion_vectors)
    }

    #[getter]
    fn co_visibility<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.co_visibility)
    }

    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.position)
    }

    fn __repr__(&self) -> String {
        // Never format millions of individual channel bytes on notebook display.
        let planes = [
            ("color", &self.color),
            ("depth", &self.depth),
            ("normal", &self.normal),
            ("semantic", &self.semantic),
            ("optical_flow", &self.optical_flow),
            ("motion_vectors", &self.motion_vectors),
            ("co_visibility", &self.co_visibility),
            ("position", &self.position),
        ];
        let present: Vec<_> = planes
            .iter()
            .filter(|(_, data)| !data.is_empty())
            .map(|(name, _)| *name)
            .collect();
        let bytes = planes.iter().map(|(_, data)| data.len()).sum::<usize>();
        format!(
            "View(time={}, planes={present:?}, bytes={bytes})",
            self.time
        )
    }
}

#[pyclass]
#[derive(Clone, Debug, Default)]
pub struct Ovoxel {
    #[pyo3(get, set)]
    pub coords: Vec<[u32; 3]>,
    #[pyo3(get, set)]
    pub dual_vertices: Vec<[u8; 3]>,
    #[pyo3(get, set)]
    pub intersected: Vec<u8>,
    #[pyo3(get, set)]
    pub base_color: Vec<[u8; 4]>,
    #[pyo3(get, set)]
    pub semantics: Vec<u16>,
    #[pyo3(get, set)]
    pub semantic_labels: Vec<String>,
    #[pyo3(get, set)]
    pub resolution: u32,
    #[pyo3(get, set)]
    pub aabb: [[f32; 3]; 2],
}

impl From<OvoxelSample> for Ovoxel {
    fn from(value: OvoxelSample) -> Self {
        Ovoxel {
            coords: value.coords,
            dual_vertices: value.dual_vertices,
            intersected: value.intersected,
            base_color: value.base_color,
            semantics: value.semantics,
            semantic_labels: value.semantic_labels,
            resolution: value.resolution,
            aabb: value.aabb,
        }
    }
}

#[pymethods]
impl Ovoxel {
    fn __repr__(&self) -> String {
        format!(
            "Ovoxel(resolution={}, cells={}, labels={})",
            self.resolution,
            self.coords.len(),
            self.semantic_labels.len()
        )
    }
}

#[pyclass]
#[derive(Clone, Debug, Default)]
pub struct ObjectObb {
    #[pyo3(get, set)]
    pub instance_id: Option<i64>,
    #[pyo3(get, set)]
    pub center: [f32; 3],
    #[pyo3(get, set)]
    pub scale: [f32; 3],
    #[pyo3(get, set)]
    pub rotation: [f32; 4],
    #[pyo3(get, set)]
    pub class_name: String,
}

impl From<core_sample::ObjectObbSample> for ObjectObb {
    fn from(value: core_sample::ObjectObbSample) -> Self {
        ObjectObb {
            instance_id: value.instance_id,
            center: value.center,
            scale: value.scale,
            rotation: value.rotation,
            class_name: value.class_name,
        }
    }
}

#[pyclass]
#[derive(Clone, Debug, Default)]
pub struct HumanPose {
    #[pyo3(get, set)]
    pub bone_positions: Vec<[f32; 3]>,
    #[pyo3(get, set)]
    pub bone_rotations: Vec<[f32; 4]>,
}

impl From<core_sample::HumanPoseSample> for HumanPose {
    fn from(value: core_sample::HumanPoseSample) -> Self {
        HumanPose {
            bone_positions: value.bone_positions,
            bone_rotations: value.bone_rotations,
        }
    }
}

#[pyclass]
#[derive(Clone, Debug, Default, Resource)]
pub struct Sample {
    #[pyo3(get)]
    pub indoor_manifest: Option<String>,
    #[pyo3(get)]
    pub indoor_render_metadata: Option<String>,
    /// Versioned raster sampling policy as JSON; absent means SSAA is disabled.
    #[pyo3(get)]
    pub sampling: Option<String>,
    #[pyo3(get)]
    pub co_visibility_metadata: Option<String>,
    #[pyo3(get)]
    pub color_encoding: String,
    #[pyo3(get)]
    pub annotation_precision: String,
    #[pyo3(get)]
    pub annotation_glass: String,
    pub views: Vec<View>,

    #[pyo3(get, set)]
    pub view_dim: u32,

    /// min and max corners of the axis-aligned bounding box
    #[pyo3(get, set)]
    pub aabb: [[f32; 3]; 2],

    #[pyo3(get, set)]
    pub object_obbs: Vec<ObjectObb>,

    #[pyo3(get, set)]
    pub human_poses: Vec<HumanPose>,

    #[pyo3(get, set)]
    pub human_instance_ids: Vec<i64>,

    #[pyo3(get, set)]
    pub human_pose_steps: Vec<Vec<HumanPose>>,

    #[pyo3(get, set)]
    pub human_bone_names: Vec<String>,

    #[pyo3(get, set)]
    pub human_bone_parents: Vec<i64>,

    #[pyo3(get, set)]
    pub ovoxel: Option<Ovoxel>,
}

impl From<core_sample::Sample> for Sample {
    fn from(value: core_sample::Sample) -> Self {
        let views = value.views.into_iter().map(View::from).collect();
        Sample {
            sampling: value.sampling.as_ref().map(|policy| {
                serde_json::to_string(policy).expect("valid capture sampling policy")
            }),
            co_visibility_metadata: value
                .co_visibility_metadata
                .as_ref()
                .map(|m| serde_json::to_string(m).expect("valid co-visibility metadata")),
            indoor_render_metadata: value
                .indoor_render_metadata
                .as_ref()
                .map(|metadata| serde_json::to_string(metadata).expect("valid render provenance")),
            annotation_glass: match value.annotation_glass {
                bevy_zeroverse::render::glass::AnnotationGlass::Surface => "surface",
                bevy_zeroverse::render::glass::AnnotationGlass::Through => "through",
            }
            .into(),
            annotation_precision: match value.annotation_precision {
                core_sample::AnnotationPrecision::Float16Hdr => "float16_hdr",
                core_sample::AnnotationPrecision::Float32Geometry => "float32_geometry",
            }
            .into(),
            indoor_manifest: value
                .indoor
                .as_ref()
                .map(|m| serde_json::to_string(m).expect("valid indoor manifest")),
            color_encoding: match value.color_encoding {
                bevy_zeroverse::render::color::ColorEncoding::Legacy => "legacy",
                bevy_zeroverse::render::color::ColorEncoding::TonemappedLinear => {
                    "tonemapped_linear"
                }
                bevy_zeroverse::render::color::ColorEncoding::Srgb => "srgb",
                bevy_zeroverse::render::color::ColorEncoding::LinearHdr => "linear_hdr",
            }
            .to_owned(),
            views,
            view_dim: value.view_dim,
            aabb: value.aabb,
            object_obbs: value.object_obbs.into_iter().map(ObjectObb::from).collect(),
            human_poses: value.human_poses.into_iter().map(HumanPose::from).collect(),
            human_instance_ids: value.human_instance_ids,
            human_pose_steps: value
                .human_pose_steps
                .into_iter()
                .map(|step| step.into_iter().map(HumanPose::from).collect())
                .collect(),
            human_bone_names: value.human_bone_names,
            human_bone_parents: value.human_bone_parents,
            ovoxel: value.ovoxel.map(Ovoxel::from),
        }
    }
}

#[pymethods]
impl Sample {
    /// Internal live-loader handoff. Transfer uniform planes to packed, writable
    /// CPU storage before moving the remaining metadata and auxiliary planes.
    fn _take_dense_rasters<'py>(
        &mut self,
        py: Python<'py>,
        width: u32,
        height: u32,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        dense::take(py, &mut self.views, [width, height])
    }

    #[getter]
    fn views<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let views_list: Vec<_> = self
            .views
            .iter()
            .cloned()
            .map(|v| Py::new(py, v))
            .collect::<PyResult<_>>()?;
        PyList::new(py, views_list)
    }

    fn take_views<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let views = std::mem::take(&mut self.views);
        let py_views: Vec<_> = views
            .into_iter()
            .map(|view| Py::new(py, view))
            .collect::<PyResult<_>>()?;
        PyList::new(py, py_views)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sample(views={}, view_dim={}, color_encoding={:?}, objects={}, humans={}, ovoxel={})",
            self.views.len(),
            self.view_dim,
            self.color_encoding,
            self.object_obbs.len(),
            self.human_instance_ids.len(),
            self.ovoxel.is_some()
        )
    }
}

#[pymodule]
pub fn bevy_zeroverse_ffi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Let the renderer initialize Bevy logging. A process-global Python logger
    // would also call into the interpreter from render threads during teardown.
    m.add(
        "CAMERA_CALIBRATION_METADATA_V2",
        bevy_zeroverse::calibration::TENSOR_METADATA_V2,
    )?;
    m.add(
        "CAMERA_CALIBRATION_METADATA",
        bevy_zeroverse::calibration::TENSOR_METADATA,
    )?;
    m.add(
        "FLOW_METADATA",
        bevy_zeroverse::render::optical_flow::annotation_metadata().to_string(),
    )?;

    m.add_class::<BevyZeroverseConfig>()?;
    m.add_class::<bevy_zeroverse::camera::gizmo::RgbGizmos>()?;
    m.add_class::<Playback>()?;
    m.add_class::<PlaybackMode>()?;
    m.add_class::<OvoxelMode>()?;
    m.add_class::<RenderMode>()?;
    m.add_class::<bevy_zeroverse::render::color::RgbTonemapping>()?;
    m.add_class::<bevy_zeroverse::render::anti_alias::PreviewAa>()?;
    m.add_class::<bevy_zeroverse::render::lighting::PreviewLighting>()?;
    m.add_class::<bevy_zeroverse::render::glass::AnnotationGlass>()?;
    m.add_class::<bevy_zeroverse::render::depth::DepthFormat>()?;
    m.add_class::<ZeroverseSceneType>()?;
    m.add_class::<bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout>()?;
    m.add_class::<bevy_zeroverse::scene::procedural_indoor::IndoorQuality>()?;

    m.add_class::<Ovoxel>()?;
    m.add_class::<Sample>()?;
    m.add_class::<View>()?;

    m.add_function(wrap_pyfunction!(initialize, m)?)?;
    m.add_function(wrap_pyfunction!(engine::next_with_prefetch, m)?)?;
    m.add_function(wrap_pyfunction!(shutdown, m)?)?;
    Ok(())
}
