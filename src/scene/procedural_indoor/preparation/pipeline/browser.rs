//! Room layout, clearance searches and motion planning run on a persistent module
//! worker in the web Studio. The embedded/library path can run without workers.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::js_sys::{Array, Float32Array, Promise, Uint32Array, Uint8Array};

#[wasm_bindgen(module = "/src/scene/procedural_indoor/preparation/worker.js")]
extern "C" {
    #[wasm_bindgen(js_name = studioWorkerEnabled)]
    pub(in crate::scene::procedural_indoor) fn worker_enabled() -> bool;
    #[wasm_bindgen(js_name = startStudioJob)]
    fn start(module: JsValue, operation: &str, data: &JsValue) -> JsValue;
    #[wasm_bindgen(js_name = studioJobResult)]
    fn result(ticket: &JsValue) -> Promise;
    #[wasm_bindgen(js_name = cancelStudioJob)]
    fn cancel(ticket: &JsValue);
}
struct Ticket(JsValue);
impl Drop for Ticket {
    fn drop(&mut self) {
        cancel(&self.0);
    }
}
async fn attempt(operation: &str, data: &JsValue) -> Result<Option<JsValue>, JsValue> {
    let ticket = start(wasm_bindgen::module(), operation, data);
    if ticket.is_null() {
        return Ok(None);
    }
    let ticket = Ticket(ticket);
    JsFuture::from(result(&ticket.0)).await.map(Some)
}
pub(in crate::scene::procedural_indoor) async fn run(
    operation: &str,
    data: &JsValue,
) -> Option<JsValue> {
    attempt(operation, data).await.unwrap_or_else(|error| {
        warn!("Studio worker unavailable, preparing locally: {error:?}");
        None
    })
}

pub(super) async fn room_job<T: serde::de::DeserializeOwned>(
    operation: &str,
    input: &impl serde::Serialize,
    seed: u64,
) -> Result<Option<T>, CaptureError> {
    if !worker_enabled() {
        return Ok(None);
    }
    let bytes = rmp_serde::to_vec_named(input).expect("serializable preparation request");
    let data = Uint8Array::from(bytes.as_slice());
    match attempt(operation, &data).await {
        Ok(Some(bytes)) => {
            match rmp_serde::from_slice(&bytes.unchecked_into::<Uint8Array>().to_vec()) {
                Ok(value) => return Ok(Some(value)),
                Err(error) => warn!("Invalid Studio worker response; retrying locally: {error}"),
            }
        }
        Err(error)
            if web_sys::js_sys::Reflect::get(&error, &"name".into())
                .ok()
                .and_then(|n| n.as_string())
                .as_deref()
                == Some("TimeoutError") =>
        {
            // Repeating the same clearance search synchronously here would also
            // freeze rendering and prevent Studio's room deadline from running.
            return Err(format!("Studio room {seed} planning worker timed out").into());
        }
        Err(error) => warn!("Studio planning worker unavailable, preparing locally: {error:?}"),
        Ok(None) => {}
    }
    Ok(None)
}

pub(super) async fn plan(request: &Request) -> Result<generated::Plan, CaptureError> {
    if let Some(plan) = room_job("plan", request, request.seed).await? {
        return plan;
    }
    super::super::cooperate().await;
    generated::plan(request)
}

#[wasm_bindgen(js_name = zeroversePlanRoom)]
pub fn plan_room(bytes: &[u8]) -> Result<Vec<u8>, JsError> {
    let request: Request = rmp_serde::from_slice(bytes)?;
    Ok(rmp_serde::to_vec_named(&generated::plan(&request))?)
}

pub(super) type RigResult = Result<
    (
        Vec<layout::IndoorCamera>,
        cameras::diagnostics::CameraSamplingDiagnostics,
        f64,
    ),
    CaptureError,
>;

#[wasm_bindgen(js_name = zeroversePlaceRoomRig)]
pub fn place_room_rig(bytes: &[u8]) -> Result<Vec<u8>, JsError> {
    let (rig, mut scene): (rig::RigRequest, IndoorManifest) = rmp_serde::from_slice(bytes)?;
    let result: RigResult = rig
        .solve(&mut scene)
        .map(|seconds| (scene.cameras, scene.camera_diagnostics, seconds));
    Ok(rmp_serde::to_vec_named(&result)?)
}

// Bevy uses MikkTSpace. Keep its actual normals, UVs, triangle winding and
// degenerate-frame repair. Only the tangent attribute needs to travel back.
pub(in crate::scene::procedural_indoor::preparation) async fn realize(geometry: Geometry) -> Mesh {
    if geometry.indices.len() >= 6144 && worker_enabled() {
        let arrays = Array::of4(
            &Float32Array::from(bytemuck::cast_slice::<_, f32>(&geometry.positions)),
            &Float32Array::from(bytemuck::cast_slice::<_, f32>(&geometry.normals)),
            &Float32Array::from(bytemuck::cast_slice::<_, f32>(&geometry.uvs)),
            &Uint32Array::from(geometry.indices.as_slice()),
        );
        if let Some(result) = run("tangents", &arrays).await {
            let values = result.unchecked_into::<Float32Array>().to_vec();
            if values.len() == geometry.positions.len() * 4 {
                let tangents: Vec<[f32; 4]> = bytemuck::allocation::try_cast_vec(values)
                    .unwrap_or_else(|(_, values)| {
                        bytemuck::allocation::pod_collect_to_vec(&values)
                    });
                return geometry
                    .into_mesh_base()
                    .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
            }
        }
    }
    geometry.into_mesh()
}

#[wasm_bindgen(js_name = zeroverseMeshTangents)]
pub fn mesh_tangents(positions: &[f32], normals: &[f32], uvs: &[f32], indices: &[u32]) -> Vec<f32> {
    let geometry = Geometry {
        positions: bytemuck::allocation::pod_collect_to_vec(positions),
        normals: bytemuck::allocation::pod_collect_to_vec(normals),
        uvs: bytemuck::allocation::pod_collect_to_vec(uvs),
        indices: indices.to_vec(),
    };
    let mut mesh = geometry.into_mesh();
    let Some(bevy::mesh::VertexAttributeValues::Float32x4(tangents)) =
        mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT)
    else {
        unreachable!("generated tangents")
    };
    tangents.into_flattened()
}
