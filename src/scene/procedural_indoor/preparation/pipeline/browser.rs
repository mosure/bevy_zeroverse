//! Room layout, clearance searches and motion planning run on a persistent module
//! worker in the web Studio. The embedded/library path can run without workers.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::js_sys::{Promise, Uint8Array};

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
/// Only missing worker support permits a local run. Never repeat a trap or
/// stalled job on the UI thread, including texture, tree and tangent work.
pub(in crate::scene::procedural_indoor) async fn run(
    operation: &str,
    data: &JsValue,
) -> Result<Option<JsValue>, String> {
    let ticket = start(wasm_bindgen::module(), operation, data);
    if ticket.is_null() {
        return Ok(None);
    }
    let ticket = Ticket(ticket);
    match JsFuture::from(result(&ticket.0)).await {
        Ok(value) => Ok(Some(value)),
        Err(error)
            if web_sys::js_sys::Reflect::get(&error, &"name".into())
                .ok()
                .and_then(|n| n.as_string())
                .as_deref()
                == Some("NotSupportedError") =>
        {
            warn!("Studio worker unavailable, preparing locally: {error:?}");
            Ok(None)
        }
        Err(error) => Err(format!("{operation} worker failed: {error:?}")),
    }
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
    let Some(bytes) = run(operation, &data)
        .await
        .map_err(|e| format!("Studio room {seed} {e}"))?
    else {
        return Ok(None);
    };
    let bytes = bytes.dyn_into::<Uint8Array>().map_err(|_| {
        format!("Studio room {seed} {operation} worker returned a non-binary result")
    })?;
    rmp_serde::from_slice(&bytes.to_vec())
        .map(Some)
        .map_err(|error| {
            format!("Studio room {seed} {operation} worker returned invalid data: {error}").into()
        })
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
