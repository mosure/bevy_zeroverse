//! A view must be active before Bevy prepares its visibility and shadow cascades.
//! Late deactivation is safe and avoids duplicate draws during readback; late
//! activation would extract a view with missing directional-light cascades.
use super::{CaptureFailure, CaptureProgress, CaptureReadiness, SamplerState};
use crate::{app::BevyZeroverseConfig, camera::ZeroverseCamera, io::image_copy::ImageCopier};
use bevy::{camera::CameraUpdateSystems, prelude::*};

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CaptureCameraGate;

mod auxiliary;
#[cfg(feature = "viewer")]
pub(crate) use auxiliary::install_kiosk;
pub(crate) use auxiliary::record_resolve;
pub use auxiliary::CaptureRenderWork;
#[cfg(not(target_arch = "wasm32"))]
mod submitted;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CaptureRenderReadiness;

/// Preparation and pipeline specialization continue. Suppress the physical
/// cameras and their dependent resolves together until the room can draw.
pub(crate) fn defer_camera_render(world: &World) -> bool {
    #[cfg(all(target_arch = "wasm32", not(feature = "viewer")))]
    let _ = world;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(defer) = super::render_settling::defer_capture_draw(world) {
        return defer;
    }
    #[cfg(feature = "viewer")]
    if let Some(frame) = world.get_resource::<crate::scene::capture_ready::render::Frame>() {
        return frame.defer_presentation();
    }
    false
}

/// Read the shared submission stamp at extraction time, not the earlier main
/// schedule. A new request or an interactive camera must keep rendering.
pub(crate) fn render_active(
    args: &BevyZeroverseConfig,
    active: bool,
    copier: Option<&ImageCopier>,
) -> bool {
    active
        && !(cfg!(not(target_arch = "wasm32"))
            && args.headless
            && !args.editor
            && copier
                .is_some_and(|c| c.requested_id() != 0 && c.submitted_id() == c.requested_id()))
}

pub(super) fn configure(app: &mut App) {
    #[cfg(not(target_arch = "wasm32"))]
    submitted::install(app);
    auxiliary::install(app);
    app.add_systems(
        PostUpdate,
        gate::<true>
            .in_set(CaptureCameraGate)
            .after(super::readiness::update)
            .before(CameraUpdateSystems)
            .before(bevy::camera::visibility::VisibilitySystems::CheckVisibility)
            .before(bevy::light::SimulationLightSystems::UpdateDirectionalLightCascades),
    );
    app.add_systems(Last, gate::<false>.in_set(CaptureCameraGate));
}

fn gate<const ALLOW_ACTIVATION: bool>(
    args: Res<BevyZeroverseConfig>,
    state: Res<SamplerState>,
    capture: Res<CaptureProgress>,
    readiness: Res<CaptureReadiness>,
    failure: Res<CaptureFailure>,
    mut cameras: Query<
        (
            &mut Camera,
            &ImageCopier,
            Option<&crate::camera::CaptureCameraIndex>,
        ),
        With<ZeroverseCamera>,
    >,
) {
    if !args.headless || args.editor {
        return;
    }
    for (mut camera, copier, index) in &mut cameras {
        // Let the entire rig participate in current visibility, light clustering
        // and cascade preparation. Drop omitted views before render extraction.
        // A retiring exposure must never activate the next row in Last.
        let selected = state.emits(index.map(|id| id.0));
        camera.is_active = (ALLOW_ACTIVATION || camera.is_active)
            && state.enabled
            && capture.ovoxel_wait_started.is_none()
            && readiness.scene_ready()
            && failure.0.is_none()
            && (ALLOW_ACTIVATION || selected)
            && capture
                .pending
                .is_none_or(|id| selected && copier.submitted_id() != id);
    }
}

#[cfg(test)]
mod tests;
