//! Native interactive renderers can still be compiling a new room when
//! Winit exits. Dropping a task cancels its future but cannot interrupt a
//! driver call already executing on an async worker. Process finalizers
//! tearing down that driver concurrently can crash even on a normal exit.
use bevy::{
    prelude::*,
    render::{
        render_resource::{CachedPipelineState, PipelineCache},
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::time::{Duration, Instant};

#[derive(Resource)]
struct Exiting;

pub(super) fn install(app: &mut App) {
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .add_systems(ExtractSchedule, observe_exit)
            .add_systems(
                Render,
                finish_compilation
                    .in_set(RenderSystems::PostCleanup)
                    .run_if(resource_exists::<Exiting>),
            );
    }
}

// Extraction sees even an AppExit written in Last. The pipelined renderer
// returns the final render world to the main thread before Winit can return.
fn observe_exit(exit: Extract<Res<Messages<AppExit>>>, mut commands: Commands) {
    if !exit.is_empty() {
        commands.insert_resource(Exiting);
    }
}

fn compiling(state: &CachedPipelineState) -> bool {
    matches!(state, CachedPipelineState::Creating(task) if !task.is_finished())
}

fn finish_compilation(cache: Res<PipelineCache>) {
    // A GPU queue fence cannot see host compilation. Wait only for tasks
    // already running, never retry missing shaders or queue new pipelines.
    let remaining = || cache.pipelines().filter(|p| compiling(&p.state)).count();
    let count = remaining();
    if count == 0 {
        return;
    }
    let start = Instant::now();
    debug!(count, "Finishing pipeline compilation before shutdown");
    while remaining() != 0 {
        if start.elapsed() >= Duration::from_secs(45) {
            warn!(
                pending = remaining(),
                "Pipeline compilation stalled during shutdown"
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    debug!(elapsed = ?start.elapsed(), "Finished pipeline compilation before shutdown");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_live_compiler_tasks_delay_exit() {
        assert!(!compiling(&CachedPipelineState::Queued));
        let pool = bevy::tasks::TaskPoolBuilder::new().num_threads(1).build();
        let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
        let state =
            CachedPipelineState::Creating(pool.spawn(async move { rx.receive().await.unwrap() }));
        assert!(compiling(&state));
        assert!(tx
            .send(Err(
                bevy::shader::ShaderCacheError::ShaderImportNotYetAvailable
            ))
            .is_ok());
        let deadline = Instant::now() + Duration::from_secs(5);
        while compiling(&state) {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
}
