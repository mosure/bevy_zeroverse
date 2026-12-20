use super::BevyZeroverseConfig;
use bevy::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use bevy::window::PrimaryWindow;

pub(super) fn install(app: &mut App) {
    // InputSystems clears the previous edges and writes the new ones. Reading
    // before it on one frame and after it on the next can lose a whole press.
    app.add_systems(PreUpdate, synchronize.after(bevy::input::InputSystems));
}

#[cfg(not(target_arch = "wasm32"))]
fn native_mode(enabled: bool) -> bevy::window::WindowMode {
    use bevy::window::{MonitorSelection, WindowMode};
    if enabled {
        WindowMode::BorderlessFullscreen(MonitorSelection::Current)
    } else {
        WindowMode::Windowed
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn synchronize(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<BevyZeroverseConfig>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut applied: Local<Option<bool>>,
) {
    let Ok(mut window) = windows.single_mut() else {
        return;
    };
    let current = !matches!(window.mode, bevy::window::WindowMode::Windowed);
    if config.keybinds && keys.just_pressed(KeyCode::F11) {
        config.fullscreen = !current;
    } else if *applied == Some(config.fullscreen) && current != config.fullscreen {
        config.fullscreen = current;
    }
    if config.fullscreen != current {
        window.mode = native_mode(config.fullscreen);
    }
    *applied = Some(config.fullscreen);
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(module = "/src/app/display/fullscreen.js")]
extern "C" {
    fn sync_fullscreen(request: Option<bool>, shortcuts: bool) -> bool;
}

#[cfg(target_arch = "wasm32")]
fn synchronize(mut config: ResMut<BevyZeroverseConfig>, mut applied: Local<Option<bool>>) {
    let request = (*applied != Some(config.fullscreen)).then_some(config.fullscreen);
    let desired = sync_fullscreen(request, config.keybinds);
    if config.fullscreen != desired {
        config.fullscreen = desired;
    }
    *applied = Some(desired);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn a_short_f11_tap_applies_in_the_input_frame_exactly_once() {
    use bevy::input::{keyboard::KeyboardInput, ButtonState, InputPlugin};

    let mut app = App::new();
    app.add_plugins(InputPlugin)
        .insert_resource(BevyZeroverseConfig {
            keybinds: true,
            fullscreen: false,
            ..default()
        });
    install(&mut app);
    let window = app
        .world_mut()
        .spawn((Window::default(), PrimaryWindow))
        .id();
    app.update();
    for enabled in [true, false, true, false] {
        for state in [ButtonState::Pressed, ButtonState::Released] {
            app.world_mut().write_message(KeyboardInput {
                key_code: KeyCode::F11,
                logical_key: bevy::input::keyboard::Key::F11,
                state,
                text: None,
                repeat: false,
                window,
            });
        }
        for _ in 0..2 {
            app.update();
            assert_eq!(
                app.world().resource::<BevyZeroverseConfig>().fullscreen,
                enabled
            );
            assert_eq!(
                app.world().get::<Window>(window).unwrap().mode,
                native_mode(enabled)
            );
        }
    }
}
