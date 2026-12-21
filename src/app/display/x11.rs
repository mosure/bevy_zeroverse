//! A resize can outpace swapchain replacement, especially on an X server
//! without a compositor. Preserve the last frame where it still fits. Clear
//! only the newly exposed strips to the same black as the letterbox.
use bevy::{
    ecs::system::NonSendMarker,
    prelude::*,
    window::{ClosingWindow, PrimaryWindow, RawHandleWrapper},
};
use wgpu::rwh::{RawDisplayHandle, RawWindowHandle};
use x11_dl::xlib;

type NewPrimary = (
    With<PrimaryWindow>,
    Added<RawHandleWrapper>,
    Without<ClosingWindow>,
);

pub(super) fn retain_on_resize(
    windows: Query<(&Window, &RawHandleWrapper), NewPrimary>,
    _main_thread: NonSendMarker,
) {
    let Ok((window, handle)) = windows.single() else {
        return;
    };
    if window.transparent {
        return;
    }
    let (RawDisplayHandle::Xlib(display), RawWindowHandle::Xlib(window)) =
        (handle.get_display_handle(), handle.get_window_handle())
    else {
        return;
    };
    let (Some(display), Ok(x)) = (display.display, xlib::Xlib::open()) else {
        return;
    };
    // SAFETY: RawHandleWrapper retains Winit's window and its connection
    // throughout this main-thread call. XSetWindowAttributes contains only
    // integers. Xlib reads the two masked fields synchronously and does not
    // retain a pointer to the attributes.
    unsafe {
        let mut attrs: xlib::XSetWindowAttributes = std::mem::zeroed();
        attrs.background_pixel = 0;
        attrs.bit_gravity = xlib::NorthWestGravity;
        (x.XChangeWindowAttributes)(
            display.as_ptr().cast(),
            window.window,
            xlib::CWBackPixel | xlib::CWBitGravity,
            &mut attrs,
        );
    }
}
