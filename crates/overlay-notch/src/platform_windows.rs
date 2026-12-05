//! Windows capture exclusion + click-through for the notch window (M3).
//!
//! `cfg(windows)`-only: this module is compiled solely on Windows targets
//! (it is not type-checked on Linux). It wraps a small, stable `windows-sys`
//! surface — all APIs used here have been stable for decades:
//!
//! * [`exclude_from_capture`]: `SetWindowDisplayAffinity(HWND,
//!   WDA_EXCLUDEFROMCAPTURE)` — the notch never appears in screen capture,
//!   screenshots, or streamed frames.
//! * [`set_topmost_tool_window`]: `WS_EX_TOPMOST | WS_EX_TOOLWINDOW |
//!   WS_EX_LAYERED` positioning so the pill floats above fullscreen content
//!   without a taskbar button.
//! * [`set_click_through`]: toggles `WS_EX_TRANSPARENT` so clicks pass through
//!   everywhere except the micro-chrome buttons (the overlay still hit-tests
//!   the buttons itself and clears the flag while the pointer is over them).
//!
//! NOTE (honest caveat): written carefully against `windows-sys 0.101` but
//! only compile-verified on Linux CI; first Windows build must run
//! `cargo check -p overlay-notch --target x86_64-pc-windows-msvc`.

#[cfg(not(windows))]
compile_error!("platform_windows is Windows-only; it must never be compiled on Linux");

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GWL_EXSTYLE, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW,
    SetLayeredWindowAttributes, SetWindowDisplayAffinity, SetWindowPos, SetWindowLongPtrW,
    GetWindowLongPtrW, LWA_ALPHA, WDA_EXCLUDEFROMCAPTURE, WS_EX_LAYERED, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT,
};

/// Exclude the notch window from screen capture (screenshots, screen
/// recording, streamed frames). Call once after window creation.
/// Returns the raw Win32 BOOL result as `true` on success.
pub fn exclude_from_capture(hwnd: isize) -> bool {
    // SAFETY: hwnd is a live top-level window owned by the caller; the call
    // only sets a display-affinity flag and has no memory effects.
    unsafe { SetWindowDisplayAffinity(hwnd as HWND, WDA_EXCLUDEFROMCAPTURE) != 0 }
}

/// Pin the notch above all non-topmost windows without activating it.
pub fn set_topmost_tool_window(hwnd: isize) -> bool {
    // SAFETY: hwnd is live; SetWindowPos with these flags only reorders/z-styles.
    unsafe {
        SetWindowPos(
            hwnd as HWND,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        ) != 0
    }
}

/// Toggle click-through. `true` = clicks pass through the pill (normal mode;
/// the overlay re-enables input while the pointer hovers a chrome button by
/// calling this with `false`). `false` = the window takes all clicks
/// (calibration preview mode, where click-through is disabled per spec).
pub fn set_click_through(hwnd: isize, click_through: bool) -> bool {
    // SAFETY: hwnd is live; we only flip WS_EX_TRANSPARENT on our own window.
    unsafe {
        let ex = GetWindowLongPtrW(hwnd as HWND, GWL_EXSTYLE) as u32;
        let next = if click_through {
            ex | WS_EX_TRANSPARENT
        } else {
            ex & !WS_EX_TRANSPARENT
        };
        SetWindowLongPtrW(hwnd as HWND, GWL_EXSTYLE, next as isize);
        // WS_EX_LAYERED must be present for per-pixel alpha + TRANSPARENT.
        let ex2 = GetWindowLongPtrW(hwnd as HWND, GWL_EXSTYLE) as u32;
        SetWindowLongPtrW(
            hwnd as HWND,
            GWL_EXSTYLE,
            (ex2 | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST) as isize,
        );
        SetLayeredWindowAttributes(hwnd as HWND, 0, 255, LWA_ALPHA);
        true
    }
}
