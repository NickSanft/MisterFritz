//! The display's power: when the monitor turns off (without a lock: the
//! screen timing out), Fritz stops drawing until it comes back. The lock
//! screen is the cover watch's (`cover.rs`, asked through WTS), not this.
//! And Windows' energy saver, and whether the PC is on battery: he and his
//! study go easy on it (`easy.rs`; plan 26, E6, and plan 28, F1).
//!
//! Plumbing from LorraineAtelier's `power.rs` (the owner's own app): a hidden
//! top-level window (a message-only one never gets `WM_POWERBROADCAST`) on a
//! thread of its own, registered for suspend/resume and for
//! `GUID_CONSOLE_DISPLAY_STATE` (and here for energy saver's two notices
//! and the power source's).
//! Changed on the way: no session-change
//! handling (Lorraine merged lock into "display off"; here the cover watch
//! owns the lock, and a display waking to show the lock screen must not
//! unpause him); the event is sent only when the state changes; the state is
//! kept, so a page that starts late can ask for it; the window procedure
//! can't unwind into Windows (`logs::guard`).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::OnceLock;

use tauri::{AppHandle, Emitter};
use windows::core::{w, GUID, PCWSTR};
use windows::Win32::Foundation::{HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Power::{
    RegisterPowerSettingNotification, RegisterSuspendResumeNotification, POWERBROADCAST_SETTING,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, RegisterClassW,
    TranslateMessage, DEVICE_NOTIFY_WINDOW_HANDLE, MSG, WM_POWERBROADCAST, WNDCLASSW,
    WS_EX_TOOLWINDOW, WS_POPUP,
};

/// The event every window gets: `true` when the display is on (or dimmed).
pub const DISPLAY_EVENT: &str = "power:display";

/// Sent on every resume (`PBT_APMRESUMESUSPEND` comes as well only when a
/// person woke it).
const PBT_APMRESUMEAUTOMATIC: u32 = 0x0012;
const PBT_POWERSETTINGCHANGE: u32 = 0x8013;
/// `Data[0]`: 0 off, 1 on, 2 dimmed.
const GUID_CONSOLE_DISPLAY_STATE: GUID = GUID::from_u128(0x6fe69556_704a_47a0_8f24_c28d936fda47);
/// Battery saver, the older notice. `Data[0]`: 0 off, 1 on.
const GUID_POWER_SAVING_STATUS: GUID = GUID::from_u128(0xe00958c0_c213_4ace_ac77_fecced2eeea5);
/// Energy saver, the newer one. `Data[0]`: 0 off, 1 standard,
/// 2 high savings. (The value is the documentation's and winnt.h's, though
/// it looks like a stand-in.)
const GUID_ENERGY_SAVER_STATUS: GUID = GUID::from_u128(0x550e8400_e29b_41d4_a716_446655440000);
/// What the PC runs on. `Data[0]`: 0 the mains, 1 its battery, 2 a short-term
/// source, such as a UPS.
const GUID_ACDC_POWER_SOURCE: GUID = GUID::from_u128(0x5d3e9a59_e9d5_4b00_a6bd_ff34ff516548);
/// What the watch asks Windows to be told of.
const ASKED: [GUID; 4] = [GUID_CONSOLE_DISPLAY_STATE, GUID_POWER_SAVING_STATUS, GUID_ENERGY_SAVER_STATUS, GUID_ACDC_POWER_SOURCE];
const WATCH_CLASS: PCWSTR = w!("FritzPowerWatch");

/// What the watch saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    Display(bool),
    Saver(Notice, bool),
    /// The PC is on battery (or a UPS), or on the mains.
    Battery(bool),
    Resumed,
}

/// Which of Windows' two notices says that energy saver is on. The newer took
/// the older's place in Windows 11 24H2, which still sends that too, and a
/// Windows before it has the older alone (winnt.h): so it is on while either
/// says so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Notice {
    Battery = 1,
    Energy = 2,
}

/// Where the watch's window procedure sends what it sees: set once, by
/// `start` (or a test's `watch`).
static SINK: OnceLock<Box<dyn Fn(Seen) + Send + Sync>> = OnceLock::new();

static DISPLAY_ON: AtomicBool = AtomicBool::new(true);
/// The notices that say energy saver is on, a bit for each.
static SAVER: AtomicU8 = AtomicU8::new(0);

/// Whether the display is on now (dimmed counts as on: he is still seen).
pub fn display_on() -> bool {
    DISPLAY_ON.load(Ordering::SeqCst)
}

/// `GUID_CONSOLE_DISPLAY_STATE`'s value, as on (true) or off.
pub fn display_state(data0: u8) -> bool {
    data0 != 0
}

/// Record a display state; `true` if it changed.
fn note_display(on: bool) -> bool {
    DISPLAY_ON.swap(on, Ordering::SeqCst) != on
}

/// Record what one notice says of energy saver; whether it is on now, if
/// that changed.
fn note_saver(which: Notice, on: bool) -> Option<bool> {
    let bit = which as u8;
    let was = if on { SAVER.fetch_or(bit, Ordering::SeqCst) } else { SAVER.fetch_and(!bit, Ordering::SeqCst) };
    let now = if on { was | bit } else { was & !bit };
    ((was != 0) != (now != 0)).then_some(now != 0)
}

/// What a sighting means for the windows: the display state to announce,
/// when it changed. A resume, or a display state they already have, is
/// nothing to them; nor are energy saver and the battery, which `easy.rs`
/// tells of.
pub fn news(seen: Seen) -> Option<bool> {
    match seen {
        Seen::Display(on) => note_display(on).then_some(on),
        Seen::Saver(..) | Seen::Battery(_) | Seen::Resumed => None,
    }
}

/// What a setting's change is to the watch: `data0` is its value's first
/// byte, all there is to any of these. Pure.
fn setting_seen(setting: GUID, data0: u8) -> Option<Seen> {
    match setting {
        GUID_CONSOLE_DISPLAY_STATE => Some(Seen::Display(display_state(data0))),
        GUID_POWER_SAVING_STATUS => Some(Seen::Saver(Notice::Battery, data0 != 0)),
        GUID_ENERGY_SAVER_STATUS => Some(Seen::Saver(Notice::Energy, data0 != 0)),
        GUID_ACDC_POWER_SOURCE => Some(Seen::Battery(data0 != 0)),
        _ => None,
    }
}

/// Start the watch for the app: display changes go to every window as
/// `power:display`, energy saver and the battery to `easy.rs`, resumes to the
/// logs and the study scene.
pub fn start(app: AppHandle) {
    let started = watch(Box::new(move |seen| {
        if seen == Seen::Resumed {
            tracing::info!("resumed from sleep");
            crate::logs::startup("resumed from sleep");
            // A controller can come back blank after a sleep (Lorraine's
            // lesson): the study scene is built anew.
            crate::wallpaper::resumed();
            crate::cinema_door::woke();
        }
        if let Seen::Saver(which, on) = seen {
            if let Some(on) = note_saver(which, on) {
                tracing::info!(on, "energy saver is {}", if on { "on: he goes easy" } else { "off" });
                crate::easy::saver(&app, on);
            }
        }
        if let Seen::Battery(on) = seen {
            tracing::info!("the PC is on {}", if on { "battery: his study holds still" } else { "the mains" });
            crate::easy::battery(&app, on);
        }
        if let Some(on) = news(seen) {
            tracing::info!(on, "the display turned {}", if on { "on" } else { "off" });
            let _ = app.emit(DISPLAY_EVENT, on);
            // No mouse hook while the display sleeps.
            crate::hook::poke();
        }
    }));
    if let Err(e) = started {
        tracing::warn!(error = %e, "couldn't start the power watch; Fritz draws while the display is off, and as much on energy saver and on battery");
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg != WM_POWERBROADCAST {
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    crate::logs::guard("power watch", || {
        let seen = match u32::try_from(wparam.0).unwrap_or(0) {
            PBT_APMRESUMEAUTOMATIC => Some(Seen::Resumed),
            PBT_POWERSETTINGCHANGE if lparam.0 != 0 => {
                // SAFETY: for PBT_POWERSETTINGCHANGE, lparam points at a
                // POWERBROADCAST_SETTING Windows owns for this call.
                let setting = unsafe { &*(lparam.0 as *const POWERBROADCAST_SETTING) };
                setting_seen(setting.PowerSetting, setting.Data[0])
            }
            _ => None,
        };
        if let (Some(seen), Some(sink)) = (seen, SINK.get()) {
            sink(seen);
        }
    });
    LRESULT(1) // TRUE: the broadcast is granted
}

/// The watch itself: a thread with a hidden window registered for the
/// notifications, sending what it sees to `sink`. Once per process.
/// Registering for a setting delivers its current value at once, so the
/// first `Display` and `Saver` arrive within moments of the start.
pub fn watch(sink: Box<dyn Fn(Seen) + Send + Sync>) -> Result<(), String> {
    if SINK.set(sink).is_err() {
        return Err("the power watch is already running".to_owned());
    }
    std::thread::Builder::new()
        .name("fritz-power-watch".into())
        .spawn(|| {
            // SAFETY: plain Win32 calls on this thread's own window; the
            // registrations live as long as the thread, which is the app's.
            unsafe {
                let hinst: HINSTANCE = GetModuleHandleW(None).map(HINSTANCE::from).unwrap_or_default();
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(wndproc),
                    hInstance: hinst,
                    lpszClassName: WATCH_CLASS,
                    ..Default::default()
                };
                RegisterClassW(&wc);
                // Top-level, never shown, no size, off the taskbar: it exists
                // only to be told.
                let hwnd = match CreateWindowExW(
                    WS_EX_TOOLWINDOW,
                    WATCH_CLASS,
                    PCWSTR::null(),
                    WS_POPUP,
                    0,
                    0,
                    0,
                    0,
                    None,
                    None,
                    Some(hinst),
                    None,
                ) {
                    Ok(h) if !h.0.is_null() => h,
                    _ => {
                        tracing::warn!("the power watch couldn't make its window");
                        return;
                    }
                };
                let _resume = RegisterSuspendResumeNotification(HANDLE(hwnd.0), DEVICE_NOTIFY_WINDOW_HANDLE);
                // One this Windows doesn't know is never told of.
                let _settings = ASKED.map(|setting| {
                    RegisterPowerSettingNotification(HANDLE(hwnd.0), &setting, DEVICE_NOTIFY_WINDOW_HANDLE)
                });
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        })
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::{
        display_on, display_state, news, note_saver, setting_seen, watch, wndproc, Notice, Seen, ASKED, GUID_ACDC_POWER_SOURCE, GUID_CONSOLE_DISPLAY_STATE,
        GUID_ENERGY_SAVER_STATUS, GUID_POWER_SAVING_STATUS, PBT_POWERSETTINGCHANGE,
    };
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    use windows::core::GUID;
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::Power::POWERBROADCAST_SETTING;
    use windows::Win32::UI::WindowsAndMessaging::WM_POWERBROADCAST;

    #[test]
    fn dimmed_is_still_on() {
        assert!(!display_state(0), "off");
        assert!(display_state(1), "on");
        assert!(display_state(2), "dimmed: he is still seen");
    }

    /// The windows hear a display state only when it changes, and the state
    /// a late page asks for follows it.
    #[test]
    fn only_a_change_is_news() {
        assert_eq!(news(Seen::Display(true)), None, "on, as it starts");
        assert_eq!(news(Seen::Display(false)), Some(false));
        assert!(!display_on());
        assert_eq!(news(Seen::Display(false)), None);
        assert_eq!(news(Seen::Resumed), None);
        assert_eq!(news(Seen::Saver(Notice::Energy, true)), None, "that is easy.rs's to tell");
        assert_eq!(news(Seen::Battery(true)), None, "and so is that");
        assert_eq!(news(Seen::Display(true)), Some(true));
        assert!(display_on());
    }

    /// Energy saver is on while either notice says so, and is news only as
    /// the first says it and the last takes it back.
    #[test]
    fn energy_saver_is_on_while_either_notice_says_so() {
        assert_eq!(note_saver(Notice::Battery, false), None, "off, as it starts");
        assert_eq!(note_saver(Notice::Battery, true), Some(true));
        assert_eq!(note_saver(Notice::Energy, true), None);
        assert_eq!(note_saver(Notice::Battery, false), None, "the other still says so");
        assert_eq!(note_saver(Notice::Energy, true), None, "standard to high savings");
        assert_eq!(note_saver(Notice::Energy, false), Some(false));
        assert_eq!(note_saver(Notice::Energy, false), None);
        assert_eq!(note_saver(Notice::Energy, true), Some(true), "the newer one alone");
        assert_eq!(note_saver(Notice::Energy, false), Some(false));
    }

    #[test]
    fn each_setting_is_read_for_what_it_is() {
        assert_eq!(setting_seen(GUID_CONSOLE_DISPLAY_STATE, 2), Some(Seen::Display(true)));
        assert_eq!(setting_seen(GUID_CONSOLE_DISPLAY_STATE, 0), Some(Seen::Display(false)));
        for (setting, which) in [(GUID_POWER_SAVING_STATUS, Notice::Battery), (GUID_ENERGY_SAVER_STATUS, Notice::Energy)] {
            assert_eq!(setting_seen(setting, 0), Some(Seen::Saver(which, false)));
            assert_eq!(setting_seen(setting, 1), Some(Seen::Saver(which, true)));
        }
        assert_eq!(setting_seen(GUID_ENERGY_SAVER_STATUS, 2), Some(Seen::Saver(Notice::Energy, true)), "high savings");
        // The mains, its battery, and a UPS that is running down.
        assert_eq!([0, 1, 2].map(|v| setting_seen(GUID_ACDC_POWER_SOURCE, v)), [false, true, true].map(|on| Some(Seen::Battery(on))));
        assert_eq!(setting_seen(GUID::from_u128(1), 1), None);
        for setting in [GUID_CONSOLE_DISPLAY_STATE, GUID_POWER_SAVING_STATUS, GUID_ENERGY_SAVER_STATUS, GUID_ACDC_POWER_SOURCE] {
            assert!(ASKED.contains(&setting), "read and not asked for: {setting:?}");
        }
        for setting in ASKED {
            assert!(setting_seen(setting, 1).is_some(), "asked for and not read: {setting:?}");
        }
    }

    /// What the watch hears goes on to `easy.rs`: energy saver when it
    /// changed, and the battery, which Windows says only as it changes.
    #[test]
    fn energy_saver_is_passed_on() {
        let src = include_str!("power.rs").replace("\r\n", "\n");
        let at = src.find("pub fn start(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let order = ["if let Seen::Saver(which, on) = seen {", "if let Some(on) = note_saver(which, on) {", "crate::easy::saver(&app, on);"];
        let found: Vec<usize> = order.iter().map(|s| body.find(s).unwrap_or_else(|| panic!("no {s}"))).collect();
        assert!(found.is_sorted(), "{found:?}");
        let battery = &body[body.find("if let Seen::Battery(on) = seen {").unwrap()..];
        assert!(battery[..battery.find("\n        }\n").unwrap()].contains("crate::easy::battery(&app, on);"));
        assert!(src.contains("let _settings = ASKED.map(|setting| {\n                    RegisterPowerSettingNotification(HANDLE(hwnd.0), &setting, DEVICE_NOTIFY_WINDOW_HANDLE)"));
    }

    /// The real registration: Windows answers it at once with the display's
    /// state now, on or off (a locked laptop may have it off).
    #[test]
    fn the_watch_hears_the_display_state_at_once() {
        let (tx, rx) = mpsc::channel();
        let tx = std::sync::Mutex::new(tx);
        watch(Box::new(move |seen| {
            let _ = tx.lock().unwrap().send(seen);
        }))
        .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let mut heard = Vec::new();
        while !heard.iter().any(|s| matches!(s, Seen::Display(_))) {
            heard.push(rx.recv_timeout(until.saturating_duration_since(Instant::now())).expect("no display state within 5 s"));
        }
        // Energy saver's notices come the same way, where this Windows has
        // them: said, not asked for.
        while let Ok(seen) = rx.recv_timeout(Duration::from_millis(500)) {
            heard.push(seen);
        }
        println!("heard at once: {heard:?}");
        assert!(watch(Box::new(|_| {})).is_err(), "once per process");

        // And one that comes later, as Windows would send it.
        for (setting, value, seen) in [
            (GUID_ENERGY_SAVER_STATUS, 2, Seen::Saver(Notice::Energy, true)),
            (GUID_POWER_SAVING_STATUS, 0, Seen::Saver(Notice::Battery, false)),
            (GUID_ACDC_POWER_SOURCE, 1, Seen::Battery(true)),
        ] {
            let sent = POWERBROADCAST_SETTING { PowerSetting: setting, DataLength: 4, Data: [value] };
            let (what, at) = (WPARAM(PBT_POWERSETTINGCHANGE as usize), LPARAM(&raw const sent as isize));
            // SAFETY: `sent` lives for the call, which is all the message has.
            let answer = unsafe { wndproc(HWND::default(), WM_POWERBROADCAST, what, at) };
            assert_eq!(answer, LRESULT(1));
            assert_eq!(rx.recv_timeout(Duration::from_secs(1)), Ok(seen));
        }
    }
}
