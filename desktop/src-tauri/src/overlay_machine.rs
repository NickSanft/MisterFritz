// Lifted from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora Contributors), src-tauri/src/overlay_machine.rs at 62ed6a5. See desktop/LICENSES/DivoraVoiceMod.txt.

//! The avatar window's lifecycle and mode, as a pure machine: the v1.55.0
//! stream overlay machine from `DivoraVoice`, with the recorder taken out
//! and parking put in.
//!
//! The backend owns Fritz's window: it builds it hidden, shows it once the
//! page says it is listening, lets it be arranged only once the page has
//! painted, and locks it again when the page stops answering. Hiding Fritz
//! parks the window off screen rather than hiding it, so the window is shown
//! once and never re-shown or re-activated. Every input — the avatar
//! commands, the page's handshake and beats, the watchdog, the lease,
//! parking, the hotkey — goes through [`OverlayCore::step`], and comes back
//! as [`Effect`]s for the shell (`overlay_windows.rs`) to run on the real
//! window. Nothing here touches a window or calls Tauri, so every rule is
//! tested on any machine. [`OverlayStatus`] is what the windows are told
//! after each change.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// The avatar window's label. The capability and `getByLabel` use it.
pub const OVERLAY_LABEL: &str = "avatar";

/// The avatar window's title.
pub const OVERLAY_TITLE: &str = "Mister Fritz";

/// The event every status change goes out as. Payload: [`OverlayStatus`].
pub const OVERLAY_STATUS_EVENT: &str = "avatar:status";

/// How long a new window may take to say it is listening before it is
/// destroyed.
pub const WATCHDOG: Duration = Duration::from_secs(10);

/// How often the Arrange lease checks for the page's beats.
pub const LEASE_TICK: Duration = Duration::from_secs(1);

/// Ticks without a beat before the lease locks the overlay again.
pub const LEASE_MISSES: u8 = 3;

/// Which rung of the click-through ladder ships (0: tao as is; 1: also make
/// the layered window opaque). A code constant, never a setting.
pub const R1_RUNG: u8 = 0;

/// The tray menu's item for leaving Arrange, shown only while arranging.
pub const TRAY_LOCK_ID: &str = "avatar-lock";
pub const TRAY_LOCK_LABEL: &str = "Lock Fritz in place";

/// The hotkey that switches the open overlay between Arrange and Locked.
pub const HOTKEY_ARRANGE: &str = "avatar:arrange";

/// A debug-only switch: the overlay page skips its ready handshake, so the
/// watchdog can be checked. The shell passes it to the page as
/// [`NO_READY_GLOBAL`].
pub const PRETEND_NO_READY_ENV: &str = "FRITZ_PRETEND_AVATAR_NO_READY";

/// The global an init script sets on the overlay page when
/// [`PRETEND_NO_READY_ENV`] is set.
pub const NO_READY_GLOBAL: &str = "__FRITZ_AVATAR_NO_READY__";

/// The global an init script sets on his page to settings.json's
/// `diagnostics.render`, in a dev build (src/avatar/render.ts).
pub const RENDER_GLOBAL: &str = "__FRITZ_RENDER__";

/// Refusals, in the user's words.
pub const NOT_OPEN: &str = "Fritz isn't on the desk.";
pub const STARTING: &str = "Fritz is still arriving. Try again in a moment.";
pub const CLOSING: &str = "Fritz is still leaving. Try again in a moment.";
pub const BAD_MODE: &str = "Unknown mode for Fritz.";
pub const BAD_STAGE: &str = "Unknown stage for Fritz.";
/// Arrange while Fritz is parked off screen.
pub const PARKED: &str = "Fritz is hidden. Show him first.";

/// Why the watchdog closed a window that never said it was listening.
pub const NO_START: &str = "His window didn't start, so it was closed. Show him to try again.";

/// Why his window was closed when its page had nothing to draw him with.
pub const NO_GRAPHICS: &str = "Windows gave his window no 3D graphics (WebGL) to draw him with, so it was closed. \
    A newer driver for this PC's graphics may put that right; then show him again.";

/// Why the lease locked the overlay: the page never beat in this Arrange.
pub const LEASE_NEVER: &str = "Fritz didn't respond, so he stayed locked in place.";

/// Why the lease locked the overlay: the page beat, then stopped.
pub const LEASE_LOST: &str =
    "Fritz stopped responding, so he was locked in place. Restart Fritz if he looks wrong.";

/// A visit's refusals (plan 18, § The hop), for the page, which then does
/// it where he stands.
pub const VISITING: &str = "Fritz is already on his way to a card.";
pub const ARRANGING: &str = "Fritz is being moved. Lock him in place first.";

/// Whether the overlay passes clicks through (Locked) or takes them
/// (Arrange). Never persisted: the overlay always opens Locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Locked,
    Arrange,
}

/// What `set_overlay_mode` and the hotkey ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeRequest {
    Locked,
    Arrange,
    /// Arrange when Locked, Locked when arranging.
    Toggle,
}

impl ModeRequest {
    /// `"locked"`, `"arrange"` or `"toggle"`; anything else is `None`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "locked" => Some(Self::Locked),
            "arrange" => Some(Self::Arrange),
            "toggle" => Some(Self::Toggle),
            _ => None,
        }
    }
}

/// The overlay page's `overlay_handshake` stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandshakeStage {
    /// The page is listening for its events.
    Ready,
    /// The page has drawn a frame since it was shown.
    Painted,
    /// The page was given no WebGL, so it can't draw him.
    NoGraphics,
}

impl HandshakeStage {
    /// `"ready"`, `"painted"` or `"noGraphics"`; anything else is `None`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ready" => Some(Self::Ready),
            "painted" => Some(Self::Painted),
            "noGraphics" => Some(Self::NoGraphics),
            _ => None,
        }
    }
}

/// A press of [`HOTKEY_ARRANGE`] is a [`ModeRequest::Toggle`]. Releases
/// (which arrive from global-hotkey's polling thread) and other ids are
/// `None`.
#[doc(hidden)]
pub fn hotkey_overlay_request(id: &str, pressed: bool) -> Option<ModeRequest> {
    (pressed && id == HOTKEY_ARRANGE).then_some(ModeRequest::Toggle)
}

/// Where the overlay window is in its life. `instance` numbers each window,
/// so a stale call from an earlier one never counts for a new one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Closed,
    /// Being built. `ready_early`: the page said ready before `Built`.
    /// `cancel`: closed while being built.
    Creating {
        instance: u32,
        ready_early: bool,
        cancel: bool,
    },
    /// Built, hidden, click-through set, placed; waiting for the ready
    /// handshake, with the watchdog armed.
    Starting {
        instance: u32,
    },
    /// Shown; waiting for the painted handshake.
    Shown {
        instance: u32,
    },
    /// Painted: Arrange is allowed.
    Painted {
        instance: u32,
    },
    Closing {
        instance: u32,
    },
}

/// [`Phase`] as the wire names it. A window being built reads as starting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PhaseName {
    Closed,
    Starting,
    Shown,
    Painted,
    Closing,
}

/// How far a visit to a card has got (plan 18, § The hop). Each stage has
/// its own time limit, after which he is sent home.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    /// Allowed: the page dissolves him, then says he has vanished.
    Granted,
    /// Vanished: cloaked, and moved to the card on a worker. Once moved,
    /// the page draws two empty frames there and says he is shown.
    Leaving,
    /// Uncloaked at the card: the page lays the note, dissolves him and
    /// asks to go home.
    AtCard,
    /// Vanished again: cloaked and moved home. Once moved, the page draws
    /// two empty frames and says he is shown, and the visit is over.
    Returning,
}

/// Which way the card is from him, on screen, so he turns to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Left,
    Right,
}

impl Stage {
    /// How long the stage may last: 2 s to vanish, 2 s to show at the card,
    /// 8 s there (3 s for the note's `at`, about 3 s to lay it, and room),
    /// and 2 s to show at home.
    pub fn limit(self) -> Duration {
        Duration::from_secs(match self {
            Self::Granted | Self::Leaving | Self::Returning => 2,
            Self::AtCard => 8,
        })
    }
}

/// A visit to a card: where he goes, where he comes back to, and how far
/// it has got. Only while painted, Locked and not parked: whatever ends
/// one of those ends the visit.
///
/// The shell steps the visit's own inputs on the main thread, so their
/// effects run there in order. The window's inputs from other threads post
/// theirs in step order, and whatever runs on the main thread in between
/// can come before a posted list: the tray, the hotkeys, and the visit's
/// own steps queued earlier. Hence what `Leave` and `Return` promise; and
/// every visit input names its visit, so a late one does nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    /// Numbers each visit, so a late answer for one never counts for the
    /// next.
    pub gen: u32,
    /// The card (a widget's name).
    pub card: &'static str,
    /// His window's corner at the card; its size doesn't change.
    pub spot: (i32, i32),
    /// Which way the card is from him there.
    pub side: Side,
    /// Where he stood: his home while the visit lasts (the saver, a park,
    /// reopening, the circle). The visit never changes it.
    pub back: OverlayRect,
    pub stage: Stage,
    /// This leg's move is done (Leaving and Returning).
    pub moved: bool,
}

impl Visit {
    /// His window at the card.
    pub fn at(&self) -> OverlayRect {
        OverlayRect {
            x: self.spot.0,
            y: self.spot.1,
            ..self.back
        }
    }
}

/// Everything that can happen to the overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// `open_overlay`, fitted to its monitor or not.
    Open {
        fit: bool,
    },
    /// The window was built, placed and made click-through.
    Built {
        instance: u32,
    },
    BuildFailed {
        instance: u32,
    },
    /// The page's `overlay_handshake` stages.
    Ready {
        instance: u32,
    },
    Painted {
        instance: u32,
    },
    NoGraphics {
        instance: u32,
    },
    /// The process that drew his page has gone (lost_page.rs).
    PageLost,
    /// The watchdog's time ran out.
    Watchdog {
        instance: u32,
    },
    /// `close_overlay`.
    #[allow(dead_code)]
    // lifted whole; Spike 0 parks and never closes (PR 2's control window may)
    Close,
    /// The window is closing (Alt+F4, or [`Effect::CloseWindow`]).
    CloseRequested,
    /// The window is gone.
    Destroyed,
    Mode(ModeRequest),
    /// The page's beat while arranging (`overlay_alive`).
    Alive {
        instance: u32,
        gen: u32,
    },
    /// The lease's tick.
    LeaseTick {
        instance: u32,
        gen: u32,
    },
    /// Hide Fritz (park his window off screen) or bring him back. Accepted
    /// in every phase: the choice outlives the window.
    Park {
        on: bool,
    },
    /// `place_overlay` placed the window.
    #[allow(dead_code)] // lifted whole; Spike 0 places only at build (Arrange moves him)
    Placed {
        fit: bool,
    },
    /// `avatar_visit`, once the shell has found the card, the spot beside
    /// it and nothing over it: may he go there?
    Visit {
        instance: u32,
        card: &'static str,
        spot: (i32, i32),
        side: Side,
        back: OverlayRect,
    },
    /// `avatar_presence`: the page has vanished him, or shown him again
    /// after its empty frames.
    Presence {
        instance: u32,
        gen: u32,
        shown: bool,
    },
    /// `avatar_visit_home`: he has vanished at the card, or a new turn
    /// began.
    VisitHome {
        instance: u32,
        gen: u32,
    },
    /// A leg's move is done; `ok` when the window was read back where it
    /// was put.
    Moved {
        gen: u32,
        home: bool,
        ok: bool,
    },
    /// A stage's time ran out.
    VisitTimeout {
        gen: u32,
        stage: Stage,
    },
    /// The shell doubts the visit (his scale changed, say).
    VisitAbort {
        gen: u32,
    },
}

/// What the shell does after a step, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// Build the window (`open` does this itself).
    Build {
        instance: u32,
    },
    /// Apply [`OverlayCore::window`] to the live window.
    ApplyWindow,
    /// Apply the window state, then show the window, back to back.
    Show,
    /// Take the foreground, remembering who had it.
    Focus,
    /// Hand the foreground back to the window that had it before Arrange.
    ReturnFocus,
    ArmWatchdog {
        instance: u32,
    },
    ArmLease {
        instance: u32,
        gen: u32,
    },
    /// Close the window (it then sends [`Input::CloseRequested`]).
    CloseWindow,
    DestroyWindow,
    /// Open him again: his window didn't start, and this is the one time he
    /// tries by himself. At a slow logon the first can take too long.
    Reopen,
    /// Send [`OverlayStatus`] on [`OVERLAY_STATUS_EVENT`].
    Emit,
    /// Rebuild the tray menu (the Lock item comes and goes with Arrange).
    RefreshTray,
    /// Move the live window off screen (x = −10000) or back where it was.
    /// Never `hide()`/`show()`: a parked window is never shown or activated
    /// again.
    Park {
        on: bool,
    },
    /// Cloak his window (`DWMWA_CLOAK`): still composed, and still visible
    /// to Windows, so its z-order and focus are untouched, but never shown.
    Cloak,
    Uncloak,
    /// A worker waits on `DwmFlush`, so the cloak is on screen first; then,
    /// on the main thread, if the visit is still leaving and unmoved, the
    /// window moves to `to` (its size unchanged), is read back, and `Moved`
    /// is said. A trip home stepped in between leaves it nothing to do.
    Leave {
        gen: u32,
        to: OverlayRect,
    },
    /// On the main thread, at once, before the effects after it: home
    /// becomes `to` (what the saver, a park and reopening read), and the
    /// window moves there, sized too if his scale changed, unless it is
    /// parked by then (the tray's Hide, ahead of this list). A visit still
    /// returning hears `Moved`.
    Return {
        gen: u32,
        to: OverlayRect,
    },
    /// `VisitTimeout` once the stage's limit has passed.
    ArmVisit {
        gen: u32,
        stage: Stage,
    },
}

/// Why a step was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    NotOpen,
    Starting,
    Closing,
    BadMode,
    /// Arrange while Fritz is parked.
    Parked,
    /// A visit while one is on.
    Visiting,
    /// A visit while he is being arranged.
    Arranging,
}

impl Refusal {
    /// The refusal in the user's words.
    pub fn message(self) -> &'static str {
        match self {
            Self::NotOpen => NOT_OPEN,
            Self::Starting => STARTING,
            Self::Closing => CLOSING,
            Self::BadMode => BAD_MODE,
            Self::Parked => PARKED,
            Self::Visiting => VISITING,
            Self::Arranging => ARRANGING,
        }
    }
}

/// The machine. The shell holds one behind a mutex and only ever changes it
/// through [`OverlayCore::step`].
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // independent facts the machine holds
pub struct OverlayCore {
    pub phase: Phase,
    pub mode: Mode,
    /// The latest window's number: the live one's, or the last one's; 0
    /// before any.
    pub last_instance: u32,
    /// Bumped on every entry to Arrange; the page's beats carry it.
    pub arrange_gen: u32,
    /// This Arrange has had its first beat, so click-through is off.
    pub arranged: bool,
    /// Lease ticks since the last beat.
    pub missed: u8,
    /// The window was placed fitted to its monitor.
    pub fit: bool,
    /// Fritz is hidden: a live window sits off screen. The user's choice,
    /// so it outlives the window, and the next one opens parked.
    pub parked: bool,
    /// Why his window was closed on him, until the next opens; or why the
    /// lease ended Arrange, while that window lasts.
    pub error: Option<&'static str>,
    /// He has opened himself again after a window that didn't start, and
    /// none has started since.
    pub again: bool,
    /// The visit to a card under way, if any.
    pub visit: Option<Visit>,
    /// The latest visit's number; 0 before any.
    pub visit_gen: u32,
}

impl Default for OverlayCore {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayCore {
    /// Closed, Locked and not parked.
    pub fn new() -> Self {
        Self {
            phase: Phase::Closed,
            mode: Mode::Locked,
            last_instance: 0,
            arrange_gen: 0,
            arranged: false,
            missed: 0,
            fit: false,
            parked: false,
            error: None,
            again: false,
            visit: None,
            visit_gen: 0,
        }
    }

    /// Apply `input`: the effects to run, in order, or why it was refused.
    /// Anything for another window, another Arrange or another visit
    /// changes nothing.
    pub fn step(&mut self, input: Input) -> Result<Vec<Effect>, Refusal> {
        match input {
            Input::Visit {
                instance,
                card,
                spot,
                side,
                back,
            } => self.ask(instance, card, spot, side, back),
            Input::Presence {
                instance,
                gen,
                shown,
            } => Ok(self.presence(instance, gen, shown)),
            Input::VisitHome { instance, gen } => Ok(self.go_home(instance, gen)),
            Input::Moved { gen, home, ok } => Ok(self.moved(gen, home, ok)),
            Input::VisitTimeout { gen, stage } => Ok(self.timed_out(gen, stage)),
            Input::VisitAbort { gen } => Ok(self.aborted(gen)),
            _ => {
                let visit = self.visit;
                let effects = self.step_window(input)?;
                match visit {
                    Some(v) if !self.may_visit() => {
                        self.visit = None;
                        Ok(self.ended(v, effects))
                    }
                    _ => Ok(effects),
                }
            }
        }
    }

    /// [`OverlayCore::step`] for the window's own inputs.
    #[allow(clippy::too_many_lines)] // §7.1 in one match, an arm per cell
    fn step_window(&mut self, input: Input) -> Result<Vec<Effect>, Refusal> {
        use Effect::{
            ApplyWindow, ArmWatchdog, Build, CloseWindow, DestroyWindow, Emit, RefreshTray, Show,
        };
        let effects = match (input, self.phase) {
            (Input::Open { fit }, Phase::Closed) => {
                // Wrapping, so no input can panic under the shell's lock.
                let n = self.last_instance.wrapping_add(1);
                self.last_instance = n;
                self.phase = Phase::Creating {
                    instance: n,
                    ready_early: false,
                    cancel: false,
                };
                self.fit = fit;
                self.error = None;
                vec![Build { instance: n }, Emit]
            }
            // The shell waits for Closed and tries once more.
            (Input::Open { .. }, Phase::Closing { .. }) => return Err(Refusal::Closing),
            (
                Input::Built { instance: j },
                Phase::Creating {
                    instance,
                    ready_early,
                    cancel,
                },
            ) if j == instance => {
                if cancel {
                    self.phase = Phase::Closing { instance };
                    vec![CloseWindow, Emit]
                } else if ready_early {
                    // Click-through went on in `ApplyWindow`, before the show.
                    self.phase = Phase::Shown { instance };
                    let mut effects = self.first_apply();
                    effects.extend([ArmWatchdog { instance }, Show, Emit]);
                    effects
                } else {
                    self.phase = Phase::Starting { instance };
                    let mut effects = self.first_apply();
                    effects.extend([ArmWatchdog { instance }, Emit]);
                    effects
                }
            }
            (Input::BuildFailed { instance: j }, Phase::Creating { instance, .. })
                if j == instance =>
            {
                self.error.get_or_insert(NO_START);
                self.closed();
                vec![Emit]
            }
            (
                Input::Ready { instance: j },
                Phase::Creating {
                    instance, cancel, ..
                },
            ) if j == instance => {
                // Shown as soon as it is built.
                self.again = false;
                self.phase = Phase::Creating {
                    instance,
                    ready_early: true,
                    cancel,
                };
                Vec::new()
            }
            (Input::Ready { instance: j }, Phase::Starting { instance }) if j == instance => {
                self.again = false;
                self.phase = Phase::Shown { instance };
                vec![Show, Emit]
            }
            (Input::Ready { instance: j }, Phase::Shown { instance }) if j == instance => {
                vec![ApplyWindow, Emit]
            }
            (Input::Ready { instance: j }, Phase::Painted { instance }) if j == instance => {
                // The page reloaded: it paints again before it may arrange,
                // and has done with not answering.
                self.phase = Phase::Shown { instance };
                self.error = None;
                if self.mode == Mode::Arrange {
                    self.lock_edge()
                } else {
                    vec![ApplyWindow, Emit]
                }
            }
            (Input::Painted { instance: j }, Phase::Shown { instance }) if j == instance => {
                self.phase = Phase::Painted { instance };
                vec![Emit]
            }
            (Input::Watchdog { instance: j }, Phase::Starting { instance }) if j == instance => {
                self.phase = Phase::Closing { instance };
                self.error = Some(NO_START);
                vec![DestroyWindow, Emit]
            }
            (
                Input::NoGraphics { instance: j },
                Phase::Creating {
                    instance,
                    ready_early,
                    ..
                },
            ) if j == instance => {
                // Closed once it is built.
                self.phase = Phase::Creating {
                    instance,
                    ready_early,
                    cancel: true,
                };
                self.error = Some(NO_GRAPHICS);
                vec![Emit]
            }
            (
                Input::NoGraphics { instance: j },
                Phase::Starting { instance }
                | Phase::Shown { instance }
                | Phase::Painted { instance },
            ) if j == instance => {
                let mut effects = vec![DestroyWindow, Emit];
                effects.extend(self.closing(instance));
                self.error = Some(NO_GRAPHICS);
                effects
            }
            (
                Input::Close | Input::PageLost,
                Phase::Creating {
                    instance,
                    ready_early,
                    ..
                },
            ) => {
                // Closed once it is built.
                self.phase = Phase::Creating {
                    instance,
                    ready_early,
                    cancel: true,
                };
                Vec::new()
            }
            (
                Input::Close,
                Phase::Starting { instance }
                | Phase::Shown { instance }
                | Phase::Painted { instance },
            ) => {
                let mut effects = vec![CloseWindow, Emit];
                effects.extend(self.closing(instance));
                effects
            }
            // At once, and not asked: no page is there to answer.
            (
                Input::PageLost,
                Phase::Starting { instance }
                | Phase::Shown { instance }
                | Phase::Painted { instance },
            ) => {
                let mut effects = vec![DestroyWindow, Emit];
                effects.extend(self.closing(instance));
                effects
            }
            (
                Input::CloseRequested,
                Phase::Starting { instance }
                | Phase::Shown { instance }
                | Phase::Painted { instance },
            ) => {
                let mut effects = vec![Emit];
                effects.extend(self.closing(instance));
                effects
            }
            (Input::Destroyed, _) if self.has_window() => {
                self.closed();
                let mut effects = vec![Emit, RefreshTray];
                if self.error == Some(NO_START) && !self.again {
                    self.again = true;
                    effects.push(Effect::Reopen);
                }
                effects
            }
            (Input::Mode(req), _) => return self.set_mode(req),
            (Input::Alive { instance, gen }, _) if self.in_lease(instance, gen) => {
                self.missed = 0;
                if self.arranged {
                    Vec::new()
                } else {
                    // The first beat: now the window takes clicks.
                    self.arranged = true;
                    vec![ApplyWindow]
                }
            }
            (Input::LeaseTick { instance, gen }, _) if self.in_lease(instance, gen) => {
                self.missed = self.missed.saturating_add(1);
                if self.missed < LEASE_MISSES {
                    Vec::new()
                } else {
                    self.error = Some(if self.arranged {
                        LEASE_LOST
                    } else {
                        LEASE_NEVER
                    });
                    self.lock_edge()
                }
            }
            (Input::Park { on }, _) => {
                let changed = self.parked != on;
                self.parked = on;
                // Hidden and shown since, he is well. Why there is no
                // window at all stays.
                if changed && self.live() {
                    self.error = None;
                }
                match (changed, self.live()) {
                    (false, _) => Vec::new(),
                    // Arrange never outlives parking: locked first, so the
                    // window goes off screen click-through, keyboard handed
                    // back.
                    (true, true) if self.mode == Mode::Arrange => {
                        let mut effects = self.lock_edge();
                        effects.push(Effect::Park { on });
                        effects
                    }
                    (true, true) => vec![Effect::Park { on }, Emit],
                    // A window being built is parked by `Built`, a closing
                    // one doesn't matter: only the windows are told.
                    (true, false) => vec![Emit],
                }
            }
            (Input::Placed { fit }, _) if self.live() => {
                self.fit = fit;
                vec![ApplyWindow, Emit]
            }
            (Input::Placed { .. }, Phase::Creating { .. }) => return Err(Refusal::Starting),
            (Input::Placed { .. }, _) => return Err(Refusal::NotOpen),
            // The table's "—": nothing changes, nothing to do.
            _ => Vec::new(),
        };
        Ok(effects)
    }

    /// `Mode(req)`. Arrange only once the page has painted, and never while
    /// parked; Locked never fails.
    fn set_mode(&mut self, req: ModeRequest) -> Result<Vec<Effect>, Refusal> {
        let arranging = self.mode == Mode::Arrange;
        let arrange = match req {
            ModeRequest::Locked => false,
            ModeRequest::Arrange => true,
            ModeRequest::Toggle => !arranging,
        };
        match (arrange, self.phase) {
            (false, Phase::Painted { .. }) if arranging => Ok(self.lock_edge()),
            (false, _) => Ok(Vec::new()),
            // Before the phase: showing him is the first thing to do, in
            // any phase.
            (true, _) if self.parked => Err(Refusal::Parked),
            (true, Phase::Painted { .. }) if arranging => Ok(Vec::new()),
            (true, Phase::Painted { instance }) => {
                self.mode = Mode::Arrange;
                self.arrange_gen = self.arrange_gen.wrapping_add(1);
                self.arranged = false;
                self.missed = 0;
                self.error = None;
                // Click-through stays on until the page's first beat.
                Ok(vec![
                    Effect::Focus,
                    Effect::Emit,
                    Effect::RefreshTray,
                    Effect::ArmLease {
                        instance,
                        gen: self.arrange_gen,
                    },
                ])
            }
            (true, Phase::Closed | Phase::Closing { .. }) => Err(Refusal::NotOpen),
            (true, _) => Err(Refusal::Starting),
        }
    }

    /// Arrange → Locked: click-through back on, and the keyboard handed
    /// back.
    fn lock_edge(&mut self) -> Vec<Effect> {
        self.mode = Mode::Locked;
        self.arranged = false;
        self.missed = 0;
        vec![
            Effect::ApplyWindow,
            Effect::ReturnFocus,
            Effect::Emit,
            Effect::RefreshTray,
        ]
    }

    /// Into Closing, Locked. A closing window gets no window state
    /// (`reconcile_plan` is `None`) and the keyboard isn't handed back, so
    /// leaving Arrange here only takes the tray item away. What the lease
    /// had to say goes with the window it was said of.
    fn closing(&mut self, instance: u32) -> Option<Effect> {
        let was_arranging = self.mode == Mode::Arrange;
        self.phase = Phase::Closing { instance };
        self.mode = Mode::Locked;
        self.arranged = false;
        self.missed = 0;
        self.error = None;
        was_arranging.then_some(Effect::RefreshTray)
    }

    /// Back to Closed: Locked, not fitted. Parking is the user's choice, so
    /// it stays; so does why the window was closed on him, for Settings.
    fn closed(&mut self) {
        if !matches!(self.phase, Phase::Closing { .. } | Phase::Creating { .. }) {
            self.error = None;
        }
        self.phase = Phase::Closed;
        self.mode = Mode::Locked;
        self.arranged = false;
        self.missed = 0;
        self.fit = false;
    }

    /// A new window's first apply, then off screen if Fritz is parked, so
    /// a parked window is never shown on screen.
    fn first_apply(&self) -> Vec<Effect> {
        let mut effects = vec![Effect::ApplyWindow];
        if self.parked {
            effects.push(Effect::Park { on: true });
        }
        effects
    }

    /// A visit may be on: painted, Locked and not parked.
    fn may_visit(&self) -> bool {
        matches!(self.phase, Phase::Painted { .. }) && self.mode == Mode::Locked && !self.parked
    }

    /// Visit `gen`, if it is on and this window's.
    fn visit_of(&self, instance: u32, gen: u32) -> Option<Visit> {
        self.visit
            .filter(|v| v.gen == gen && self.phase == Phase::Painted { instance })
    }

    /// Whether the window's page `instance` may ask for a visit now: it is
    /// the painted window's, Locked and not parked, with no visit on. The
    /// shell asks before it looks for the card, so a refusal here is the
    /// one the page hears; `Visit` asks again.
    pub fn may_ask(&self, instance: u32) -> Result<(), Refusal> {
        if self.parked {
            return Err(Refusal::Parked);
        }
        match self.phase {
            Phase::Painted { instance: i } if i == instance => {}
            // A page from a window since closed.
            Phase::Painted { .. } => return Err(Refusal::NotOpen),
            Phase::Closed => return Err(Refusal::NotOpen),
            Phase::Closing { .. } => return Err(Refusal::Closing),
            Phase::Creating { .. } | Phase::Starting { .. } | Phase::Shown { .. } => {
                return Err(Refusal::Starting)
            }
        }
        if self.mode == Mode::Arrange {
            return Err(Refusal::Arranging);
        }
        if self.visit.is_some() {
            return Err(Refusal::Visiting);
        }
        Ok(())
    }

    /// `Visit`, if `may_ask`.
    fn ask(
        &mut self,
        instance: u32,
        card: &'static str,
        spot: (i32, i32),
        side: Side,
        back: OverlayRect,
    ) -> Result<Vec<Effect>, Refusal> {
        self.may_ask(instance)?;
        let gen = self.visit_gen.wrapping_add(1);
        self.visit_gen = gen;
        let v = Visit {
            gen,
            card,
            spot,
            side,
            back,
            stage: Stage::Granted,
            moved: false,
        };
        Ok(vec![self.enter(v, Stage::Granted), Effect::Emit])
    }

    /// Into `stage`, its move not yet made; its timer.
    fn enter(&mut self, mut v: Visit, stage: Stage) -> Effect {
        v.stage = stage;
        v.moved = false;
        self.visit = Some(v);
        Effect::ArmVisit { gen: v.gen, stage }
    }

    /// `Presence`: vanished once granted, he leaves; shown once moved, he
    /// is at the card or, coming back, home.
    fn presence(&mut self, instance: u32, gen: u32, shown: bool) -> Vec<Effect> {
        let Some(v) = self.visit_of(instance, gen) else {
            return Vec::new();
        };
        match (v.stage, shown, v.moved) {
            (Stage::Granted, false, _) => {
                let timer = self.enter(v, Stage::Leaving);
                vec![Effect::Cloak, Effect::Leave { gen, to: v.at() }, timer, Effect::Emit]
            }
            (Stage::Leaving, true, true) => {
                let timer = self.enter(v, Stage::AtCard);
                vec![Effect::Uncloak, timer, Effect::Emit]
            }
            (Stage::Returning, true, true) => {
                self.visit = None;
                vec![Effect::Uncloak, Effect::Emit]
            }
            _ => Vec::new(),
        }
    }

    /// `VisitHome`: before he has gone, the visit just ends; once gone, he
    /// comes back the way he went.
    fn go_home(&mut self, instance: u32, gen: u32) -> Vec<Effect> {
        let Some(v) = self.visit_of(instance, gen) else {
            return Vec::new();
        };
        match v.stage {
            Stage::Granted => {
                self.visit = None;
                vec![Effect::Emit]
            }
            Stage::Leaving | Stage::AtCard => self.turn_home(v),
            Stage::Returning => Vec::new(),
        }
    }

    /// Back the way he went: cloaked, moved home, then shown by the page.
    fn turn_home(&mut self, v: Visit) -> Vec<Effect> {
        let timer = self.enter(v, Stage::Returning);
        vec![
            Effect::Cloak,
            Effect::Return {
                gen: v.gen,
                to: v.back,
            },
            timer,
            Effect::Emit,
        ]
    }

    /// `Moved`: at the card, the page may show him there; not where he was
    /// put, he comes back; home, or as near as the window went, the page
    /// shows him.
    fn moved(&mut self, gen: u32, home: bool, ok: bool) -> Vec<Effect> {
        let Some(mut v) = self.visit.filter(|v| v.gen == gen && !v.moved) else {
            return Vec::new();
        };
        match (v.stage, home) {
            (Stage::Leaving, false) if !ok => self.turn_home(v),
            (Stage::Leaving, false) | (Stage::Returning, true) => {
                v.moved = true;
                self.visit = Some(v);
                vec![Effect::Emit]
            }
            _ => Vec::new(),
        }
    }

    /// `VisitTimeout`, if the stage it was armed for is still on.
    fn timed_out(&mut self, gen: u32, stage: Stage) -> Vec<Effect> {
        match self.visit {
            Some(v) if v.gen == gen && v.stage == stage => self.home_now(v),
            _ => Vec::new(),
        }
    }

    /// `VisitAbort`.
    fn aborted(&mut self, gen: u32) -> Vec<Effect> {
        match self.visit {
            Some(v) if v.gen == gen => self.home_now(v),
            _ => Vec::new(),
        }
    }

    /// At any doubt: home at once, uncloaked, and the page told, which
    /// shows him whole. Before he has gone there is nothing to undo.
    fn home_now(&mut self, v: Visit) -> Vec<Effect> {
        self.visit = None;
        if v.stage == Stage::Granted {
            return vec![Effect::Emit];
        }
        vec![
            Effect::Cloak,
            Effect::Return {
                gen: v.gen,
                to: v.back,
            },
            Effect::Uncloak,
            Effect::Emit,
        ]
    }

    /// The window's own input, with `effects`, ended visit `v`. Before he
    /// has gone there is nothing to undo. Otherwise he goes home first,
    /// cloaked, so the shell keeps `back` as his home even when the window
    /// is closing (the cloak then goes with the window). A park comes after
    /// the move home and before the uncloak, so he never flashes at home.
    fn ended(&self, v: Visit, mut effects: Vec<Effect>) -> Vec<Effect> {
        if v.stage == Stage::Granted {
            return effects;
        }
        let park = effects
            .iter()
            .position(|e| matches!(e, Effect::Park { on: true }));
        let (home_at, uncloak_at) = park.map_or((0, 0), |i| (i, i + 1));
        if self.live() {
            effects.insert(uncloak_at, Effect::Uncloak);
        }
        let home = [
            Effect::Cloak,
            Effect::Return {
                gen: v.gen,
                to: v.back,
            },
        ];
        effects.splice(home_at..home_at, home);
        effects
    }

    /// The current window's instance: being built, live or closing.
    #[allow(dead_code)] // lifted whole; the tests' invariants read it
    pub fn instance(&self) -> Option<u32> {
        match self.phase {
            Phase::Closed => None,
            Phase::Creating { instance, .. }
            | Phase::Starting { instance }
            | Phase::Shown { instance }
            | Phase::Painted { instance }
            | Phase::Closing { instance } => Some(instance),
        }
    }

    /// A window exists: Starting, Shown, Painted or Closing.
    pub fn has_window(&self) -> bool {
        matches!(
            self.phase,
            Phase::Starting { .. }
                | Phase::Shown { .. }
                | Phase::Painted { .. }
                | Phase::Closing { .. }
        )
    }

    /// The window is given its window state (`reconcile_plan`) and `Placed`
    /// is accepted: Starting, Shown or Painted. A closing window still has
    /// its `NonRudeHWND` mark taken off and is closed or destroyed.
    pub fn live(&self) -> bool {
        matches!(
            self.phase,
            Phase::Starting { .. } | Phase::Shown { .. } | Phase::Painted { .. }
        )
    }

    /// Locked, or arranging before the page's first beat.
    pub fn effectively_locked(&self) -> bool {
        !(self.mode == Mode::Arrange && self.arranged)
    }

    /// A beat or tick for `instance` and `gen` belongs to this Arrange.
    pub fn in_lease(&self, instance: u32, gen: u32) -> bool {
        self.phase == Phase::Painted { instance }
            && self.mode == Mode::Arrange
            && self.arrange_gen == gen
    }

    /// The state the live window should be in.
    pub fn window(&self) -> WindowState {
        WindowState {
            ignore_cursor: self.effectively_locked(),
            resizable: !self.fit,
        }
    }

    /// The setters that bring the window to [`OverlayCore::window`], in
    /// order; `None` unless the window is live.
    pub fn reconcile_plan(&self, rung: u8) -> Option<Vec<Setter>> {
        self.live().then(|| setter_plan(self.window(), rung))
    }

    /// What the windows are told.
    pub fn status(&self) -> OverlayStatus {
        let phase = match self.phase {
            Phase::Closed => PhaseName::Closed,
            Phase::Creating { .. } | Phase::Starting { .. } => PhaseName::Starting,
            Phase::Shown { .. } => PhaseName::Shown,
            Phase::Painted { .. } => PhaseName::Painted,
            Phase::Closing { .. } => PhaseName::Closing,
        };
        OverlayStatus {
            open: phase != PhaseName::Closed,
            phase,
            instance: self.last_instance,
            mode: self.mode,
            arrange_gen: self.arrange_gen,
            can_arrange: phase == PhaseName::Painted && !self.parked,
            fit: self.fit,
            parked: self.parked,
            error: self.error.map(str::to_owned),
            visit: self.visit.map(|v| VisitStatus {
                gen: v.gen,
                card: v.card,
                side: v.side,
                stage: v.stage,
                moved: v.moved,
            }),
        }
    }
}

/// The live window's click-through and resizability. It is shown once and
/// never hidden (parking moves it off screen, [`Effect::Park`]), so
/// visibility isn't part of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowState {
    pub ignore_cursor: bool,
    pub resizable: bool,
}

/// One window call the shell makes to apply a [`WindowState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setter {
    IgnoreCursor(bool),
    /// Rung 1 only: make the layered window opaque.
    LayerOpaque,
    Resizable(bool),
}

/// The setters for `w`, in the order they must run.
#[doc(hidden)]
pub fn setter_plan(w: WindowState, rung: u8) -> Vec<Setter> {
    if w.ignore_cursor {
        // Locked: click-through first, then rung 1's layered attributes.
        let mut plan = vec![Setter::IgnoreCursor(true)];
        if rung == 1 {
            plan.push(Setter::LayerOpaque);
        }
        plan.push(Setter::Resizable(w.resizable));
        plan
    } else {
        vec![Setter::IgnoreCursor(false), Setter::Resizable(w.resizable)]
    }
}

/// Whether Lock hands the foreground back to `saved` (window handles as
/// integers; 0 is none).
#[doc(hidden)]
pub fn should_return_focus(fg: isize, ours: isize, saved: isize, saved_ok: bool) -> bool {
    // Only while the overlay still has the keyboard: a Lock from Settings or
    // the tray leaves it where it is.
    ours != 0 && fg == ours && saved != 0 && saved != ours && saved_ok
}

/// What every overlay command returns and `overlay:status` carries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
#[allow(clippy::struct_excessive_bools)] // flat status flags for one wire event
pub struct OverlayStatus {
    /// A window exists (any phase but closed).
    pub open: bool,
    pub phase: PhaseName,
    /// The current or last window's number; 0 before any.
    pub instance: u32,
    pub mode: Mode,
    /// Bumped on every entry to Arrange; the page echoes it in its beats.
    pub arrange_gen: u32,
    /// Arrange would be accepted now: painted, and not parked.
    pub can_arrange: bool,
    /// The window was placed fitted to its monitor.
    pub fit: bool,
    /// Fritz is hidden (parked off screen), whether or not a window is open.
    pub parked: bool,
    /// Why his window was closed on him, or why the lease ended Arrange.
    pub error: Option<String>,
    /// The visit to a card under way, for the page to play its part.
    pub visit: Option<VisitStatus>,
}

/// A visit as the page is told it: its number, the card and which way it
/// is from him, how far it has got, and whether this leg's move is done (the page then draws its empty
/// frames and says he is shown).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VisitStatus {
    pub gen: u32,
    pub card: &'static str,
    pub side: Side,
    pub stage: Stage,
    pub moved: bool,
}

/// A window rectangle in physical pixels, as main computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct OverlayRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl OverlayRect {
    /// The rectangle, if each side is 1..=32768 px.
    pub fn sane(self) -> Option<Self> {
        let side = 1..=32_768;
        (side.contains(&self.width) && side.contains(&self.height)).then_some(self)
    }
}

/// Whether the window read back at `pos` and `size` is where it was put.
#[doc(hidden)]
pub fn placement_settled(want: OverlayRect, pos: (i32, i32), size: (u32, u32)) -> bool {
    // Exactly, as the JS placement did: WM_DPICHANGED may have rescaled it.
    pos == (want.x, want.y) && size == (want.width, want.height)
}

#[cfg(test)]
mod tests {
    use super::{
        hotkey_overlay_request, placement_settled, setter_plan, should_return_focus, Effect,
        HandshakeStage, Input, Mode, ModeRequest, OverlayCore, OverlayRect, Phase, PhaseName,
        Refusal, Setter, WindowState, HOTKEY_ARRANGE, LEASE_LOST, LEASE_MISSES, LEASE_NEVER,
        NO_GRAPHICS, NO_READY_GLOBAL, NO_START, OVERLAY_LABEL, OVERLAY_STATUS_EVENT, OVERLAY_TITLE, PARKED,
        PRETEND_NO_READY_ENV, RENDER_GLOBAL, TRAY_LOCK_ID, TRAY_LOCK_LABEL,
    };
    use super::{Side, Stage, Visit, ARRANGING, VISITING};
    use std::time::Duration;
    use serde_json::Value;
    use std::collections::{BTreeSet, HashSet};
    // `Park` here is the effect; the input is always written `Input::Park`.
    use Effect::{
        ApplyWindow, ArmLease, ArmWatchdog, Build, CloseWindow, DestroyWindow, Emit, Focus, Park,
        RefreshTray, Reopen, ReturnFocus, Show,
    };
    use Effect::{ArmVisit, Cloak, Leave, Return, Uncloak};

    /// The window every test opens first.
    const I: u32 = 1;

    /// Where the visits go from, and to: his window at home, and its corner
    /// beside the desk card.
    const BACK: OverlayRect = OverlayRect {
        x: 100,
        y: 200,
        width: 400,
        height: 600,
    };
    const SPOT: (i32, i32) = (2400, 90);
    const AT: OverlayRect = OverlayRect {
        x: 2400,
        y: 90,
        width: 400,
        height: 600,
    };
    const ASK: Input = Input::Visit {
        instance: I,
        card: "desk",
        spot: SPOT,
        side: Side::Right,
        back: BACK,
    };

    /// Visit `gen` to the desk card, at `stage`.
    fn visit(gen: u32, stage: Stage, moved: bool) -> Visit {
        Visit {
            gen,
            card: "desk",
            spot: SPOT,
            side: Side::Right,
            back: BACK,
            stage,
            moved,
        }
    }

    /// What every Arrange → Locked edge does.
    const LOCK_EDGE: [Effect; 4] = [ApplyWindow, ReturnFocus, Emit, RefreshTray];

    /// Parking while arranging: the lock edge, then off screen.
    const PARK_LOCKED: [Effect; 5] = [
        ApplyWindow,
        ReturnFocus,
        Emit,
        RefreshTray,
        Park { on: true },
    ];

    /// The wire contract both test suites read.
    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap()
    }

    fn sorted_keys(v: &Value) -> Vec<String> {
        let mut keys: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        keys
    }

    /// Step through `inputs`, failing on a refusal; every effect, in order.
    fn step_all(core: &mut OverlayCore, inputs: &[Input]) -> Vec<Effect> {
        let mut effects = Vec::new();
        for &input in inputs {
            match core.step(input) {
                Ok(e) => effects.extend(e),
                Err(r) => panic!("{input:?} refused: {r:?}"),
            }
        }
        effects
    }

    /// Window 1, shown and painted, Locked.
    fn painted() -> OverlayCore {
        let mut core = OverlayCore::new();
        step_all(
            &mut core,
            &[
                Input::Open { fit: false },
                Input::Built { instance: I },
                Input::Ready { instance: I },
                Input::Painted { instance: I },
            ],
        );
        core
    }

    /// [`painted`], then in Arrange (generation 1) before the page's first
    /// beat.
    fn arranging() -> OverlayCore {
        let mut core = painted();
        step_all(&mut core, &[Input::Mode(ModeRequest::Arrange)]);
        core
    }

    /// The whole core, to check nothing else changed (it has no
    /// `PartialEq`).
    fn facts(core: &OverlayCore) -> String {
        format!("{core:?}")
    }

    /// `src/avatar/wire.fixture.json` is what the avatar page's tests read
    /// too, so a change on either side fails the other side's tests.
    #[test]
    fn wire_fixture_matches_rust() {
        let f = fixture();
        assert_eq!(f["label"], OVERLAY_LABEL);
        assert_eq!(f["title"], OVERLAY_TITLE);
        assert_eq!(f["events"]["status"], OVERLAY_STATUS_EVENT);
        assert_eq!(f["hotkeys"]["arrange"], HOTKEY_ARRANGE);
        assert_eq!(f["debug"]["noReadyEnv"], PRETEND_NO_READY_ENV);
        assert_eq!(f["debug"]["noReadyGlobal"], NO_READY_GLOBAL);
        assert_eq!(f["debug"]["renderGlobal"], RENDER_GLOBAL);

        // The names `mode` and `phase` take on the wire, in order.
        let modes = [Mode::Locked, Mode::Arrange].map(|m| serde_json::to_value(m).unwrap());
        assert_eq!(Value::from(modes.to_vec()), f["modes"]);
        let phases = [
            PhaseName::Closed,
            PhaseName::Starting,
            PhaseName::Shown,
            PhaseName::Painted,
            PhaseName::Closing,
        ]
        .map(|p| serde_json::to_value(p).unwrap());
        assert_eq!(Value::from(phases.to_vec()), f["phases"]);

        let closed = serde_json::to_value(OverlayCore::new().status()).unwrap();
        assert_eq!(closed, f["statusSamples"]["closed"]);
        let keys: Vec<Value> = sorted_keys(&closed).into_iter().map(Value::from).collect();
        assert_eq!(Value::from(keys), f["statusKeys"]);

        // The other samples, from the machine driven there.
        let mut arranging = OverlayCore::new();
        step_all(
            &mut arranging,
            &[
                Input::Open { fit: false },
                Input::Built { instance: I },
                Input::Ready { instance: I },
                Input::Painted { instance: I },
                Input::Mode(ModeRequest::Arrange),
            ],
        );
        assert_eq!(
            serde_json::to_value(arranging.status()).unwrap(),
            f["statusSamples"]["arranging"]
        );
        let mut watchdog = OverlayCore::new();
        step_all(
            &mut watchdog,
            &[
                Input::Open { fit: false },
                Input::Built { instance: I },
                Input::Watchdog { instance: I },
            ],
        );
        assert_eq!(
            serde_json::to_value(watchdog.status()).unwrap(),
            f["statusSamples"]["watchdog"]
        );
        let mut parked = painted();
        step_all(&mut parked, &[Input::Park { on: true }]);
        assert_eq!(
            serde_json::to_value(parked.status()).unwrap(),
            f["statusSamples"]["parked"]
        );
        let mut visiting = painted();
        step_all(
            &mut visiting,
            &[
                ASK,
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: false,
                },
                Input::Moved {
                    gen: 1,
                    home: false,
                    ok: true,
                },
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: true,
                },
            ],
        );
        assert_eq!(
            serde_json::to_value(visiting.status()).unwrap(),
            f["statusSamples"]["visiting"]
        );
        let stages = [Stage::Granted, Stage::Leaving, Stage::AtCard, Stage::Returning]
            .map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(Value::from(stages.to_vec()), f["visitStages"]);
        let sides = [Side::Left, Side::Right].map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(Value::from(sides.to_vec()), f["visitSides"]);

        for s in f["modeRequests"].as_array().unwrap() {
            assert!(ModeRequest::parse(s.as_str().unwrap()).is_some(), "{s}");
        }
        for s in f["handshakeStages"].as_array().unwrap() {
            assert!(HandshakeStage::parse(s.as_str().unwrap()).is_some(), "{s}");
        }
        for junk in ["", "Locked", "lock", "ready ", "shown"] {
            assert_eq!(ModeRequest::parse(junk), None, "{junk}");
            assert_eq!(HandshakeStage::parse(junk), None, "{junk}");
        }

        // A window being built reads as starting.
        let mut creating = OverlayCore::new();
        creating.step(Input::Open { fit: false }).unwrap();
        let s = creating.status();
        assert_eq!((s.open, s.phase), (true, PhaseName::Starting));
    }

    /// The page, the capabilities, the tray and the hotkeys depend on these
    /// names: `getByLabel` and the capability use the label, the page
    /// listens on the status event.
    #[test]
    fn names_are_the_avatar_contract() {
        assert_eq!(OVERLAY_LABEL, "avatar");
        assert_eq!(OVERLAY_TITLE, "Mister Fritz");
        assert_eq!(OVERLAY_STATUS_EVENT, "avatar:status");
        assert_eq!(
            (TRAY_LOCK_ID, TRAY_LOCK_LABEL),
            ("avatar-lock", "Lock Fritz in place")
        );
        assert_eq!(HOTKEY_ARRANGE, "avatar:arrange");
        assert_eq!(
            (PRETEND_NO_READY_ENV, NO_READY_GLOBAL),
            ("FRITZ_PRETEND_AVATAR_NO_READY", "__FRITZ_AVATAR_NO_READY__")
        );
    }

    /// A §7.1 cell: the table's "—", a refusal, or these effects with the
    /// core changed by the function (and nothing else changed).
    #[derive(Clone, Copy)]
    enum Want {
        Same,
        No(Refusal),
        Go(&'static [Effect], fn(&mut OverlayCore)),
    }

    /// A §7.1 row: an input, and its cells that aren't "—", by column.
    type Row<'a> = (Input, &'a [(&'a [&'a str], Want)]);

    /// Back to Locked from Arrange.
    fn locked(c: &mut OverlayCore) {
        c.mode = Mode::Locked;
        c.arranged = false;
        c.missed = 0;
    }

    /// Into Arrange from the columns' generation 5.
    fn arrange_6(c: &mut OverlayCore) {
        c.mode = Mode::Arrange;
        c.arrange_gen = 6;
        c.arranged = false;
        c.missed = 0;
        c.error = None;
    }

    /// §7.1's columns: a core in each phase, holding the facts its rows
    /// need. Each window is instance 1, in arrange generation 5, fitted.
    /// The `parked` columns are the same cores with Fritz hidden; a parked
    /// core is never arranging.
    /// `canArrange` says exactly whether Arrange would be accepted, in every
    /// column that isn't already arranging, so a control that trusts it never
    /// offers an Arrange the machine refuses (or hides one it would take).
    #[test]
    fn can_arrange_is_what_arrange_would_do() {
        for (name, core) in columns() {
            if core.mode == Mode::Arrange {
                continue;
            }
            let accepted = core.clone().step(Input::Mode(ModeRequest::Arrange)).is_ok();
            assert_eq!(core.status().can_arrange, accepted, "{name}");
        }
    }

    fn columns() -> [(&'static str, OverlayCore); 15] {
        let at = |phase: Phase| {
            let mut core = OverlayCore::new();
            core.phase = phase;
            core.last_instance = 1;
            core.arrange_gen = 5;
            core.fit = phase != Phase::Closed;
            core
        };
        let creating = |ready_early, cancel| {
            at(Phase::Creating {
                instance: 1,
                ready_early,
                cancel,
            })
        };
        let mut painted = at(Phase::Painted { instance: 1 });
        // The lease locked it earlier, so the next Arrange clears an error.
        painted.error = Some(LEASE_NEVER);
        let mut arranging = at(Phase::Painted { instance: 1 });
        arranging.mode = Mode::Arrange;
        let mut arranged = arranging.clone();
        arranged.arranged = true;
        arranged.missed = LEASE_MISSES - 1;
        let mut closing = at(Phase::Closing { instance: 1 });
        closing.error = Some(NO_START);
        let parked = |core: &OverlayCore| {
            let mut core = core.clone();
            core.parked = true;
            core
        };
        let parked_painted = parked(&painted);
        let parked_closing = parked(&closing);
        [
            ("closed", at(Phase::Closed)),
            ("creating", creating(false, false)),
            ("early", creating(true, false)),
            ("cancelled", creating(false, true)),
            ("starting", at(Phase::Starting { instance: 1 })),
            ("shown", at(Phase::Shown { instance: 1 })),
            ("painted", painted),
            // Arrange before the first beat, and after it with the lease
            // one tick from running out.
            ("arranging", arranging),
            ("arranged", arranged),
            ("closing", closing),
            ("parked closed", parked(&at(Phase::Closed))),
            ("parked creating", parked(&creating(false, false))),
            ("parked early", parked(&creating(true, false))),
            ("parked painted", parked_painted),
            ("parked closing", parked_closing),
        ]
    }

    /// §7.1, every input against every phase. Each row lists its cells that
    /// aren't "—"; every other cell is checked to be "—". Instance 9 and
    /// generation 4 are stale.
    #[test]
    #[allow(clippy::too_many_lines)] // the table, one entry per cell
    fn machine_table_is_exhaustive() {
        use Want::{Go, No};
        const CREATING: &[&str] = &[
            "creating",
            "early",
            "cancelled",
            "parked creating",
            "parked early",
        ];
        const BEFORE_PAINT: &[&str] = &["creating", "early", "cancelled", "starting", "shown"];
        const NOT_LIVE: &[&str] = &["closed", "creating", "early", "cancelled", "closing"];
        const LIVE: &[&str] = &[
            "starting",
            "shown",
            "painted",
            "arranging",
            "arranged",
            "parked painted",
        ];
        const ARRANGE: &[&str] = &["arranging", "arranged"];
        const ALL_PARKED: &[&str] = &[
            "parked closed",
            "parked creating",
            "parked early",
            "parked painted",
            "parked closing",
        ];
        const PARKED_NOT_LIVE: &[&str] = &[
            "parked closed",
            "parked creating",
            "parked early",
            "parked closing",
        ];
        const ARRANGE_EFFECTS: &[Effect] = &[
            Focus,
            Emit,
            RefreshTray,
            ArmLease {
                instance: 1,
                gen: 6,
            },
        ];
        let rows: &[Row<'_>] = &[
            (
                Input::Open { fit: true },
                &[
                    (
                        // Parked stays parked: the new window opens parked.
                        &["closed", "parked closed"],
                        Go(&[Build { instance: 2 }, Emit], |c| {
                            c.phase = Phase::Creating {
                                instance: 2,
                                ready_early: false,
                                cancel: false,
                            };
                            c.last_instance = 2;
                            c.fit = true;
                        }),
                    ),
                    (&["closing", "parked closing"], No(Refusal::Closing)),
                ],
            ),
            (
                Input::Built { instance: 1 },
                &[
                    (
                        &["creating"],
                        Go(&[ApplyWindow, ArmWatchdog { instance: 1 }, Emit], |c| {
                            c.phase = Phase::Starting { instance: 1 };
                        }),
                    ),
                    (
                        &["early"],
                        Go(
                            &[ApplyWindow, ArmWatchdog { instance: 1 }, Show, Emit],
                            |c| c.phase = Phase::Shown { instance: 1 },
                        ),
                    ),
                    // Parked: off screen straight after the first apply.
                    (
                        &["parked creating"],
                        Go(
                            &[
                                ApplyWindow,
                                Park { on: true },
                                ArmWatchdog { instance: 1 },
                                Emit,
                            ],
                            |c| c.phase = Phase::Starting { instance: 1 },
                        ),
                    ),
                    (
                        &["parked early"],
                        Go(
                            &[
                                ApplyWindow,
                                Park { on: true },
                                ArmWatchdog { instance: 1 },
                                Show,
                                Emit,
                            ],
                            |c| c.phase = Phase::Shown { instance: 1 },
                        ),
                    ),
                    (
                        &["cancelled"],
                        Go(&[CloseWindow, Emit], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                        }),
                    ),
                ],
            ),
            (Input::Built { instance: 9 }, &[]),
            (
                Input::BuildFailed { instance: 1 },
                &[(
                    CREATING,
                    Go(&[Emit], |c| {
                        c.phase = Phase::Closed;
                        c.fit = false;
                        c.error = Some(NO_START);
                    }),
                )],
            ),
            (Input::BuildFailed { instance: 9 }, &[]),
            (
                Input::Ready { instance: 1 },
                &[
                    (
                        &["creating", "parked creating"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: true,
                                cancel: false,
                            };
                        }),
                    ),
                    (
                        &["cancelled"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: true,
                                cancel: true,
                            };
                        }),
                    ),
                    (
                        &["starting"],
                        Go(&[Show, Emit], |c| c.phase = Phase::Shown { instance: 1 }),
                    ),
                    // The page reloaded.
                    (&["shown"], Go(&[ApplyWindow, Emit], |_| {})),
                    (
                        &["painted", "parked painted"],
                        Go(&[ApplyWindow, Emit], |c| {
                            c.phase = Phase::Shown { instance: 1 };
                            c.error = None;
                        }),
                    ),
                    (
                        ARRANGE,
                        Go(&LOCK_EDGE, |c| {
                            c.phase = Phase::Shown { instance: 1 };
                            locked(c);
                        }),
                    ),
                ],
            ),
            (Input::Ready { instance: 9 }, &[]),
            (
                Input::Painted { instance: 1 },
                &[(
                    &["shown"],
                    Go(&[Emit], |c| c.phase = Phase::Painted { instance: 1 }),
                )],
            ),
            (Input::Painted { instance: 9 }, &[]),
            (
                Input::Watchdog { instance: 1 },
                &[(
                    &["starting"],
                    Go(&[DestroyWindow, Emit], |c| {
                        c.phase = Phase::Closing { instance: 1 };
                        c.error = Some(NO_START);
                    }),
                )],
            ),
            (Input::Watchdog { instance: 9 }, &[]),
            (
                Input::NoGraphics { instance: 1 },
                &[
                    (
                        &["creating", "cancelled", "parked creating"],
                        Go(&[Emit], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: false,
                                cancel: true,
                            };
                            c.error = Some(NO_GRAPHICS);
                        }),
                    ),
                    (
                        &["early", "parked early"],
                        Go(&[Emit], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: true,
                                cancel: true,
                            };
                            c.error = Some(NO_GRAPHICS);
                        }),
                    ),
                    (
                        &["starting", "shown", "painted", "parked painted"],
                        Go(&[DestroyWindow, Emit], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = Some(NO_GRAPHICS);
                        }),
                    ),
                    (
                        ARRANGE,
                        Go(&[DestroyWindow, Emit, RefreshTray], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = Some(NO_GRAPHICS);
                            locked(c);
                        }),
                    ),
                ],
            ),
            (Input::NoGraphics { instance: 9 }, &[]),
            (
                Input::PageLost,
                &[
                    (
                        // Closed once it is built.
                        &["creating", "parked creating"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: false,
                                cancel: true,
                            };
                        }),
                    ),
                    (
                        &["early", "parked early"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: true,
                                cancel: true,
                            };
                        }),
                    ),
                    (
                        &["starting", "shown", "painted", "parked painted"],
                        Go(&[DestroyWindow, Emit], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = None;
                        }),
                    ),
                    (
                        ARRANGE,
                        Go(&[DestroyWindow, Emit, RefreshTray], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = None;
                            locked(c);
                        }),
                    ),
                ],
            ),
            (
                Input::Close,
                &[
                    (
                        &["creating", "parked creating"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: false,
                                cancel: true,
                            };
                        }),
                    ),
                    (
                        &["early", "parked early"],
                        Go(&[], |c| {
                            c.phase = Phase::Creating {
                                instance: 1,
                                ready_early: true,
                                cancel: true,
                            };
                        }),
                    ),
                    (
                        &["starting", "shown", "painted", "parked painted"],
                        Go(&[CloseWindow, Emit], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = None;
                        }),
                    ),
                    (
                        ARRANGE,
                        Go(&[CloseWindow, Emit, RefreshTray], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            locked(c);
                        }),
                    ),
                ],
            ),
            (
                Input::CloseRequested,
                &[
                    (
                        &["starting", "shown", "painted", "parked painted"],
                        Go(&[Emit], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            c.error = None;
                        }),
                    ),
                    (
                        ARRANGE,
                        Go(&[Emit, RefreshTray], |c| {
                            c.phase = Phase::Closing { instance: 1 };
                            locked(c);
                        }),
                    ),
                ],
            ),
            (
                Input::Destroyed,
                &[
                    (
                        LIVE,
                        // Parked stays parked.
                        Go(&[Emit, RefreshTray], |c| {
                            c.phase = Phase::Closed;
                            c.fit = false;
                            c.error = None;
                            locked(c);
                        }),
                    ),
                    (
                        // It didn't start: why is kept, and he tries again.
                        &["closing", "parked closing"],
                        Go(&[Emit, RefreshTray, Reopen], |c| {
                            c.phase = Phase::Closed;
                            c.fit = false;
                            c.again = true;
                        }),
                    ),
                ],
            ),
            (
                Input::Mode(ModeRequest::Arrange),
                &[
                    (&["closed", "closing"], No(Refusal::NotOpen)),
                    (BEFORE_PAINT, No(Refusal::Starting)),
                    (&["painted"], Go(ARRANGE_EFFECTS, arrange_6)),
                    // Parked, in any phase: show him first.
                    (ALL_PARKED, No(Refusal::Parked)),
                ],
            ),
            (
                Input::Mode(ModeRequest::Locked),
                &[(ARRANGE, Go(&LOCK_EDGE, locked))],
            ),
            (
                Input::Mode(ModeRequest::Toggle),
                &[
                    (&["closed", "closing"], No(Refusal::NotOpen)),
                    (BEFORE_PAINT, No(Refusal::Starting)),
                    (&["painted"], Go(ARRANGE_EFFECTS, arrange_6)),
                    (ARRANGE, Go(&LOCK_EDGE, locked)),
                    (ALL_PARKED, No(Refusal::Parked)),
                ],
            ),
            (
                Input::Alive {
                    instance: 1,
                    gen: 5,
                },
                &[
                    (&["arranging"], Go(&[ApplyWindow], |c| c.arranged = true)),
                    (&["arranged"], Go(&[], |c| c.missed = 0)),
                ],
            ),
            (
                Input::Alive {
                    instance: 9,
                    gen: 5,
                },
                &[],
            ),
            (
                Input::Alive {
                    instance: 1,
                    gen: 4,
                },
                &[],
            ),
            (
                Input::LeaseTick {
                    instance: 1,
                    gen: 5,
                },
                &[
                    (&["arranging"], Go(&[], |c| c.missed = 1)),
                    (
                        &["arranged"],
                        Go(&LOCK_EDGE, |c| {
                            c.error = Some(LEASE_LOST);
                            locked(c);
                        }),
                    ),
                ],
            ),
            (
                Input::LeaseTick {
                    instance: 9,
                    gen: 5,
                },
                &[],
            ),
            (
                Input::LeaseTick {
                    instance: 1,
                    gen: 4,
                },
                &[],
            ),
            (
                Input::Park { on: true },
                &[
                    // No window to move yet, or none worth moving: `Built`
                    // parks a new one.
                    (NOT_LIVE, Go(&[Emit], |c| c.parked = true)),
                    (
                        &["starting", "shown", "painted"],
                        Go(&[Park { on: true }, Emit], |c| {
                            c.parked = true;
                            c.error = None;
                        }),
                    ),
                    // Locked first, then off screen.
                    (
                        ARRANGE,
                        Go(&PARK_LOCKED, |c| {
                            c.parked = true;
                            locked(c);
                        }),
                    ),
                ],
            ),
            (
                Input::Park { on: false },
                &[
                    (PARKED_NOT_LIVE, Go(&[Emit], |c| c.parked = false)),
                    (
                        &["parked painted"],
                        Go(&[Park { on: false }, Emit], |c| {
                            c.parked = false;
                            c.error = None;
                        }),
                    ),
                ],
            ),
            (
                Input::Placed { fit: false },
                &[
                    (
                        &["closed", "closing", "parked closed", "parked closing"],
                        No(Refusal::NotOpen),
                    ),
                    (CREATING, No(Refusal::Starting)),
                    (LIVE, Go(&[ApplyWindow, Emit], |c| c.fit = false)),
                ],
            ),
            // No column has a visit on: only the ask does anything.
            (
                ASK,
                &[
                    (ALL_PARKED, No(Refusal::Parked)),
                    (&["closed"], No(Refusal::NotOpen)),
                    (BEFORE_PAINT, No(Refusal::Starting)),
                    (&["closing"], No(Refusal::Closing)),
                    (ARRANGE, No(Refusal::Arranging)),
                    (
                        &["painted"],
                        Go(
                            &[
                                ArmVisit {
                                    gen: 1,
                                    stage: Stage::Granted,
                                },
                                Emit,
                            ],
                            |c| {
                                c.visit_gen = 1;
                                c.visit = Some(visit(1, Stage::Granted, false));
                            },
                        ),
                    ),
                ],
            ),
            (
                Input::Presence {
                    instance: 1,
                    gen: 0,
                    shown: false,
                },
                &[],
            ),
            (
                Input::VisitHome {
                    instance: 1,
                    gen: 0,
                },
                &[],
            ),
            (
                Input::Moved {
                    gen: 0,
                    home: false,
                    ok: true,
                },
                &[],
            ),
            (
                Input::VisitTimeout {
                    gen: 0,
                    stage: Stage::Granted,
                },
                &[],
            ),
            (Input::VisitAbort { gen: 0 }, &[]),
        ];

        let columns = columns();
        check_rows(rows, &columns);

        // Every kind of input has a row and every phase a column: a new one
        // doesn't compile here until it is added.
        let kinds: BTreeSet<u8> = rows.iter().map(|(input, _)| kind(input)).collect();
        assert_eq!(kinds.len(), KINDS);
        let phases: BTreeSet<u8> = columns
            .iter()
            .map(|(_, core)| match core.phase {
                Phase::Closed => 0,
                Phase::Creating { .. } => 1,
                Phase::Starting { .. } => 2,
                Phase::Shown { .. } => 3,
                Phase::Painted { .. } => 4,
                Phase::Closing { .. } => 5,
            })
            .collect();
        assert_eq!(phases.len(), 6);
        // Parked columns too, and none of them arranging.
        assert!(columns.iter().any(|(_, core)| core.parked));
        assert!(!columns
            .iter()
            .any(|(_, core)| core.parked && core.mode == Mode::Arrange));
    }

    /// How many kinds of input there are, and each one's number: a new one
    /// doesn't compile here until it is added, and then both tables need a
    /// row for it.
    const KINDS: usize = 25;
    fn kind(input: &Input) -> u8 {
        match input {
            Input::Open { .. } => 0,
            Input::Built { .. } => 1,
            Input::BuildFailed { .. } => 2,
            Input::Ready { .. } => 3,
            Input::Painted { .. } => 4,
            Input::Watchdog { .. } => 5,
            Input::Close => 6,
            Input::CloseRequested => 7,
            Input::Destroyed => 8,
            Input::Mode(ModeRequest::Locked) => 9,
            Input::Mode(ModeRequest::Arrange) => 10,
            Input::Mode(ModeRequest::Toggle) => 11,
            Input::Alive { .. } => 12,
            Input::LeaseTick { .. } => 13,
            Input::Park { on: true } => 14,
            Input::Park { on: false } => 15,
            Input::Placed { .. } => 16,
            Input::Visit { .. } => 17,
            Input::Presence { .. } => 18,
            Input::VisitHome { .. } => 19,
            Input::Moved { .. } => 20,
            Input::VisitTimeout { .. } => 21,
            Input::VisitAbort { .. } => 22,
            Input::NoGraphics { .. } => 23,
            Input::PageLost => 24,
        }
    }

    /// Each row's cells against each column: a cell not given is "—".
    fn check_rows(rows: &[Row<'_>], columns: &[(&'static str, OverlayCore)]) {
        let names: Vec<&str> = columns.iter().map(|&(name, _)| name).collect();
        for &(input, cells) in rows {
            for &(cols, _) in cells {
                for col in cols {
                    assert!(names.contains(col), "{input:?}: no column {col}");
                }
            }
            for (name, start) in columns {
                let mut wants = cells
                    .iter()
                    .filter(|(cols, _)| cols.contains(name))
                    .map(|&(_, want)| want);
                let want = wants.next().unwrap_or(Want::Same);
                assert!(wants.next().is_none(), "{input:?}: {name} given twice");
                let mut core = start.clone();
                let got = core.step(input);
                let case = format!("{input:?} in {name}");
                let after = match want {
                    Want::Same => {
                        assert_eq!(got, Ok(Vec::new()), "{case}");
                        start.clone()
                    }
                    Want::No(refusal) => {
                        assert_eq!(got, Err(refusal), "{case}");
                        start.clone()
                    }
                    Want::Go(effects, change) => {
                        assert_eq!(got, Ok(effects.to_vec()), "{case}");
                        let mut after = start.clone();
                        change(&mut after);
                        after
                    }
                };
                assert_eq!(facts(&core), facts(&after), "{case}");
            }
        }
    }

    /// Window 1, painted and Locked, with visit 3 at each stage, the one
    /// before it 2 and the next 4.
    fn visit_columns() -> [(&'static str, OverlayCore); 7] {
        let at = |stage: Option<(Stage, bool)>| {
            let mut core = painted();
            core.visit_gen = 3;
            core.visit = stage.map(|(stage, moved)| visit(3, stage, moved));
            core
        };
        [
            ("none", at(None)),
            ("granted", at(Some((Stage::Granted, false)))),
            ("leaving", at(Some((Stage::Leaving, false)))),
            ("arriving", at(Some((Stage::Leaving, true)))),
            ("at card", at(Some((Stage::AtCard, false)))),
            ("returning", at(Some((Stage::Returning, false)))),
            ("landing", at(Some((Stage::Returning, true)))),
        ]
    }

    fn staged(c: &mut OverlayCore, stage: Stage, moved: bool) {
        c.visit = Some(visit(3, stage, moved));
    }

    fn visit_over(c: &mut OverlayCore) {
        c.visit = None;
    }

    /// § The hop's visit, every input against every stage. The window's
    /// inputs end a visit as they end what it needs; the rest leave it be.
    #[test]
    #[allow(clippy::too_many_lines)] // the table, one entry per cell
    fn visit_table_is_exhaustive() {
        use Want::{Go, No};
        const ALL: &[&str] = &[
            "none",
            "granted",
            "leaving",
            "arriving",
            "at card",
            "returning",
            "landing",
        ];
        const VISITS: &[&str] = &[
            "granted",
            "leaving",
            "arriving",
            "at card",
            "returning",
            "landing",
        ];
        // Not gone yet: neither cloaked nor moved.
        const HERE: &[&str] = &["none", "granted"];
        const GONE: &[&str] = &["leaving", "arriving", "at card", "returning", "landing"];
        const LEAVE: &[Effect] = &[
            Cloak,
            Leave { gen: 3, to: AT },
            ArmVisit {
                gen: 3,
                stage: Stage::Leaving,
            },
            Emit,
        ];
        const TURN_HOME: &[Effect] = &[
            Cloak,
            Return { gen: 3, to: BACK },
            ArmVisit {
                gen: 3,
                stage: Stage::Returning,
            },
            Emit,
        ];
        const HOME_NOW: &[Effect] = &[Cloak, Return { gen: 3, to: BACK }, Uncloak, Emit];
        const ARRANGE_1: &[Effect] = &[
            Focus,
            Emit,
            RefreshTray,
            ArmLease {
                instance: 1,
                gen: 1,
            },
        ];
        const HOME_ARRANGE_1: &[Effect] = &[
            Cloak,
            Return { gen: 3, to: BACK },
            Uncloak,
            Focus,
            Emit,
            RefreshTray,
            ArmLease {
                instance: 1,
                gen: 1,
            },
        ];
        let arranged: fn(&mut OverlayCore) = |c| {
            c.mode = Mode::Arrange;
            c.arrange_gen = 1;
            c.visit = None;
        };
        let closing: fn(&mut OverlayCore) = |c| {
            c.phase = Phase::Closing { instance: 1 };
            c.visit = None;
        };
        let blind: fn(&mut OverlayCore) = |c| {
            c.phase = Phase::Closing { instance: 1 };
            c.error = Some(NO_GRAPHICS);
            c.visit = None;
        };
        let destroyed: fn(&mut OverlayCore) = |c| {
            c.closed();
            c.visit = None;
        };
        let rows: &[Row<'_>] = &[
            (
                ASK,
                &[
                    (
                        &["none"],
                        Go(
                            &[
                                ArmVisit {
                                    gen: 4,
                                    stage: Stage::Granted,
                                },
                                Emit,
                            ],
                            |c| {
                                c.visit_gen = 4;
                                c.visit = Some(visit(4, Stage::Granted, false));
                            },
                        ),
                    ),
                    (VISITS, No(Refusal::Visiting)),
                ],
            ),
            // From a page whose window has since closed.
            (
                Input::Visit {
                    instance: 9,
                    card: "desk",
                    spot: SPOT,
                    side: Side::Right,
                    back: BACK,
                },
                &[(ALL, No(Refusal::NotOpen))],
            ),
            (
                Input::Presence {
                    instance: I,
                    gen: 3,
                    shown: false,
                },
                &[(&["granted"], Go(LEAVE, |c| staged(c, Stage::Leaving, false)))],
            ),
            (
                Input::Presence {
                    instance: I,
                    gen: 3,
                    shown: true,
                },
                &[
                    (
                        &["arriving"],
                        Go(
                            &[
                                Uncloak,
                                ArmVisit {
                                    gen: 3,
                                    stage: Stage::AtCard,
                                },
                                Emit,
                            ],
                            |c| staged(c, Stage::AtCard, false),
                        ),
                    ),
                    (&["landing"], Go(&[Uncloak, Emit], visit_over)),
                ],
            ),
            (
                Input::VisitHome { instance: I, gen: 3 },
                &[
                    (&["granted"], Go(&[Emit], visit_over)),
                    (
                        &["leaving", "arriving", "at card"],
                        Go(TURN_HOME, |c| staged(c, Stage::Returning, false)),
                    ),
                ],
            ),
            (
                Input::Moved {
                    gen: 3,
                    home: false,
                    ok: true,
                },
                &[(&["leaving"], Go(&[Emit], |c| staged(c, Stage::Leaving, true)))],
            ),
            (
                Input::Moved {
                    gen: 3,
                    home: false,
                    ok: false,
                },
                &[(
                    &["leaving"],
                    Go(TURN_HOME, |c| staged(c, Stage::Returning, false)),
                )],
            ),
            (
                Input::Moved {
                    gen: 3,
                    home: true,
                    ok: true,
                },
                &[(
                    &["returning"],
                    Go(&[Emit], |c| staged(c, Stage::Returning, true)),
                )],
            ),
            // Not where it was put, but home is as far as he goes.
            (
                Input::Moved {
                    gen: 3,
                    home: true,
                    ok: false,
                },
                &[(
                    &["returning"],
                    Go(&[Emit], |c| staged(c, Stage::Returning, true)),
                )],
            ),
            (
                Input::VisitTimeout {
                    gen: 3,
                    stage: Stage::Granted,
                },
                &[(&["granted"], Go(&[Emit], visit_over))],
            ),
            (
                Input::VisitTimeout {
                    gen: 3,
                    stage: Stage::Leaving,
                },
                &[(&["leaving", "arriving"], Go(HOME_NOW, visit_over))],
            ),
            (
                Input::VisitTimeout {
                    gen: 3,
                    stage: Stage::AtCard,
                },
                &[(&["at card"], Go(HOME_NOW, visit_over))],
            ),
            (
                Input::VisitTimeout {
                    gen: 3,
                    stage: Stage::Returning,
                },
                &[(&["returning", "landing"], Go(HOME_NOW, visit_over))],
            ),
            (
                Input::VisitAbort { gen: 3 },
                &[
                    (&["granted"], Go(&[Emit], visit_over)),
                    (GONE, Go(HOME_NOW, visit_over)),
                ],
            ),
            // Another window's, or another visit's.
            (
                Input::Presence {
                    instance: 9,
                    gen: 3,
                    shown: false,
                },
                &[],
            ),
            (
                Input::Presence {
                    instance: 9,
                    gen: 3,
                    shown: true,
                },
                &[],
            ),
            (
                Input::Presence {
                    instance: I,
                    gen: 2,
                    shown: false,
                },
                &[],
            ),
            (
                Input::Presence {
                    instance: I,
                    gen: 4,
                    shown: true,
                },
                &[],
            ),
            (Input::VisitHome { instance: 9, gen: 3 }, &[]),
            (Input::VisitHome { instance: I, gen: 2 }, &[]),
            (Input::VisitHome { instance: I, gen: 4 }, &[]),
            (
                Input::Moved {
                    gen: 2,
                    home: false,
                    ok: true,
                },
                &[],
            ),
            (
                Input::Moved {
                    gen: 4,
                    home: true,
                    ok: true,
                },
                &[],
            ),
            (
                Input::VisitTimeout {
                    gen: 2,
                    stage: Stage::Leaving,
                },
                &[],
            ),
            (
                Input::VisitTimeout {
                    gen: 4,
                    stage: Stage::Granted,
                },
                &[],
            ),
            (Input::VisitAbort { gen: 2 }, &[]),
            (Input::VisitAbort { gen: 4 }, &[]),
            // The window's own inputs that end what a visit needs: home
            // first, and a park between the move home and the uncloak.
            (
                Input::Park { on: true },
                &[
                    (
                        HERE,
                        Go(&[Park { on: true }, Emit], |c| {
                            c.parked = true;
                            c.visit = None;
                        }),
                    ),
                    (
                        GONE,
                        Go(
                            &[
                                Cloak,
                                Return { gen: 3, to: BACK },
                                Park { on: true },
                                Uncloak,
                                Emit,
                            ],
                            |c| {
                                c.parked = true;
                                c.visit = None;
                            },
                        ),
                    ),
                ],
            ),
            (
                Input::Mode(ModeRequest::Arrange),
                &[(HERE, Go(ARRANGE_1, arranged)), (GONE, Go(HOME_ARRANGE_1, arranged))],
            ),
            (
                Input::Mode(ModeRequest::Toggle),
                &[(HERE, Go(ARRANGE_1, arranged)), (GONE, Go(HOME_ARRANGE_1, arranged))],
            ),
            // The page reloaded, and knows nothing of the visit.
            (
                Input::Ready { instance: I },
                &[
                    (
                        HERE,
                        Go(&[ApplyWindow, Emit], |c| {
                            c.phase = Phase::Shown { instance: 1 };
                            c.visit = None;
                        }),
                    ),
                    (
                        GONE,
                        Go(
                            &[Cloak, Return { gen: 3, to: BACK }, Uncloak, ApplyWindow, Emit],
                            |c| {
                                c.phase = Phase::Shown { instance: 1 };
                                c.visit = None;
                            },
                        ),
                    ),
                ],
            ),
            // Closing: home is told, and the cloak goes with the window.
            (
                Input::Close,
                &[
                    (HERE, Go(&[CloseWindow, Emit], closing)),
                    (
                        GONE,
                        Go(&[Cloak, Return { gen: 3, to: BACK }, CloseWindow, Emit], closing),
                    ),
                ],
            ),
            (
                Input::PageLost,
                &[
                    (HERE, Go(&[DestroyWindow, Emit], closing)),
                    (
                        GONE,
                        Go(&[Cloak, Return { gen: 3, to: BACK }, DestroyWindow, Emit], closing),
                    ),
                ],
            ),
            (
                Input::CloseRequested,
                &[
                    (HERE, Go(&[Emit], closing)),
                    (GONE, Go(&[Cloak, Return { gen: 3, to: BACK }, Emit], closing)),
                ],
            ),
            (
                Input::Destroyed,
                &[
                    (HERE, Go(&[Emit, RefreshTray], destroyed)),
                    (
                        GONE,
                        Go(
                            &[Cloak, Return { gen: 3, to: BACK }, Emit, RefreshTray],
                            destroyed,
                        ),
                    ),
                ],
            ),
            (
                Input::NoGraphics { instance: I },
                &[
                    (HERE, Go(&[DestroyWindow, Emit], blind)),
                    (
                        GONE,
                        Go(&[Cloak, Return { gen: 3, to: BACK }, DestroyWindow, Emit], blind),
                    ),
                ],
            ),
            // These leave a visit be.
            (
                Input::Placed { fit: true },
                &[(ALL, Go(&[ApplyWindow, Emit], |c| c.fit = true))],
            ),
            (Input::Mode(ModeRequest::Locked), &[]),
            (Input::Park { on: false }, &[]),
            (Input::Open { fit: true }, &[]),
            (Input::Built { instance: I }, &[]),
            (Input::BuildFailed { instance: I }, &[]),
            (Input::Ready { instance: 9 }, &[]),
            (Input::Painted { instance: I }, &[]),
            (Input::Watchdog { instance: I }, &[]),
            (Input::Alive { instance: I, gen: 0 }, &[]),
            (Input::LeaseTick { instance: I, gen: 0 }, &[]),
        ];
        check_rows(rows, &visit_columns());
        let kinds: BTreeSet<u8> = rows.iter().map(|(input, _)| kind(input)).collect();
        assert_eq!(kinds.len(), KINDS);
    }

    /// A visit's refusals are the user's words, and an abort sends him home
    /// as fast as it can: a home of another size goes with the move.
    #[test]
    fn a_visit_refuses_in_words_and_goes_home_as_it_was() {
        assert_eq!(Refusal::Visiting.message(), VISITING);
        assert_eq!(Refusal::Arranging.message(), ARRANGING);
        assert_eq!(
            [Stage::Granted, Stage::Leaving, Stage::AtCard, Stage::Returning].map(Stage::limit),
            [2, 2, 8, 2].map(Duration::from_secs)
        );
        assert_eq!(visit(1, Stage::Leaving, false).at(), AT);
        // Home is where he stood, whatever size it was.
        let mut core = painted();
        let back = OverlayRect {
            width: 500,
            height: 750,
            ..BACK
        };
        step_all(
            &mut core,
            &[
                Input::Visit {
                    instance: I,
                    card: "desk",
                    spot: SPOT,
                    side: Side::Left,
                    back,
                },
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: false,
                },
            ],
        );
        // The page is told which way he turns.
        assert_eq!(core.status().visit.map(|v| v.side), Some(Side::Left));
        assert_eq!(
            core.step(Input::VisitAbort { gen: 1 }),
            Ok(vec![Cloak, Return { gen: 1, to: back }, Uncloak, Emit])
        );
        assert_eq!(core.visit, None);
    }

    /// A whole visit, as the page and the shell play it: to the card and
    /// home, each leg cloaked from before its move to after the page has
    /// drawn there.
    #[test]
    fn a_visit_goes_to_the_card_and_home() {
        let mut core = painted();
        let effects = step_all(
            &mut core,
            &[
                ASK,
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: false,
                },
                Input::Moved {
                    gen: 1,
                    home: false,
                    ok: true,
                },
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: true,
                },
                Input::VisitHome { instance: I, gen: 1 },
                Input::Moved {
                    gen: 1,
                    home: true,
                    ok: true,
                },
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: true,
                },
            ],
        );
        let arm = |stage| ArmVisit { gen: 1, stage };
        assert_eq!(
            effects,
            [
                arm(Stage::Granted),
                Emit,
                Cloak,
                Leave { gen: 1, to: AT },
                arm(Stage::Leaving),
                Emit,
                Emit,
                Uncloak,
                arm(Stage::AtCard),
                Emit,
                Cloak,
                Return { gen: 1, to: BACK },
                arm(Stage::Returning),
                Emit,
                Emit,
                Uncloak,
                Emit,
            ]
        );
        assert_eq!((core.visit, core.visit_gen), (None, 1));
        // The page hears when a leg's move is done, so it may show him.
        let mut leaving = painted();
        step_all(
            &mut leaving,
            &[
                ASK,
                Input::Presence {
                    instance: I,
                    gen: 1,
                    shown: false,
                },
            ],
        );
        assert_eq!(leaving.status().visit.map(|v| v.moved), Some(false));
        step_all(
            &mut leaving,
            &[Input::Moved {
                gen: 1,
                home: false,
                ok: true,
            }],
        );
        assert_eq!(leaving.status().visit.map(|v| v.moved), Some(true));
        // The next visit is numbered on.
        assert_eq!(
            core.step(ASK),
            Ok(vec![
                ArmVisit {
                    gen: 2,
                    stage: Stage::Granted
                },
                Emit
            ])
        );
    }

    #[test]
    fn cannot_arrange_before_painted() {
        let arrange = Input::Mode(ModeRequest::Arrange);
        let toggle = Input::Mode(ModeRequest::Toggle);
        let mut core = OverlayCore::new();
        assert_eq!(core.step(arrange), Err(Refusal::NotOpen));
        assert_eq!(core.step(toggle), Err(Refusal::NotOpen));
        for input in [
            Input::Open { fit: false },
            Input::Built { instance: I },
            Input::Ready { instance: I },
        ] {
            core.step(input).unwrap();
            assert_eq!(
                core.step(arrange),
                Err(Refusal::Starting),
                "after {input:?}"
            );
            assert_eq!(core.step(toggle), Err(Refusal::Starting), "after {input:?}");
            assert!(!core.status().can_arrange, "after {input:?}");
            // Locking never fails.
            assert_eq!(core.step(Input::Mode(ModeRequest::Locked)), Ok(Vec::new()));
        }
        core.step(Input::Painted { instance: I }).unwrap();
        assert!(core.status().can_arrange);
        assert!(core.step(arrange).unwrap().contains(&Focus));
        assert_eq!(core.mode, Mode::Arrange);
        // Closing: not open any more.
        core.step(Input::Close).unwrap();
        assert_eq!(core.step(arrange), Err(Refusal::NotOpen));
        assert_eq!(core.mode, Mode::Locked);
    }

    #[test]
    fn painted_for_another_instance_is_ignored() {
        let mut core = OverlayCore::new();
        step_all(
            &mut core,
            &[
                Input::Open { fit: false },
                Input::Built { instance: I },
                Input::Ready { instance: I },
            ],
        );
        for other in [0, 2, u32::MAX] {
            let before = facts(&core);
            assert_eq!(
                core.step(Input::Painted { instance: other }),
                Ok(Vec::new())
            );
            assert_eq!(facts(&core), before, "painted from {other}");
        }
        // The old window's page, after the next window opened.
        step_all(
            &mut core,
            &[
                Input::Close,
                Input::Destroyed,
                Input::Open { fit: false },
                Input::Built { instance: 2 },
                Input::Ready { instance: 2 },
            ],
        );
        assert_eq!(core.step(Input::Painted { instance: I }), Ok(Vec::new()));
        assert_eq!(core.status().phase, PhaseName::Shown);
        assert_eq!(core.step(Input::Painted { instance: 2 }), Ok(vec![Emit]));
        assert_eq!(core.status().phase, PhaseName::Painted);
    }

    #[test]
    fn ready_for_another_instance_is_ignored() {
        // While building: another page's ready doesn't make it show early.
        let mut core = OverlayCore::new();
        step_all(
            &mut core,
            &[Input::Open { fit: false }, Input::Ready { instance: 2 }],
        );
        assert_eq!(
            core.step(Input::Built { instance: I }),
            Ok(vec![ApplyWindow, ArmWatchdog { instance: I }, Emit])
        );
        // Starting: no show.
        assert_eq!(core.step(Input::Ready { instance: 2 }), Ok(Vec::new()));
        assert_eq!(core.status().phase, PhaseName::Starting);
        assert_eq!(
            core.step(Input::Ready { instance: I }),
            Ok(vec![Show, Emit])
        );
        // Shown and arranging: no reload for another page.
        assert_eq!(core.step(Input::Ready { instance: 0 }), Ok(Vec::new()));
        step_all(
            &mut core,
            &[
                Input::Painted { instance: I },
                Input::Mode(ModeRequest::Arrange),
            ],
        );
        let before = facts(&core);
        assert_eq!(core.step(Input::Ready { instance: 0 }), Ok(Vec::new()));
        assert_eq!(facts(&core), before);
    }

    #[test]
    fn ready_before_built_shows_after_built() {
        let mut core = OverlayCore::new();
        core.step(Input::Open { fit: false }).unwrap();
        // The page can load before `open` steps Built: nothing to show yet.
        assert_eq!(core.step(Input::Ready { instance: I }), Ok(Vec::new()));
        assert_eq!(core.status().phase, PhaseName::Starting);
        // Built: click-through first, then shown.
        assert_eq!(
            core.step(Input::Built { instance: I }),
            Ok(vec![ApplyWindow, ArmWatchdog { instance: I }, Show, Emit])
        );
        assert_eq!(core.status().phase, PhaseName::Shown);
        // Shown once: a reload re-applies, never shows again.
        assert_eq!(
            core.step(Input::Ready { instance: I }),
            Ok(vec![ApplyWindow, Emit])
        );
        // The watchdog it armed finds it shown.
        assert_eq!(core.step(Input::Watchdog { instance: I }), Ok(Vec::new()));
        assert_eq!(core.step(Input::Painted { instance: I }), Ok(vec![Emit]));
    }

    #[test]
    fn ready_in_painted_relocks_reload() {
        // Locked: back to Shown, re-applied, the keyboard left alone.
        let mut core = painted();
        assert_eq!(
            core.step(Input::Ready { instance: I }),
            Ok(vec![ApplyWindow, Emit])
        );
        assert_eq!(core.status().phase, PhaseName::Shown);
        assert_eq!(
            core.step(Input::Mode(ModeRequest::Arrange)),
            Err(Refusal::Starting)
        );

        // Arranging after a beat: locked, and the keyboard handed back.
        let mut core = arranging();
        core.step(Input::Alive {
            instance: I,
            gen: 1,
        })
        .unwrap();
        assert_eq!(
            core.step(Input::Ready { instance: I }),
            Ok(LOCK_EDGE.to_vec())
        );
        assert_eq!(
            (core.status().phase, core.mode),
            (PhaseName::Shown, Mode::Locked)
        );
        assert!(core.window().ignore_cursor);
        // That Arrange's lease ends with it.
        assert!(!core.in_lease(I, 1));
        // The reloaded page paints again before it may arrange.
        assert_eq!(
            core.step(Input::Mode(ModeRequest::Arrange)),
            Err(Refusal::Starting)
        );
        core.step(Input::Painted { instance: I }).unwrap();
        assert!(core.step(Input::Mode(ModeRequest::Arrange)).is_ok());
    }

    #[test]
    fn watchdog_fires_only_while_starting() {
        let watchdog = Input::Watchdog { instance: I };
        let ignored = |core: &mut OverlayCore| {
            let before = facts(core);
            assert_eq!(core.step(watchdog), Ok(Vec::new()), "{before}");
            assert_eq!(facts(core), before);
        };
        let mut core = OverlayCore::new();
        ignored(&mut core);
        core.step(Input::Open { fit: false }).unwrap();
        ignored(&mut core);
        core.step(Input::Built { instance: I }).unwrap();
        // Another window's watchdog.
        assert_eq!(core.step(Input::Watchdog { instance: 2 }), Ok(Vec::new()));
        // Ready in time: shown, painted or closing when it fires.
        let mut ready = core.clone();
        ready.step(Input::Ready { instance: I }).unwrap();
        ignored(&mut ready);
        ready.step(Input::Painted { instance: I }).unwrap();
        ignored(&mut ready);
        ready.step(Input::Close).unwrap();
        ignored(&mut ready);
        // Never ready: destroyed, with the reason.
        assert_eq!(core.step(watchdog), Ok(vec![DestroyWindow, Emit]));
        assert_eq!(core.status().phase, PhaseName::Closing);
        assert_eq!(core.status().error.as_deref(), Some(NO_START));
    }

    /// Why his window didn't start is Settings' to say for as long as there
    /// is none: it used to go as the window did, unread. The first time he
    /// tries once more by himself, and only the first, until one starts.
    #[test]
    fn a_window_that_doesnt_start_says_why_and_is_opened_once_more() {
        fn fails(core: &mut OverlayCore) -> Vec<Effect> {
            core.step(Input::Open { fit: false }).unwrap();
            assert_eq!(core.status().error, None, "a new window, a new start");
            let instance = core.last_instance;
            step_all(core, &[Input::Built { instance }, Input::Watchdog { instance }]);
            assert_eq!(core.status().error.as_deref(), Some(NO_START));
            assert_eq!(core.step(Input::CloseRequested), Ok(Vec::new()));
            let effects = core.step(Input::Destroyed).unwrap();
            assert_eq!(core.status().phase, PhaseName::Closed);
            assert_eq!(core.status().error.as_deref(), Some(NO_START));
            effects
        }
        for early in [false, true] {
            let mut core = OverlayCore::new();
            assert_eq!(fails(&mut core), [Emit, RefreshTray, Reopen]);
            for _ in 0..2 {
                assert_eq!(fails(&mut core), [Emit, RefreshTray], "not over and over");
            }
            for input in [Input::Park { on: true }, Input::Park { on: false }] {
                assert_eq!(core.step(input), Ok(vec![Emit]));
                assert_eq!(core.status().error.as_deref(), Some(NO_START), "{input:?}");
            }
            // One that starts, closed by its owner: nothing to say of it,
            // and the next that doesn't is tried again.
            core.step(Input::Open { fit: false }).unwrap();
            let instance = core.last_instance;
            let mut start = [Input::Built { instance }, Input::Ready { instance }];
            if early {
                start.reverse();
            }
            step_all(&mut core, &start);
            assert_eq!(core.step(Input::Watchdog { instance }), Ok(Vec::new()));
            step_all(&mut core, &[Input::Close]);
            assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
            assert_eq!(core.status().error, None);
            assert_eq!(fails(&mut core), [Emit, RefreshTray, Reopen]);
        }
    }

    /// Where Windows has no WebGL for him, another window would do no
    /// better: closed as soon as its page says so, and not tried again.
    #[test]
    fn a_window_without_graphics_is_closed_at_once_and_says_so() {
        let mut core = OverlayCore::new();
        step_all(&mut core, &[Input::Open { fit: false }, Input::Built { instance: I }]);
        assert_eq!(core.step(Input::NoGraphics { instance: I }), Ok(vec![DestroyWindow, Emit]));
        assert_eq!(core.step(Input::Watchdog { instance: I }), Ok(Vec::new()));
        assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
        assert_eq!(core.status().error.as_deref(), Some(NO_GRAPHICS));
        // Said while it was still being built: never shown.
        step_all(&mut core, &[Input::Open { fit: false }, Input::NoGraphics { instance: 2 }]);
        assert_eq!(core.step(Input::Built { instance: 2 }), Ok(vec![CloseWindow, Emit]));
        step_all(&mut core, &[Input::CloseRequested]);
        assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
        assert_eq!(core.status().error.as_deref(), Some(NO_GRAPHICS));
        // And one that Windows wouldn't make at all.
        step_all(&mut core, &[Input::Open { fit: false }, Input::BuildFailed { instance: 3 }]);
        assert_eq!(core.status().error.as_deref(), Some(NO_START));
    }

    /// His page's process can go before his window is built: it goes as
    /// soon as it is, and he can be shown again. Gone without the machine
    /// knowing, he was stuck closing until Fritz was started again.
    #[test]
    fn a_page_lost_as_its_window_is_made_lets_him_open_again() {
        let mut core = OverlayCore::new();
        step_all(&mut core, &[Input::Open { fit: false }]);
        assert_eq!(core.step(Input::PageLost), Ok(Vec::new()));
        assert_eq!(core.step(Input::Built { instance: I }), Ok(vec![CloseWindow, Emit]));
        assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
        assert_eq!((core.phase, core.status().error), (Phase::Closed, None));
        assert!(core.step(Input::Open { fit: false }).is_ok());
        // One already on its way out goes as it was.
        step_all(&mut core, &[Input::Built { instance: 2 }, Input::Close]);
        assert_eq!(core.step(Input::PageLost), Ok(Vec::new()));
    }

    /// What the lease said was of the window he was arranged in, and of
    /// then: Settings says it until he is hidden or shown, or his page
    /// starts anew.
    #[test]
    fn what_the_lease_said_isnt_said_for_good() {
        for last in [
            &[Input::Close, Input::Destroyed][..],
            &[Input::Destroyed],
            &[Input::Park { on: true }],
            &[Input::Ready { instance: I }],
        ] {
            let mut core = painted();
            core.error = Some(LEASE_LOST);
            step_all(&mut core, &[Input::Park { on: false }, Input::Mode(ModeRequest::Locked)]);
            assert_eq!(core.status().error.as_deref(), Some(LEASE_LOST), "nothing has changed");
            step_all(&mut core, last);
            assert_eq!(core.status().error, None, "{last:?}");
        }
    }

    #[test]
    fn close_while_creating_closes_after_build() {
        for ready_early in [false, true] {
            let mut core = OverlayCore::new();
            core.step(Input::Open { fit: true }).unwrap();
            if ready_early {
                core.step(Input::Ready { instance: I }).unwrap();
            }
            // Nothing to close yet: remembered until it is built.
            assert_eq!(core.step(Input::Close), Ok(Vec::new()));
            assert_eq!(core.step(Input::Close), Ok(Vec::new()));
            assert_eq!(core.status().phase, PhaseName::Starting);
            // Built: closed at once, never shown, no watchdog.
            assert_eq!(
                core.step(Input::Built { instance: I }),
                Ok(vec![CloseWindow, Emit])
            );
            assert_eq!(core.status().phase, PhaseName::Closing);
            assert_eq!(core.step(Input::Ready { instance: I }), Ok(Vec::new()));
            assert_eq!(core.step(Input::CloseRequested), Ok(Vec::new()));
            assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
            let s = core.status();
            assert_eq!((s.phase, s.fit), (PhaseName::Closed, false));
            // And it opens again as the next window.
            assert_eq!(
                core.step(Input::Open { fit: false }),
                Ok(vec![Build { instance: 2 }, Emit])
            );
        }
    }

    #[test]
    fn close_while_arranging_locks_and_refreshes_tray() {
        // `close_overlay`, and Alt+F4 on the focused overlay.
        for (input, want) in [
            (Input::Close, vec![CloseWindow, Emit, RefreshTray]),
            (Input::CloseRequested, vec![Emit, RefreshTray]),
        ] {
            for beat in [false, true] {
                let mut core = arranging();
                if beat {
                    core.step(Input::Alive {
                        instance: I,
                        gen: 1,
                    })
                    .unwrap();
                }
                // A closing window gets no window state and no ReturnFocus
                // (`Close` only closes it), so the keyboard goes wherever
                // Windows puts it.
                assert_eq!(core.step(input), Ok(want.clone()), "{input:?}");
                assert_eq!(
                    (core.status().phase, core.mode),
                    (PhaseName::Closing, Mode::Locked)
                );
                // The lease ends.
                assert!(!core.in_lease(I, 1));
                let tick = Input::LeaseTick {
                    instance: I,
                    gen: 1,
                };
                assert_eq!(core.step(tick), Ok(Vec::new()));
                assert_eq!(core.step(Input::CloseRequested), Ok(Vec::new()));
                assert_eq!(core.step(Input::Destroyed), Ok(vec![Emit, RefreshTray]));
            }
        }
        // Locked: the tray has nothing to drop.
        let mut core = painted();
        assert_eq!(core.step(Input::Close), Ok(vec![CloseWindow, Emit]));
    }

    #[test]
    fn arrange_waits_for_first_beat() {
        let mut core = painted();
        assert_eq!(
            core.step(Input::Mode(ModeRequest::Arrange)),
            Ok(vec![
                Focus,
                Emit,
                RefreshTray,
                ArmLease {
                    instance: I,
                    gen: 1
                }
            ])
        );
        // Still click-through until the page beats.
        let still = WindowState {
            ignore_cursor: true,
            resizable: true,
        };
        assert_eq!(core.window(), still);
        assert!(core.effectively_locked());
        assert_eq!(
            core.step(Input::Alive {
                instance: I,
                gen: 1
            }),
            Ok(vec![ApplyWindow])
        );
        let open = WindowState {
            ignore_cursor: false,
            resizable: true,
        };
        assert_eq!(core.window(), open);
        // Later beats only keep the lease.
        assert_eq!(
            core.step(Input::Alive {
                instance: I,
                gen: 1
            }),
            Ok(Vec::new())
        );
        assert_eq!(core.window(), open);
    }

    #[test]
    fn lease_relocks_after_three_silent_ticks() {
        assert_eq!(LEASE_MISSES, 3);
        let tick = Input::LeaseTick {
            instance: I,
            gen: 1,
        };
        let beat = Input::Alive {
            instance: I,
            gen: 1,
        };

        // Never beat: the page never drew its chrome.
        let mut core = arranging();
        assert_eq!(step_all(&mut core, &[tick, tick]), Vec::new());
        assert_eq!(core.mode, Mode::Arrange);
        assert_eq!(core.step(tick), Ok(LOCK_EDGE.to_vec()));
        assert_eq!(core.mode, Mode::Locked);
        assert_eq!(core.status().error.as_deref(), Some(LEASE_NEVER));
        // The lease's thread stops here.
        assert!(!core.in_lease(I, 1));

        // Beat, then stopped. A beat starts the count again.
        let mut core = arranging();
        assert_eq!(
            step_all(&mut core, &[beat, tick, tick, beat, tick, tick]),
            vec![ApplyWindow]
        );
        assert_eq!(core.mode, Mode::Arrange);
        assert!(!core.window().ignore_cursor);
        assert_eq!(core.step(tick), Ok(LOCK_EDGE.to_vec()));
        assert_eq!(core.status().error.as_deref(), Some(LEASE_LOST));
        assert!(core.window().ignore_cursor);

        // The next Arrange starts clean.
        core.step(Input::Mode(ModeRequest::Arrange)).unwrap();
        assert_eq!(core.status().error, None);
        assert_eq!(core.status().arrange_gen, 2);
    }

    #[test]
    fn stale_gen_tick_ignored() {
        // Arrange, Lock, Arrange again: the first lease's thread may tick
        // once more before it notices.
        let mut core = arranging();
        step_all(
            &mut core,
            &[
                Input::Mode(ModeRequest::Locked),
                Input::Mode(ModeRequest::Arrange),
            ],
        );
        assert_eq!(core.arrange_gen, 2);
        let before = facts(&core);
        for stale in [
            Input::LeaseTick {
                instance: I,
                gen: 1,
            },
            Input::LeaseTick {
                instance: 2,
                gen: 2,
            },
            Input::LeaseTick {
                instance: 0,
                gen: 2,
            },
        ] {
            for _ in 0..LEASE_MISSES {
                assert_eq!(core.step(stale), Ok(Vec::new()), "{stale:?}");
            }
        }
        assert_eq!(facts(&core), before);
        // Locked: even this generation's ticks do nothing.
        core.step(Input::Mode(ModeRequest::Locked)).unwrap();
        let before = facts(&core);
        for _ in 0..LEASE_MISSES {
            let tick = Input::LeaseTick {
                instance: I,
                gen: 2,
            };
            assert_eq!(core.step(tick), Ok(Vec::new()));
        }
        assert_eq!(facts(&core), before);
    }

    #[test]
    fn stale_gen_beat_ignored() {
        let mut core = arranging();
        step_all(
            &mut core,
            &[
                Input::Mode(ModeRequest::Locked),
                Input::Mode(ModeRequest::Arrange),
                Input::LeaseTick {
                    instance: I,
                    gen: 2,
                },
            ],
        );
        // A beat from the first Arrange's page, or from another window's.
        for stale in [
            Input::Alive {
                instance: I,
                gen: 1,
            },
            Input::Alive {
                instance: 2,
                gen: 2,
            },
        ] {
            assert_eq!(core.step(stale), Ok(Vec::new()), "{stale:?}");
            assert!(core.window().ignore_cursor, "{stale:?}");
            // ... and it doesn't hold the lease either.
            assert_eq!(core.missed, 1, "{stale:?}");
        }
        assert_eq!(
            core.step(Input::Alive {
                instance: I,
                gen: 2
            }),
            Ok(vec![ApplyWindow])
        );
        assert!(!core.window().ignore_cursor);
    }

    #[test]
    fn focus_and_return_focus_only_on_edges() {
        let focus = |effects: &[Effect]| {
            (
                effects.iter().filter(|&&e| e == Focus).count(),
                effects.iter().filter(|&&e| e == ReturnFocus).count(),
            )
        };
        // A whole life without Arrange, parked and back: no focus effects.
        let mut core = OverlayCore::new();
        let life = step_all(
            &mut core,
            &[
                Input::Open { fit: false },
                Input::Park { on: true },
                Input::Built { instance: I },
                Input::Ready { instance: I },
                Input::Painted { instance: I },
                Input::Placed { fit: true },
                Input::Park { on: false },
                Input::Ready { instance: I },
                Input::Painted { instance: I },
            ],
        );
        assert_eq!(focus(&life), (0, 0));
        // Locked → Locked: nothing to hand back.
        assert_eq!(core.step(Input::Mode(ModeRequest::Locked)), Ok(Vec::new()));
        // Locked → Arrange: focus, once.
        let e = core.step(Input::Mode(ModeRequest::Toggle)).unwrap();
        assert_eq!(focus(&e), (1, 0));
        // Arrange → Arrange, and the first beat: nothing.
        assert_eq!(core.step(Input::Mode(ModeRequest::Arrange)), Ok(Vec::new()));
        let e = core
            .step(Input::Alive {
                instance: I,
                gen: 1,
            })
            .unwrap();
        assert_eq!(focus(&e), (0, 0));
        // Arrange → Locked: handed back, once.
        let e = core.step(Input::Mode(ModeRequest::Toggle)).unwrap();
        assert_eq!(focus(&e), (0, 1));
        // A second Lock (Esc, then the button): nothing more.
        assert_eq!(core.step(Input::Mode(ModeRequest::Locked)), Ok(Vec::new()));
        // Closing while arranging: nothing either.
        core.step(Input::Mode(ModeRequest::Arrange)).unwrap();
        let e = step_all(&mut core, &[Input::Close, Input::Destroyed]);
        assert_eq!(focus(&e), (0, 0));
    }

    /// Hiding Fritz moves a live window off screen and back, and nothing
    /// else; with no live window the windows are only told. The same answer
    /// twice does nothing.
    #[test]
    fn park_and_unpark_round_trip() {
        let park = Input::Park { on: true };
        let unpark = Input::Park { on: false };
        // Starting, shown and painted alike.
        let mut core = OverlayCore::new();
        let mut live = Vec::new();
        for input in [
            Input::Open { fit: false },
            Input::Built { instance: I },
            Input::Ready { instance: I },
            Input::Painted { instance: I },
        ] {
            core.step(input).unwrap();
            if core.live() {
                live.push(core.clone());
            }
        }
        assert_eq!(live.len(), 3);
        for mut core in live {
            let (phase, window) = (core.phase, core.window());
            assert_eq!(core.step(unpark), Ok(Vec::new()), "{phase:?}");
            assert_eq!(core.step(park), Ok(vec![Park { on: true }, Emit]));
            assert!(core.parked, "{phase:?}");
            assert_eq!(core.step(park), Ok(Vec::new()), "{phase:?}");
            // Only the position moves: the phase, the mode and the window
            // state stay.
            assert_eq!(
                (core.phase, core.mode, core.window()),
                (phase, Mode::Locked, window)
            );
            assert_eq!(core.step(unpark), Ok(vec![Park { on: false }, Emit]));
            assert!(!core.parked, "{phase:?}");
            assert_eq!(core.step(unpark), Ok(Vec::new()), "{phase:?}");
        }
        // Closed, being built, closing: no window to move.
        let mut creating = OverlayCore::new();
        creating.step(Input::Open { fit: false }).unwrap();
        let mut closing = painted();
        closing.step(Input::Close).unwrap();
        for mut core in [OverlayCore::new(), creating, closing] {
            let phase = core.phase;
            assert_eq!(core.step(unpark), Ok(Vec::new()), "{phase:?}");
            assert_eq!(core.step(park), Ok(vec![Emit]), "{phase:?}");
            assert_eq!(core.step(park), Ok(Vec::new()), "{phase:?}");
            assert_eq!(core.step(unpark), Ok(vec![Emit]), "{phase:?}");
            assert_eq!(core.phase, phase);
        }
    }

    /// Parking while arranging takes the lock edge first, so the window
    /// goes off screen click-through with the keyboard handed back, and the
    /// lease ends.
    #[test]
    fn parking_while_arranging_locks_first() {
        let tick = Input::LeaseTick {
            instance: I,
            gen: 1,
        };
        for beat in [false, true] {
            let mut core = arranging();
            if beat {
                core.step(Input::Alive {
                    instance: I,
                    gen: 1,
                })
                .unwrap();
            }
            assert_eq!(
                core.step(Input::Park { on: true }),
                Ok(PARK_LOCKED.to_vec()),
                "beat {beat}"
            );
            assert_eq!((core.mode, core.parked), (Mode::Locked, true));
            assert!(core.window().ignore_cursor);
            assert!(!core.in_lease(I, 1));
            let before = facts(&core);
            for _ in 0..LEASE_MISSES {
                assert_eq!(core.step(tick), Ok(Vec::new()));
            }
            assert_eq!(facts(&core), before);
            // Not the lease's doing: no error.
            assert_eq!(core.status().error, None);
            // Back on screen, still Locked; Arrange again is a new lease.
            assert_eq!(
                core.step(Input::Park { on: false }),
                Ok(vec![Park { on: false }, Emit])
            );
            assert_eq!(core.mode, Mode::Locked);
            assert!(core.step(Input::Mode(ModeRequest::Arrange)).is_ok());
            assert_eq!(core.arrange_gen, 2);
        }
    }

    /// A window built while Fritz is parked goes off screen straight after
    /// its first apply, so it is never shown on screen.
    #[test]
    fn built_while_parked_parks_before_show() {
        let parked_start = [ApplyWindow, Park { on: true }, ArmWatchdog { instance: I }];
        for ready_early in [false, true] {
            // Parked before the window opened, and while it was built.
            for park_first in [true, false] {
                let case = format!("ready early {ready_early}, park first {park_first}");
                let mut core = OverlayCore::new();
                if park_first {
                    assert_eq!(core.step(Input::Park { on: true }), Ok(vec![Emit]));
                }
                core.step(Input::Open { fit: false }).unwrap();
                if !park_first {
                    assert_eq!(core.step(Input::Park { on: true }), Ok(vec![Emit]));
                }
                if ready_early {
                    core.step(Input::Ready { instance: I }).unwrap();
                }
                let mut life = core.step(Input::Built { instance: I }).unwrap();
                assert_eq!(life[..3], parked_start, "{case}");
                if !ready_early {
                    // Already off screen: the show doesn't move it again.
                    assert_eq!(
                        core.step(Input::Ready { instance: I }),
                        Ok(vec![Show, Emit]),
                        "{case}"
                    );
                    life.extend([Show, Emit]);
                }
                let at = |e: Effect| life.iter().position(|&x| x == e).unwrap();
                assert!(at(Park { on: true }) < at(Show), "{case}");
                assert_eq!(core.status().phase, PhaseName::Shown, "{case}");
            }
        }
        // Closed while being built: closed at once, nothing to move.
        let mut core = OverlayCore::new();
        step_all(
            &mut core,
            &[
                Input::Park { on: true },
                Input::Open { fit: false },
                Input::Close,
            ],
        );
        assert_eq!(
            core.step(Input::Built { instance: I }),
            Ok(vec![CloseWindow, Emit])
        );
        // Shown again before it was built: no Park at all.
        let mut core = OverlayCore::new();
        step_all(
            &mut core,
            &[
                Input::Park { on: true },
                Input::Open { fit: false },
                Input::Park { on: false },
            ],
        );
        assert_eq!(
            core.step(Input::Built { instance: I }),
            Ok(vec![ApplyWindow, ArmWatchdog { instance: I }, Emit])
        );
    }

    #[test]
    fn arrange_refused_while_parked() {
        let mut core = painted();
        core.step(Input::Park { on: true }).unwrap();
        let before = facts(&core);
        let toggle = hotkey_overlay_request(HOTKEY_ARRANGE, true).unwrap();
        for req in [ModeRequest::Arrange, ModeRequest::Toggle, toggle] {
            assert_eq!(core.step(Input::Mode(req)), Err(Refusal::Parked), "{req:?}");
        }
        assert_eq!(facts(&core), before);
        assert_eq!(Refusal::Parked.message(), PARKED);
        // Locking never fails.
        assert_eq!(core.step(Input::Mode(ModeRequest::Locked)), Ok(Vec::new()));
        // Parked comes before the phase: showing him is the first step.
        let mut other = OverlayCore::new();
        other.step(Input::Park { on: true }).unwrap();
        for input in [
            Input::Open { fit: false },
            Input::Built { instance: I },
            Input::Close,
        ] {
            assert_eq!(
                other.step(Input::Mode(ModeRequest::Arrange)),
                Err(Refusal::Parked),
                "before {input:?}"
            );
            other.step(input).unwrap();
        }
        // Shown again: Arrange works.
        core.step(Input::Park { on: false }).unwrap();
        assert!(core
            .step(Input::Mode(ModeRequest::Arrange))
            .unwrap()
            .contains(&Focus));
    }

    /// Parking is the user's choice: closing a window, however it ends,
    /// leaves it, and the next window opens parked.
    #[test]
    fn parked_survives_close_and_reopen() {
        let mut core = painted();
        core.step(Input::Park { on: true }).unwrap();
        step_all(&mut core, &[Input::Close, Input::Destroyed]);
        let s = core.status();
        assert_eq!((s.phase, s.parked), (PhaseName::Closed, true));
        // The next window: off screen before it is shown.
        step_all(
            &mut core,
            &[Input::Open { fit: false }, Input::Ready { instance: 2 }],
        );
        assert!(core.status().parked);
        assert_eq!(
            core.step(Input::Built { instance: 2 }),
            Ok(vec![
                ApplyWindow,
                Park { on: true },
                ArmWatchdog { instance: 2 },
                Show,
                Emit
            ])
        );
        // Alt+F4, a failed build, and the watchdog leave it too.
        step_all(
            &mut core,
            &[
                Input::CloseRequested,
                Input::Destroyed,
                Input::Open { fit: false },
                Input::BuildFailed { instance: 3 },
            ],
        );
        assert_eq!((core.phase, core.parked), (Phase::Closed, true));
        step_all(
            &mut core,
            &[
                Input::Open { fit: false },
                Input::Built { instance: 4 },
                Input::Watchdog { instance: 4 },
                Input::Destroyed,
            ],
        );
        assert_eq!((core.phase, core.parked), (Phase::Closed, true));
    }

    #[test]
    fn status_carries_parked() {
        let mut core = OverlayCore::new();
        assert!(!core.status().parked);
        for input in [
            Input::Park { on: true },
            Input::Open { fit: false },
            Input::Built { instance: I },
            Input::Ready { instance: I },
            Input::Park { on: false },
            Input::Painted { instance: I },
            Input::Park { on: true },
            Input::Close,
            Input::Destroyed,
        ] {
            core.step(input).unwrap();
            assert_eq!(core.status().parked, core.parked, "after {input:?}");
        }
        let wire = serde_json::to_value(core.status()).unwrap();
        assert_eq!(
            (&wire["open"], &wire["parked"]),
            (&Value::Bool(false), &Value::Bool(true))
        );
    }

    #[test]
    fn reconcile_plan_only_while_live() {
        // phase, has_window, live, instance
        let rows = [
            (Phase::Closed, false, false, None),
            (
                Phase::Creating {
                    instance: I,
                    ready_early: true,
                    cancel: false,
                },
                false,
                false,
                Some(I),
            ),
            (Phase::Starting { instance: I }, true, true, Some(I)),
            (Phase::Shown { instance: I }, true, true, Some(I)),
            (Phase::Painted { instance: I }, true, true, Some(I)),
            (Phase::Closing { instance: I }, true, false, Some(I)),
        ];
        for (phase, has_window, live, instance) in rows {
            let mut core = OverlayCore::new();
            core.phase = phase;
            assert_eq!(core.has_window(), has_window, "{phase:?}");
            assert_eq!(core.live(), live, "{phase:?}");
            assert_eq!(core.instance(), instance, "{phase:?}");
            for rung in [0, 1] {
                let plan = live.then(|| setter_plan(core.window(), rung));
                assert_eq!(core.reconcile_plan(rung), plan, "{phase:?} rung {rung}");
            }
        }
    }

    #[test]
    fn setter_plan_orders() {
        use Setter::{IgnoreCursor, LayerOpaque, Resizable};
        for resizable in [false, true] {
            // Locked: click-through first, then rung 1's layered attributes,
            // then the resizable style.
            let locked = WindowState {
                ignore_cursor: true,
                resizable,
            };
            assert_eq!(
                setter_plan(locked, 0),
                vec![IgnoreCursor(true), Resizable(resizable)]
            );
            assert_eq!(
                setter_plan(locked, 1),
                vec![IgnoreCursor(true), LayerOpaque, Resizable(resizable)]
            );
            // Arrange: click-through off, on either rung.
            let arrange = WindowState {
                ignore_cursor: false,
                resizable,
            };
            for rung in [0, 1] {
                assert_eq!(
                    setter_plan(arrange, rung),
                    vec![IgnoreCursor(false), Resizable(resizable)],
                    "rung {rung}"
                );
            }
        }
    }

    #[test]
    fn should_return_focus_table() {
        const OURS: isize = 0x10;
        const GAME: isize = 0x20;
        const MAIN: isize = 0x30;
        const TRAY: isize = 0x40;
        // fg, ours, saved, saved_ok → hand it back
        let rows = [
            // The hotkey in a game, Arrange, then Esc.
            (OURS, OURS, GAME, true, true),
            // Settings' Arrange, then Esc.
            (OURS, OURS, MAIN, true, true),
            // Settings' Lock: main has the foreground.
            (MAIN, OURS, MAIN, true, false),
            // The tray's Lock: the tray's hidden window has it.
            (TRAY, OURS, GAME, true, false),
            // The game was closed meanwhile.
            (OURS, OURS, GAME, false, false),
            // Nothing saved.
            (OURS, OURS, 0, true, false),
            (OURS, OURS, 0, false, false),
            // Saved is the overlay itself.
            (OURS, OURS, OURS, true, false),
            // No overlay window.
            (0, 0, GAME, true, false),
            (GAME, 0, GAME, true, false),
        ];
        for (fg, ours, saved, saved_ok, want) in rows {
            assert_eq!(
                should_return_focus(fg, ours, saved, saved_ok),
                want,
                "fg {fg}, ours {ours}, saved {saved}, ok {saved_ok}"
            );
        }
    }

    #[test]
    fn hotkey_overlay_request_table() {
        assert_eq!(HOTKEY_ARRANGE, "avatar:arrange");
        let rows = [
            ("avatar:arrange", true, Some(ModeRequest::Toggle)),
            // Releases arrive from global-hotkey's polling thread.
            ("avatar:arrange", false, None),
            ("replay:save", true, None),
            ("sb:x", true, None),
            ("", true, None),
            ("avatar:arrange ", true, None),
            ("Avatar:arrange", true, None),
            ("avatar:", true, None),
            // DivoraVoice's id.
            ("overlay:arrange", true, None),
        ];
        for (id, pressed, want) in rows {
            assert_eq!(
                hotkey_overlay_request(id, pressed),
                want,
                "{id:?} {pressed}"
            );
        }
    }

    #[test]
    fn placement_settled_cases() {
        // On a monitor left of the primary.
        let want = OverlayRect {
            x: -1920,
            y: 40,
            width: 480,
            height: 360,
        };
        assert!(placement_settled(want, (-1920, 40), (480, 360)));
        for (pos, size) in [
            ((-1919, 40), (480, 360)),
            ((-1920, 41), (480, 360)),
            ((-1920, 40), (481, 360)),
            ((-1920, 40), (480, 359)),
            // Rescaled by WM_DPICHANGED.
            ((-1920, 40), (720, 540)),
            ((40, -1920), (360, 480)),
        ] {
            assert!(!placement_settled(want, pos, size), "{pos:?} {size:?}");
        }
    }

    /// A seeded linear congruential generator: the same walks every run.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from(self.0 >> 33).unwrap() % n
        }
    }

    /// A random input, mostly for the current window and Arrange, sometimes
    /// for the one before or after. Weighted so walks reach Arrange and
    /// both of the lease's relocks often. Parking draws its own coin: `on`
    /// is always false by the time an arranging core gets past the lease's
    /// early return, and parking while arranging has to come up.
    fn random_input(rng: &mut Lcg, core: &OverlayCore) -> Input {
        let near =
            |rng: &mut Lcg, n: u32| [n, n, n, n.wrapping_sub(1), n.wrapping_add(1)][rng.below(5)];
        let instance = near(rng, core.last_instance);
        let gen = near(rng, core.arrange_gen);
        let on = rng.below(2) == 0;
        if core.mode == Mode::Arrange && on {
            return if rng.below(3) == 0 {
                Input::Alive { instance, gen }
            } else {
                Input::LeaseTick { instance, gen }
            };
        }
        // A visit's inputs, mostly for this visit: nearly always while one
        // is on, a third of the time when one may start, and now and then
        // otherwise.
        let visit_odds = if core.visit.is_some() {
            7
        } else if core.may_visit() {
            3
        } else {
            1
        };
        if rng.below(8) < visit_odds {
            let gen = near(rng, core.visit_gen);
            return random_visit_input(rng, instance, gen);
        }
        match rng.below(30) {
            0 | 1 => Input::Open { fit: on },
            2 | 3 => Input::Built { instance },
            4 => Input::BuildFailed { instance },
            5 | 6 => Input::Ready { instance },
            7 | 8 => Input::Painted { instance },
            9 if on => Input::NoGraphics { instance },
            9 => Input::Watchdog { instance },
            10 if on => Input::PageLost,
            10 => Input::Close,
            11 => Input::CloseRequested,
            12 => Input::Destroyed,
            13 => Input::Mode(ModeRequest::Locked),
            14 => Input::Mode(ModeRequest::Arrange),
            15 | 16 => Input::Mode(ModeRequest::Toggle),
            17..=19 => Input::Alive { instance, gen },
            20..=25 => Input::LeaseTick { instance, gen },
            26 | 27 => Input::Park {
                on: rng.below(2) == 0,
            },
            _ => Input::Placed { fit: on },
        }
    }

    /// A visit's input, for visit `gen`. Each stage answers only its own,
    /// and they come up often enough for walks to get to the card and home
    /// again. The ask's spot and home vary, so a move that took another
    /// visit's would show.
    fn random_visit_input(rng: &mut Lcg, instance: u32, gen: u32) -> Input {
        let coin = |rng: &mut Lcg| rng.below(2) == 0;
        let some = |rng: &mut Lcg| i32::try_from(rng.below(5)).unwrap();
        match rng.below(18) {
            0 => Input::Visit {
                instance,
                card: "desk",
                spot: (some(rng) * 300, 90),
                side: if coin(rng) { Side::Left } else { Side::Right },
                back: OverlayRect {
                    x: some(rng) * 100,
                    ..BACK
                },
            },
            1..=8 => Input::Presence {
                instance,
                gen,
                shown: coin(rng),
            },
            9 => Input::VisitHome { instance, gen },
            10..=15 => Input::Moved {
                gen,
                home: coin(rng),
                ok: rng.below(4) != 0,
            },
            16 => Input::VisitTimeout {
                gen,
                stage: [
                    Stage::Granted,
                    Stage::Leaving,
                    Stage::AtCard,
                    Stage::Returning,
                ][rng.below(4)],
            },
            _ => Input::VisitAbort { gen },
        }
    }

    /// How often the walks got somewhere, so they can't pass by staying in
    /// Closed.
    #[derive(Debug, Default)]
    struct Reached {
        shows: usize,
        focus: usize,
        return_focus: usize,
        watchdog: usize,
        reopened: usize,
        lease_never: usize,
        lease_lost: usize,
        clicks_taken: usize,
        /// `Park` effects, those after a lock edge, and windows built and
        /// shown while parked.
        parks: usize,
        park_locks: usize,
        parked_shows: usize,
        /// Visits that left for a card, got there, came home whole, were
        /// sent home at once, or were parked from away.
        leaves: usize,
        at_cards: usize,
        landings: usize,
        sent_home: usize,
        park_homes: usize,
        refusals: BTreeSet<String>,
    }

    /// One step of a walk: the input, the core before and after, and the
    /// answer.
    struct Walked<'a> {
        input: Input,
        before: &'a OverlayCore,
        after: &'a OverlayCore,
        result: &'a Result<Vec<Effect>, Refusal>,
        case: &'a str,
    }

    /// A refusal, or an input for another window or another Arrange,
    /// changes nothing.
    fn check_nothing_stale(s: &Walked<'_>, reached: &mut Reached) {
        let (before, case) = (s.before, s.case);
        let stale = match s.input {
            Input::Built { instance }
            | Input::BuildFailed { instance }
            | Input::Ready { instance }
            | Input::Painted { instance }
            | Input::NoGraphics { instance }
            | Input::Watchdog { instance } => before.instance() != Some(instance),
            Input::Alive { instance, gen } | Input::LeaseTick { instance, gen } => {
                before.phase != (Phase::Painted { instance })
                    || before.mode != Mode::Arrange
                    || before.arrange_gen != gen
            }
            Input::Presence { instance, gen, .. } | Input::VisitHome { instance, gen } => {
                before.phase != (Phase::Painted { instance })
                    || !before.visit.is_some_and(|v| v.gen == gen)
            }
            Input::Moved { gen, .. }
            | Input::VisitTimeout { gen, .. }
            | Input::VisitAbort { gen } => !before.visit.is_some_and(|v| v.gen == gen),
            _ => false,
        };
        if stale {
            assert_eq!(*s.result, Ok(Vec::new()), "{case}");
        }
        if let Err(refusal) = s.result {
            reached.refusals.insert(format!("{refusal:?}"));
        }
        if stale || s.result.is_err() {
            assert_eq!(facts(s.after), facts(before), "{case}");
        }
    }

    /// The invariants on the state.
    fn check_state(s: &Walked<'_>, reached: &mut Reached) {
        let (after, case) = (s.after, s.case);
        // Arrange only while painted; a beat only in Arrange.
        if after.mode == Mode::Arrange {
            assert!(matches!(after.phase, Phase::Painted { .. }), "{case}");
        }
        if after.arranged {
            assert_eq!(after.mode, Mode::Arrange, "{case}");
        }
        // Closed: Locked, not fitted, and nothing said but why.
        if after.phase == Phase::Closed {
            assert_eq!((after.mode, after.fit), (Mode::Locked, false), "{case}");
            assert!(matches!(after.error, None | Some(NO_START | NO_GRAPHICS)), "{case}");
        }
        // Clicks are taken only in Arrange, after a beat, inside the lease,
        // and only a beat starts taking them.
        if !after.window().ignore_cursor {
            reached.clicks_taken += 1;
            assert!(
                after.mode == Mode::Arrange && after.arranged && after.missed < LEASE_MISSES,
                "{case}"
            );
            if s.before.window().ignore_cursor {
                assert!(matches!(s.input, Input::Alive { .. }), "{case}");
            }
        }
        // Never arranging while parked: parking locks first, and Arrange
        // is refused.
        if after.parked {
            assert_eq!(after.mode, Mode::Locked, "{case}");
        }
        // A visit only while painted, Locked and not parked, numbered as
        // the last one asked for; it never changes where it goes, or where
        // it comes back to.
        if let Some(v) = after.visit {
            assert!(after.may_visit(), "{case}");
            assert_eq!(v.gen, after.visit_gen, "{case}");
            if let Some(b) = s.before.visit.filter(|b| b.gen == v.gen) {
                assert_eq!((v.card, v.spot, v.back), (b.card, b.spot, b.back), "{case}");
            }
        }
        assert!(after.visit_gen >= s.before.visit_gen, "{case}");
    }

    /// The invariants on the effects.
    fn check_effects(s: &Walked<'_>, effects: &[Effect], reached: &mut Reached) {
        let (before, after, case) = (s.before, s.after, s.case);
        // Focus only on Locked → Arrange, with a lease; ReturnFocus only on
        // Arrange → Locked in Painted, or the reload to Shown.
        let entered = before.mode == Mode::Locked && after.mode == Mode::Arrange;
        let left = before.mode == Mode::Arrange
            && after.mode == Mode::Locked
            && matches!(after.phase, Phase::Painted { .. } | Phase::Shown { .. });
        assert_eq!(effects.contains(&Focus), entered, "{case}");
        assert_eq!(effects.contains(&ReturnFocus), left, "{case}");
        let lease = ArmLease {
            instance: after.last_instance,
            gen: after.arrange_gen,
        };
        assert_eq!(effects.contains(&lease), entered, "{case}");
        reached.focus += usize::from(entered);
        reached.return_focus += usize::from(left);
        // Beats never cause status traffic.
        if matches!(s.input, Input::Alive { .. }) {
            assert!(!effects.contains(&Emit), "{case}");
        }
        // He opens himself again only once a window that didn't start is
        // gone, and not twice with none started in between.
        if effects.contains(&Reopen) {
            reached.reopened += 1;
            assert_eq!((after.phase, after.error), (Phase::Closed, Some(NO_START)), "{case}");
            assert!(!before.again && after.again, "{case}");
        }
        if before.again && !after.again {
            assert!(matches!(s.input, Input::Ready { .. }), "{case}");
        }
        // Every status change is told; every mode change reaches the tray.
        if after.status() != before.status() {
            assert!(effects.contains(&Emit), "{case}");
        }
        if after.mode != before.mode {
            assert!(effects.contains(&RefreshTray), "{case}");
        }
        if matches!(s.input, Input::LeaseTick { .. }) && effects == LOCK_EDGE {
            match after.error {
                Some(LEASE_NEVER) => reached.lease_never += 1,
                Some(LEASE_LOST) => reached.lease_lost += 1,
                other => panic!("relocked with {other:?}: {case}"),
            }
        }
        // A `Park` goes only to a live window, at most once a step, to
        // where the core says; from Arrange, only after the lock edge, and
        // last.
        let parks: Vec<usize> = (0..effects.len())
            .filter(|&i| matches!(effects[i], Park { .. }))
            .collect();
        assert!(parks.len() <= 1, "{case}");
        if let Some(&i) = parks.first() {
            reached.parks += 1;
            assert_eq!(effects[i], Park { on: after.parked }, "{case}");
            assert!(after.live(), "{case}");
            if before.mode == Mode::Arrange {
                reached.park_locks += 1;
                assert_eq!(effects[..i], LOCK_EDGE, "{case}");
                assert_eq!(i + 1, effects.len(), "{case}");
            }
        }
    }

    /// One seeded walk of `steps` inputs from `pick`, each step checked.
    #[allow(clippy::too_many_lines)] // one walk, its checks in order
    fn walk(
        seed: u64,
        steps: usize,
        pick: fn(&mut Lcg, &OverlayCore) -> Input,
        reached: &mut Reached,
    ) {
        let mut rng = Lcg(seed);
        let mut core = OverlayCore::new();
        // Instances whose Built applied the window, and that were shown.
        let mut applied = HashSet::new();
        let mut shown = HashSet::new();
        // Whether the shell's window is off screen, as the effects so
        // far left it. A new window is built where it belongs.
        let mut off_screen = false;
        // Whether it is cloaked, and at a card, likewise.
        let mut cloaked = false;
        let mut at_card = false;
        for n in 0..steps {
            let input = pick(&mut rng, &core);
            let before = core.clone();
            let result = core.step(input);
            let case = format!("seed {seed} step {n}: {input:?} on {before:?} → {core:?}");
            let s = Walked {
                input,
                before: &before,
                after: &core,
                result: &result,
                case: &case,
            };
            let effects = result.clone().unwrap_or_default();
            check_nothing_stale(&s, reached);
            check_state(&s, reached);
            check_effects(&s, &effects, reached);
            // Shown at most once per window, and only after its Built
            // applied click-through, and parked by then if Fritz is.
            for effect in &effects {
                let i = core.instance();
                match effect {
                    Build { .. } => {
                        off_screen = false;
                        cloaked = false;
                        at_card = false;
                    }
                    ApplyWindow if matches!(input, Input::Built { .. }) => {
                        applied.insert(i.unwrap());
                    }
                    Park { on } => {
                        // Never parked from the card: home first.
                        assert!(!at_card, "parked from the card: {case}");
                        off_screen = *on;
                    }
                    Cloak => cloaked = true,
                    Uncloak => cloaked = false,
                    // Each move cloaked, to where its visit says.
                    Leave { gen, to } => {
                        assert!(cloaked, "moved uncloaked: {case}");
                        let v = before.visit.filter(|v| v.gen == *gen);
                        assert_eq!(v.map(|v| v.at()), Some(*to), "{case}");
                        at_card = true;
                        reached.leaves += 1;
                    }
                    Return { gen, to } => {
                        assert!(cloaked, "moved uncloaked: {case}");
                        let v = before.visit.filter(|v| v.gen == *gen);
                        assert_eq!(v.map(|v| v.back), Some(*to), "{case}");
                        at_card = false;
                        off_screen = false;
                    }
                    Show => {
                        let i = i.unwrap();
                        assert_eq!(core.phase, Phase::Shown { instance: i }, "{case}");
                        assert!(applied.contains(&i), "shown before applied: {case}");
                        assert!(shown.insert(i), "shown twice: {case}");
                        assert_eq!(off_screen, core.parked, "shown in the wrong place: {case}");
                        reached.shows += 1;
                        reached.parked_shows += usize::from(core.parked);
                    }
                    DestroyWindow => reached.watchdog += 1,
                    _ => {}
                }
            }
            // A live window is always where the core says.
            if core.live() {
                assert_eq!(off_screen, core.parked, "{case}");
            }
            // Cloaked only while away, and at the card only while
            // there: a visit always ends uncloaked, after its last move,
            // home.
            let stage = core.visit.map(|v| v.stage);
            if core.live() {
                let away = matches!(stage, Some(Stage::Leaving | Stage::Returning));
                let there = matches!(stage, Some(Stage::Leaving | Stage::AtCard));
                assert_eq!((cloaked, at_card), (away, there), "{case}");
            }
            let was = before.visit.map(|v| v.stage);
            reached.at_cards +=
                usize::from(was == Some(Stage::Leaving) && stage == Some(Stage::AtCard));
            reached.landings += usize::from(
                was == Some(Stage::Returning)
                    && stage.is_none()
                    && matches!(input, Input::Presence { .. }),
            );
            let homed = effects.iter().any(|e| matches!(e, Return { .. }));
            reached.sent_home += usize::from(homed && effects.contains(&Uncloak));
            reached.park_homes += usize::from(homed && effects.contains(&Park { on: true }));
        }
    }

    /// §7.1's invariants, over 50 seeded walks of 10,000 inputs each.
    #[test]
    fn invariants_hold_on_random_walks() {
        let mut reached = Reached::default();
        for seed in 0..50 {
            walk(seed, 10_000, random_input, &mut reached);
        }
        let all = [
            "Arranging",
            "Closing",
            "NotOpen",
            "Parked",
            "Starting",
            "Visiting",
        ]
        .map(str::to_owned);
        assert!(
            reached.shows > 0
                && reached.focus > 0
                && reached.return_focus > 0
                && reached.watchdog > 0
                && reached.reopened > 0
                && reached.lease_never > 0
                && reached.lease_lost > 0
                && reached.clicks_taken > 0
                && reached.parks > 0
                && reached.park_locks > 0
                && reached.parked_shows > 0
                && reached.refusals == BTreeSet::from(all),
            "{reached:?}"
        );
    }

    /// Mostly a visit's inputs, with the window brought back to painted,
    /// Locked and shown when something took it away, so walks visit often;
    /// now and then anything at all.
    fn visit_input(rng: &mut Lcg, core: &OverlayCore) -> Input {
        let n = core.last_instance;
        let mend = match core.phase {
            Phase::Closed => Input::Open { fit: false },
            Phase::Creating { .. } => Input::Built { instance: n },
            Phase::Starting { .. } => Input::Ready { instance: n },
            Phase::Shown { .. } => Input::Painted { instance: n },
            Phase::Closing { .. } => Input::Destroyed,
            Phase::Painted { .. } if core.parked => Input::Park { on: false },
            Phase::Painted { .. } => Input::Mode(ModeRequest::Locked),
        };
        if !core.may_visit() && rng.below(4) != 0 {
            return mend;
        }
        if rng.below(10) == 0 {
            return random_input(rng, core);
        }
        let near =
            |rng: &mut Lcg, n: u32| [n, n, n, n.wrapping_sub(1), n.wrapping_add(1)][rng.below(5)];
        let instance = near(rng, n);
        let gen = near(rng, core.visit_gen);
        random_visit_input(rng, instance, gen)
    }

    /// § The hop's invariants, over 50 seeded walks of 5,000 inputs that
    /// keep the window where a visit may start: every move cloaked, every
    /// visit over uncloaked and home, never parked from the card, and a
    /// visit's home never changed.
    #[test]
    fn visits_hold_on_random_walks() {
        let mut reached = Reached::default();
        for seed in 0..50 {
            walk(seed, 5_000, visit_input, &mut reached);
        }
        assert!(
            reached.leaves > 0
                && reached.at_cards > 0
                && reached.landings > 0
                && reached.sent_home > 0
                && reached.park_homes > 0,
            "{reached:?}"
        );
    }
}
