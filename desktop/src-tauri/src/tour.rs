//! The tour (plans/20-demo-tour.md, T1): the shell's side, as a pure
//! machine, as the visit is (`overlay_machine.rs`). The shell decides, his
//! page performs (`src/avatar/tour.ts`, T2), and the panel shows (T3).
//!
//! [`TourCore::step`] takes what happens, and gives back [`Effect`]s for
//! the shell to carry out: show him, hide Settings and bring it back, open
//! and close the panel, hand his page a step. The person's own business
//! ends the tour at once ([`Stop`]), and puts back what the tour changed:
//! his real work always wins, and he is never left halfway through the
//! script. Nothing here touches a window, so every rule is tested on any
//! machine.
//!
//! Where it was, and why it stopped, is kept ([`Left`]) until a tour is next
//! given: Settings says both, and offers to carry on from there
//! ([`Input::CarryOn`]; plan 22, R30). Only then: the business that stopped
//! it comes first.
//!
//! The steps are `src/shared/tour.json`, which his page reads too.
//!
//! What a step shows as it goes (T4) is his page's to say ([`Input::Shows`]):
//! the study's card rung now, why the step falls back if it can't be shown
//! ([`Why`]), and how long it lasts. The tour keeps it for the panel, and
//! rings each card on the study scene as it comes ([`Effect::Spotlight`]).

// Some of it is for the panel and the study (T3, T4): only the tests read
// that yet.
#![cfg_attr(not(test), allow(dead_code))]

use serde::{Deserialize, Serialize};

use crate::visit::Why;

/// The script, as both sides read it.
pub const SCRIPT_JSON: &str = include_str!("../../src/shared/tour.json");

/// A step of the script, as far as the shell needs it: his page reads the
/// rest (its words and its captions).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepSpec {
    pub id: String,
    /// His acts, one after another.
    pub acts: Vec<String>,
    /// His acts where the step can't be shown.
    #[serde(default)]
    pub fallback_acts: Vec<String>,
    /// The cards rung in turn.
    #[serde(default)]
    pub cards: Vec<String>,
    /// The card he visits.
    #[serde(default)]
    pub hop: Option<String>,
    /// His other places, named.
    #[serde(default)]
    pub places: Vec<String>,
    /// His figure turns in the panel.
    #[serde(default)]
    pub up_close: bool,
    /// He comes into view.
    #[serde(default)]
    pub appear: bool,
    /// He goes back as he was.
    #[serde(default)]
    pub leave: bool,
}

#[derive(Deserialize)]
struct Script {
    steps: Vec<StepSpec>,
}

/// The script's steps, read once.
pub fn steps() -> &'static [StepSpec] {
    static STEPS: std::sync::OnceLock<Vec<StepSpec>> = std::sync::OnceLock::new();
    STEPS.get_or_init(|| {
        serde_json::from_str::<Script>(SCRIPT_JSON)
            .map(|s| s.steps)
            .expect("src/shared/tour.json is the tour's script (its tests read it)")
    })
}

/// The director's turn his page performs turn `turn` under.
pub fn turn_id(turn: u32) -> String {
    format!("tour-{turn}")
}

/// Where the tour is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    /// He was hidden: waiting for him to be on screen.
    Starting,
    /// Step `n` (from 0) is his page's to perform.
    Step(usize),
    /// Over, and waiting for him to be hidden again, as he was.
    Ending,
}

/// Why the tour stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Stop {
    /// Played to its end.
    Finished,
    /// The panel's Stop, Esc, or the panel closed.
    Panel,
    /// A turn for the desk.
    Turn,
    /// A reminder.
    Reminder,
    /// Push-to-talk held.
    PushToTalk,
    /// The summon key (his prompt).
    Summon,
    /// The park key.
    Park,
    /// Hide, from the tray or Settings.
    Hide,
    /// Arrange.
    Arrange,
    /// A fullscreen app (the wallpaper's own check).
    Fullscreen,
    /// His window closed under it (a page the watchdog closed).
    Window,
    /// Fritz quitting.
    Quit,
}

impl Stop {
    pub const ALL: [Stop; 12] = [
        Stop::Finished,
        Stop::Panel,
        Stop::Turn,
        Stop::Reminder,
        Stop::PushToTalk,
        Stop::Summon,
        Stop::Park,
        Stop::Hide,
        Stop::Arrange,
        Stop::Fullscreen,
        Stop::Window,
        Stop::Quit,
    ];

    /// Whether he is hidden again, if the tour showed him. Not for his real
    /// business, which needs him on screen (a turn, a reminder, his keys,
    /// Arrange); nor for the person's own Hide or park, which hides him
    /// already; nor as Fritz quits. A window closed under it opens again as
    /// the person had him.
    fn hides_him_again(self) -> bool {
        matches!(self, Stop::Finished | Stop::Panel | Stop::Fullscreen | Stop::Window)
    }

    /// His real business, which needs him on screen.
    fn needs_him(self) -> bool {
        matches!(self, Stop::Turn | Stop::Reminder | Stop::PushToTalk | Stop::Summon | Stop::Arrange)
    }

    /// A stop his page may ask for: what only it hears of (a turn asked at
    /// the desk, a reminder come due).
    pub fn from_page(why: &str) -> Option<Stop> {
        match why {
            "turn" => Some(Stop::Turn),
            "reminder" => Some(Stop::Reminder),
            _ => None,
        }
    }
}

/// A tour that stopped before its last step: why, and the step it was on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Left {
    pub why: Stop,
    pub step: usize,
}

/// What happens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// Give a tour: whether he is hidden now, and whether Settings is open.
    /// One given while he is still being hidden after the last has him back
    /// for it, and hides him again after, as that one would have.
    Start { hidden: bool, settings_open: bool },
    /// The same, from the step the last one stopped on (its first, if none
    /// was left).
    CarryOn { hidden: bool, settings_open: bool },
    /// He is on screen, after [`Effect::ShowHim`].
    Shown,
    /// His page has done the step it was handed as turn `turn`: its acts
    /// and its words.
    StepDone { turn: u32 },
    /// The panel's Next (→, Enter).
    Next,
    /// The panel's Back (←).
    Back,
    /// A dot of the panel's, or its Try again: step `n`, from its start,
    /// the one on or any other of the script's.
    GoTo(usize),
    /// The panel's Pause, and play again (Space).
    Pause,
    Resume,
    /// The tour ends at once.
    Stop(Stop),
    /// He is hidden again, after [`Effect::HideHim`]. The shell answers
    /// every `HideHim` with it, even when he is hidden already.
    Hidden,
    /// His page says what step turn `turn` shows now: the card rung (none
    /// before, between and after them), why it falls back if it can't be
    /// shown, and how long it lasts, in milliseconds. A card not the step's,
    /// or an older turn's, is nothing.
    Shows { turn: u32, card: Option<&'static str>, fallback: Option<Why>, lasts_ms: u32 },
}

/// What the shell does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    /// Bring him on screen, the vanish run backwards: a show the settings
    /// never keep, as the cover watch's park isn't kept, so the person's
    /// Hide is still theirs if Fritz quits mid-tour.
    ShowHim,
    /// Hide him again, as he was; the shell answers with [`Input::Hidden`].
    HideHim,
    /// He isn't to be hidden now: his page stops vanishing him and he comes
    /// back whole, for the person's business that needs him, or for a tour
    /// given as he was going (which hides him again after).
    StayShown,
    /// Settings lies over his cards: out of the way, and back where it was.
    HideSettings,
    RestoreSettings,
    OpenPanel,
    ClosePanel,
    /// His page performs step `step` as turn `turn` (the director's turn
    /// [`turn_id`]), new for each, so a step played again has its gestures
    /// again and a step done late is known by its turn. `paused`: it holds
    /// the step from its start, until [`Effect::Resume`].
    Perform { step: usize, turn: u32, paused: bool },
    /// His page holds the step, or goes on with it.
    Pause,
    Resume,
    /// His page leaves off the tour; the shell logs why (never a line of
    /// his).
    Halt(Stop),
    /// The study scene rings the card (`wallpaper:spotlight`).
    Spotlight(&'static str),
    /// The panel grows to hold his figure, for Up close, or goes back to
    /// its own size: as the step begins, and after the panel closes.
    GrowPanel(bool),
}

/// What the panel is told.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TourStatus {
    /// "idle", "starting", "step" or "ending".
    pub phase: &'static str,
    pub step: Option<usize>,
    pub steps: usize,
    /// The step's turn, new each time one is begun; 0 with none on.
    pub turn: u32,
    pub paused: bool,
    /// The card rung now, its caption the panel's.
    pub card: Option<&'static str>,
    /// Why the step falls back, if it does: the panel's caption for it.
    pub fallback: Option<Why>,
    /// How long the step lasts, in milliseconds; 0 until his page has said.
    pub lasts_ms: u32,
}

/// What a step shows now, as his page says: nothing yet as it begins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Shows {
    card: Option<&'static str>,
    fallback: Option<Why>,
    lasts_ms: u32,
}

/// The tour, as a pure state.
#[derive(Debug, Clone)]
pub struct TourCore {
    phase: Phase,
    steps: usize,
    paused: bool,
    /// The step in hand was done while paused: on to the next when played.
    done_while_paused: bool,
    /// What the tour changed, to put back.
    showed_him: bool,
    hid_settings: bool,
    /// The step the tour begins at, once he is on screen.
    from: usize,
    /// Where the last tour stopped, until the next.
    left: Option<Left>,
    /// The last turn handed out.
    turns: u32,
    /// What the step in hand shows now.
    shows: Shows,
    /// Each step's cards, to ring in turn.
    cards: Vec<Vec<String>>,
    /// Which steps are Up close, and whether the panel is grown for one.
    up_close: Vec<bool>,
    big: bool,
}

impl TourCore {
    /// A tour of `steps` steps (the script's, [`steps`]).
    pub fn new(steps: usize) -> Self {
        Self {
            phase: Phase::Idle,
            steps,
            paused: false,
            done_while_paused: false,
            showed_him: false,
            hid_settings: false,
            from: 0,
            left: None,
            turns: 0,
            shows: Shows::default(),
            cards: Vec::new(),
            up_close: Vec::new(),
            big: false,
        }
    }

    /// The tour of the script `specs`, with their cards and its Up close.
    pub fn of(specs: &[StepSpec]) -> Self {
        Self {
            cards: specs.iter().map(|s| s.cards.clone()).collect(),
            up_close: specs.iter().map(|s| s.up_close).collect(),
            ..Self::new(specs.len())
        }
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Whether a tour is on: not once it is over, though he is still going.
    pub fn is_on(&self) -> bool {
        matches!(self.phase, Phase::Starting | Phase::Step(_))
    }

    /// Where the last tour stopped, and why: none once one is given, nor of
    /// one that ended by itself, on its last step, or as Fritz quit.
    pub fn left(&self) -> Option<Left> {
        self.left
    }

    /// Whether turn `turn` is the one in hand, and if so whether it is held:
    /// none once another step, or none, is on.
    pub fn in_hand(&self, turn: u32) -> Option<bool> {
        (matches!(self.phase, Phase::Step(_)) && turn == self.turns).then_some(self.paused)
    }

    /// Whether he is shown only for the tour, and the person's Hide is still
    /// theirs: the state file keeps him hidden meanwhile, so a crash or a
    /// quit mid-tour leaves him as they had him.
    pub fn keeps_hidden(&self) -> bool {
        match self.phase {
            Phase::Idle => false,
            Phase::Starting | Phase::Step(_) => self.showed_him,
            Phase::Ending => true,
        }
    }

    pub fn status(&self) -> TourStatus {
        let (phase, step) = match self.phase {
            Phase::Idle => ("idle", None),
            Phase::Starting => ("starting", None),
            Phase::Step(n) => ("step", Some(n)),
            Phase::Ending => ("ending", None),
        };
        TourStatus {
            phase,
            step,
            steps: self.steps,
            turn: step.map_or(0, |_| self.turns),
            paused: self.paused,
            card: self.shows.card,
            fallback: self.shows.fallback,
            lasts_ms: self.shows.lasts_ms,
        }
    }

    /// One input, and what the shell must do for it.
    pub fn step(&mut self, input: Input) -> Vec<Effect> {
        match (self.phase, input) {
            (Phase::Idle | Phase::Ending, Input::Start { hidden, settings_open }) if self.steps > 0 => {
                self.begin(0, hidden, settings_open)
            }
            (Phase::Idle | Phase::Ending, Input::CarryOn { hidden, settings_open }) if self.steps > 0 => {
                self.begin(self.left.map_or(0, |l| l.step), hidden, settings_open)
            }
            (Phase::Starting, Input::Shown) => self.go_to(self.from),
            (Phase::Starting | Phase::Step(_), Input::Stop(why)) => self.end(why),
            (Phase::Step(n), Input::StepDone { turn }) if turn == self.turns => {
                if self.paused {
                    self.done_while_paused = true;
                    Vec::new()
                } else {
                    self.after(n)
                }
            }
            (Phase::Step(n), Input::Next) => self.after(n),
            (Phase::Step(n), Input::Back) => self.go_to(n.saturating_sub(1)),
            (Phase::Step(_), Input::GoTo(n)) if n < self.steps => self.go_to(n),
            (Phase::Step(_), Input::Pause) if !self.paused => {
                self.paused = true;
                vec![Effect::Pause]
            }
            (Phase::Step(n), Input::Resume) if self.paused => {
                self.paused = false;
                if std::mem::take(&mut self.done_while_paused) {
                    let mut out = vec![Effect::Resume];
                    out.extend(self.after(n));
                    out
                } else {
                    vec![Effect::Resume]
                }
            }
            (Phase::Step(n), Input::Shows { turn, card, fallback, lasts_ms })
                if turn == self.turns && card.is_none_or(|c| self.cards.get(n).is_some_and(|cs| cs.iter().any(|s| s == c))) =>
            {
                let rung = card.filter(|c| self.shows.card != Some(*c));
                self.shows = Shows { card, fallback, lasts_ms };
                rung.map(Effect::Spotlight).into_iter().collect()
            }
            // He is hidden again.
            (Phase::Ending, Input::Hidden) => {
                self.phase = Phase::Idle;
                Vec::new()
            }
            // A stop that would hide him again anyway (a fullscreen app
            // parking him, say): he goes on being hidden as the person had
            // him, and the shell still answers Hidden.
            (Phase::Ending, Input::Stop(why)) if why.hides_him_again() => Vec::new(),
            // Before he is, something of the person's own has him as it wants
            // him: on screen for his real business, which stops the vanish;
            // else hidden or going, and the tour has nothing left to do.
            (Phase::Ending, Input::Stop(why)) => {
                self.phase = Phase::Idle;
                if why.needs_him() {
                    vec![Effect::StayShown]
                } else {
                    Vec::new()
                }
            }
            // A second Start, a step done that isn't the turn in hand (its
            // page was behind), Shown or Hidden out of turn, a stop with no
            // tour: nothing.
            _ => Vec::new(),
        }
    }

    /// A tour begun, at step `from`, once he is on screen. Still going from
    /// the last, he comes back for it, the person's Hide kept.
    fn begin(&mut self, from: usize, hidden: bool, settings_open: bool) -> Vec<Effect> {
        let going = self.phase == Phase::Ending;
        self.paused = false;
        self.done_while_paused = false;
        self.showed_him = hidden || going;
        self.hid_settings = settings_open;
        self.from = from;
        self.left = None;
        let mut out = Vec::new();
        if going && !hidden {
            out.push(Effect::StayShown);
        }
        out.push(Effect::OpenPanel);
        if settings_open {
            out.push(Effect::HideSettings);
        }
        if hidden {
            self.phase = Phase::Starting;
            out.push(Effect::ShowHim);
        } else {
            out.extend(self.go_to(from));
        }
        out
    }

    /// Step `n` handed to his page, as a new turn, held if the tour is
    /// paused; the panel grown for it first, if it is Up close, or back to
    /// its own size after one.
    fn go_to(&mut self, n: usize) -> Vec<Effect> {
        self.phase = Phase::Step(n);
        self.done_while_paused = false;
        self.shows = Shows::default();
        self.turns += 1;
        let mut out = Vec::new();
        let big = self.up_close.get(n).copied().unwrap_or(false);
        if big != self.big {
            self.big = big;
            out.push(Effect::GrowPanel(big));
        }
        out.push(Effect::Perform { step: n, turn: self.turns, paused: self.paused });
        out
    }

    /// The step after `n`, or the end.
    fn after(&mut self, n: usize) -> Vec<Effect> {
        if n + 1 < self.steps {
            self.go_to(n + 1)
        } else {
            self.end(Stop::Finished)
        }
    }

    /// The tour over, for `why`: his page leaves off, the panel closes, and
    /// what the tour changed is put back. Quitting puts nothing back: the
    /// windows go with Fritz, and the show of him was never kept.
    fn end(&mut self, why: Stop) -> Vec<Effect> {
        let step = match self.phase {
            Phase::Step(n) => n,
            _ => self.from,
        };
        // On its last step it is as good as over: nothing to carry on.
        let cut_short = !matches!(why, Stop::Finished | Stop::Quit) && step + 1 < self.steps;
        self.left = cut_short.then_some(Left { why, step });
        self.paused = false;
        self.done_while_paused = false;
        self.shows = Shows::default();
        let was_big = std::mem::take(&mut self.big);
        let mut out = vec![Effect::Halt(why)];
        if why == Stop::Quit {
            self.phase = Phase::Idle;
            self.showed_him = false;
            self.hid_settings = false;
            return out;
        }
        out.push(Effect::ClosePanel);
        if std::mem::take(&mut self.hid_settings) {
            out.push(Effect::RestoreSettings);
        }
        // Hidden already: it opens at its own size for the next tour.
        if was_big {
            out.push(Effect::GrowPanel(false));
        }
        if std::mem::take(&mut self.showed_him) && why.hides_him_again() {
            out.push(Effect::HideHim);
            self.phase = Phase::Ending;
        } else {
            self.phase = Phase::Idle;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap()
    }

    fn perform(step: usize, turn: u32) -> Effect {
        Effect::Perform { step, turn, paused: false }
    }

    fn held(step: usize, turn: u32) -> Effect {
        Effect::Perform { step, turn, paused: true }
    }

    fn done(turn: u32) -> Input {
        Input::StepDone { turn }
    }

    /// The panel grows for Up close alone, as it begins, and goes back to
    /// its own size as it is left, whichever way; after it closes, at the
    /// end. Quitting leaves it be: the window goes with Fritz.
    #[test]
    fn the_panel_grows_for_up_close_alone() {
        let specs = steps();
        let up = specs.iter().position(|s| s.up_close).unwrap();
        assert!(up >= 2 && up + 1 < specs.len());
        let mut t = TourCore::of(&specs);
        let grew = |out: &[Effect]| out.iter().filter(|e| matches!(e, Effect::GrowPanel(_))).cloned().collect::<Vec<_>>();
        assert_eq!(grew(&t.step(Input::Start { hidden: false, settings_open: true })), []);
        for _ in 1..up {
            assert_eq!(grew(&t.step(Input::Next)), []);
        }
        // As Up close begins, before his page has it.
        let out = t.step(Input::Next);
        assert_eq!(out, [Effect::GrowPanel(true), perform(up, t.turns)]);
        // Back, and on to it again by its step done.
        assert_eq!(t.step(Input::Back), [Effect::GrowPanel(false), perform(up - 1, t.turns)]);
        assert_eq!(t.step(done(t.turns)), [Effect::GrowPanel(true), perform(up, t.turns)]);
        // Played again from Up close: grown already.
        assert_eq!(grew(&t.step(Input::Pause)), []);
        assert_eq!(t.step(done(t.turns)), []);
        assert_eq!(t.step(Input::Resume), [Effect::Resume, Effect::GrowPanel(false), perform(up + 1, t.turns)]);
        assert_eq!(t.step(Input::Back), [Effect::GrowPanel(true), perform(up, t.turns)]);
        // Stopped on it: closed, Settings back, then its own size.
        assert_eq!(t.step(Input::Stop(Stop::Panel)), [Effect::Halt(Stop::Panel), Effect::ClosePanel, Effect::RestoreSettings, Effect::GrowPanel(false)]);
        // The next tour starts small, with nothing to undo.
        t.step(Input::Start { hidden: false, settings_open: false });
        for _ in 0..up {
            t.step(Input::Next);
        }
        assert_eq!(t.step(Input::Stop(Stop::Quit)), [Effect::Halt(Stop::Quit)]);
        assert_eq!(grew(&t.step(Input::Start { hidden: false, settings_open: false })), []);
        // A tour with no Up close never grows it.
        let mut plain = TourCore::new(3);
        for input in [Input::Start { hidden: false, settings_open: false }, Input::Next, Input::Next, Input::Next] {
            assert_eq!(grew(&plain.step(input)), []);
        }
    }

    /// A tour of `n` steps, begun with him shown and Settings shut.
    fn begun(n: usize) -> TourCore {
        let mut t = TourCore::new(n);
        assert_eq!(t.step(Input::Start { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 1)]);
        t
    }

    #[test]
    fn the_script_is_read() {
        let s = steps();
        assert_eq!(s.len(), 13);
        let ids: Vec<&str> = s.iter().map(|s| s.id.as_str()).collect();
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), ids.len(), "{ids:?}");
        // He comes into view first, and goes back as he was last; no other step does either.
        assert_eq!(s.iter().position(|s| s.appear), Some(0));
        assert_eq!(s.iter().rposition(|s| s.appear), Some(0));
        assert_eq!(s.iter().position(|s| s.leave), Some(s.len() - 1));
        assert_eq!(s.iter().filter(|s| s.leave).count(), 1);
        assert_eq!(s.iter().filter(|s| s.up_close).count(), 1);
    }

    #[test]
    fn its_acts_are_his_acts() {
        let f = fixture();
        let names: Vec<&str> = f["actNames"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
        assert_eq!(names.len(), 15, "{names:?}");
        let mut played = 0;
        for s in steps() {
            for act in s.acts.iter().chain(&s.fallback_acts) {
                assert!(names.contains(&act.as_str()), "{}: {act}", s.id);
                played += 1;
            }
        }
        assert!(played >= 12, "{played}");
        let hop = steps().iter().find(|s| s.hop.is_some()).unwrap();
        assert_eq!(hop.fallback_acts, ["snap"]);
    }

    #[test]
    fn its_cards_are_his_cards() {
        let f = fixture();
        let widgets: Vec<&str> =
            f["widgetLayout"]["widgets"].as_array().unwrap().iter().map(|w| w.as_str().unwrap()).collect();
        let s = steps();
        let rung: Vec<&str> = s.iter().flat_map(|s| s.cards.iter().map(String::as_str)).collect();
        // The last three wait to be asked for (plan 28, F14).
        let at_first: Vec<&str> = widgets.iter().copied().filter(|w| f["cardsDefaults"][w] == Value::Bool(true)).collect();
        assert_eq!(rung, at_first, "every card there is at first rung, once each, in their order");
        let hops: Vec<&str> = s.iter().filter_map(|s| s.hop.as_deref()).collect();
        assert_eq!(hops, ["desk"]);
        assert!(widgets.contains(&hops[0]));
    }

    #[test]
    fn its_names_are_the_pages() {
        let f = fixture();
        let stops = Stop::ALL.map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(Value::from(stops.to_vec()), f["tourStops"]);
        let mut t = TourCore::new(2);
        let mut phases = vec![t.status().phase];
        t.step(Input::Start { hidden: true, settings_open: false });
        phases.push(t.status().phase);
        t.step(Input::Shown);
        phases.push(t.status().phase);
        t.step(Input::Stop(Stop::Panel));
        phases.push(t.status().phase);
        assert_eq!(Value::from(phases), f["tourPhases"]);
        let mut parsed: Vec<Stop> = Vec::new();
        for s in f["tourStops"].as_array().unwrap() {
            parsed.push(serde_json::from_value(s.clone()).unwrap());
        }
        assert_eq!(parsed, Stop::ALL);
        assert_eq!(turn_id(7), "tour-7");
    }

    #[test]
    fn played_through_step_by_step() {
        let mut t = begun(3);
        assert_eq!(t.status(), TourStatus { phase: "step", step: Some(0), steps: 3, turn: 1, ..TourStatus::default() });
        assert_eq!(t.step(done(1)), [perform(1, 2)]);
        assert_eq!(t.step(done(2)), [perform(2, 3)]);
        assert_eq!(t.step(done(3)), [Effect::Halt(Stop::Finished), Effect::ClosePanel]);
        assert_eq!(t.phase(), Phase::Idle);
        // And given again, its turns new.
        assert_eq!(t.step(Input::Start { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 4)]);
    }

    #[test]
    fn hidden_he_is_shown_first_and_hidden_again_at_the_end() {
        let mut t = TourCore::new(2);
        assert_eq!(t.step(Input::Start { hidden: true, settings_open: false }), [Effect::OpenPanel, Effect::ShowHim]);
        assert_eq!(t.phase(), Phase::Starting);
        assert_eq!(t.step(done(0)), []); // nothing is his page's yet
        assert_eq!(t.step(Input::Next), []);
        assert_eq!(t.step(Input::Shown), [perform(0, 1)]);
        assert_eq!(t.step(Input::Shown), []);
        assert_eq!(t.step(done(1)), [perform(1, 2)]);
        assert_eq!(t.step(done(2)), [Effect::Halt(Stop::Finished), Effect::ClosePanel, Effect::HideHim]);
        assert_eq!(t.phase(), Phase::Ending);
        // Nothing of the tour's goes on until he is hidden.
        assert_eq!(t.step(Input::Next), []);
        assert_eq!(t.phase(), Phase::Ending);
        assert_eq!(t.step(Input::Hidden), []);
        assert_eq!(t.phase(), Phase::Idle);
        assert_eq!(t.step(Input::Hidden), []);
    }

    #[test]
    fn ending_gives_way_to_the_persons_own_business() {
        for why in Stop::ALL {
            let mut t = TourCore::new(1);
            t.step(Input::Start { hidden: true, settings_open: false });
            t.step(Input::Shown);
            assert_eq!(t.step(Input::Stop(Stop::Panel)), [Effect::Halt(Stop::Panel), Effect::ClosePanel, Effect::HideHim]);
            assert_eq!(t.phase(), Phase::Ending);
            // Nothing is put back twice: the tour has nothing left to undo.
            // His real business has him back whole; the rest hide him anyway.
            let needs = matches!(why, Stop::Turn | Stop::Reminder | Stop::PushToTalk | Stop::Summon | Stop::Arrange);
            let want: &[Effect] = if needs { &[Effect::StayShown] } else { &[] };
            assert_eq!(t.step(Input::Stop(why)), want, "{why:?}");
            assert_eq!(why.needs_him(), needs, "{why:?}");
            // One that would hide him again anyway leaves him going, the
            // person's Hide kept, until the shell says he is hidden.
            if why.hides_him_again() {
                assert_eq!(t.phase(), Phase::Ending, "{why:?}");
                assert!(t.keeps_hidden(), "{why:?}");
                assert_eq!(t.step(Input::Hidden), []);
            }
            assert_eq!(t.phase(), Phase::Idle, "{why:?}");
            assert_eq!(t.step(Input::Start { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 2)]);
        }
    }

    #[test]
    fn settings_goes_and_comes_back_where_it_was() {
        let mut t = TourCore::new(1);
        assert_eq!(
            t.step(Input::Start { hidden: false, settings_open: true }),
            [Effect::OpenPanel, Effect::HideSettings, perform(0, 1)]
        );
        assert_eq!(t.step(done(1)), [Effect::Halt(Stop::Finished), Effect::ClosePanel, Effect::RestoreSettings]);
        // Shut when the tour began, it stays shut.
        let mut t = begun(1);
        assert_eq!(t.step(done(1)), [Effect::Halt(Stop::Finished), Effect::ClosePanel]);
    }

    #[test]
    fn every_stop_ends_it_at_once_and_puts_back_what_it_changed() {
        for why in Stop::ALL {
            for (hidden, settings_open) in [(false, false), (true, false), (false, true), (true, true)] {
                for shown_yet in [false, true] {
                    if !hidden && !shown_yet {
                        continue;
                    }
                    let mut t = TourCore::new(3);
                    t.step(Input::Start { hidden, settings_open });
                    if shown_yet {
                        if hidden {
                            t.step(Input::Shown);
                        }
                        t.step(done(1));
                        t.step(Input::Pause);
                    }
                    let mut want = vec![Effect::Halt(why)];
                    if why != Stop::Quit {
                        want.push(Effect::ClosePanel);
                        if settings_open {
                            want.push(Effect::RestoreSettings);
                        }
                    }
                    let again = hidden && matches!(why, Stop::Finished | Stop::Panel | Stop::Fullscreen | Stop::Window);
                    if again {
                        want.push(Effect::HideHim);
                    }
                    let case = format!("{why:?} hidden={hidden} settings={settings_open} shown={shown_yet}");
                    assert_eq!(t.step(Input::Stop(why)), want, "{case}");
                    assert_eq!(t.phase(), if again { Phase::Ending } else { Phase::Idle }, "{case}");
                    assert!(!t.status().paused, "{case}");
                    // Stopped, nothing more happens for it.
                    for late in [done(2), done(3), Input::Next, Input::Back, Input::Resume, Input::Shown, Input::Stop(why)] {
                        assert_eq!(t.step(late), [], "{case} {late:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_state_file_keeps_him_hidden_while_the_tour_shows_him() {
        let mut t = TourCore::new(2);
        assert!(!t.keeps_hidden());
        t.step(Input::Start { hidden: true, settings_open: false });
        assert!(t.keeps_hidden(), "starting");
        t.step(Input::Shown);
        assert!(t.keeps_hidden(), "a step");
        t.step(Input::Stop(Stop::Panel));
        assert!(t.keeps_hidden(), "going");
        t.step(Input::Hidden);
        assert!(!t.keeps_hidden(), "hidden again");
        // Shown when it began: nothing to keep.
        let mut t = TourCore::new(2);
        t.step(Input::Start { hidden: false, settings_open: false });
        assert!(!t.keeps_hidden());
        // Left on screen for his real business: he is shown now.
        let mut t = TourCore::new(2);
        t.step(Input::Start { hidden: true, settings_open: false });
        t.step(Input::Shown);
        t.step(Input::Stop(Stop::Turn));
        assert!(!t.keeps_hidden());
    }

    #[test]
    fn the_page_asks_only_for_what_only_it_hears_of() {
        assert_eq!(Stop::from_page("turn"), Some(Stop::Turn));
        assert_eq!(Stop::from_page("reminder"), Some(Stop::Reminder));
        for other in ["quit", "panel", "finished", "hide", "Turn", ""] {
            assert_eq!(Stop::from_page(other), None, "{other}");
        }
    }

    #[test]
    fn his_real_business_leaves_him_on_screen() {
        for why in [Stop::Turn, Stop::Reminder, Stop::PushToTalk, Stop::Summon, Stop::Arrange, Stop::Park, Stop::Hide, Stop::Quit] {
            assert!(!why.hides_him_again(), "{why:?}");
        }
        for why in [Stop::Finished, Stop::Panel, Stop::Fullscreen, Stop::Window] {
            assert!(why.hides_him_again(), "{why:?}");
        }
    }

    /// Where it was, and why it stopped, until a tour is next given: which
    /// goes on from there if it is asked to, he being shown first or not.
    #[test]
    fn it_can_be_carried_on_from_where_it_stopped() {
        for why in Stop::ALL {
            let mut t = begun(4);
            assert_eq!(t.left(), None);
            t.step(Input::Next);
            t.step(Input::Next);
            assert_eq!(t.left(), None, "still on");
            t.step(Input::Stop(why));
            let cut_short = !matches!(why, Stop::Finished | Stop::Quit);
            assert_eq!(t.left(), cut_short.then_some(Left { why, step: 2 }), "{why:?}");
            if !cut_short {
                continue;
            }
            // A stop after it, with none on, says nothing of it.
            t.step(Input::Stop(Stop::Reminder));
            assert_eq!(t.left(), Some(Left { why, step: 2 }), "{why:?}");
            // On from there, and back from it as ever.
            assert_eq!(t.step(Input::CarryOn { hidden: false, settings_open: true }), [Effect::OpenPanel, Effect::HideSettings, perform(2, 4)]);
            assert_eq!(t.left(), None, "given again");
            assert_eq!(t.step(Input::CarryOn { hidden: false, settings_open: false }), [], "one is on");
            assert_eq!(t.step(Input::Back), [perform(1, 5)]);
            // Or from its start.
            t.step(Input::Stop(why));
            assert_eq!(t.left(), Some(Left { why, step: 1 }));
            assert_eq!(t.step(Input::Start { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 6)]);
            assert_eq!(t.left(), None);
        }
        // Hidden, he is shown first; stopped before he is, it was on the
        // step it was to begin at.
        let mut t = TourCore::new(4);
        t.step(Input::Start { hidden: false, settings_open: false });
        t.step(Input::Next);
        t.step(Input::Stop(Stop::Hide));
        assert_eq!(t.step(Input::CarryOn { hidden: true, settings_open: false }), [Effect::OpenPanel, Effect::ShowHim]);
        t.step(Input::Stop(Stop::Turn));
        assert_eq!(t.left(), Some(Left { why: Stop::Turn, step: 1 }));
        t.step(Input::CarryOn { hidden: true, settings_open: false });
        assert_eq!(t.step(Input::Shown), [perform(1, 3)]);
        // Hiding again: his real business stops the vanish, not the reason.
        t.step(Input::Stop(Stop::Panel));
        assert_eq!(t.phase(), Phase::Ending);
        assert_eq!(t.step(Input::Stop(Stop::Reminder)), [Effect::StayShown]);
        assert_eq!(t.left(), Some(Left { why: Stop::Panel, step: 1 }));
        // A tour from its start is one from its start, hidden too.
        t.step(Input::Start { hidden: true, settings_open: false });
        assert_eq!(t.step(Input::Shown), [perform(0, 4)]);
        t.step(Input::Stop(Stop::Arrange));
        assert_eq!(t.left(), Some(Left { why: Stop::Arrange, step: 0 }));
        // On its last step, it is as good as over.
        let mut t = begun(3);
        t.step(Input::Next);
        t.step(Input::Next);
        t.step(Input::Stop(Stop::Reminder));
        assert_eq!(t.left(), None);
        // None left: from its start. And no script, no tour.
        assert_eq!(t.step(Input::CarryOn { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 4)]);
        assert_eq!(TourCore::new(0).step(Input::CarryOn { hidden: false, settings_open: false }), []);
    }

    /// Settings offers it as he begins to go: he comes back for it, and is
    /// hidden again after, as the person has him.
    #[test]
    fn a_tour_given_while_he_is_going_has_him_back() {
        for carry_on in [false, true] {
            let give = |hidden| match carry_on {
                true => Input::CarryOn { hidden, settings_open: true },
                false => Input::Start { hidden, settings_open: true },
            };
            let first = if carry_on { 1 } else { 0 };
            let going = || {
                let mut t = TourCore::new(4);
                t.step(Input::Start { hidden: true, settings_open: true });
                t.step(Input::Shown);
                t.step(Input::Next);
                t.step(Input::Stop(Stop::Panel));
                assert_eq!(t.phase(), Phase::Ending);
                t
            };
            let mut t = going();
            assert_eq!(t.step(give(false)), [Effect::StayShown, Effect::OpenPanel, Effect::HideSettings, perform(first, 3)]);
            assert!(t.keeps_hidden() && t.left().is_none());
            // The last one's word that he has gone is late, and nothing.
            assert_eq!(t.step(Input::Hidden), []);
            assert_eq!(t.phase(), Phase::Step(first));
            let out = t.step(Input::Stop(Stop::Panel));
            assert_eq!(out, [Effect::Halt(Stop::Panel), Effect::ClosePanel, Effect::RestoreSettings, Effect::HideHim]);
            // Out of sight already, he is shown as ever.
            let mut t = going();
            assert_eq!(t.step(give(true)), [Effect::OpenPanel, Effect::HideSettings, Effect::ShowHim]);
            assert_eq!(t.step(Input::Shown), [perform(first, 3)]);
            assert!(t.keeps_hidden());
        }
    }

    /// A step handed over a moment after it began is handed over only while
    /// it is still the one on, and held if it has been since.
    #[test]
    fn a_turn_is_in_hand_until_the_next() {
        let mut t = TourCore::new(3);
        assert_eq!(t.in_hand(0), None, "no tour");
        t.step(Input::Start { hidden: true, settings_open: false });
        assert_eq!(t.in_hand(0), None, "none handed out");
        t.step(Input::Shown);
        assert_eq!((t.in_hand(1), t.in_hand(0), t.in_hand(2)), (Some(false), None, None));
        t.step(Input::Pause);
        assert_eq!(t.in_hand(1), Some(true));
        t.step(Input::Next);
        assert_eq!((t.in_hand(1), t.in_hand(2)), (None, Some(true)));
        t.step(Input::Stop(Stop::Turn));
        assert_eq!(t.in_hand(2), None, "over");
        // On from its start to its end, not while he goes after it.
        let mut t = TourCore::new(1);
        assert!(!t.is_on());
        t.step(Input::Start { hidden: true, settings_open: false });
        assert!(t.is_on(), "starting");
        t.step(Input::Shown);
        assert!(t.is_on(), "a step");
        t.step(done(1));
        assert!(!t.is_on() && t.phase() == Phase::Ending, "going");
    }

    #[test]
    fn a_step_done_late_is_not_the_turn_in_hand() {
        let mut t = begun(3);
        assert_eq!(t.step(Input::Next), [perform(1, 2)]);
        assert_eq!(t.step(done(1)), []); // the page was a step behind
        assert_eq!(t.step(done(3)), []);
        assert_eq!(t.status().step, Some(1));
        assert_eq!(t.step(done(2)), [perform(2, 3)]);
        // A step played again is a new turn: the old one's done is late.
        assert_eq!(t.step(Input::Back), [perform(1, 4)]);
        assert_eq!(t.step(done(2)), []);
        assert_eq!(t.status().step, Some(1));
        assert_eq!(t.step(Input::Back), [perform(0, 5)]);
        assert_eq!(t.step(Input::Back), [perform(0, 6)]);
        assert_eq!(t.step(done(5)), []);
        assert_eq!(t.status().step, Some(0));
        assert_eq!(t.step(done(6)), [perform(1, 7)]);
    }

    #[test]
    fn next_and_back() {
        let mut t = begun(3);
        assert_eq!(t.step(Input::Back), [perform(0, 2)]); // the first again, as a new turn
        assert_eq!(t.step(Input::Next), [perform(1, 3)]);
        assert_eq!(t.step(Input::Next), [perform(2, 4)]);
        assert_eq!(t.step(Input::Back), [perform(1, 5)]);
        assert_eq!(t.step(Input::Next), [perform(2, 6)]);
        assert_eq!(t.step(Input::Next), [Effect::Halt(Stop::Finished), Effect::ClosePanel]);
    }

    #[test]
    fn paused_it_waits_for_play() {
        let mut t = begun(3);
        assert_eq!(t.step(Input::Pause), [Effect::Pause]);
        assert_eq!(t.step(Input::Pause), []);
        assert!(t.status().paused);
        // Done while paused: on only when played again.
        assert_eq!(t.step(done(1)), []);
        assert_eq!(t.status().step, Some(0));
        assert_eq!(t.step(Input::Resume), [Effect::Resume, perform(1, 2)]);
        assert!(!t.status().paused);
        assert_eq!(t.step(Input::Resume), []);
        // Played again before it was done: it goes on with the step.
        assert_eq!(t.step(Input::Pause), [Effect::Pause]);
        assert_eq!(t.step(Input::Resume), [Effect::Resume]);
        assert_eq!(t.step(done(2)), [perform(2, 3)]);
        // Next and Back while paused move, the new step handed over held,
        // and it stays paused; a step done before the move is not the new
        // one's.
        assert_eq!(t.step(Input::Pause), [Effect::Pause]);
        assert_eq!(t.step(done(3)), []);
        assert_eq!(t.step(Input::Back), [held(1, 4)]);
        assert!(t.status().paused);
        assert_eq!(t.step(Input::Resume), [Effect::Resume]);
        assert_eq!(t.status().step, Some(1));
        // Pause and Resume are a step's: none at the end of the tour.
        assert_eq!(t.step(Input::Next), [perform(2, 5)]);
        assert_eq!(t.step(Input::Next), [Effect::Halt(Stop::Finished), Effect::ClosePanel]);
        assert_eq!(t.step(Input::Pause), []);
        assert_eq!(t.step(Input::Resume), []);
        // A new tour starts playing.
        assert_eq!(t.step(Input::Start { hidden: false, settings_open: false }), [Effect::OpenPanel, perform(0, 6)]);
    }

    #[test]
    fn a_second_start_and_a_stop_with_no_tour_do_nothing() {
        let mut t = TourCore::new(2);
        assert_eq!(t.step(Input::Stop(Stop::Panel)), []);
        assert_eq!(t.step(done(0)), []);
        assert_eq!(t.step(Input::Next), []);
        assert_eq!(t.step(Input::Shown), []);
        let mut t = begun(2);
        assert_eq!(t.step(Input::Start { hidden: true, settings_open: true }), []);
        assert_eq!(t.status().step, Some(0));
        // No script, no tour.
        let mut none = TourCore::new(0);
        assert_eq!(none.step(Input::Start { hidden: false, settings_open: false }), []);
        assert_eq!(none.phase(), Phase::Idle);
    }

    #[test]
    fn the_status_says_where_it_is() {
        let mut t = TourCore::new(4);
        assert_eq!(t.status(), TourStatus { phase: "idle", steps: 4, ..TourStatus::default() });
        t.step(Input::Start { hidden: true, settings_open: false });
        assert_eq!(t.status(), TourStatus { phase: "starting", steps: 4, ..TourStatus::default() });
        t.step(Input::Shown);
        t.step(Input::Next);
        t.step(Input::Pause);
        assert_eq!(t.status(), TourStatus { phase: "step", step: Some(1), steps: 4, turn: 2, paused: true, ..TourStatus::default() });
        t.step(Input::Shows { turn: 2, card: None, fallback: Some(Why::Away), lasts_ms: 7800 });
        let json = serde_json::to_value(t.status()).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"phase": "step", "step": 1, "steps": 4, "turn": 2, "paused": true, "card": null, "fallback": "away", "lastsMs": 7800})
        );
        t.step(Input::Stop(Stop::Panel));
        assert_eq!(t.status(), TourStatus { phase: "ending", steps: 4, ..TourStatus::default() });
    }

    /// A dot, or Try again: any step of the script's, the one on too, begun
    /// anew and held if the tour is; nothing off a step, or past the last.
    #[test]
    fn it_goes_to_the_step_asked_for() {
        let mut t = TourCore::new(4);
        assert_eq!(t.step(Input::GoTo(2)), []);
        t.step(Input::Start { hidden: true, settings_open: false });
        assert_eq!(t.step(Input::GoTo(2)), [], "he isn't on screen yet");
        t.step(Input::Shown);
        assert_eq!(t.step(Input::GoTo(2)), [perform(2, 2)]);
        t.step(Input::Shows { turn: 2, card: None, fallback: Some(Why::Covered), lasts_ms: 9000 });
        assert_eq!((t.status().fallback, t.status().lasts_ms), (Some(Why::Covered), 9000));
        // The same again: a new turn, showing nothing yet.
        assert_eq!(t.step(Input::GoTo(2)), [perform(2, 3)]);
        assert_eq!(t.status(), TourStatus { phase: "step", step: Some(2), steps: 4, turn: 3, ..TourStatus::default() });
        assert_eq!(t.step(done(2)), [], "the turn it had is over");
        // Done while held, then somewhere else: that is all it was.
        t.step(Input::Pause);
        t.step(done(3));
        assert_eq!(t.step(Input::GoTo(0)), [held(0, 4)]);
        assert_eq!(t.step(Input::Resume), [Effect::Resume]);
        assert_eq!(t.step(Input::GoTo(4)), []);
        assert_eq!(t.step(Input::GoTo(3)), [perform(3, 5)]);
        t.step(Input::Stop(Stop::Panel));
        assert_eq!(t.step(Input::GoTo(1)), []);
        // To Up close and away, the panel grown for it.
        let specs = steps();
        let up = specs.iter().position(|s| s.up_close).unwrap();
        let mut t = TourCore::of(specs);
        t.step(Input::Start { hidden: false, settings_open: false });
        assert_eq!(t.step(Input::GoTo(up)), [Effect::GrowPanel(true), perform(up, 2)]);
        assert_eq!(t.step(Input::GoTo(up)), [perform(up, 3)]);
        assert_eq!(t.step(Input::GoTo(0)), [Effect::GrowPanel(false), perform(0, 4)]);
    }

    /// The study: each card his page rings is rung on the scene once as it
    /// comes, and the panel told it; a fallback kept; all of it for the
    /// step in hand alone, and gone with it.
    #[test]
    fn the_study_rings_its_cards_and_says_what_it_shows() {
        let specs = steps();
        let study = specs.iter().position(|s| s.id == "study").unwrap();
        let hop = specs.iter().position(|s| s.id == "hop").unwrap();
        let mut t = TourCore::of(specs);
        let shows = |turn, card, no: bool| Input::Shows { turn, card, fallback: no.then_some(Why::Covered), lasts_ms: 5000 };
        let falls = |t: &TourCore| t.status().fallback.is_some();
        // Nothing before a tour, and nothing while he is being shown.
        assert_eq!(t.step(shows(0, Some("clock"), false)), []);
        t.step(Input::Start { hidden: true, settings_open: false });
        assert_eq!(t.step(shows(0, Some("clock"), true)), []);
        assert_eq!((t.status().card, falls(&t), t.status().lasts_ms), (None, false, 0));
        t.step(Input::Shown);
        for _ in 0..study {
            t.step(Input::Next);
        }
        let turn = 1 + study as u32;
        assert_eq!(t.status().step, Some(study));
        assert_eq!(t.step(shows(turn, Some("clock"), false)), [Effect::Spotlight("clock")]);
        assert_eq!((t.status().card, falls(&t), t.status().lasts_ms), (Some("clock"), false, 5000));
        // Said again, it isn't rung again.
        assert_eq!(t.step(shows(turn, Some("clock"), false)), []);
        assert_eq!(t.step(shows(turn, Some("weather"), false)), [Effect::Spotlight("weather")]);
        // An older turn's, or a card that isn't the step's, is nothing.
        assert_eq!(t.step(shows(turn - 1, Some("desk"), true)), []);
        assert_eq!(t.step(shows(turn + 1, Some("desk"), true)), []);
        assert_eq!(t.step(shows(turn, Some("nowhere"), true)), []);
        assert_eq!((t.status().card, falls(&t)), (Some("weather"), false));
        // Between cards and after them, none; a fallback, kept.
        assert_eq!(t.step(shows(turn, None, true)), []);
        assert_eq!((t.status().card, t.status().fallback), (None, Some(Why::Covered)));
        // The same card again after none is rung again.
        assert_eq!(t.step(shows(turn, Some("weather"), false)), [Effect::Spotlight("weather")]);
        // A step with no cards rings none, and falls back all the same.
        t.step(Input::Next);
        assert_eq!(t.status().step, Some(hop));
        assert_eq!((t.status().card, falls(&t), t.status().lasts_ms), (None, false, 0), "gone with its step");
        assert_eq!(t.step(shows(turn + 1, Some("desk"), false)), []);
        assert_eq!(t.step(shows(turn + 1, None, true)), []);
        assert!(falls(&t));
        // Back, its turn new: what it showed is gone.
        t.step(Input::Back);
        assert_eq!((t.status().card, falls(&t)), (None, false));
        assert_eq!(t.step(shows(turn, Some("clock"), false)), [], "the study's last turn is an older one now");
        assert_eq!(t.step(shows(turn + 2, Some("inbox"), false)), [Effect::Spotlight("inbox")]);
        // And at the end, nothing.
        t.step(Input::Stop(Stop::Panel));
        assert_eq!((t.status().card, falls(&t)), (None, false));
        assert_eq!(t.step(shows(turn + 2, Some("inbox"), false)), []);
        // A tour with no script cards rings none.
        let mut bare = begun(2);
        assert_eq!(bare.step(shows(1, Some("clock"), false)), []);
        assert_eq!(bare.step(shows(1, None, true)), []);
        assert!(falls(&bare));
    }

    /// Any run of inputs: the panel opens and closes in turn, a step is
    /// always one of the script's and handed over under a new turn, held
    /// exactly while the tour is paused, and at most one tour runs.
    #[test]
    fn any_run_of_inputs_holds_together() {
        let mut seed: u64 = 7;
        let mut rand = move |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..200 {
            let mut t = TourCore::new(5);
            let mut showing = false;
            let mut last_turn: u32 = 0;
            for _ in 0..60 {
                let input = match rand(11) {
                    0 => Input::Start { hidden: rand(2) == 0, settings_open: rand(2) == 0 },
                    1 => Input::Shown,
                    2 => done(last_turn.saturating_sub(rand(2) as u32)),
                    3 => Input::Next,
                    4 => Input::Back,
                    5 => Input::Pause,
                    6 => Input::Resume,
                    7 => Input::Stop(Stop::ALL[rand(12) as usize]),
                    8 => Input::CarryOn { hidden: rand(2) == 0, settings_open: rand(2) == 0 },
                    9 => Input::GoTo(rand(7) as usize),
                    _ => Input::Hidden,
                };
                let (before, left) = (t.phase(), t.left());
                let out = t.step(input);
                // Kept only while no tour is on, and only a step there is
                // more after; it changes only with what the shell does.
                if let Some(l) = t.left() {
                    assert!(matches!(t.phase(), Phase::Idle | Phase::Ending) && l.step + 1 < 5, "{l:?}");
                }
                assert!(t.left() == left || !out.is_empty(), "{input:?}");
                for e in &out {
                    match e {
                        Effect::OpenPanel => {
                            assert!(!showing, "{out:?}");
                            showing = true;
                        }
                        Effect::ClosePanel => {
                            assert!(showing, "{out:?}");
                            showing = false;
                        }
                        Effect::Perform { step, turn, paused } => {
                            assert!(*step < 5);
                            assert_eq!(*turn, last_turn + 1);
                            last_turn = *turn;
                            assert_eq!(*paused, t.status().paused);
                        }
                        // Fritz quitting takes the panel with him.
                        Effect::Halt(Stop::Quit) => showing = false,
                        _ => {}
                    }
                }
                if let Phase::Step(n) = t.phase() {
                    assert!(n < 5);
                    assert!(showing);
                }
                if matches!(t.phase(), Phase::Idle | Phase::Ending) {
                    assert!(!t.status().paused);
                }
                if t.phase() == Phase::Idle {
                    assert!(!t.keeps_hidden());
                }
                if before == Phase::Idle && t.phase() != Phase::Idle {
                    assert_eq!(out.first(), Some(&Effect::OpenPanel));
                }
                // Going, and wanted again: the person's Hide is still kept.
                if before == Phase::Ending && matches!(t.phase(), Phase::Starting | Phase::Step(_)) {
                    assert!(out.contains(&Effect::OpenPanel) && t.keeps_hidden(), "{out:?}");
                }
            }
        }
    }
}
