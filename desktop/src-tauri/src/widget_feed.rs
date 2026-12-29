//! The brain's widgets, as the avatar's page hears them (plan 14 build
//! § 4.7): it holds the device's one session, subscribes to the widgets
//! and hands each `widget` frame here (`companion_widget`), and the shell
//! passes it on to the study scene's windows (`widget:seen`), keeping the
//! newest of each for a page that starts later (`widgets_now`). One
//! connection to the brain per device, as the plan chose, not one per
//! window. The brain answers each subscribe with the widgets it feeds this
//! desk (PR 17), which the page hands here too (`companion_widgets_fed`):
//! any other kept is let go of, and the scene's windows told which
//! (`widget:gone`), so the owner's agenda and inbox don't stay on a desk
//! once Google is off or the desk is someone else's.
//!
//! Settings › Layout says how each card stands (plan 22, R25): which the
//! brain feeds this desk, and when each was last heard, with none of their
//! words (`states`; `widget:states`, to Settings alone, as either changes).
//! It asks for those apart, by `widgets_now` too, to draw its small copy of
//! the cards (R27).
//!
//! The study circle reads only whether each is fresh (its threads are lit
//! while it is); the widgets' cards read the payloads. Only the
//! avatar's page may hand one in; a name is a widget's (lower case, 32
//! characters at most), a payload a JSON object of 64 KiB at most, and no
//! more than eight are kept, the brain's own limit on a subscription.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;

/// To each study scene window, one widget as it comes.
pub const SEEN_EVENT: &str = "widget:seen";
/// To each study scene window, the widgets let go of, by name.
pub const GONE_EVENT: &str = "widget:gone";
/// To Settings, as a widget comes or the brain says which it feeds: how
/// they stand (`States`).
pub const STATES_EVENT: &str = "widget:states";
/// The most kept: the brain's `WIDGETS_MAX`.
pub const MAX_WIDGETS: usize = 8;
/// The largest payload kept, as JSON.
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024;

/// A widget as a page hears it: how long it holds (`ttl_s`, 0 until the
/// next), how long ago it came (`age_ms`), and what it says.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Seen {
    pub name: String,
    pub ttl_s: u32,
    pub age_ms: u64,
    pub payload: Value,
}

#[derive(Debug, Clone)]
struct Kept {
    ttl_s: u32,
    at: Instant,
    payload: Value,
}

/// How a kept widget stands: how long it holds and how long ago it came, as
/// `Seen` has them, and nothing of what it says.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stands {
    pub name: String,
    pub ttl_s: u32,
    pub age_ms: u64,
}

/// How the widgets stand, for Settings › Layout.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct States {
    /// The widgets the brain feeds this desk, by its last word; null before
    /// it has said, and once it is gone or none are asked for.
    pub fed: Option<Vec<String>>,
    /// Those kept, in their names' order.
    pub heard: Vec<Stands>,
}

static FEED: Mutex<BTreeMap<String, Kept>> = Mutex::new(BTreeMap::new());
/// What the brain last said it feeds this desk.
static FED: Mutex<Option<Vec<String>>> = Mutex::new(None);

fn feed() -> MutexGuard<'static, BTreeMap<String, Kept>> {
    FEED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `name` is a widget's: a lower-case letter, then up to 31 more
/// letters, digits, `-` or `_`. Pure.
pub fn name_ok(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && name.len() <= 32
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

/// Why a widget handed in isn't kept, if it isn't. Pure.
pub fn refusal(name: &str, payload: &Value, known: usize, is_new: bool) -> Option<&'static str> {
    if !name_ok(name) {
        return Some("that isn't a widget's name");
    }
    if !payload.is_object() {
        return Some("a widget's payload is an object");
    }
    if serde_json::to_vec(payload).map_or(usize::MAX, |b| b.len()) > MAX_PAYLOAD_BYTES {
        return Some("that widget's payload is too big");
    }
    if is_new && known >= MAX_WIDGETS {
        return Some("no more widgets are kept");
    }
    None
}

/// Keep widget `name` as heard now; what to pass on, or why not.
pub fn keep(name: &str, ttl_s: u32, payload: Value) -> Result<Seen, String> {
    let mut all = feed();
    if let Some(why) = refusal(name, &payload, all.len(), !all.contains_key(name)) {
        return Err(why.to_owned());
    }
    all.insert(name.to_owned(), Kept { ttl_s, at: Instant::now(), payload: payload.clone() });
    Ok(Seen { name: name.to_owned(), ttl_s, age_ms: 0, payload })
}

/// Let go of every widget kept but those named in `fed` (what the brain
/// feeds this desk now), and keep that for `states`; the names let go of,
/// in order.
pub fn keep_only(fed: &[String]) -> Vec<String> {
    *FED.lock().unwrap_or_else(PoisonError::into_inner) = fed_names(fed);
    keep_only_in(&mut feed(), fed)
}

/// The brain is gone: what it fed is no longer so of the next to answer,
/// which says for itself. Whether there was a word to let go of. What it
/// said is kept, for the cards to show.
pub fn forget_fed() -> bool {
    FED.lock().unwrap_or_else(PoisonError::into_inner).take().is_some()
}

/// The widgets named in `fed`, as many as are ever kept. None for none: his
/// page asks for none while the study scene is off, which says nothing of
/// what the brain would feed. Pure.
fn fed_names(fed: &[String]) -> Option<Vec<String>> {
    let names: Vec<String> = fed.iter().filter(|name| name_ok(name)).take(MAX_WIDGETS).cloned().collect();
    (!names.is_empty()).then_some(names)
}

fn keep_only_in(all: &mut BTreeMap<String, Kept>, fed: &[String]) -> Vec<String> {
    let gone: Vec<String> = all.keys().filter(|name| !fed.contains(name)).cloned().collect();
    for name in &gone {
        all.remove(name);
    }
    gone
}

/// Whether what is kept of `name` has more than its card says shut: the
/// day's objectives there (text.ts's `tyriaText`), which an older brain
/// doesn't send, nor one that can't look at the account.
pub fn has_more(name: &str) -> bool {
    feed().get(name).is_some_and(|k| more_in(&k.payload))
}

fn more_in(payload: &Value) -> bool {
    payload.get("daily").is_some_and(Value::is_array)
}

/// Every widget kept, with its age at `now`.
pub fn now_at(now: Instant) -> Vec<Seen> {
    feed()
        .iter()
        .map(|(name, k)| Seen {
            name: name.clone(),
            ttl_s: k.ttl_s,
            age_ms: u64::try_from(now.saturating_duration_since(k.at).as_millis()).unwrap_or(u64::MAX),
            payload: k.payload.clone(),
        })
        .collect()
}

/// Every widget kept, with its age now.
pub fn now() -> Vec<Seen> {
    now_at(Instant::now())
}

/// How the widgets stand now.
pub fn states() -> States {
    let fed = FED.lock().unwrap_or_else(PoisonError::into_inner).clone();
    States { fed, heard: now().into_iter().map(stands).collect() }
}

/// `s` without what it says. Pure.
fn stands(s: Seen) -> Stands {
    Stands { name: s.name, ttl_s: s.ttl_s, age_ms: s.age_ms }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// More than the card says shut is the day's objectives, none of them
    /// too: an older brain sends none, nor one that can't look.
    #[test]
    fn a_card_has_more_once_the_brain_says_the_objectives() {
        for (payload, more) in [
            (json!({"done": 2, "daily": [{"title": "Log In"}], "week": null}), true),
            (json!({"done": 0, "daily": []}), true),
            (json!({"why": "key", "daily": null, "week": null}), false),
            (json!({"done": 2}), false),
        ] {
            assert_eq!(more_in(&payload), more, "{payload}");
        }
        assert!(!has_more("nobodys"));
    }
    use serde_json::json;
    use std::time::Duration;

    #[test]
    fn names_are_widgets() {
        for ok in ["clock", "weather", "desk", "a", "now-playing", "agenda_2", &"a".repeat(32)] {
            assert!(name_ok(ok), "{ok:?}");
        }
        for bad in ["", "Clock", "1clock", "-x", "we ather", "desk!", "ünï", &"a".repeat(33)] {
            assert!(!name_ok(bad), "{bad:?}");
        }
    }

    #[test]
    fn a_widget_is_refused_for_what_it_is() {
        let p = json!({"time": "09:00"});
        assert_eq!(refusal("clock", &p, 0, true), None);
        assert!(refusal("Clock", &p, 0, true).is_some());
        assert!(refusal("clock", &json!([1]), 0, true).is_some(), "an array isn't a payload");
        assert!(refusal("clock", &json!("x"), 0, true).is_some());
        let big = json!({"s": "x".repeat(MAX_PAYLOAD_BYTES)});
        assert!(refusal("clock", &big, 0, true).is_some());
        let at_most = json!({"s": "x".repeat(MAX_PAYLOAD_BYTES - 8)});
        assert_eq!(serde_json::to_vec(&at_most).unwrap().len(), MAX_PAYLOAD_BYTES);
        assert_eq!(refusal("clock", &at_most, 0, true), None);
        assert!(refusal("ninth", &p, MAX_WIDGETS, true).is_some(), "no ninth");
        assert_eq!(refusal("clock", &p, MAX_WIDGETS, false), None, "an eighth is replaced");
    }

    #[test]
    fn the_newest_of_each_is_kept_with_its_age() {
        // Names no other test uses: the feed is the process's.
        let first = keep("t-feed-a", 120, json!({"n": 1})).unwrap();
        assert_eq!(first, Seen { name: "t-feed-a".into(), ttl_s: 120, age_ms: 0, payload: json!({"n": 1}) });
        keep("t-feed-a", 60, json!({"n": 2})).unwrap();
        keep("t-feed-b", 0, json!({})).unwrap();
        let later = Instant::now() + Duration::from_millis(1500);
        let all = now_at(later);
        let a = all.iter().find(|s| s.name == "t-feed-a").unwrap();
        assert_eq!((a.ttl_s, &a.payload), (60, &json!({"n": 2})), "the newest");
        assert!(a.age_ms >= 1500, "{}", a.age_ms);
        assert!(all.iter().any(|s| s.name == "t-feed-b"));
        assert!(keep("Bad", 1, json!({})).is_err());
        assert!(!now().iter().any(|s| s.name == "Bad"));
        let wire = serde_json::to_value(&first).unwrap();
        let mut keys: Vec<&str> = wire.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["ageMs", "name", "payload", "ttlS"]);
    }

    #[test]
    fn all_but_the_widgets_fed_are_let_go_of() {
        // A map of its own: the feed is the process's, and other tests' own.
        let kept = |p: Value| Kept { ttl_s: 0, at: Instant::now(), payload: p };
        let mut all: BTreeMap<String, Kept> =
            ["inbox", "clock", "agenda", "desk"].iter().map(|n| ((*n).to_owned(), kept(json!({"n": n})))).collect();
        let fed: Vec<String> = ["clock", "desk", "weather"].iter().map(|n| (*n).to_owned()).collect();
        assert_eq!(keep_only_in(&mut all, &fed), ["agenda", "inbox"]);
        assert_eq!(all.keys().collect::<Vec<_>>(), ["clock", "desk"]);
        assert_eq!(all["desk"].payload, json!({"n": "desk"}), "what is fed is kept as it was");
        assert_eq!(keep_only_in(&mut all, &fed), Vec::<String>::new(), "nothing more to let go of");
        assert_eq!(keep_only_in(&mut all, &[]), ["clock", "desk"]);
        assert!(all.is_empty());
    }

    #[test]
    fn what_the_brain_feeds_is_kept_as_widgets_names_only() {
        let names = |all: &[&str]| all.iter().map(|n| (*n).to_owned()).collect::<Vec<String>>();
        assert_eq!(fed_names(&names(&["weather", "Clock", "", "desk"])), Some(names(&["weather", "desk"])));
        let many: Vec<String> = (0..20).map(|i| format!("w{i}")).collect();
        assert_eq!(fed_names(&many), Some(many[..MAX_WIDGETS].to_vec()));
        assert_eq!(fed_names(&[]), None, "none asked for: nothing said of what it would feed");
        assert_eq!(fed_names(&names(&["Clock"])), None);
    }

    /// Settings hears how they stand, on the page's keys (src/control/api.ts
    /// reads the fixture's sample), and never what one says.
    #[test]
    fn how_they_stand_is_the_wire_contract_without_a_payload() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["events"]["widgetStates"], STATES_EVENT);
        let seen = |name: &str, ttl_s, age_ms| Seen { name: name.into(), ttl_s, age_ms, payload: json!({"secret": name}) };
        let said = States {
            fed: Some(vec!["clock".into(), "weather".into(), "desk".into()]),
            heard: [seen("clock", 120, 30_000), seen("desk", 0, 900_000)].into_iter().map(stands).collect(),
        };
        let wire = serde_json::to_value(&said).unwrap();
        assert_eq!(wire, fixture["widgetStatesSample"]);
        assert!(!wire.to_string().contains("secret"));
        assert_eq!(serde_json::to_value(States { fed: None, heard: vec![] }).unwrap(), json!({"fed": null, "heard": []}));
    }

    /// The one test that sets what is fed: the state is the process's.
    #[test]
    fn what_is_fed_is_told_from_the_brains_last_word() {
        assert_eq!(states().fed, None, "nothing before it has said");
        keep("t-feed-c", 60, json!({"n": 1})).unwrap();
        let fed: Vec<String> = ["clock", "t-feed-a", "t-feed-b", "t-feed-c"].iter().map(|n| (*n).to_owned()).collect();
        keep_only(&fed);
        let now = states();
        assert_eq!(now.fed, Some(fed));
        let c = now.heard.iter().find(|s| s.name == "t-feed-c").unwrap();
        assert_eq!(c.ttl_s, 60);
        assert!(c.age_ms < 60_000, "{}", c.age_ms);
        // The brain gone: nothing is fed until the next says, and what was
        // heard is kept.
        assert!(forget_fed(), "there was a word: Settings is told");
        let gone = states();
        assert_eq!(gone.fed, None);
        assert!(gone.heard.iter().any(|s| s.name == "t-feed-c"));
        assert!(!forget_fed(), "said once, however long it is gone");
    }
}
