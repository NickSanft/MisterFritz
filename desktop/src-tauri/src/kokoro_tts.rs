// Lifted in part from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora Contributors),
// divora-core/src/tts/kokoro.rs and divora-core/src/tts/mod.rs at 62ed6a5. See desktop/LICENSES/DivoraVoiceMod.txt.
//! His voice (plan 14, PR 10): Kokoro on the CPU, from the files
//! Settings › Voice fetches (voice_fetch.rs), or `scripts/fetch_voice.py`,
//! into `%APPDATA%\com.divora.fritz\tts\`.
//!
//! Text → espeak-ng IPA (`tts_phonemize`) → Kokoro's token ids
//! (`tts_tokens`) → Kokoro's ONNX model with the voice's style vector → mono
//! f32 samples at 24 kHz. DivoraVoice's `StylePack` and `PRESET_VOICES` are
//! lifted as they are, and `infer` without ndarray; the rest is Fritz's own:
//!
//! - **Loaded once, then kept until a quiet spell.** DivoraVoice loads the
//!   model (92 MB, an optimised graph) for every line; Fritz speaks a
//!   sentence at a time, so the session, the vocab and the voice pack stay
//!   loaded after the first (`ENGINE`, one sentence at a time), and are let
//!   go `QUIET` after the last. ONNX Runtime itself stays.
//! - **ONNX Runtime from the data folder only**, by its full path
//!   (`ort::init_from`), never by name: Windows has an older copy of its own
//!   in System32 that `ort` refuses, and `ort` panics when a load by name
//!   fails. And only once Fritz has loaded it himself and asked its version
//!   (`runtime_usable`): `ort::init_from` hangs for good on a DLL it can't
//!   load or won't take. No `ort` call is made before that load has
//!   succeeded.
//! - **Four threads, none spinning** (the owner games on this PC).
//! - **The store it works in is given back after each line** (`giving_back`),
//!   as the brain's is. Kept, it grows to the longest line he has said, some
//!   500 MB after one long sentence.
//! - **A voice it doesn't know is George** (`bm_george`, the default), so a
//!   setting from elsewhere can't leave him silent.
//!
//! Nothing here logs what he says: only how long it was, and how long it
//! took.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use ort::session::{builder::GraphOptimizationLevel, RunOptions, Session};
use ort::value::Tensor;

use crate::tts_phonemize::{PhonemizeError, Phonemizer};
use crate::tts_tokens;

/// Kokoro renders at a fixed 24 kHz.
pub const SAMPLE_RATE: u32 = 24_000;
/// The voice Settings start with, and the one an unknown voice falls back to.
pub const DEFAULT_VOICE: &str = "bm_george";
/// The longest text one call will speak, in characters. The brain sends a
/// sentence at a time, far below this; it only bounds the work one call
/// can ask for.
pub const MAX_TEXT_CHARS: usize = 2_000;
/// Kokoro's threads: four of the owner's 24 cores, so a reply never takes
/// the whole CPU from a game.
const THREADS: usize = 4;
/// How long after he last spoke, or was got ready to, his voice is let go.
/// The brain's own waits as long (quiet_spell.py). Loading it again takes
/// about half a second, and push-to-talk does that while the owner talks.
const QUIET: Duration = Duration::from_secs(600);
/// The most a piece of text given to Kokoro holds, in characters, so its
/// phonemes stay under Kokoro's 510 as a rule (`render` halves one that
/// doesn't). A sentence from the brain is shorter, and is said whole.
const CHUNK_CHARS: usize = 300;

const MODEL_FILE: &str = "kokoro-v1.0.int8.onnx";
/// DivoraVoice's compact `DVTS` voice pack (its preset voices only).
const VOICES_FILE: &str = "voices-divora.bin";
const CONFIG_FILE: &str = "kokoro-config.json";
/// ONNX Runtime's CPU build, out of PyPI's onnxruntime 1.26.0 wheel.
const RUNTIME_FILE: &str = "onnxruntime.dll";
const ESPEAK_FILES: [&str; 3] = ["espeak-ng.exe", "libespeak-ng.dll", "espeak-ng-data/phontab"];

/// Kokoro's `style` vector dimension (the model's `style` input is `[1, 256]`).
const STYLE_DIM: usize = 256;

/// The curated preset voices: `(id, display name, lang)`. Display names are
/// DivoraVoice's; the ids are the voice pack's keys (DivoraVoice's
/// `PRESET_VOICES`, verbatim).
pub const PRESET_VOICES: &[(&str, &str, &str)] = &[
    ("af_heart", "Aria — warm (US)", "en-us"),
    ("af_bella", "Bella — bright (US)", "en-us"),
    ("af_aoede", "Aoede — clear (US)", "en-us"),
    ("am_michael", "Michael — deep (US)", "en-us"),
    ("am_puck", "Puck — lively (US)", "en-us"),
    ("bf_emma", "Emma — soft (UK)", "en-gb"),
    ("bm_george", "George — crisp (UK)", "en-gb"),
];

/// What he says to be heard in a voice (Settings › Voice's *Hear him*).
pub const AUDITION: &str = "Good evening, sir. I trust this voice will do.";

/// Whether `id` is one of the presets.
#[must_use]
pub fn is_preset(id: &str) -> bool {
    PRESET_VOICES.iter().any(|&(p, _, _)| p == id)
}

/// Why he can't speak a line.
#[derive(Debug)]
pub enum TtsError {
    /// These files aren't in the folder yet (Settings › Voice fetches them,
    /// or fetch_voice.py).
    NotInstalled(Vec<&'static str>),
    /// Nothing in the text to say.
    EmptyText,
    /// Longer than `MAX_TEXT_CHARS`.
    TooLong(usize),
    Phonemize(PhonemizeError),
    /// ONNX Runtime or the model couldn't be loaded.
    Runtime(String),
    /// The model couldn't say it.
    Inference(String),
}

impl fmt::Display for TtsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInstalled(missing) => write!(
                f,
                "his voice isn't installed (no {}): fetch it in Settings › Voice",
                missing.join(", ")
            ),
            Self::EmptyText => write!(f, "nothing to say"),
            Self::TooLong(n) => write!(f, "too long to say at once ({n} characters, at most {MAX_TEXT_CHARS})"),
            Self::Phonemize(e) => write!(f, "couldn't read it aloud: {e}"),
            Self::Runtime(e) => write!(f, "his voice couldn't be loaded: {e}"),
            Self::Inference(e) => write!(f, "his voice failed: {e}"),
        }
    }
}

impl From<PhonemizeError> for TtsError {
    fn from(e: PhonemizeError) -> Self {
        Self::Phonemize(e)
    }
}

/// His voice's folder: `tts` in the data folder (a test's own, in a test).
#[must_use]
pub fn dir() -> PathBuf {
    crate::settings::app_dir().join("tts")
}

/// Where each of his voice's files is, in one folder.
#[derive(Debug, Clone)]
pub struct Assets {
    dir: PathBuf,
}

impl Assets {
    #[must_use]
    pub fn in_dir(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf() }
    }

    /// The files that aren't there, by the name voice_fetch.rs and
    /// fetch_voice.py give them (voice_fetch.rs's tests hold the pins to it).
    /// Files only: nothing is opened or loaded.
    #[must_use]
    pub fn missing(&self) -> Vec<&'static str> {
        [MODEL_FILE, VOICES_FILE, CONFIG_FILE, RUNTIME_FILE]
            .into_iter()
            .chain(ESPEAK_FILES)
            .filter(|name| !self.dir.join(name).is_file())
            .collect()
    }

    #[must_use]
    pub fn installed(&self) -> bool {
        self.missing().is_empty()
    }
}

/// Whether his voice's files are all in his folder.
#[must_use]
pub fn installed() -> bool {
    Assets::in_dir(&dir()).installed()
}

/// The voice for `id`, and the language espeak-ng reads it in: `id` if it is
/// one of the presets, else George.
#[must_use]
pub fn voice(id: &str) -> (&'static str, &'static str) {
    let (id, _, lang) = PRESET_VOICES
        .iter()
        .find(|&&(p, _, _)| p == id)
        .or_else(|| PRESET_VOICES.iter().find(|&&(p, _, _)| p == DEFAULT_VOICE))
        .copied()
        .expect("George is a preset");
    (id, lang)
}

/// A parsed Divora voice pack: voice id → `rows × dim` style matrix (one
/// style row per phoneme-token length, `0..rows`).
pub struct StylePack {
    rows: usize,
    dim: usize,
    voices: HashMap<String, Vec<f32>>,
}

impl StylePack {
    /// Parse the compact `DVTS` format: `"DVTS"` · u32 version · u32 voiceCount
    /// · u32 rows · u32 dim, then per voice: u32 nameLen · name (utf8) ·
    /// `rows·dim` f32 (little-endian). `None` on any structural mismatch.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || &bytes[0..4] != b"DVTS" {
            return None;
        }
        let u32_at = |off: usize| -> Option<usize> {
            let s = bytes.get(off..off + 4)?;
            Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
        };
        let _version = u32_at(4)?;
        let n = u32_at(8)?;
        let rows = u32_at(12)?;
        let dim = u32_at(16)?;
        if rows == 0 || dim == 0 {
            return None;
        }
        let count = rows.checked_mul(dim)?;
        let need = count.checked_mul(4)?;
        let mut off = 20usize;
        let mut voices = HashMap::with_capacity(n);
        for _ in 0..n {
            let name_len = u32_at(off)?;
            off += 4;
            let name = std::str::from_utf8(bytes.get(off..off + name_len)?)
                .ok()?
                .to_string();
            off += name_len;
            let raw = bytes.get(off..off + need)?;
            off += need;
            let (quads, _tail) = raw.as_chunks::<4>();
            let data = quads.iter().copied().map(f32::from_le_bytes).collect();
            voices.insert(name, data);
        }
        Some(Self { rows, dim, voices })
    }

    /// The style vector for `voice_id` at phoneme-token length `token_len`
    /// (clamped to the last row). `None` if the voice isn't in the pack.
    #[must_use]
    pub fn style(&self, voice_id: &str, token_len: usize) -> Option<&[f32]> {
        let v = self.voices.get(voice_id)?;
        let row = token_len.min(self.rows - 1);
        let start = row * self.dim;
        v.get(start..start + self.dim)
    }

    /// Whether the pack contains `voice_id`.
    #[must_use]
    pub fn has_voice(&self, voice_id: &str) -> bool {
        self.voices.contains_key(voice_id)
    }
}

/// Run one framed token sequence through Kokoro → 24 kHz f32 samples.
/// `tokens` is the padded `[0, …ids, 0]` sequence; `style` is a
/// [`STYLE_DIM`]-length vector; `speed` is `1.0` for normal rate. Tensors are
/// a shape and a vector each (DivoraVoice builds them with ndarray).
fn infer(session: &mut Session, run: &RunOptions, tokens: &[i64], style: &[f32], speed: f32) -> Result<Vec<f32>, String> {
    if style.len() != STYLE_DIM {
        return Err(format!("a style of {} values, not {STYLE_DIM}", style.len()));
    }
    let e = |e: ort::Error| e.to_string();
    let tok = Tensor::from_array(([1usize, tokens.len()], tokens.to_vec())).map_err(e)?;
    let sty = Tensor::from_array(([1usize, style.len()], style.to_vec())).map_err(e)?;
    let spd = Tensor::from_array(([1usize], vec![speed])).map_err(e)?;
    let inputs = ort::inputs!["tokens" => tok, "style" => sty, "speed" => spd];
    let outputs = session.run_with_options(inputs, run).map_err(e)?;
    let (_, value) = outputs.iter().next().ok_or("the model gave no output")?;
    let (_, samples) = value.try_extract_tensor::<f32>().map_err(e)?;
    Ok(samples.to_vec())
}

/// Kokoro, loaded: kept from the first line he speaks until a quiet spell.
struct Engine {
    session: Session,
    /// What each line is run with (`giving_back`).
    run: RunOptions,
    vocab: HashMap<char, i64>,
    pack: StylePack,
    phonemizer: Phonemizer,
    /// When he last spoke with it, or it was got ready.
    used: Instant,
}

/// The one engine, and the one sentence being spoken: a second waits.
static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
/// Whether a thread waits to let the engine go. Changed with `ENGINE` locked.
static WAITED_ON: AtomicBool = AtomicBool::new(false);
/// ONNX Runtime, opened once a run from the data folder (or why it
/// couldn't be). Never opened while its file is missing.
static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
/// An unknown voice is said once a run, not every sentence.
static WARNED_VOICE: AtomicBool = AtomicBool::new(false);
/// How many times Kokoro was loaded, for the test that it is kept.
#[cfg(test)]
static LOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The engine, waiting for the sentence before. A sentence that panicked
/// (in ONNX Runtime, say) leaves no half-used engine: it is loaded anew.
fn engine() -> MutexGuard<'static, Option<Engine>> {
    ENGINE.lock().unwrap_or_else(|poisoned| {
        ENGINE.clear_poison();
        let mut g = poisoned.into_inner();
        *g = None;
        g
    })
}

/// ONNX Runtime from `dll`, by its full path, once `runtime_usable` has
/// said `ort` can load it. Its first answer stands for the run: `ort` can't
/// load a second.
fn runtime(dll: &Path) -> Result<(), TtsError> {
    runtime_in(&RUNTIME, dll)
}

fn runtime_in(cell: &OnceLock<Result<(), String>>, dll: &Path) -> Result<(), TtsError> {
    cell.get_or_init(|| {
        let opened = (|| {
            let version = runtime_usable(dll)?;
            let env = ort::init_from(dll).map_err(|e| e.to_string())?;
            env.commit();
            Ok::<_, String>(version)
        })();
        // Said once, as it is kept for the run: a path and a version,
        // nothing he says.
        match &opened {
            Ok(version) => tracing::info!("voice: ONNX Runtime {version}"),
            Err(why) => tracing::warn!("voice: ONNX Runtime refused: {why}"),
        }
        opened.map(|_| ())
    })
    .clone()
    .map_err(TtsError::Runtime)
}

/// `dll`'s version, if it is an ONNX Runtime `ort` can use, asked here
/// before `ort` is: `ort::init_from` deadlocks on any failure to load or on
/// a version it refuses (it builds its error through the library it couldn't
/// load, re-entering its own once-lock), so a missing, broken or old DLL, or
/// a PC without the Visual C++ runtime, would hang his voice for good.
/// Kept loaded when it can be used: `ort`'s own load, of the same path, is of
/// this one then, and looks for nothing it needs itself.
#[cfg(windows)]
fn runtime_usable(dll: &Path) -> Result<String, String> {
    use windows::core::s;
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::GetProcAddress;
    let module = opened(dll, crate::brain_host::pack().map(|p| p.python_folder()).as_deref(), &VISUAL_C)?;
    // SAFETY: a library loaded by its full path; it is only asked its
    // version and its API's presence, through the entry point every ONNX
    // Runtime exports, with the signature ort-sys gives it.
    unsafe {
        let checked = (|| {
            let entry = GetProcAddress(module, s!("OrtGetApiBase")).ok_or("it isn't ONNX Runtime (no OrtGetApiBase)")?;
            let entry: unsafe extern "system" fn() -> *const ort::sys::OrtApiBase = std::mem::transmute(entry);
            let base = entry();
            if base.is_null() {
                return Err("it isn't ONNX Runtime (no API base)".to_string());
            }
            let version = std::ffi::CStr::from_ptr(((*base).GetVersionString)()).to_string_lossy().into_owned();
            let mut parts = version.split('.').map(|p| p.parse::<u32>().ok());
            let (major, minor) = (parts.next().flatten(), parts.next().flatten());
            if major != Some(1) || minor.is_none_or(|m| m < ort::MINOR_VERSION) {
                return Err(format!("ONNX Runtime {version} won't do: 1.{} or later is needed", ort::MINOR_VERSION));
            }
            if ((*base).GetApi)(ort::MINOR_VERSION).is_null() {
                return Err(format!("ONNX Runtime {version} has no API {}", ort::MINOR_VERSION));
            }
            Ok(version)
        })();
        if checked.is_err() {
            let _ = FreeLibrary(module);
        }
        checked
    }
}

/// Microsoft's Visual C++ runtime, as far as his voice asks for it: ONNX
/// Runtime all of it, espeak-ng some. Windows doesn't come with it.
#[cfg(windows)]
const VISUAL_C: [&str; 4] = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"];

/// What a PC without it is told, where there is no copy to give him.
#[cfg(windows)]
const NO_VISUAL_C: &str = "it needs Microsoft's Visual C++ runtime, which this PC hasn't. \
    Install “Microsoft Visual C++ Redistributable” (X64) from Microsoft's site, then quit Fritz and start him again";

/// `dll`, loaded from its full path. What it needs is looked for beside it
/// as well. If something isn't on this PC, `needs` are put there out of
/// `from`, which is the folder of his brain's Python: the installer carries
/// them for that. espeak-ng, in the same folder, finds them there too.
#[cfg(windows)]
fn opened(dll: &Path, from: Option<&Path>, needs: &[&str]) -> Result<windows::Win32::Foundation::HMODULE, String> {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::{ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND};
    use windows::Win32::System::LibraryLoader::{LoadLibraryExW, LOAD_WITH_ALTERED_SEARCH_PATH};
    let load = || {
        // SAFETY: a library loaded by its full path, whose pointer outlives
        // the call; the error mode is this thread's own, and put back.
        unsafe {
            // As libloading loads it for ort: with critical errors failed
            // rather than shown, so a damaged DLL is an error, not a "Bad
            // Image" box waiting for a click.
            let mut previous = 0u32;
            let guarded = SetThreadErrorMode(SEM_FAILCRITICALERRORS, &mut previous) != 0;
            let loaded = LoadLibraryExW(&HSTRING::from(dll.as_os_str()), None, LOAD_WITH_ALTERED_SEARCH_PATH);
            if guarded {
                SetThreadErrorMode(previous, std::ptr::null_mut());
            }
            loaded
        }
    };
    let said = |e: windows::core::Error| format!("couldn't load {}: {}", dll.display(), e.message());
    // One of an old Visual C++ may be there without what is asked of it.
    let lacks = |e: &windows::core::Error| [ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND].iter().any(|w| e.code() == w.to_hresult());
    let why = match load() {
        Ok(module) => return Ok(module),
        Err(e) if !lacks(&e) || !dll.is_file() => return Err(said(e)),
        Err(e) => said(e),
    };
    // The page is told what to do about it, the log what happened.
    let put = match from.zip(dll.parent()) {
        Some((from, to)) => put_beside(from, to, needs).map_err(|e| format!("they couldn't be put beside it: {e}")),
        None => Err("there is no brain here to have them from".to_owned()),
    };
    if let Err(e) = put {
        tracing::warn!("voice: {why} (Visual C++'s files, it seems; {e})");
        return Err(NO_VISUAL_C.into());
    }
    tracing::info!("voice: this PC hasn't all of Visual C++'s files, so his brain's are beside his voice now");
    load().map_err(said)
}

/// Copy the files `names` from one folder to another, each whole or not at
/// all. One of an earlier brain's gives way to this one's: it is looked for
/// before the PC's own, and didn't do.
#[cfg(windows)]
fn put_beside(from: &Path, to: &Path, names: &[&str]) -> std::io::Result<()> {
    use std::io::Write;
    for name in names {
        let (its, there) = (std::fs::read(from.join(name))?, to.join(name));
        if std::fs::read(&there).is_ok_and(|had| had == its) {
            continue;
        }
        let part = to.join(format!("{name}.part"));
        let mut file = std::fs::File::create(&part)?;
        file.write_all(&its)?;
        file.sync_all()?;
        drop(file);
        // Something may be looking the new file over.
        crate::voice_fetch::rename(&part, &there)?;
    }
    Ok(())
}

/// SEM_FAILCRITICALERRORS, for SetThreadErrorMode.
#[cfg(windows)]
const SEM_FAILCRITICALERRORS: u32 = 1;

// kernel32's, declared as libloading declares it (the windows crate has it
// only behind a feature of its own).
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
}

#[cfg(not(windows))]
fn runtime_usable(_dll: &Path) -> Result<String, String> {
    Err("his voice is Windows' only".into())
}

/// The voice pack in `bytes`, which must have George, the voice any other
/// falls back to.
fn pack_from(bytes: &[u8]) -> Result<StylePack, TtsError> {
    let pack = StylePack::parse(bytes).ok_or_else(|| TtsError::Runtime("invalid voice pack".into()))?;
    if !pack.has_voice(DEFAULT_VOICE) {
        return Err(TtsError::Runtime(format!("the voice pack has no {DEFAULT_VOICE}")));
    }
    Ok(pack)
}

/// `voice`'s style for `ids`, a sequence framed with a pad at each end:
/// Kokoro selects the style vector by the *unpadded* token length.
fn style_for<'a>(pack: &'a StylePack, voice: &str, ids: &[i64]) -> Option<&'a [f32]> {
    pack.style(voice, ids.len().saturating_sub(2))
}

/// A run that gives ONNX Runtime's working store back as it ends. Once
/// ONNX Runtime is loaded, and not before.
fn giving_back() -> ort::Result<RunOptions> {
    let mut run = RunOptions::new()?;
    run.add_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")?;
    Ok(run)
}

/// Load Kokoro from `dir`: its files checked first, then ONNX Runtime, the
/// vocab, the voice pack and the model.
fn load(dir: &Path) -> Result<Engine, TtsError> {
    let assets = Assets::in_dir(dir);
    let missing = assets.missing();
    if !missing.is_empty() {
        return Err(TtsError::NotInstalled(missing));
    }
    runtime(&dir.join(RUNTIME_FILE))?;
    let config = std::fs::read_to_string(dir.join(CONFIG_FILE))
        .map_err(|e| TtsError::Runtime(format!("read kokoro config: {e}")))?;
    let vocab = tts_tokens::parse_vocab(&config).map_err(|e| TtsError::Runtime(format!("parse kokoro vocab: {e}")))?;
    let pack_bytes =
        std::fs::read(dir.join(VOICES_FILE)).map_err(|e| TtsError::Runtime(format!("read voice pack: {e}")))?;
    let pack = pack_from(&pack_bytes)?;
    let e = |e: ort::Error<_>| TtsError::Runtime(e.to_string());
    let session = Session::builder()
        .map_err(|e| TtsError::Runtime(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(e)?
        .with_intra_threads(THREADS)
        .map_err(e)?
        .with_inter_threads(1)
        .map_err(e)?
        .with_intra_op_spinning(false)
        .map_err(e)?
        .with_inter_op_spinning(false)
        .map_err(e)?
        .commit_from_file(dir.join(MODEL_FILE))
        .map_err(|e| TtsError::Runtime(e.to_string()))?;
    #[cfg(test)]
    LOADS.fetch_add(1, Ordering::SeqCst);
    Ok(Engine {
        session,
        run: giving_back().map_err(|e| TtsError::Runtime(e.to_string()))?,
        vocab,
        pack,
        phonemizer: Phonemizer::from_dir(dir),
        used: Instant::now(),
    })
}

/// Wait until what `kept` holds hasn't been used for `quiet`, then let it go
/// and say whether there was any. A sentence being spoken holds the lock, so
/// it is never let go in the middle of one.
fn let_go_when_quiet<T>(
    kept: &Mutex<Option<T>>,
    waited_on: &AtomicBool,
    used: impl Fn(&T) -> Instant,
    quiet: Duration,
) -> bool {
    loop {
        let left = {
            let mut g = kept.lock().unwrap_or_else(PoisonError::into_inner);
            let left = g.as_ref().map_or(Duration::ZERO, |t| quiet.saturating_sub(used(t).elapsed()));
            if left.is_zero() {
                waited_on.store(false, Ordering::SeqCst);
                return g.take().is_some();
            }
            left
        };
        std::thread::sleep(left);
    }
}

/// A thread to let the engine go, unless there is one. Called with `ENGINE`
/// locked, as an engine is loaded.
fn wait_on_it() {
    if WAITED_ON.swap(true, Ordering::SeqCst) {
        return;
    }
    let started = std::thread::Builder::new().name("voice-quiet".into()).spawn(|| {
        if let_go_when_quiet(&ENGINE, &WAITED_ON, |e| e.used, QUIET) {
            tracing::info!("voice: Kokoro let go, after a quiet spell");
        }
    });
    if let Err(e) = started {
        WAITED_ON.store(false, Ordering::SeqCst);
        tracing::warn!("voice: Kokoro stays loaded: {e}");
    }
}

/// The engine, loaded from `dir` if it isn't yet, and in use from now.
fn loaded<'a>(g: &'a mut MutexGuard<'static, Option<Engine>>, dir: &Path) -> Result<&'a mut Engine, TtsError> {
    if g.is_none() {
        let t = Instant::now();
        **g = Some(load(dir)?);
        tracing::info!(ms = t.elapsed().as_millis() as u64, "voice: Kokoro loaded");
        wait_on_it();
    }
    let engine = g.as_mut().expect("just loaded");
    engine.used = Instant::now();
    Ok(engine)
}

/// A warm on its way, so a run of presses starts one.
static WARMING: AtomicBool = AtomicBool::new(false);
/// How many warms were started, for the test that a run starts one.
#[cfg(test)]
static WARMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Load his voice now, if it isn't loaded, so the first sentence doesn't
/// wait for it.
pub fn warm() -> Result<(), TtsError> {
    loaded(&mut engine(), &dir()).map(|_| ())
}

/// `warm`, on a thread of its own, unless one is on its way: push-to-talk
/// asks it as the owner starts talking, which leaves the time he talks and
/// the brain thinks for Kokoro's load. A sentence asked meanwhile waits for
/// the load rather than loading it again.
pub fn warm_in_background() {
    if WARMING.swap(true, Ordering::SeqCst) {
        return;
    }
    let started = std::thread::Builder::new().name("voice-warm".into()).spawn(|| {
        #[cfg(test)]
        WARMS.fetch_add(1, Ordering::SeqCst);
        if let Err(e) = warm() {
            tracing::debug!("voice: not warmed: {e}");
        }
        WARMING.store(false, Ordering::SeqCst);
    });
    if let Err(e) = started {
        WARMING.store(false, Ordering::SeqCst);
        tracing::warn!("voice: couldn't warm: {e}");
    }
}

/// `text` in voice `voice_id` (George if it isn't one), as 24 kHz mono f32
/// samples: each of its sentences in turn, back to back.
pub fn synthesize(text: &str, voice_id: &str) -> Result<Vec<f32>, TtsError> {
    synthesize_in(&dir(), text, voice_id)
}

fn synthesize_in(dir: &Path, text: &str, voice_id: &str) -> Result<Vec<f32>, TtsError> {
    let chars = text.chars().count();
    if chars > MAX_TEXT_CHARS {
        return Err(TtsError::TooLong(chars));
    }
    let chunks = chunks(text);
    if chunks.is_empty() {
        return Err(TtsError::EmptyText);
    }
    let (id, lang) = voice(voice_id);
    if id != voice_id && !WARNED_VOICE.swap(true, Ordering::Relaxed) {
        tracing::warn!("voice: {:?} isn't one of his voices; {id} speaks", crate::printable(voice_id, 40));
    }
    let t = Instant::now();
    let mut g = engine();
    let engine = loaded(&mut g, dir)?;
    // The pack is DivoraVoice's seven; one it lacks is George's too.
    let id = if engine.pack.has_voice(id) { id } else { DEFAULT_VOICE };
    let mut samples: Vec<f32> = Vec::new();
    let made = chunks.iter().try_for_each(|chunk| render(engine, chunk, lang, id, &mut samples));
    engine.used = Instant::now();
    made?;
    if samples.is_empty() {
        return Err(TtsError::EmptyText);
    }
    tracing::info!(
        chars,
        ms = t.elapsed().as_millis() as u64,
        audio_ms = samples.len() as u64 * 1000 / u64::from(SAMPLE_RATE),
        "voice: spoke"
    );
    Ok(samples)
}

/// The text in the pieces Kokoro is given: the whole of it when it fits,
/// which a sentence from the brain does. DivoraVoice's `split_text` cuts at
/// every stop, and reads "3.50" as "3." and "50", or "e.g. here" as two
/// sentences; so it is only for a text too long to say at once, which is
/// then cut into sentences and words as DivoraVoice cuts it.
/// A piece with no letter or digit in it is nothing to say: espeak-ng reads
/// a lone "!" as "exclamation", a "*" as "asterisk".
fn chunks(text: &str) -> Vec<String> {
    let text = text.trim();
    let pieces = if text.chars().count() <= CHUNK_CHARS {
        vec![text.to_string()]
    } else {
        tts_tokens::split_text(text, CHUNK_CHARS)
    };
    pieces.into_iter().filter(|p| p.chars().any(char::is_alphanumeric)).collect()
}

/// `chunk` said into `out`. Kokoro takes at most 510 phonemes and drops the
/// rest, and a chunk's phonemes can outnumber its characters (numbers,
/// initials), so one that phonemizes longer is halved at the space nearest
/// its middle, each half said in turn; only a single word too long for
/// Kokoro (there is none in English) is cut as DivoraVoice cuts it.
fn render(engine: &mut Engine, chunk: &str, lang: &str, voice: &str, out: &mut Vec<f32>) -> Result<(), TtsError> {
    let phonemes = engine.phonemizer.phonemize(chunk, lang)?;
    if phonemes.chars().count() > tts_tokens::MAX_PHONEME_LENGTH {
        if let Some((first, rest)) = halves(chunk) {
            render(engine, first, lang, voice, out)?;
            return render(engine, rest, lang, voice, out);
        }
    }
    let ids = tts_tokens::phonemes_to_ids(&phonemes, &engine.vocab);
    // Nothing the model knows (a chunk of punctuation): nothing to say.
    if ids.len() <= 2 {
        return Ok(());
    }
    let style = style_for(&engine.pack, voice, &ids).ok_or_else(|| TtsError::Inference("style lookup failed".into()))?;
    out.extend(infer(&mut engine.session, &engine.run, &ids, style, 1.0).map_err(TtsError::Inference)?);
    Ok(())
}

/// `text` cut at the space nearest its middle (by characters), both halves
/// trimmed and neither empty; `None` when it has no such space.
fn halves(text: &str) -> Option<(&str, &str)> {
    let middle = text.chars().count() / 2;
    text.char_indices()
        .enumerate()
        .filter(|&(_, (_, c))| c.is_whitespace())
        .min_by_key(|&(n, _)| n.abs_diff(middle))
        .map(|(_, (at, c))| (text[..at].trim(), text[at + c.len_utf8()..].trim()))
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
}

/// Samples as the page takes them: f32, little-endian, back to back (a
/// Float32Array over the ArrayBuffer `ipc::Response` gives it).
#[must_use]
pub fn le_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic pack: 1 voice "x", rows=2, dim=3.
    fn synth_pack() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"DVTS");
        b.extend_from_slice(&1u32.to_le_bytes()); // version
        b.extend_from_slice(&1u32.to_le_bytes()); // voice count
        b.extend_from_slice(&2u32.to_le_bytes()); // rows
        b.extend_from_slice(&3u32.to_le_bytes()); // dim
        b.extend_from_slice(&1u32.to_le_bytes()); // name_len
        b.extend_from_slice(b"x");
        for f in [0.0f32, 1.0, 2.0, 10.0, 11.0, 12.0] {
            b.extend_from_slice(&f.to_le_bytes());
        }
        b
    }

    #[test]
    fn parse_indexes_rows_and_clamps() {
        let p = StylePack::parse(&synth_pack()).unwrap();
        assert!(p.has_voice("x"));
        assert_eq!(p.style("x", 0).unwrap(), &[0.0, 1.0, 2.0]);
        assert_eq!(p.style("x", 1).unwrap(), &[10.0, 11.0, 12.0]);
        // Beyond the last row clamps to it.
        assert_eq!(p.style("x", 99).unwrap(), &[10.0, 11.0, 12.0]);
        assert!(p.style("missing", 0).is_none());
    }

    /// A pack of `voices`, `rows` rows of `dim` values, each value its row
    /// times ten plus its column.
    fn pack_of(voices: &[&str], rows: u32, dim: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"DVTS");
        for n in [1, voices.len() as u32, rows, dim] {
            b.extend_from_slice(&n.to_le_bytes());
        }
        for v in voices {
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            for r in 0..rows {
                for c in 0..dim {
                    b.extend_from_slice(&((r * 10 + c) as f32).to_le_bytes());
                }
            }
        }
        b
    }

    #[test]
    fn a_pack_must_have_george() {
        let p = pack_from(&pack_of(&["af_heart", "bm_george"], 2, 3)).expect("George is in it");
        assert!(p.has_voice("af_heart") && p.has_voice("bm_george"));
        match pack_from(&pack_of(&["af_heart"], 2, 3)) {
            Err(TtsError::Runtime(e)) => assert_eq!(e, "the voice pack has no bm_george"),
            other => panic!("{:?}", other.map(|_| ())),
        }
        assert!(matches!(pack_from(b"DVTS"), Err(TtsError::Runtime(e)) if e == "invalid voice pack"));
    }

    #[test]
    fn the_style_is_picked_by_the_unpadded_length() {
        let p = pack_from(&pack_of(&["bm_george"], 4, 1)).unwrap();
        // One token between the pads: row 1.
        assert_eq!(style_for(&p, "bm_george", &[0, 5, 0]), Some(&[10.0][..]));
        assert_eq!(style_for(&p, "bm_george", &[0, 5, 6, 0]), Some(&[20.0][..]));
        // Just the pads: row 0; past the last row: the last.
        assert_eq!(style_for(&p, "bm_george", &[0, 0]), Some(&[0.0][..]));
        assert_eq!(style_for(&p, "bm_george", &[0, 1, 2, 3, 4, 5, 6, 0]), Some(&[30.0][..]));
        assert_eq!(style_for(&p, "bm_george", &[]), Some(&[0.0][..]));
        assert_eq!(style_for(&p, "af_heart", &[0, 5, 0]), None);
    }

    fn cases() -> serde_json::Value {
        serde_json::from_str(include_str!("../voice-cases.json")).unwrap()
    }

    /// The brain says it as the desk does (kokoro_voice.py, plan 23's R40):
    /// voice-cases.json holds both to it.
    #[test]
    fn the_brain_says_it_the_same() {
        let cases = cases();
        for (name, ours) in [
            ("sampleRate", SAMPLE_RATE as usize),
            ("maxTextChars", MAX_TEXT_CHARS),
            ("chunkChars", CHUNK_CHARS),
            ("threads", THREADS),
            ("styleDim", STYLE_DIM),
        ] {
            assert_eq!(cases[name], ours, "{name}");
        }
        assert_eq!(cases["files"], serde_json::json!([MODEL_FILE, VOICES_FILE, CONFIG_FILE]));
        #[cfg(windows)]
        assert_eq!(cases["visualC"], serde_json::json!(VISUAL_C));
        assert_eq!(cases["defaultVoice"], DEFAULT_VOICE);
        let voices = cases["voices"].as_object().unwrap();
        assert_eq!(voices.len(), PRESET_VOICES.len());
        for (id, _, lang) in PRESET_VOICES {
            assert_eq!(voices[*id], *lang, "{id}");
        }
        let pieces = cases["chunks"].as_array().unwrap();
        assert!(pieces.len() > 10);
        for case in pieces {
            let wanted: Vec<String> = serde_json::from_value(case["pieces"].clone()).unwrap();
            assert_eq!(chunks(case["text"].as_str().unwrap()), wanted, "{case}");
        }
        let cut = cases["halves"].as_array().unwrap();
        assert!(cut.len() > 10);
        for case in cut {
            let wanted: Option<(String, String)> = serde_json::from_value(case["halves"].clone()).unwrap();
            let ours = halves(case["text"].as_str().unwrap()).map(|(a, b)| (a.to_string(), b.to_string()));
            assert_eq!(ours, wanted, "{case}");
        }
        for case in cases["styleRow"].as_array().unwrap() {
            let rows = case["rows"].as_u64().unwrap() as u32;
            let pack = pack_from(&pack_of(&["bm_george"], rows, 1)).unwrap();
            let ids = vec![0; case["ids"].as_u64().unwrap() as usize];
            let row = case["row"].as_u64().unwrap() as f32;
            assert_eq!(style_for(&pack, "bm_george", &ids), Some(&[row * 10.0][..]), "{case}");
        }
    }

    /// The same words, the same phonemes, the same tokens, and sound of the
    /// same length, though the brain's ONNX Runtime is another version. Needs
    /// the fetched files, as `he_speaks` does.
    #[test]
    #[ignore = "needs the fetched voice (FRITZ_TTS_TEST_DIR)"]
    fn the_brain_really_says_it_the_same() {
        let dir = PathBuf::from(std::env::var_os("FRITZ_TTS_TEST_DIR").expect("FRITZ_TTS_TEST_DIR"));
        let vocab = tts_tokens::parse_vocab(&std::fs::read_to_string(dir.join(CONFIG_FILE)).unwrap()).unwrap();
        let phonemizer = Phonemizer::from_dir(&dir);
        for case in cases()["spoken"].as_array().unwrap() {
            let (id, lang) = voice(case["voice"].as_str().unwrap());
            let text = case["text"].as_str().unwrap();
            let phonemes = phonemizer.phonemize(text, lang).unwrap();
            assert_eq!(phonemes, case["phonemes"].as_str().unwrap(), "{text}");
            let ids: Vec<i64> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tts_tokens::phonemes_to_ids(&phonemes, &vocab), ids, "{text}");
            assert_eq!(synthesize_in(&dir, text, id).unwrap().len() as u64, case["samples"], "{text}");
        }
    }

    #[test]
    fn a_sentence_that_fits_is_said_whole() {
        for s in [
            "It costs 3.50 pounds, e.g. at the shop.",
            "Version 2.0 is out! Shall I install it?",
            "Well\u{2026} I suppose so.",
        ] {
            assert_eq!(chunks(s), [s], "{s}");
        }
        assert_eq!(chunks("  Good evening, sir.\n"), ["Good evening, sir."]);
        assert!(chunks(" \n ").is_empty());
        // Nothing with no letter or digit in it: espeak-ng would name it.
        for nothing in ["... !?", "!", "*", "#", "\u{2014}", "( )"] {
            assert!(chunks(nothing).is_empty(), "{nothing:?}");
        }
        for something in ["Hm...", "100%", "\u{3b1}!", "\u{4f60}\u{597d}"] {
            assert_eq!(chunks(something), [something], "{something:?}");
        }
        // A long text's pieces of punctuation alone are left out too.
        let long = format!("{} !!! {}", "word ".repeat(70), "word ".repeat(70));
        assert!(chunks(&long).iter().all(|p| p.chars().any(char::is_alphanumeric)));
        let fits = "a".repeat(CHUNK_CHARS);
        assert_eq!(chunks(&fits), [fits.as_str()]);
    }

    #[test]
    fn a_text_too_long_is_cut_into_sentences_and_words() {
        let sentence = "This is one of many sentences in a long reply, sir. ";
        let long = sentence.repeat(12);
        let pieces = chunks(&long);
        assert!(pieces.len() > 1);
        assert!(pieces.iter().all(|p| p.chars().count() <= CHUNK_CHARS), "{pieces:?}");
        let words = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(words(&pieces.join(" ")), words(&long), "nothing lost");
    }

    #[test]
    fn halves_cut_at_the_space_nearest_the_middle() {
        assert_eq!(halves("one two three four"), Some(("one two", "three four")));
        assert_eq!(halves("a b"), Some(("a", "b")));
        assert_eq!(halves("caf\u{e9} au lait, s'il vous pla\u{ee}t"), Some(("caf\u{e9} au lait,", "s'il vous pla\u{ee}t")));
        for none in ["word", "", " ", " x", "x "] {
            assert_eq!(halves(none), None, "{none:?}");
        }
    }

    #[test]
    fn parse_rejects_bad_input() {
        assert!(StylePack::parse(b"XXXXxxxxxxxxxxxxxxxx").is_none());
        assert!(StylePack::parse(b"DV").is_none());
        assert!(StylePack::parse(&[]).is_none());
        // A pack cut short, or with no rows, is no pack.
        let p = synth_pack();
        assert!(StylePack::parse(&p[..p.len() - 1]).is_none());
        let mut no_rows = p.clone();
        no_rows[12..16].copy_from_slice(&0u32.to_le_bytes());
        assert!(StylePack::parse(&no_rows).is_none());
    }

    fn scratch(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("tts-test-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn every_file_is_needed_and_named_as_the_fetcher_names_it() {
        let d = scratch("assets");
        let a = Assets::in_dir(&d);
        let all = [
            "kokoro-v1.0.int8.onnx",
            "voices-divora.bin",
            "kokoro-config.json",
            "onnxruntime.dll",
            "espeak-ng.exe",
            "libespeak-ng.dll",
            "espeak-ng-data/phontab",
        ];
        assert_eq!(a.missing(), all);
        std::fs::create_dir_all(d.join("espeak-ng-data")).unwrap();
        for (i, name) in all.iter().enumerate() {
            assert!(!a.installed(), "{name} and after are missing");
            std::fs::write(d.join(name), b"x").unwrap();
            assert_eq!(a.missing(), all[i + 1..]);
        }
        assert!(a.installed());
        // A folder by a file's name is not the file.
        std::fs::remove_file(d.join("onnxruntime.dll")).unwrap();
        std::fs::create_dir(d.join("onnxruntime.dll")).unwrap();
        assert_eq!(a.missing(), ["onnxruntime.dll"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn missing_files_say_so_before_anything_is_loaded() {
        let d = scratch("missing");
        match synthesize_in(&d, "Good evening, sir.", DEFAULT_VOICE) {
            Err(TtsError::NotInstalled(missing)) => assert_eq!(missing.len(), 7),
            other => panic!("expected NotInstalled, got {other:?}"),
        }
        assert!(RUNTIME.get().is_none(), "ONNX Runtime isn't opened for a folder without it");
        assert!(engine().is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A warm with no voice to load says so and is done, so the next press
    /// can warm again; a run of them starts one at a time.
    #[test]
    fn a_warm_without_his_voice_ends_and_can_come_again() {
        assert!(matches!(warm(), Err(TtsError::NotInstalled(_))), "a test's own folder has no voice");
        let ended = || {
            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            while WARMING.load(Ordering::SeqCst) {
                assert!(Instant::now() < deadline, "the warm never ended");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        // One on its way: a press now starts none.
        ended();
        let before = WARMS.load(Ordering::SeqCst);
        WARMING.store(true, Ordering::SeqCst);
        warm_in_background();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(WARMS.load(Ordering::SeqCst), before, "none while one is on its way");
        WARMING.store(false, Ordering::SeqCst);
        warm_in_background();
        ended();
        assert_eq!(WARMS.load(Ordering::SeqCst), before + 1);
        assert!(engine().is_none());
        assert!(RUNTIME.get().is_none(), "nothing to load: ONNX Runtime isn't opened");
    }

    #[test]
    fn text_is_checked_before_the_engine() {
        let d = scratch("text");
        assert!(matches!(synthesize_in(&d, "   \n ", DEFAULT_VOICE), Err(TtsError::EmptyText)));
        let long = "a".repeat(MAX_TEXT_CHARS + 1);
        assert!(matches!(synthesize_in(&d, &long, DEFAULT_VOICE), Err(TtsError::TooLong(n)) if n == MAX_TEXT_CHARS + 1));
        // At the limit, it goes on (to the missing files here).
        let most = "a".repeat(MAX_TEXT_CHARS);
        assert!(matches!(synthesize_in(&d, &most, DEFAULT_VOICE), Err(TtsError::NotInstalled(_))));
        // Characters, not bytes.
        let wide = "é".repeat(MAX_TEXT_CHARS);
        assert!(matches!(synthesize_in(&d, &wide, DEFAULT_VOICE), Err(TtsError::NotInstalled(_))));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_unknown_voice_is_george() {
        assert_eq!(voice("bm_george"), ("bm_george", "en-gb"));
        assert_eq!(voice("af_heart"), ("af_heart", "en-us"));
        assert_eq!(voice("bf_emma"), ("bf_emma", "en-gb"));
        for unknown in ["", "first", "BM_GEORGE", "bm_george ", "../x"] {
            assert_eq!(voice(unknown), ("bm_george", "en-gb"), "{unknown:?}");
        }
        assert!(PRESET_VOICES.iter().any(|&(id, _, _)| id == DEFAULT_VOICE));
    }

    /// Settings' default voice is his default here.
    #[test]
    fn settings_start_with_his_default_voice() {
        assert_eq!(crate::settings::Settings::default().audio.tts_voice, DEFAULT_VOICE);
    }

    #[test]
    fn samples_go_to_the_page_as_little_endian_f32() {
        let bytes = le_bytes(&[0.0, 1.0, -0.5]);
        assert_eq!(bytes.len(), 12);
        assert_eq!(&bytes[4..8], &1.0f32.to_le_bytes());
        assert_eq!(f32::from_le_bytes(bytes[8..12].try_into().unwrap()), -0.5);
        assert!(le_bytes(&[]).is_empty());
    }

    #[test]
    fn the_errors_say_what_to_do() {
        let e = TtsError::NotInstalled(vec!["onnxruntime.dll", "espeak-ng.exe"]);
        assert_eq!(
            e.to_string(),
            "his voice isn't installed (no onnxruntime.dll, espeak-ng.exe): fetch it in Settings › Voice"
        );
        assert!(TtsError::TooLong(2001).to_string().contains("2001"));
    }

    /// ONNX Runtime is opened in one place only, by its full path from the
    /// data folder: never by name (which would find Windows' own, too old,
    /// and panic), and never before the files are checked.
    #[test]
    fn onnx_runtime_is_opened_only_by_its_full_path() {
        let all = include_str!("kokoro_tts.rs").replace('\r', "");
        let src = &all[..all.find(concat!("#[cfg(test)]\nmod ", "tests {")).unwrap()];
        assert_eq!(src.matches(concat!("ort::init", "_from(")).count(), 1);
        assert!(src.contains(concat!("runtime(&dir.join(", "RUNTIME_FILE))?;")));
        assert!(src.contains(concat!("let env = ort::init", "_from(dll)")), "the path it is given, nothing else");
        // And only once runtime_usable has said ort can load it: ort hangs on
        // a load that fails.
        let init = src.find(concat!("ort::init", "_from(dll)")).unwrap();
        let usable = src.find(concat!("let version = runtime", "_usable(dll)?;")).unwrap();
        assert!(usable < init);
        assert_eq!(src.matches(concat!("runtime", "_usable(dll)?")).count(), 1);
        assert!(!src.contains(concat!("ORT_DYLIB", "_PATH")), "no load by an environment variable");
        assert!(!src.contains(concat!("ort::", "init()")));
        // In load, the files come first, then the runtime, then the session.
        let load = &src[src.find(concat!("fn ", "load(")).unwrap()..];
        let files = load.find(concat!("assets.", "missing()")).unwrap();
        let rt = load.find(concat!("runtime(", "&dir")).unwrap();
        let session = load.find(concat!("Session::", "builder()")).unwrap();
        assert!(files < rt && rt < session);
        assert_eq!(src.matches(concat!("Session::", "builder()")).count(), 1);
    }

    /// `f`'s answer, and what it logged on this thread.
    fn logged<T>(f: impl FnOnce() -> T) -> (T, String) {
        use std::sync::Arc;
        #[derive(Clone)]
        struct Buf(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf(Arc::new(Mutex::new(Vec::new())));
        let w = buf.clone();
        let subscriber = tracing_subscriber::fmt().with_writer(move || w.clone()).finish();
        let out = tracing::subscriber::with_default(subscriber, f);
        let text = String::from_utf8_lossy(&buf.0.lock().unwrap()).into_owned();
        (out, text)
    }

    /// A runtime `ort` couldn't load is refused at once and never handed to
    /// it (its init_from hangs on one). Each is tried on a thread with a
    /// cell of its own, so a hang fails this test rather than the run, and
    /// the run's own runtime is left alone.
    #[test]
    fn a_runtime_that_cant_be_used_is_refused_without_hanging() {
        let d = scratch("badrt");
        std::fs::write(d.join("fake.dll"), b"not a dll at all").unwrap();
        let mut cases = vec![
            (d.join("missing.dll"), "couldn't load"),
            (d.join("fake.dll"), "couldn't load"),
            (PathBuf::from(r"C:\Windows\System32\kernel32.dll"), "isn't ONNX Runtime"),
        ];
        // Windows' own, where it has one (1.17 on the owner's PC), is too old.
        let inbox = PathBuf::from(r"C:\Windows\System32\onnxruntime.dll");
        if inbox.is_file() {
            cases.push((inbox, "won't do: 1.24 or later is needed"));
        }
        for (dll, want) in cases {
            let (tx, rx) = std::sync::mpsc::channel();
            let p = dll.clone();
            std::thread::spawn(move || {
                // Twice on one cell, as every sentence asks: the same
                // answer, and said once.
                let cell = OnceLock::new();
                let _ = tx.send(logged(|| {
                    let first = runtime_in(&cell, &p).map_err(|e| e.to_string());
                    let again = runtime_in(&cell, &p).map_err(|e| e.to_string());
                    assert_eq!(first, again);
                    first
                }));
            });
            let (got, log) = rx
                .recv_timeout(std::time::Duration::from_secs(20))
                .unwrap_or_else(|_| panic!("{dll:?}: hung"));
            let err = got.expect_err("refused");
            assert!(err.contains(want), "{dll:?}: {err}");
            // And the log says why, once.
            assert_eq!(log.matches("voice: ONNX Runtime refused:").count(), 1, "{log}");
            assert!(log.contains(want), "{log}");
        }
        assert_eq!(ort::MINOR_VERSION, 24, "the api-24 feature");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// On a PC without Microsoft's Visual C++ files he was silent, and all
    /// that was said was that a file which is there couldn't be found. One of
    /// those files stands in for ONNX Runtime: changed to ask for another by
    /// a name no PC has.
    #[cfg(windows)]
    #[test]
    fn what_a_pc_hasnt_of_visual_c_is_put_beside_his_voice() {
        use windows::Win32::Foundation::FreeLibrary;
        let system = Path::new(r"C:\Windows\System32");
        let (asks, asked) = (system.join("msvcp140_1.dll"), system.join("msvcp140.dll"));
        if !asks.is_file() || !asked.is_file() {
            return eprintln!("this PC has no Visual C++ to try it with");
        }
        let d = scratch("visualc");
        let (voice, pack) = (d.join("tts"), d.join("python"));
        std::fs::create_dir_all(&voice).unwrap();
        std::fs::create_dir_all(&pack).unwrap();
        let mut bytes = std::fs::read(asks).unwrap();
        let at: Vec<usize> = (0..bytes.len() - 12).filter(|&i| bytes[i..i + 12].eq_ignore_ascii_case(b"msvcp140.dll")).collect();
        assert!(!at.is_empty(), "it asks for the other");
        for i in at {
            bytes[i..i + 12].copy_from_slice(b"fritz140.dll");
        }
        let dll = voice.join("asks.dll");
        std::fs::write(&dll, bytes).unwrap();
        let needs = ["fritz140.dll"];
        // Nothing to have it from; or a pack that hasn't got it either.
        for from in [None, Some(pack.as_path())] {
            let (refused, log) = logged(|| opened(&dll, from, &needs));
            let said = refused.unwrap_err();
            assert!(said.contains("Visual C++ Redistributable") && !said.contains("asks.dll"), "{said}");
            assert!(log.contains("couldn't load") && log.contains("asks.dll"), "{log}");
        }
        std::fs::copy(asked, pack.join("fritz140.dll")).unwrap();
        let module = opened(&dll, Some(&pack), &needs).expect("with his brain's");
        let mut names: Vec<_> = std::fs::read_dir(&voice).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["asks.dll", "fritz140.dll"], "and nothing half copied");
        // SAFETY: loaded just now, and nothing of it is used.
        unsafe { FreeLibrary(module) }.unwrap();
        // There from now on: found beside it, with nothing to have it from.
        let module = opened(&dll, None, &needs).expect("it is beside it");
        // SAFETY: as above.
        unsafe { FreeLibrary(module) }.unwrap();
        // One of an earlier brain's, which would be found first for good.
        std::fs::write(voice.join("fritz140.dll"), "old, or damaged").unwrap();
        opened(&dll, None, &needs).expect_err("it won't do");
        let own = std::fs::read(pack.join("fritz140.dll")).unwrap();
        put_beside(&pack, &voice, &needs).unwrap();
        assert!(std::fs::read(voice.join("fritz140.dll")).unwrap() == own, "this brain's");
        // The same one is left alone.
        let written = || std::fs::metadata(voice.join("fritz140.dll")).unwrap().modified().unwrap();
        let before = written();
        put_beside(&pack, &voice, &needs).unwrap();
        assert_eq!(written(), before);
        // And his real one is given his brain's folder to have them from.
        let src = include_str!("kokoro_tts.rs");
        assert!(src.contains(concat!("opened(dll, crate::brain_host::pack().map(|p| p.python_", "folder()).as_deref(), &VISUAL_C)?;")));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Settings › Voice's *Hear him* takes one of these, and nothing else.
    #[test]
    fn a_preset_is_known_by_its_id() {
        assert!(PRESET_VOICES.iter().all(|(id, _, _)| is_preset(id)) && is_preset(DEFAULT_VOICE));
        for no in ["", "George", "bm_george ", "bm_fable", "BM_GEORGE"] {
            assert!(!is_preset(no), "{no:?}");
        }
        assert!(AUDITION.chars().count() < MAX_TEXT_CHARS);
    }

    /// Kokoro's session is built with four threads, none spinning (the
    /// owner games on this PC), and the graph optimised: read from the
    /// source, since only the real model can run it.
    #[test]
    fn kokoro_takes_four_threads_and_none_spin() {
        assert_eq!(THREADS, 4);
        let all = include_str!("kokoro_tts.rs").replace('\r', "");
        let src = &all[..all.find(concat!("#[cfg(test)]\nmod ", "tests {")).unwrap()];
        let build = &src[src.find(concat!("Session::", "builder()")).unwrap()..];
        let build = &build[..build.find(concat!(".commit_", "from_file(")).unwrap()];
        for want in [
            concat!(".with_optimization_level(", "GraphOptimizationLevel::Level3)"),
            concat!(".with_intra_threads(", "THREADS)"),
            concat!(".with_inter_threads(", "1)"),
            concat!(".with_intra_op_spinning(", "false)"),
            concat!(".with_inter_op_spinning(", "false)"),
        ] {
            assert_eq!(build.matches(want).count(), 1, "{want}");
        }
    }

    /// Its store is given back after each line. Checked in the source, as
    /// above; `he_speaks` sees what it saves.
    #[test]
    fn each_line_gives_its_store_back() {
        let all = include_str!("kokoro_tts.rs").replace('\r', "");
        let src = &all[..all.find(concat!("#[cfg(test)]\nmod ", "tests {")).unwrap()];
        assert!(src.contains("run.add_config_entry(\"memory.enable_memory_arena_shrinkage\", \"cpu:0\")?;"));
        assert_eq!(src.matches("session.run_with_options(inputs, run)").count(), 1);
        assert!(!src.contains(concat!("session.", "run(")), "none runs without it");
    }

    /// A sentence that panicked leaves the engine unloaded and the lock
    /// whole, so the next sentence loads it anew rather than failing.
    #[test]
    fn a_panic_leaves_no_poisoned_engine() {
        let _ = std::thread::spawn(|| {
            let _g = ENGINE.lock();
            panic!("a sentence panicked");
        })
        .join();
        assert!(engine().is_none());
        assert!(!ENGINE.is_poisoned(), "cleared, so it isn't reloaded at every sentence");
    }

    #[test]
    fn let_go_after_a_quiet_spell_and_not_before() {
        const SPELL: Duration = Duration::from_millis(200);
        assert_eq!(QUIET, Duration::from_secs(600));
        let kept = Mutex::new(Some(Instant::now()));
        let waited_on = AtomicBool::new(true);
        let gone = |quiet| let_go_when_quiet(&kept, &waited_on, |used| *used, quiet);
        std::thread::scope(|s| {
            let gone = s.spawn(|| (gone(SPELL), Instant::now()));
            let mut last = Instant::now();
            for _ in 0..5 {
                std::thread::sleep(SPELL / 4);
                last = Instant::now();
                *kept.lock().unwrap().as_mut().expect("used all along") = last;
            }
            let (gone, at) = gone.join().unwrap();
            assert!(gone && at - last >= SPELL, "{:?} after it was last used", at - last);
        });
        assert!(kept.lock().unwrap().is_none());
        assert!(!waited_on.load(Ordering::SeqCst), "the next one loaded is waited on anew");
        assert!(!gone(SPELL), "nothing to let go of");
        // In the middle of a sentence it waits, and then sees it was used.
        let mut speaking = kept.lock().unwrap();
        *speaking = Some(Instant::now());
        std::thread::scope(|s| {
            let gone = s.spawn(|| (gone(SPELL), Instant::now()));
            std::thread::sleep(SPELL * 2);
            assert!(!gone.is_finished());
            let last = Instant::now();
            *speaking = Some(last);
            drop(speaking);
            let (gone, at) = gone.join().unwrap();
            assert!(gone && at - last >= SPELL);
        });
    }

    /// Every load is waited on, and a sentence is a use of it as it ends,
    /// said or not. In the source, since only the real model can be loaded.
    #[test]
    fn a_load_is_waited_on_and_a_sentence_is_a_use() {
        let all = include_str!("kokoro_tts.rs").replace('\r', "");
        let src = &all[..all.find(concat!("#[cfg(test)]\nmod ", "tests {")).unwrap()];
        let load = &src[src.find("        **g = Some(load(dir)?);").unwrap()..];
        assert!(load[..load.find("    }\n").unwrap()].contains("        wait_on_it();\n"));
        assert!(load[..load.find("\n}\n").unwrap()].contains("    engine.used = Instant::now();\n    Ok(engine)"));
        assert!(src.contains("    engine.used = Instant::now();\n    made?;\n"));
        assert!(src.contains("let_go_when_quiet(&ENGINE, &WAITED_ON, |e| e.used, QUIET)"));
    }

    /// The real thing: the fetched files, ONNX Runtime and Kokoro, a sentence
    /// spoken. Needs the files (`scripts/fetch_voice.py`), so it's
    /// `#[ignore]`d: run with `FRITZ_TTS_TEST_DIR` set to that folder and
    /// `-- --ignored`.
    #[test]
    #[ignore = "needs the fetched voice (FRITZ_TTS_TEST_DIR)"]
    fn he_speaks() {
        let dir = PathBuf::from(std::env::var_os("FRITZ_TTS_TEST_DIR").expect("FRITZ_TTS_TEST_DIR"));
        assert_eq!(runtime_usable(&dir.join(RUNTIME_FILE)).as_deref(), Ok("1.26.0"), "the fetched one will do");
        let t = Instant::now();
        let first = synthesize_in(&dir, "Good evening, sir.", DEFAULT_VOICE).expect("he speaks");
        let cold = t.elapsed();
        let t = Instant::now();
        let second = synthesize_in(&dir, "It is half past nine \u{2014} shall I draw the curtains?", "first")
            .expect("in George's voice");
        let warm = t.elapsed();
        for s in [&first, &second] {
            assert!(s.len() > SAMPLE_RATE as usize / 2, "at least half a second: {}", s.len());
            assert!(s.iter().all(|x| x.is_finite() && x.abs() <= 4.0));
            let rms = (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt();
            assert!(rms > 0.005, "not silence: {rms}");
        }
        eprintln!(
            "cold {cold:?} for {:.2} s, warm {warm:?} for {:.2} s",
            first.len() as f32 / SAMPLE_RATE as f32,
            second.len() as f32 / SAMPLE_RATE as f32
        );
        // Timing can't show it (a longer second sentence can take longer
        // than a short first one with the load), so count the loads.
        assert_eq!(LOADS.load(Ordering::SeqCst), 1, "loaded once, then kept");
        // A sentence that panics leaves no engine, and the next loads anew.
        let _ = std::thread::spawn(|| {
            let _g = ENGINE.lock();
            panic!("a sentence panicked");
        })
        .join();
        assert!(engine().is_none(), "a panicked sentence leaves no engine behind");
        synthesize_in(&dir, "Very good, sir.", DEFAULT_VOICE).expect("loaded anew");
        assert_eq!(LOADS.load(Ordering::SeqCst), 2);
        for nothing in ["...", "... !?", "*"] {
            assert!(matches!(synthesize_in(&dir, nothing, DEFAULT_VOICE), Err(TtsError::EmptyText)), "{nothing}");
        }
        // A sentence whose phonemes outnumber Kokoro's 510 is said in full,
        // in halves, not cut short: as long as its two halves said apart.
        let numbers: Vec<String> = (1..=12).map(|i| (1_000_000 + i * 12_345).to_string()).collect();
        let all = synthesize_in(&dir, &numbers.join(" "), DEFAULT_VOICE).unwrap();
        let first = synthesize_in(&dir, &numbers[..6].join(" "), DEFAULT_VOICE).unwrap();
        let rest = synthesize_in(&dir, &numbers[6..].join(" "), DEFAULT_VOICE).unwrap();
        let (all, apart) = (all.len() as f32, (first.len() + rest.len()) as f32);
        assert!((all / apart - 1.0).abs() < 0.25, "{all} samples whole, {apart} apart");
        // What a long line works in is given back: kept, it is 500 MB.
        *engine() = None;
        synthesize_in(&dir, "Very good, sir.", DEFAULT_VOICE).unwrap();
        let before = private_mb();
        let long = "The rain has not let up since four, sir, and the lamps along the drive are lit, though I should be surprised if anybody came by that way tonight, what with the river where it is and the post road under water";
        let t = Instant::now();
        let said = synthesize_in(&dir, long, DEFAULT_VOICE).unwrap();
        let (took, after) = (t.elapsed(), private_mb());
        eprintln!("{:.1} s of speech in {took:?}; {before} MB before it, {after} after", said.len() as f32 / SAMPLE_RATE as f32);
        assert!(after < before + 100, "{before} MB before one long line, {after} after");
        // After a quiet spell all of it goes, and round after round no more
        // is left behind.
        let mut left = Vec::new();
        for _ in 0..4 {
            let held = private_mb();
            assert!(WAITED_ON.load(Ordering::SeqCst), "the one loaded is waited on");
            assert!(let_go_when_quiet(&ENGINE, &AtomicBool::new(true), |e| e.used, Duration::from_millis(1)));
            left.push(private_mb());
            let t = Instant::now();
            loaded(&mut engine(), &dir).unwrap();
            let took = t.elapsed();
            synthesize_in(&dir, "Very good, sir.", DEFAULT_VOICE).unwrap();
            eprintln!("{held} MB, {} once let go, loaded again in {took:?}", left[left.len() - 1]);
        }
        assert!(left[0] + 80 < after && left[3] < left[0] + 30, "{after} MB, {left:?} once let go");
    }

    /// What this process holds that is its own, in MB.
    #[cfg(windows)]
    fn private_mb() -> usize {
        // PROCESS_MEMORY_COUNTERS_EX, for K32GetProcessMemoryInfo (the
        // windows crate has them behind a feature of their own).
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            size: u32,
            faults: u32,
            sizes: [usize; 8],
            private: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
        }
        let size = std::mem::size_of::<Counters>() as u32;
        let mut held = Counters { size, ..Default::default() };
        // SAFETY: -1 is this process, and the struct is as large as it says.
        assert_ne!(unsafe { K32GetProcessMemoryInfo(-1, &mut held, size) }, 0);
        held.private >> 20
    }

    #[cfg(not(windows))]
    fn private_mb() -> usize {
        0
    }
}
