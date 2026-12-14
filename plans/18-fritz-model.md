# 18. Fritz's own body: the eldritch butler

[← back to index](README.md) · [plan 14 — why and what](14-desktop-companion.md) · [plan 14 — the build plan](14-desktop-companion-build.md) · [plan 17 — Phase 5](17-desktop-phase-5.md) · [decisions](DECISIONS.md)

_Written 13 December 2026, from an interview with the owner that day and four research passes: the avatar's code, his window and the study scene, the house style, and how to build a VRM and its animations. It comes after plan 17's PR 21 and PR 22 (the owner's order). Its slices are M1–M8 (M for model). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol. Facts from outside the tree were checked the same day against the sources listed at the end._

---

## Goal

Fritz wears a body of his own: a tall, gaunt butler.
- **Clothes:** a black, six-button, double-breasted tailcoat with silver buttons; a Divora-violet vest and cravat; black trousers; white gloves.
- **Face:** none. His head is a smooth void, and glyphs in Divora's sigil style turn where his face would be.

**He shows what he is doing:**
- he reads a tome while he looks something up;
- he writes with a quill;
- he checks a pocket watch;
- he conjures;
- he snaps his fingers for the servants below stairs;
- he hops across the desktop to a widget card to leave a note there.

He also bows, fidgets, listens, and answers moods with his body.

**All of it keeps the desk's rules:**
- one paced loop;
- nothing animated by CSS or `requestAnimationFrame`;
- every motion governed by the owner's motion setting;
- nothing flashes faster than 3 Hz, and glows ease over at least 330 ms;
- nothing moves while he is parked.

## What the owner chose (13 December 2026)

| Question | Answer |
|---|---|
| Head | A smooth dark void, like a tailor's dummy. Glyphs turn in a faintly glowing hollow at its front. |
| Glyphs | New marks in Divora's sigil style: the stroked line icons of `src/divora/sigils/Sigil.tsx`. |
| Glyph glow | Follows the theme's accent (`--indigo`: violet, abyssal cyan or ember amber), as the study circle's core does. |
| Build | Tall and gaunt. |
| Tailcoat | Black, double-breasted, six silver buttons. |
| Neck | A purple cravat, chosen over the suggested wing collar and bow tie. |
| Vest and cravat colour | Divora violet: the `#7C5CF6` family, in a deeper cloth shade. |
| Hands | White gloves. |
| Eldritch touches | Shadow wisps, living coat tails and spectral hands. Not a floating monocle. |
| How he is made | Claude writes Python scripts that build him in Blender with the VRM add-on, checking renders as it goes. The owner reviews the renders. |
| Teleport | He hops to the card, then home. When he can't reach the card, he does it from where he stands. |
| Task animations | Reading, the hop, writing with a quill, a pocket watch, conjuring, and a snap for the work below stairs. |
| Everyday animations | A bow on greeting, idle fidgets (rich motion only), mood gestures and a listening pose. |
| Where he lives | The scripts and the built model are committed as his default body, all rights reserved. The repo is public and has no licence. |
| Order | After plan 17's PR 21 and PR 22. |

## What was verified (13 December 2026)

**His body today.**
- **Where the model comes from.** The page asks the shell for the owner's model (`avatar_vrm`: `avatar.vrmPath`, else `%APPDATA%\com.divora.fritz\avatar\fritz.vrm`, up to 256 MiB). Failing that, it falls back to `desktop/public/placeholder.vrm` (`loadActor` in `src/avatar/main.ts`; `fetchOwnersModel` in `status.ts`).
  - `avatar:reload` swaps models live.
  - The old model is disposed only once the new one is ready.
  - The page tells the shell which model it is wearing, `export` or `placeholder` (`Wearing`, in `status.ts`, `control/api.ts` and `lib.rs`, with tests in `lib.rs`). Settings › Model words it.
- **The owner's `fritz.vrm` is VRoid's stock sample, not a butler.**
  - Meta title *AvatarSample_C*, author VRoid, VRM 0.0, 13.1 MB.
  - 26,988 triangles, 14 MToon materials, 8 spring groups, and eye bones (lookAt type bone).
  - Plan 14's P6, a butler made in VRoid, was never made.
  - While that file is there, it overrides any body the app ships.
- **No animation system.** `VrmActor` drives everything procedurally. There is no `AnimationMixer`, no clip and no gesture system in `src/`. `@pixiv/three-vrm-animation` is not installed: the build plan listed it, but it was never added.
- **What the code asks of a model:**
  - **Bones.** The rest pose lowers `leftUpperArm` and `rightUpperArm` and bends the forearms, starting from a T-pose (`ARM_DOWN`, `FOREARM_BEND`). Breathing moves `chest`, `upperChest`, both shoulders, `hips` and `head`. Each bone is optional.
    - `breathe()` and `look()` set those bones' rotations outright every frame, rather than adding to them.
  - **Expressions, by name.**
    - `blink`, every 2–6 s.
    - `aa`, from the speech level (`lipSync.ts`). `ih ou ee oh` are never driven.
    - The moods (`face.ts`): `happy` at 0.4, `surprised` or `Surprised` at 0.5, `sad` at 0.4.
    - A name the model lacks is skipped silently.
  - **Gaze.**
    - `vrm.lookAt` gets a world target from the cursor, within yaw ±35° and pitch ±20°. The head bone takes 40% of the yaw and 30% of the pitch (`look.ts`).
    - The gaze starts at the head bone plus `EYES_ABOVE_HEAD` (0.07 m), a constant that assumes eyes.
  - **Tint** (`setTint`, `tint.ts`), on MToon materials only:
    - the outline leans 35% toward the theme's `--text-lo`;
    - the accent (`--indigo`) is added to the parametric rim, and a black rim gets fresnel 5;
    - colours an expression owns are laid on again after every update.
  - **Springs and materials.** Spring bones, and each material's own `update(delta)`, run inside `vrm.update(dt)`.
- **A faceless model fails quietly.** Nothing breaks loudly. But blink, speech, moods and gaze all stop showing unless the file binds those expression names to something it has.
- **Framing and the hit shape assume a body that stays still.**
  - `bounds()` is `Box3.setFromObject` over the whole `vrm.scene`, taken again on every resize. A halo, prop or particle inside `vrm.scene` shrinks him in the window. Render layers don't help: neither `bounds()` nor the hit shape's `traverseVisible` honours them.
  - The hit shape (`hitShape.ts`) is measured once, at rest: at most 6 boxes, as fractions of the window. A lean or a reach is not tracked. `placeholder.test.ts` also checks the shape (2–6 boxes, arms under 0.6 of the width, nothing over his head).
  - Because the boxes are fractions, moving the window needs no new shape.
- `placeholder.test.ts` pins the placeholder: its expression list, 7 spring joints, and a height of 1.6–1.9 m.

**The loop and its budget.**
- **One loop.** One `PacedLoop` (setTimeout-paced) runs at 30 fps. It stops while he is parked (hidden, a fullscreen app on his monitor, or the lock screen) and while the display is off.
- **No other animation.** `check-paced.mjs` and `check-no-css-animation.mjs` forbid `requestAnimationFrame`, `setAnimationLoop`, `.animate(`, keyframes and CSS transitions on the avatar, prompt and wallpaper pages. The reason: any of them made Chromium present every vsync, which was the main idle GPU cost.
- **Motion levels** (`src/divora/theme.ts`): functional 0, ambient 0.6, rich 1.
  - Windows' reduced-motion setting forces functional, unless the owner chose otherwise.
  - At 0, the glance, tilt and gaze stop. Blink, breath, mouth and face still move.
- **The only measurement** is the placeholder on the Intel iGPU (`desktop/docs/SPIKE0.md`): animating minus parked is 5.6% (WebView2 4.2%, DWM 1.8%) at 3840×2400, 200%.
  - The sample model's cost was never measured.
  - Spike 0 suggested under 3% on the dGPU, but no threshold was ever agreed.

**What the desk hears about his work.**
- **Server frames:** welcome, state, stt, token, mood, progress, speech, speak, done, error, widget, fed, reminder, gw2_said, ping, pong.
  - The desk does not handle `reminder`.
  - `Reminder` has no `turn_id`, and the turn reducer drops any frame that doesn't match the current turn (`frame()` in `state.ts`).
- **No frame says which tool he is using.**
  - The brain knows: it reads `tool_call['name']` where `mister_fritz.py` sends `TOOL_NOTICES` through `progress_callback`.
  - But `Progress` carries only the notice's text. It is sent once per tool per turn, when the tool is called (not when it ends).
  - Google tools get their notice by service (`google_mcp.NOTICES`, or *Consulting your Google* when no service word matches), only for tools offered to that turn (`per_user`).
  - `progress_callback` takes one argument in all three of its callers (`admin_panel.py`, `main_discord.py`, `companion_api.py`).
- **New fields are safe; new caps are not.**
  - The desk checks only the fields it knows (`shape` in `src/shared/protocol.ts`), so an older desk ignores a new optional field on `progress`.
  - But it checks `server_caps` against the caps it knows (`listOf(oneOf(CAP_VALUES))`), and drops any frame that fails, welcome included (`received` in `companion.ts`). A brain offering a new cap would never welcome an older desk.
- **Only `desk_note` changes a widget card.**
  - It calls `widgets.leave_note`, then `_desk_changed` sends a `desk` widget frame whose note carries an `at`.
  - A `desk` frame also follows every turn (the last exchange). So "a note was added" means the note's `at` changed.
  - Agenda and inbox are read-only Google data, on 5- and 2-minute feeds.

**His window and the study scene.**
- **The avatar window:**
  - 340×640 logical the first time; transparent and always on top;
  - click-through when Locked; not focusable (`WS_EX_NOACTIVATE`); out of Alt-Tab;
  - the top 28% is kept for his bubble (`HEADROOM`).
  - Clicks on him come from a low-level mouse hook, tested against the page's hit boxes.
- **The page can't move its own window.** Its capability grants only `start-dragging` and `start-resize-dragging`. The shell moves the window in two cases today:
  - placing it when the window is built: size, position, read back, up to 3 passes for a DPI change;
  - parking it: a move to (−10000, 0), never a hide. Spike 0 showed this takes no focus.
- **His saved spot** is `settings.avatar.rect`, written every 5 s from `standing()`, which is the live window's bounds while he is shown.
  - `standing()` feeds six things: the saver, the cover watch, the cursor gaze, the prompt's placement, reopening the window, and the study circle.
  - The circle's `shown` is `open && !parked` (`wallpaper::shown`); nothing says "dissolved".
- **The cover watch** (every 1 s) parks him under a fullscreen app on his monitor, or at the lock screen.
- **The study scene:**
  - one opaque webview per monitor, under the desktop icons;
  - Canvas2D at 10 fps (30 while the circle moves);
  - takes no input, and is given nothing that moves a window;
  - follows Fritz from the shell's `wallpaper:fritz {x, y, size, shown}`, easing over 0.25 s, and snapping when he was out of sight.
- **Widget cards** are on the primary monitor only, placed as percentages of its work area with a scale.
  - The scene page reports each card's size (`widget_sizes_seen`), and knows each drawn card's rectangle (`getBoundingClientRect` in `mount.tsx`).
  - **The shell can't yet work out where a card is drawn.** Rust holds only the saved places (`settings.rs`) and a `vertical` flag. The default places, the clamp to 0–99% and the scale bounds live only in TypeScript (`placeOf` and `DEFAULTS` in `wallpaper/widgets/layout.ts`).
- **The pages share no event bus.** Everything goes page → command → shell → `emit_to`.
  - Each new event goes in `wire.fixture.json`, and a Rust test counts them (24 today).
  - The fixture's `commands` block must match the shell's invoke handlers one for one, and `capabilities/avatar.json` lists every avatar command; each command checks its calling window itself (`from_the_avatar`).
- **"Covered" today means a click at one point.** `windows_ext::covered_at` asks whether a window above a given hwnd takes a click at one point; only the mouse hook uses it. A card has no hwnd and is a rectangle, so it doesn't fit.

**Making the model.**
- **The VRM Add-on for Blender** (saturday06; MIT or GPL-3.0), v4.10.5 of 11 November 2026:
  - supports Blender 2.93 to 5.3;
  - has a scripting API (`bpy.ops.export_scene.vrm`; the humanoid map under `vrm_addon_extension.vrm1.humanoid`);
  - covers MToon 1.0, and spring bones with extended colliders and limits;
  - exports VRM Animation (`.vrma`).
- **Headless.** Blender runs scripts without its window (`-b -P script.py --python-exit-code 1`). Whether the add-on's export works that way is not documented: M1 proves it.
- **Without Blender.** `bpy-vrm-format` on PyPI gives the same API on the `bpy` module. But `bpy` 5.3.1 is Python 3.13 only, and about 1.3 GB.
- Neither Blender nor VRoid Studio is installed on the owner's PC.
- **Blender's licence and scripts: unconfirmed.** The plan's reviewer read Blender's licence FAQ as treating distributed scripts that use its Python API as GPL. What is made with Blender (the exported model) is the maker's. blender.org refused automated reads on 13 December 2026 (a bot check), so this is for the owner to confirm (open question 6).
- **The placeholder's generator is no route.** `make_placeholder_vrm.py` (standard library, CC0, 585 lines) writes rigid box and ellipsoid parts with no UVs and no textures. Good as a fixture; not a way to make a real model.

**The glyph face fits VRM 1.0 with no new shader.**
- **UV animation.** MToon 1.0 has `uvAnimationScrollXSpeedFactor`, `uvAnimationScrollYSpeedFactor` and `uvAnimationRotationSpeedFactor` (radians a second, about UV 0.5, 0.5).
  - They are scaled per pixel by `uvAnimationMaskTexture`, and apply to the base, emissive and other textures.
  - three-vrm 3.5.5's `MToonMaterial.update(delta)` advances them (checked in the installed module). `VrmActor` already calls it, through `vrm.update(dt)`.
  - A material has one speed, so rings turning opposite ways must be separate materials.
- **Expression binds.** VRM 1.0 expressions can bind:
  - morph targets;
  - `materialColorBinds`, including `emissionColor`, which three-vrm maps to `emissive`;
  - `textureTransformBinds` (scale and offset).
  - So `blink`, `aa`, the moods and `lookLeft/Right/Up/Down` (lookAt type expression) can drive the glyphs' glow, size and drift, under the names the code already uses.
  - **A bound property is put back every frame.** `expressionManager.update` restores each bound value to its initial one before applying the weights (`clearAppliedWeight` in three-vrm-core 3.5.5). A tint laid on `emissive` before that is lost; laid on after, it must multiply, not replace, or the binds vanish.
  - Texture transforms apply after MToon's UV rotation, and three-vrm scales `repeat` about UV (0, 0). A scale bind that should stay centred needs an offset of (1 − s)/2 in the same bind.
  - `lookAt.offsetFromHeadBone` exists in three-vrm 3.5.5, in the head's own frame, so it turns with the head.

**Animations.**
- **VRMA** (VRMC_vrm_animation 1.0, complete) carries:
  - humanoid rotations and the hips' translation;
  - preset and custom expressions, as node tracks;
  - a look-at target.
  - Only the first animation in a file is read, and non-humanoid nodes are not covered.
- **`@pixiv/three-vrm-animation` 3.6.1.** `VRMAnimationLoaderPlugin` and `createVRMAnimationClip` make a clip, played by an `AnimationMixer` on `vrm.scene`, with `mixer.update(dt)` before `vrm.update(dt)`.
- **Versions.** three-vrm 3.6.0 also added `VRMC_springBone_limit`. Adding the animation package beside three-vrm 3.5.5 would likely duplicate `three-vrm-core`, so both move to 3.6.x together.
- **Motion sources:**
  - Mixamo's raw files may not be redistributed (Adobe's FAQ), so none go in the public repo.
  - CMU's licence says nothing about commercial use.
  - The licence of VRoid's free VRMA was not confirmed.
  - The owner's gestures are bespoke anyway (a tome, a quill, a watch), so they are keyed by script.

**Style.**
- **Tokens.** `tokens.css` (DivoraVoice's, verbatim) has the moods dusk, ink (the house default) and midnight, and the accents brand, abyssal and ember.
  - `--indigo` changes with the accent: `#6D5BF0`, `#4ABDE0` or `#F2A857`.
  - **`#7C5CF6` never changes.** It is `--grad`'s middle stop, `--line-glow`, `--accent-bg` and `--glow-accent`.
- **Sigils:** 67 hand-drawn marks.
  - A 24-unit grid; stroke 1.5 (1/16 of the box); round caps.
  - Rings, ticks and dots; secondary strokes at lower opacity; dashes such as `0.5 3.2` and `2 6`.
  - Fritz's own 8, at the end of the list, are the repo's own. The rest are MIT (DivoraVoiceMod, with its notice kept in `desktop/LICENSES/DivoraVoiceMod.txt`).
- **A void with glyphs is a house pattern already:** the "deep disc with a glowing glyph" (`--core-ink` stays dark in both themes).
- **DivoraVoice's spell circle sets the precedents:**
  - rings turning once in 22 to 120 s; a spark round its orbit in 7 s;
  - pulse rings growing from 0.8 to 1.6 while fading from .7 to 0;
  - spark colours `#7C5CF6`, `#9F7CFF`, `#C9B8FF` and `#EC4899`.
- **Plan 14's rules stand:**
  - no borrowed artwork and no photographic textures;
  - no second palette;
  - nothing flashing faster than 3 Hz, and glows easing over at least 330 ms;
  - the character changes with the theme only through tint (its Q10).

## Design

### The look

A style brief that the scripts build to, and that the renders are reviewed against.

- **Silhouette.** About 1.9 m and eight and a half heads tall, with long forearms and fingers, a narrow waist and high shoulders. The tailcoat cuts away at the front at the waist and falls in two tails to the back of the knee. Even as a flat black shape, he should read as a butler.
- **Head.** A smooth, slightly long egg on a long neck: matte near-black (the `#0d0a16` family), with a rim lit by the theme's accent. Its front is an oval hollow, darker still. The glyphs sit a little below its surface, so they shift against the rim as he turns.
- **Clothes.** MToon, flat colour, with authored shade colours and no photographic textures. The look needs about fourteen flat colours, so they share one palette-atlas material (a small texture of colour swatches, each part's UVs on its swatch) to stay within the material budget.
  - **Tailcoat:** black (`#0e0c10`). Satin-dark lapels, a shade lighter. Six silver buttons (`#c9c6d4`, with a bright shade) in two columns of three.
  - **Vest and cravat:** Divora violet. The vest is a deep cloth shade of `#7C5CF6` (around `#4a3896`), and the cravat a shade brighter, so both read as fabric under the glyphs' glow.
  - **Hands:** white shirt cuffs show at the wrist. White gloves, in `#ECE7F8` (the house's text-hi, not pure white).
  - **Below:** black trousers, and black shoes with a faint shine.
- **Outline and rim.** Outlines near-black and rims black, so `setTint`'s 35% lean and its fresnel rim work as they do today.
- **Wisps.** Thin smoke at the cuffs and the coat's hem, in the accent's colour at low alpha. A few at rest at rich motion; a burst when he hops.
- **Living tails.** Spring bones, plus a slow drift of their own at rich motion: their gravity direction wanders a few degrees over tens of seconds, so they seem to breathe. At ambient and functional they are plain springs. three-vrm exposes each joint's settings; M6 confirms this works.
- **Spectral hands.** A second pair of gloves, see-through and glowing in the accent, that appear for chores.
- **Props:**
  - a dark tome, with a silver sigil on the cover and faintly lit pages;
  - a black quill with a silver nib;
  - a silver pocket watch on a chain to his vest pocket, with glyphs for numerals.

### The glyph face

Three layers sit in the hollow. Each is a flat disc mesh with UVs centred on (0.5, 0.5), with its own MToon material: a black base and an emissive glyph texture.

1. **The outer ring:** twelve glyphs in a band, turning once in about 40 s.
2. **The inner ring:** a dotted ring with cardinal ticks (the grammar of the *settings* sigil), turning the other way once in about 22 s.
3. **The core:** one mark that doesn't turn but drifts toward where he looks. It is new, drawn in the hand of Fritz's own *butler* sigil.

The build script draws the glyphs on the sigil grammar (24-unit cells, stroke 1/16, round caps, lower alpha on the secondary strokes) into one 1024² texture. They are new marks, the repo's own. If any DivoraVoice path is reused, `desktop/LICENSES/DivoraVoiceMod.txt` already covers it, and `desktop/docs/LIFTED.md` lists it.

His expressions are bound to the glyphs, under the names the code already drives. These are VRM 1.0 binds, so they need no code change.

**The glow obeys plan 14's rule** (nothing faster than 3 Hz; glows ease over at least 330 ms). Blink and speech change fast, so they move the glyphs (scale and offset binds) and never their glow. Only the moods change the glow, and they ease in over 330 ms. Every scale bind carries the offset of (1 − s)/2 that keeps it centred.

| Name | What the code does with it | What the glyphs do |
|---|---|---|
| `blink` | Every 2–6 s: 60 ms in, 100 ms out. | The rings draw in a little and back (scale): a flicker of movement, with no change of light. |
| `aa` (and `ih ou ee oh`, the same) | Follows the speech level. | The inner ring swells and the core lifts slightly (scale and offset), with no change of light. |
| `happy` (pleased, 0.4) | While the bubble stands; eases in over 330 ms. | The rings widen a little and brighten. |
| `surprised` (alarmed, 0.5) | While the bubble stands; eases in over 330 ms. | The rings spread out and the core brightens. |
| `sad` (weary, 0.4) | While the bubble stands; eases in over 330 ms. | Everything dims and the core sinks (an offset bind). |
| `lookLeft/Right/Up/Down` | lookAt type expression, from the cursor. | The core drifts toward the cursor (offset binds). The head takes its share as today. |

The face does need four code changes (M3):
- the gaze starts at the file's `lookAt.offsetFromHeadBone` instead of `EYES_ABOVE_HEAD`;
- **the accent multiplies the glow.** The glyph emissive is authored in greyscale, and the moods' binds brighten or dim that grey. After `vrm.update`, a new channel in `setTint` multiplies each glyph material's emissive by `--indigo`. Replacing the colour instead would erase the binds. M1 proves this exact order;
- a mood eases in over 330 ms instead of 300 (`IN_MS` in `face.ts`), for every model;
- each glyph material turns at its authored speed times the motion factor. At functional motion the rings stand still, while blink, speech and moods still show, as the face does today.

### How he is built

- **`desktop/model/` holds the Python scripts for Blender.**
  - `build_fritz.py` and its helpers: body, clothes, head and face, glyph texture, rig and weights, springs, expressions, props.
  - One script per clip, under `anims/`.
  - A `README.md` saying how to run them: `blender -b -P desktop/model/build_fritz.py --python-exit-code 1 -- --out …`.
  - The Blender and add-on versions are pinned in the script, which refuses any others.
- **Output, committed:** `desktop/public/fritz.vrm` (his body) and `desktop/public/anims/*.vrma` (his clips).
  - The repo is public with no licence, so the model and clips are all rights reserved, and `desktop/LICENSES/fritz-model.txt` says so.
  - The file's VRM meta says the same: avatar permission for the author only, no redistribution, no modification, credited as the owner chooses (open question 1).
  - The scripts' own licence waits on open question 6 (Blender and GPL).
- **Load order** (M2):
  1. `avatar.vrmPath`, or `fritz.vrm` in app data: the owner's override, as now;
  2. then `desktop/public/fritz.vrm`;
  3. then `desktop/public/placeholder.vrm`, if that fails.
  - The placeholder stays as the tests' fixture and the last resort.
  - `Wearing` gains a third value for his own body, through `avatar_loaded`, `avatar_model` and Settings › Model's wording, with `lib.rs`'s tests.
  - The owner's VRoid sample keeps overriding him until the owner moves it aside. The app never touches that file.
- **Budgets.** `src/avatar/fritzModel.test.ts` loads the committed file as `placeholder.test.ts` loads the placeholder, and checks:
  - VRM 1.0, with the humanoid bones `VrmActor` uses;
  - the expressions above, plus the props' custom ones;
  - lookAt type expression;
  - MToon on every material;
  - springs with colliders;
  - the placeholder's shape checks (2–6 hit boxes, arms under 0.6 of the width, nothing over his head), which the tails, props and hands could break;
  - at most 30k triangles (the sample has 27k), at most 12 materials, and textures no bigger than 1024². Vitest runs in node, where GLTFLoader can't decode images, so texture sizes are read from the GLB's own bytes;
  - a file of at most 6 MB. The installer bundles `public/`, so it grows by as much.
  - A second test parses each committed `.vrma` against the model and checks it stays inside the rest box.
  - CI never runs Blender.
- **Checking his look.** Two kinds of picture, both in the scratch folder and never committed:
  - Blender's own quick renders, while building;
  - the truth: a dev-only viewer page, `desktop/model/viewer.html`, on the Vite dev server. It loads the file with the app's own three-vrm and MToon. In the browser pane it shows front, side, back and three-quarter stills, and plays clips.
  - It stays out of the build with no config change (`vite.config.ts` lists its inputs explicitly), and out of `check-paced.mjs`'s pages.
  - The owner reviews those stills at each slice.

### His animations

- **Clips** are keyed by bpy scripts and exported as VRMA, so they are reproducible and the repo's own.
  - Each is short (0.6–3 s), and starts and ends near his rest pose.
  - Any glow a clip changes (the conjuring flare, the spectral hands appearing) eases over at least 330 ms; the clip scripts enforce it.
  - Each stays inside his rest frame, because the window frames him at rest and the hit shape is measured at rest. The build measures each clip's reach against the rest box, and CI checks it again (the `.vrma` test above).
- **Runtime** (M4):
  - three-vrm and `@pixiv/three-vrm-animation` move to 3.6.x together.
  - `VrmActor` gets an `AnimationMixer`.
  - **Breath and look become offsets.** Today they set rotations outright, so run after the mixer they would overwrite a clip: the bow, weary's dropped shoulders, the listening lean. Instead:
    - each tick, every bone the playing clip doesn't bind goes back to its rest rotation, so offsets never pile up;
    - breath and look are then added on top of whatever pose is there;
    - a clip can claim a bone (the head while he reads, say), and the gaze's share on it fades out while claimed.
  - Each tick runs, in order:
    1. `mixer.update(dt)`, with unbound bones reset to rest;
    2. the procedural offsets: breath, look, and the head's share of the gaze;
    3. `vrm.update(dt)`, then the glyph tint.
  - Clips crossfade in and out of the procedural rest over 0.25 s.
  - The mixer and the effects are disposed with the old model on `avatar:reload`.
- **A director** (`src/avatar/acts.ts`), pure and tested like `state.ts`:
  - one act at a time;
  - what starts and ends each act, and what it plays at each motion level;
  - what interrupts what: a new turn's act replaces an idle fidget. A new turn during a hop has the page send him home (`avatar_visit_home`), since only the page knows about turns.
- **Motion levels:**
  - **Functional:** no clip and no effect. His face still shows speech and moods.
  - **Ambient:** clips play at their own pace. Fades instead of the dissolve, no idle fidgets, no idle wisps, and plain springs.
  - **Rich:** everything.
- **Props and spectral hands live in the VRM**, hidden until called.
  - Each prop is a mesh weighted wholly to a hand bone, collapsed by a morph target until a custom expression (`prop_tome`, `tome_open`, `prop_quill`, `prop_watch`, `hands_spectral`) opens it. VRMA clips animate custom expressions, so each clip brings its own prop.
  - The spectral hands are a see-through pair, weighted to his real hands but set beside them, so they work in step with his own. One mechanism, and no extra bones.
  - If that reads poorly in the viewer, M5 can give them nodes of their own, moved by the director. That choice is the owner's to approve (open question 3).
- **Effects** (wisps, the dissolve) are drawn in the same canvas and tick, but kept outside `vrm.scene` (in the three.js scene beside it), because neither `bounds()` nor the hit shape honours render layers.
- **The dissolve is technique only.** Codrops' article shows the method (a noise threshold with an edge band); no code is copied, so nothing goes in `LIFTED.md`.

| Act | When | What he does |
|---|---|---|
| Read | The act `read`: search_web, scrape_web, scrape_website, search_documents, search_memories, read_file, search_files, list_directory, analyze_image, gw2_account, gw2_wallet, gw2_prices, gw2_find_item, gw2_legendary, Gmail and Drive, and any Google tool with no service word. | The tome appears in his left hand and opens. He reads, turning a page now and then, until the next token after the act, or done. |
| Write | The act `write`: save_memory, write_file, edit_file, schedule_message, cancel_reminder, gw2_goal. | The quill appears, and he writes a line in the air that leaves a short-lived trail of glyphs. |
| Watch | The act `watch`: list_my_schedules, the calendar tools and `whats_on_today` (his glance at the day). Also a fired `reminder`. | The watch comes out of his vest pocket. He opens it, looks, and closes it. |
| Conjure | The act `conjure`: generate_image. | The glyphs flare, and the spectral hands trace a sigil in the air. |
| Snap | The act `snap`: execute_command. | He snaps his fingers, and the spectral hands hurry out of frame and back. |
| Place | The act `place` with `card: "desk"`: desk_note. | The hop (below). |
| Bow | The model's first show after start, and the prompt opening (a new `avatar:greet` from the shell). | A small bow from the waist. |
| Listen | Push-to-talk held (local). | He leans in, with a hand cupped by where an ear would be. |
| Moods | The `mood` frame. | Pleased: a slight bow. Alarmed: a recoil, while `surprised` scatters the glyphs. Weary: his shoulders drop. |
| Fidget | Rich motion only, every 40–120 s. Never during a turn or while his bubble shows. | A cuff, the cravat, the glyphs rearranging, or a glance at the watch. |

### What the brain tells the desk (M5)

- **New fields on `Progress`:** an optional `act` (`read`, `write`, `watch`, `conjure`, `snap` or `place`) and, for `place`, an optional `card` (a widget name).
  - They come from a `TOOL_ACTS` table beside `TOOL_NOTICES` in `mister_fritz.py`. For Google tools they go by service, beside `google_mcp.NOTICES`, under the same `per_user` gate as the notices.
  - They are sent with the notice, once per tool per turn, as now. A tool with no act sends none.
  - **They travel by a second callback.** All three callers' `progress_callback` take one argument. So the run's metadata gains an optional `act_callback`, which only the companion supplies. The companion then sends one `Progress` carrying both the notice and the act.
- **No new cap.** An older desk refuses a welcome whose caps it doesn't know, so a cap would lock it out. The optional field is enough: an older desk ignores it, and a newer desk with an older brain just doesn't act.
  - `companion_protocol.py` changes, and `protocol.ts` is regenerated.
  - The fixtures gain a progress frame with `act` and one without.
- **The desk handles `reminder` for the first time:** the watch, plus the reminder's text in his bubble as a reply's text would be. Never spoken (open question 2).
  - It has no `turn_id`, so it comes into the turn reducer as an event of its own, as the *unheard* note does (`state.ts`), not as a turn frame.
  - During a turn in flight it waits for that turn's end; while he is parked it waits, as his bubble does.
- **Only `desk_note` places anything today.** The table names the card each tool changes, so a later tool that changes another card hops there with no new desk code.
- **The act comes when the tool is called, not when it succeeds.** `desk_note` can still refuse after its act is sent (`agent_tools.py`), so the hop places a note only when the card's new `at` arrives.

### The hop (M7)

When an act says `place` with a card:

1. **May he go?** The page calls a new avatar-only command, `avatar_visit`, naming the card.
   - **Where the card is.** The primary monitor's scene page reports each drawn card's rectangle, as it already reports their sizes (an extension of `widget_sizes_seen`). This way the shell never repeats the layout's defaults and clamps in Rust.
   - It picks a spot beside the card, on the side facing the middle of the screen, kept inside the work area.
   - It refuses, with a reason, unless all of these hold:
     - the study scene is on and drew the card;
     - Fritz stands on the primary monitor (so no DPI change);
     - he is Locked, shown and not parked;
     - no fullscreen app covers the primary monitor;
     - no window covers the card. This is a new rectangle test: it walks the top-level windows from the top down, skipping Fritz's own and click-through ones, and asks whether any visible one overlaps the card. `covered_at` doesn't fit, since it tests one point above one hwnd.
2. **Out.** He dissolves into wisps and the glyphs collapse: 0.6 s, or a fade at ambient.
   - The page tells the shell through a new command, `avatar_presence` (vanished or shown).
   - `wallpaper::shown` takes it into account, so the circle fades rather than sliding across the screen. The circle stays hidden at the card (the portal ring marks the spot), and finds him again at home.
3. **The move.** The shell moves the window as a park does, under a visit state of its own. **Home and live spots part ways** for the visit's length:
   - **home** feeds the saver and reopening the window, so a visit spot is never saved;
   - **live** (the visit spot) feeds the cursor gaze, the cover watch and the prompt's placement;
   - a park during the visit sends him home;
   - Arrange or Hide ends the visit at home first.
   - A summoning ring flares on the scene at the destination (a new `wallpaper:portal` event).
4. **In, and place.**
   - After one painted frame at the new spot, he reassembles and turns to the card.
   - When the desk card's new `at` arrives, he lays the note on it with a gesture, the spectral hands helping. If no new `at` comes within 3 s (the tool refused, say), he goes home without the gesture.
   - His bubble goes with him, since it is in his window.
5. **Home.** Out, `avatar_visit_home`, in, and the circle finds him again.

**Wiring.** `avatar_visit`, `avatar_visit_home` and `avatar_presence` go in `wire.fixture.json`'s `commands` and in `capabilities/avatar.json`'s list, and each checks its calling window (`from_the_avatar`). `wallpaper:portal` and `avatar:greet` go in its events, and the count test moves from 24.

**At any doubt, he goes home.**
- The shell sends him home at once on a refusal, a timeout, a park, Arrange, Hide or quitting. The shell, not the page, owns where he is.
- The page sends him home (`avatar_visit_home`) when a new turn starts, since only the page knows about turns.
- **When he can't go,** he does it where he stands: the spectral hands flick a glyph toward the card's side of the screen.
- **At functional motion** there is no hop and no gesture.

## The slices

**M0: answers, no code.** The owner's answers (above), plus things only the owner can do or approve:
- installing Blender (the release the pinned add-on supports, from blender.org, several hundred MB);
- installing the VRM add-on (from Blender's extensions platform);
- the npm downloads in M4: `@pixiv/three-vrm-animation` and the three-vrm update to 3.6.x;
- the scripts' licence (open question 6);
- moving the VRoid sample out of `%APPDATA%\com.divora.fritz\avatar\`, once the owner wants to see the new body.

- **M1, the pipeline spike (model, M).** A block-out script builds:
  - his proportions, in grey;
  - a humanoid armature with automatic weights;
  - one glyph ring with UV rotation and an `aa` bind;
  - all exported headless.

  The block-out is loaded in the viewer, and, on the owner's say, in the desk through `avatar.vrmPath`. It proves:
  - headless export works;
  - three-vrm 3.5.5 parses it;
  - the ring turns, and the `aa` scale bind stays centred;
  - a mood's greyscale emissive bind survives the accent multiplied on after `vrm.update`;
  - and it measures the GPU cost against Spike 0's figure (`spike0-gpu.ps1`).

  Written up in `desktop/docs/MODEL-SPIKE.md`. **Gate:** if headless export fails, the owner runs the add-on's export from Blender's own window, on a `.blend` the script saves. Otherwise, changing the route is the owner's call.
- **M2, his body (model + desk, L).**
  - The full mesh: clothes, materials, outlines, weights, and springs with leg colliders.
  - New files: `desktop/public/fritz.vrm`, `desktop/model/`, `desktop/LICENSES/fritz-model.txt`.
  - The load order, the third `Wearing` value, and `fritzModel.test.ts`.
  - The owner reviews the viewer's stills. Revisions continue until the owner is happy, each its own commit.
- **M3, the face (model + desk, M).**
  - The glyph texture, the three layers, every bind above, and lookAt type expression.
  - The desk's gaze origin, the accent multiplied on the glyphs, the mood's 330 ms ease, and the motion-scaled turning.
- **M4, the clip runtime (desk + model, M).**
  - three-vrm and three-vrm-animation move to 3.6.x. The springs are checked again, and their limits are now honoured: a hinge, so the tails can't swing forward.
  - The mixer, breath and look as offsets, the director, and effects kept outside `vrm.scene`.
  - The `.vrma` test.
  - The first clips, which need nothing from the brain: the bow (with `avatar:greet`) and the listening pose.
- **M5, his work (brain + desk + model, M).**
  - `act` and `card`, `act_callback`, `TOOL_ACTS`, and `reminder` on the desk.
  - The props and the spectral hands.
  - Clips for read, write, watch, conjure and snap.
- **M6, the eldritch touches (desk + model, M).**
  - The wisps.
  - The dissolve: MToon shader injection, or a plain fade if that proves fragile.
  - The tails' drift, idle fidgets and mood gestures.
- **M7, the hop (shell + desk + scene, L).**
  - `avatar_visit`, `avatar_visit_home` and `avatar_presence`, with their wiring.
  - The visit state in the overlay machine: home and live spots, the saver, park, Arrange, Hide and cover.
  - The scene's card rectangles, the rectangle cover test, and `wallpaper:portal`.
  - The page's sequence, and the fallback where he stands.
- **M8, the gate (docs, S).**
  - The README's *His body*: what he is, where his scripts are, how to rebuild him, and the override.
  - The GPU measured again, with the real model and every effect.
  - The owner's checks.

Each slice gets the owner's checks in `plans/owner-checks.md`, as before.

**Order:**
- M1, M2 and M3 go in that order.
- M4 can go any time after M2.
- M5 and M6 need M4.
- M7 needs M5 (the `place` act) and M6 (the dissolve).

## What not to build

- **Nothing third-party in the repo:** no Mixamo motion, BOOTH items, VRoid presets or AI-generated meshes.
- **No post-processing** (bloom, composer passes) on the transparent window until it has been tested there. The glow is emissive.
- **No `requestAnimationFrame`, CSS animation, or second always-visible window.** Effects live in his own canvas and tick.
- **No per-theme outfits** (plan 14's Q10 stands). The theme reaches him through outline, rim and the glyphs' glow.
- **No change to the owner's `fritz.vrm`, and no move.**
- **No hop he can't make safely,** no hop across monitors, and no hop at functional motion.
- **No guessing tools from notice text.** The brain names the act.
- **No new speech.** A reminder in the bubble is shown, never spoken.

## Risks, ranked

1. **Scripted modelling looks crude.**
   - A faceless, stylised design is the kindest case for it: there is no face to sculpt. But cloth, folds and hands are hard to get right in code alone.
   - Mitigation: a block-out first, stills reviewed at every step, and revisions as commits.
   - Fallback, the owner's call: a commissioned artist working from this plan's brief and the block-out. About £500 to £3,000 and 1–4 weeks; ask for the source file and the right to modify it.
2. **The add-on's headless export fails, or its API changes.** Versions are pinned, and M1 proves the export first.
3. **The accent fights the emissive binds.** The binds put `emissive` back every frame, so the accent must be multiplied on after `vrm.update`, over a greyscale glow. M1 checks exactly this. If it fails, the moods move only scale and offset, and the glow is the accent alone.
4. **GPU cost on a transparent window.** More materials, particles and clips at 30 fps.
   - Measured in M1 and again in M8, against Spike 0's 5.6%.
   - Trimmed (fewer particles, the drift off, fewer glyph layers) if it grows past half as much again. That bound is proposed; the owner may set another (open question 4).
5. **The hop flickers, or lands in the wrong place.** Risks: one stale frame at the new spot, a DPI change, or a card hidden under a window.
   - He vanishes before the move, and appears only after a painted frame.
   - Primary monitor only.
   - The shell owns the visit, and sends him home at any doubt.
6. **Gestures leave his frame or his hit shape.** Clips are checked against the rest box at build time. A reaching hand outside the hit boxes lets clicks through, which is harmless.
7. **The three-vrm 3.6 update changes his springs.** It gets its own commit in M4, with both the placeholder's springs and the new model's checked.
8. **Breath and look turned into offsets change his idle.** Done in M4 before any clip, with the placeholder's idle tests as the check that he looks the same at rest.
9. **The owner's sample overrides him.** The README and M0 say so. The app never moves that file.
10. **The scripts' licence.** If Blender's licence does reach distributed scripts, "all rights reserved" can hold for the model but not for the scripts (open question 6).

## Open questions for the owner

Each has a default, and this plan is written to the defaults. The answers above settle everything else.

1. **Credit in the file's meta.** Default: the name on the repo's commits, with the VRM licence fields set to all rights reserved (the author only, no redistribution, no modification).
2. **A reminder on the desk.** Default: the watch gesture, and the reminder's text in his bubble, never spoken.
3. **Spectral hands.** Default: weighted to his own hands and set beside them. Nodes of their own only if the viewer shows that reads poorly.
4. **The GPU bound.** Default: animating minus parked no more than half as much again as Spike 0's 5.6% on the iGPU. (Spike 0 also suggested under 3% on the dGPU, never agreed.)
5. **How often he fidgets.** Default: once every 40–120 s, at rich motion only.
6. **The scripts' licence.** The owner chose "all rights reserved" before this came up. The reviewer read Blender's licence FAQ as making distributed scripts that use its Python API GPL; what Blender makes (the model) stays the owner's. Not confirmed: blender.org refused automated reads. Default: the owner reads blender.org/about/license and chooses before M2. Until then, the model and clips are all rights reserved, and the scripts carry a GPL-3.0-or-later notice, the cautious reading. The other choice is to keep the scripts out of the repo.

## Later, not in this plan

- He dangles by the collar while dragged in Arrange.
- His glyphs dim to embers after a long quiet, and a candle appears at night.
- A wisp of acknowledgement when the cursor rests on him.
- Seasonal touches, such as a scarf in winter.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 48)

- **49.** Fritz's own body is built by committed Blender scripts with the VRM add-on. The built model is committed as his default body, all rights reserved; the scripts' licence follows open question 6. A `fritz.vrm` in app data still overrides it, and the CC0 placeholder stays as the tests' fixture and the last resort.
- **50.** His face is glyphs: MToon 1.0 materials turning by their own UV animation, driven by expression binds under the names the code already uses (`blink`, `aa`, `happy`, `surprised`, `sad`, `look*`). Blink and speech move the glyphs; only the moods change their glow, easing over at least 330 ms. The glow is greyscale in the file, multiplied by the theme's accent.
- **51.** His gestures are VRMA clips keyed by script, played through three-vrm-animation inside the paced loop. Functional motion plays none, and nothing third-party goes in the repo.
- **52.** The brain names what a tool is doing (`act` on `progress`, as an optional field and with no new cap, so older desks still connect). The desk never reads notice text to guess.
- **53.** He visits a widget card only when he can see it and reach it on one monitor. The shell owns the visit, a visit never changes his home, and any doubt sends him home.

## Sources (checked 13 December 2026)

- **VRM Add-on for Blender:** github.com/saturday06/VRM-Addon-for-Blender (its releases; v4.10.5); vrm-addon-for-blender.info (the scripting API, VRMA export, animation).
- **Blender:** command-line arguments (docs.blender.org/manual/en/latest/advanced/command_line/arguments.html).
- **PyPI:** bpy-vrm-format 4.10.5; bpy 5.3.1.
- **The VRM specification** (github.com/vrm-c/vrm-specification):
  - VRMC_materials_mtoon-1.0;
  - VRMC_vrm-1.0, its expressions and lookAt;
  - VRMC_vrm_animation-1.0;
  - VRMC_springBone-1.0, VRMC_springBone_extended_collider-1.0 and VRMC_springBone_limit-1.0.
- **three-vrm** (github.com/pixiv/three-vrm):
  - its releases (3.6.0, 3.6.1);
  - `MToonMaterial`, `VRMExpressionMaterialColorBind`, `VRMExpressionTextureTransformBind`, `VRMLookAtExpressionApplier` and `VRMSpringBoneLoaderPlugin`;
  - the three-vrm-animation loader example;
  - the npm registry's `@pixiv/three-vrm-animation`.
- **Motion licences:** Adobe Community's Mixamo FAQ; the CMU motion-capture FAQ (mocap.cs.cmu.edu/faqs.php); VRoid's news post on its free VRMA.
- **Routes not taken:** two artists' public commission pages (2026), for prices; Meshy's pricing and rigging docs (docs.meshy.ai).
- **Effects:** Codrops, *Implementing a Dissolve Effect with Shaders and Particles in Three.js* (17 February 2025).
- **DivoraVoiceMod** (github.com/NickSanft/DivoraVoiceMod, master, read 13 December 2026): `SpellCircle`, `SparkLayer`, `styles.css`.
- **Blender's licence page** (blender.org/about/license): not read. It sits behind a bot check, so open question 6 rests on the reviewer's reading.
- **Local:**
  - three-vrm 3.5.5 and three 0.187.0 in `node_modules`;
  - the owner's `fritz.vrm`: its own JSON, read and not changed;
  - a search for Blender and VRoid Studio on this PC (neither installed).

## Appendix: index entry for `plans/README.md`

> [18. Fritz's own body](18-fritz-model.md) — the eldritch butler.
> - **The look:** a tall, gaunt figure in a black double-breasted tailcoat with silver buttons, a Divora-violet vest and cravat, and white gloves, with a void for a head and sigil-style glyphs turning where his face would be.
> - **How he is made:** built by committed Blender scripts with the VRM add-on, and committed as his default body, all rights reserved.
> - **The face:** VRM 1.0 MToon UV animation and expression binds, so blink, speech, moods and gaze show on the glyphs with no new shader.
> - **What he does:** gestures are VRMA clips keyed by script, played by a director in the paced loop (read, write, watch, conjure, snap, bow, listen, moods, fidgets). The brain names each tool's act on `progress`, and he hops to a widget card through a shell-owned visit, falling back to a gesture where he stands.
>
> Slices M1–M8, after plan 17's PRs 21 and 22. Decisions 49–53 proposed.
