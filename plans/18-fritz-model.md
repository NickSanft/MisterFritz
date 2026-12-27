# 18. Fritz's own body: the eldritch butler

[← back to index](README.md) · [plan 14 — why and what](14-desktop-companion.md) · [plan 14 — the build plan](14-desktop-companion-build.md) · [plan 17 — Phase 5](17-desktop-phase-5.md) · [decisions](DECISIONS.md)

_Written 13 December 2026, from an interview with the owner that day and four research passes: the avatar's code, his window and the study scene, the house style, and how to build a VRM and its animations. It comes after plan 17's PR 21 and PR 22 (the owner's order). Its slices are M1–M8 (M for model). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol. Facts from outside the tree were checked the same day against the sources listed at the end._

_Second pass, 14 December 2026. The owner took every default in the open questions. Five more research passes then worked out how to handle each risk: experiments in node against the installed three 0.187 and three-vrm 3.5.5 (190 tests, kept in scratch, none in the repo), and reads of the VRM add-on's source and CI, Blender's source, three.js, Chromium and Microsoft's Win32 documentation. Their answers are folded into the design, the slices and § Risks, which now says for each risk how it is handled, what checks it, and what to fall back to. Claims that could not be checked are marked unverified._

_Built: M1–M8 from 14 to 18 December 2026, and M9's spike on the 19th, which made Gemma 4 the default model._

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
- **Headless.** Blender runs scripts without its window. The add-on's own CI does exactly this on Windows: it unzips portable Blender 5.2.0 and runs `blender.exe --background -noaudio --python-exit-code 1 --python …`, and its tests require `export_scene.vrm` and `export_scene.vrma` to return `{'FINISHED'}`. All 14 jobs were green at the v4.10.5 commit, Windows on Blender 5.2, 4.5 and 4.2 included (checked 14 December).
  - **Order matters.** Blender runs its arguments in the order given, and `-P` reads the exit-code setting when it runs (`creator_args.cc`, checked). So `--python-exit-code 1` must come before `--python`; placed after it, a failed build exits 0.
  - **A refused export is not an error.** When the add-on's validator finds a fatal problem, the export returns `{'CANCELLED'}` without raising. The script must check the result itself.
- **Without Blender.** `bpy-vrm-format` on PyPI gives the same API on the `bpy` module. But `bpy` 5.3.1 is Python 3.13 only, and about 1.3 GB.
- Neither Blender nor VRoid Studio is installed on the owner's PC.
- **Blender's licence and scripts.** Blender's own repository has asked that published scripts be GPL-compatible since 2017 (commit 2d5935a9c0: such scripts "now are officially required to be compliant with GNU GPL"). Its manual says the GPL applies to Blender, not to the artwork made with it, so the exported model is the maker's. blender.org's licence page still refused automated reads on 14 December (a bot check), so the owner reads it before M2 (the owner's answer 6). Not legal advice.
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
- **Versions.** three-vrm 3.6.0 also added `VRMC_springBone_limit`.
  - `@pixiv/three-vrm-animation` 3.6.1 pins `@pixiv/three-vrm-core` at exactly 3.6.1 (checked on npm). Beside three-vrm 3.5.5 it would install a second core, and the types would likely clash. So both move to 3.6.1 together, pinned exactly.
  - From 3.5.5 to 3.6.1 the source changed only in the spring bones (the limits) and in WebGPU's MToon. Core, the loader, the WebGL MToon, node constraints and the animation package are unchanged; the shipped bundles agree.
  - `package.json` has `"@pixiv/three-vrm": "^3.5.5"` today, so any lockfile rebuild would move to 3.6.1 silently.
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

- **Silhouette.** About 1.9 m and eight and a half heads tall, with long forearms and fingers, a narrow waist and high shoulders. The tailcoat cuts away at the front at the waist and falls in two tails to the middle of the calf, parted and a little flared, so they show past his legs from the front too (to the back of the knee until the owner asked, 16 December 2026). Even as a flat black shape, he should read as a butler.
- **Head.** A smooth, slightly long egg on a long neck: matte near-black (the `#0d0a16` family), with a rim lit by the theme's accent. Its front is an oval hollow, darker still. The glyphs sit a little below its surface, so they shift against the rim as he turns.
- **Clothes.** MToon, flat colour, with authored shade colours and no photographic textures. The look needs about fourteen flat colours, so they share one palette-atlas material (a small texture of colour swatches, each part's UVs on its swatch) to stay within the material budget.
  - **Tailcoat:** black (`#0e0c10`). Satin-dark lapels, a shade lighter. Six silver buttons (`#c9c6d4`, with a bright shade) in two columns of three.
  - **Vest and cravat:** Divora violet. The vest is a deep cloth shade of `#7C5CF6` (around `#4a3896`), and the cravat a shade brighter, so both read as fabric under the glyphs' glow.
  - **Hands:** white shirt cuffs show at the wrist. White gloves, in `#ECE7F8` (the house's text-hi, not pure white).
  - **Below:** black trousers, and black shoes with a faint shine.
- **Outline and rim.** Outlines near-black and rims black, so `setTint`'s 35% lean and its fresnel rim work as they do today.
- **What reads at his size.** In his 340×640 window he stands about 420 logical px tall: some 4.5 mm of him to a pixel. A finger is 4–8 px wide and a button 5–9 px. Folds and stitching vanish at that size. What reads is the silhouette, blocks of flat colour, layers the outlines can show, and pose, and those are what scripts do well.
- **Authoring rules that keep him cheap to draw** (free, and checked by `fritzModel.test.ts`):
  - the clothes are the body: no hidden body under them, and no hidden surfaces (shirt under vest under coat) left in;
  - outlines on the outer shells only. MToon draws each outlined part twice, skinning and all;
  - no outline on the glyph discs, props, spectral hands or buttons. A prop collapsed by its morph but still outlined would leave a speck at his hand;
  - no morph targets on the body, which cost on every vertex of their mesh (his outer ring of glyphs has four, on 146 vertices, and his ring of dots one);
  - props as meshes of their own.
- **Wisps.** Thin smoke at the cuffs and the coat's hem, in the accent's colour at low alpha. A few at rest at rich motion; a burst when he hops. (As built, at rest: eight, two beside each cuff and two beside each tail's end, each a tall curl of smoke that rises, widens and fades over 3.5 to 5.5 s. Beside, a few centimetres out from his middle, since his sleeves and his tails hid them where they are. The burst, after the hop (`burst.ts`): twelve more, from across him (his head, chest, hips, hands and knees, then where those at rest rise), as he begins to go in patches and as he begins to come back so (the dissolve's `takeBurst`), each rising up and out from their middle at up to 0.3 m a second and growing from 6 to 16 cm wide, all gone within 0.5 s, before he is (0.6 s), so a hop's empty frames have none. Together they cover at most the 85% of the window those at rest leave.)
- **Living tails.** Spring bones, plus a slow drift of their own at rich motion: their gravity direction wanders a few degrees over tens of seconds, so they seem to breathe. At ambient and functional they are plain springs. three-vrm exposes each joint's settings; M6 confirms this works. (As built: 6° each way, back to front over 37 s and side to side over 23 s. The ends of his tails wander 4 to 8 cm from his hips.)
- **Spectral hands.** A second pair of gloves, see-through and glowing in the accent, that appear for chores.
- **Props:**
  - a dark tome, with a silver sigil on the cover and faintly lit pages;
  - a black quill with a silver nib;
  - a silver pocket watch on a chain to his vest pocket, with glyphs for numerals.

### The glyph face

Three layers sit in the hollow, 2 mm apart. Each is a flat disc mesh with UVs centred on (0.5, 0.5), with its own MToon material: a black base and an emissive glyph texture. The two nearer ones are rings with a hole in them, so those behind show and his face has depth as he turns. Each has room for its marks at every size an expression gives them, so none is ever cut off by the one in front (a test tries every mix, moods that overlap included), but for a moment as the outer ring comes down past the inner one to hang.

1. **The outer ring:** twelve glyphs in a band, turning once in about 40 s.
2. **The inner ring:** a dotted ring with cardinal ticks (the grammar of the *settings* sigil), turning the other way once in about 22 s.
3. **The core:** one mark that doesn't turn but drifts toward where he looks: his bow tie in a ring, from Fritz's own *butler* sigil. It is what shows of his face at desk size, where the whole of it is about 26 px across.

The build script draws the glyphs on the sigil grammar (24-unit cells, round caps, lower alpha on the secondary strokes) into a 512² texture a layer: one for all three would let a swelling ring reach its neighbour's marks. Their strokes are bolder than the grammar's 1/16, which at desk size is under half a pixel, and the pictures are read from their smaller copies (mipmaps), or they would flicker as they turn. They are new marks, the repo's own. If any DivoraVoice path is reused, `desktop/LICENSES/DivoraVoiceMod.txt` already covers it, and `desktop/docs/LIFTED.md` lists it.

His expressions are bound to the glyphs, under the names the code already drives. These are VRM 1.0 binds, which three-vrm plays.

**The glow obeys plan 14's rule** (nothing faster than 3 Hz; glows ease over at least 330 ms). Blink and speech change fast, so they move the glyphs (scale and offset binds) and never their glow. Only the moods change the glow, and they ease in over 330 ms. Every scale bind carries the offset of (1 − s)/2 that keeps it centred.

| Name | What the code does with it | What the glyphs do |
|---|---|---|
| `blink` | Every 2–6 s: 60 ms in, 100 ms out. | The rings draw in a little and back, and the core narrows as an eye would (scale): a flicker of movement, with no change of glow. |
| `aa` | Follows the speech level, or a soft beat while an answer with no voice comes in. | The core pulses and the inner ring swells a little (scale), with no change of light. |
| `happy` (pleased) | While the bubble stands; eases in over 330 ms. | The outer ring comes down and hangs under the core as a slight smile, its marks gliding along it (a morph); all brighten. |
| `surprised` (alarmed) | While the bubble stands; eases in over 330 ms. | The outer ring stretches to a tall oval (a morph), the inner one spreads, and the core brightens. |
| `sad` (weary) | While the bubble stands; eases in over 330 ms. | The outer ring hangs as a slight frown (a morph), the core half shuts, and everything dims. |
| `lookLeft/Right/Up/Down` | lookAt type expression, from the cursor. | The core drifts toward the cursor (offset binds). The head takes its share as today. |

The smile, the pulse and the rest of the symbols' moves are the owner's idea (16 December). A ring hangs by a morph target: its disc is cut at the top, laid along an arc, and shrunk to nothing toward the cut. Its picture goes on turning, so marks come in at one end of the smile and go out at the other.

The face does need six code changes (M3):
- the gaze starts at the file's `lookAt.offsetFromHeadBone` instead of `EYES_ABOVE_HEAD` (kept for a model with no look-at, and for a file that gives the head bone itself);
- **the accent multiplies the glow.** The glyph emissive is authored in greyscale, and the moods' binds brighten or dim that grey. Replacing the colour instead would erase the binds. Settled by experiment (exact over 1,000 frames, two moods at once, and a theme change mid-run), with four rules:
  - only materials named `Glyph…` (the build names them) are touched, so the owner's VRoid emissives are left alone. They get no rim light: they are flat, so from the side it would lie over the whole of them;
  - the constructor keeps each glyph material's own emissive before any update. Kept later, a first `setTint` during a mood would keep a brightened value;
  - `setTint` sets each glyph material to its own emissive × the accent (`--indigo`, as a linear colour);
  - the glyph materials an `emissionColor` bind owns are multiplied by the accent again every tick, right after `vrm.update`, beside today's rim and outline re-lay. Unbound ones are only ever set in `setTint`, so nothing compounds.
  - `setTint` ends with one `expressionManager.update()` and that re-lay, so the frame `fit()` draws straight after dressing shows the mood. Today's bound rims have the same one-frame gap, which this closes too.
  - **Each glyph material is used by exactly one mesh part.** three-vrm's VRM 1.0 loader collects materials by walking the scene and doesn't drop duplicates, so a shared material gets each bind twice: in the experiment, a mood at 1 reached 1.4 instead of 0.9, and a doubled scale bind would knock `aa` off centre;
- a mood eases in over 330 ms instead of 300 (`IN_MS` in `face.ts`), for every model;
- **his moods show whole on glyphs.** The weights in `face.ts` (0.4, 0.5) are for a human face, where a whole expression is too much; a model with `Glyph…` materials takes `shown`, 0 to 1. One mood gives way to another there, never more than one between them: two morphs whole at once would throw his marks off his face;
- a voice's level is raised to the power 0.6 for the pulse, since most of what he says opens a mouth only a quarter. A typed answer has no voice, so his bow tie keeps a soft beat (2.5 a second) while its words come in, unless there is to be no motion. A human mouth never does;
- each glyph material turns at its authored speed times the motion factor. At functional motion the rings stand still, while blink, speech and moods still show, as the face does today. (Done with M2a, since he is worn from then on.)

### How he is built

- **`desktop/model/` holds the Python scripts for Blender.**
  - `build_fritz.py` and its helpers: body, clothes, head and face, glyph texture, rig and weights, springs, expressions, props.
  - One script per clip, under `anims/`.
  - `review.py`: the renders and the numbers that gate an export (below).
  - **`design/` holds what makes him Fritz, as data:** the proportion table (`params`), the garment profiles, the palette, the glyphs' strokes and the clips' key poses. The scripts are generic builders that read it. This split is what lets the scripts be GPL while his design stays reserved (the owner's answer 6).
  - A `README.md` saying how to run them.
- **Pinned tools, outside OneDrive:**
  - Blender 5.2.5 LTS (supported to July 2028), from the portable zip `blender-5.2.5-windows-x64.zip` (387 MiB, sha256 `1fad54a676c3bb08fdcb5a2ae1eaaf02f8c492af02bd5ca292bcdbb28b6bb29a`), unpacked to `%LOCALAPPDATA%\Programs\blender-5.2.5\` with an empty `portable\` folder beside `blender.exe`, so it keeps no settings anywhere else.
  - The add-on's release zip `VRM_Addon_for_Blender-Extension-4_10_5.zip` (1.6 MB, sha256 `5f0dd6a277f33961cc453ca401d36ae99272f6bcd06994e8c375d2b922b44bf1`), unzipped beside it. It is a copy of the add-on's `src/io_scene_vrm`.
  - `desktop/model/README.md` repeats the hashes, and both downloads are checked against them.
- **The command,** in this order:
  `blender.exe --background --factory-startup -noaudio --offline-mode --disable-autoexec --python-exit-code 1 --python desktop\model\build_fritz.py -- --addon-dir … --out …`, then check the exit code.
- **What the build script does,** raising on any failure:
  1. refuses any Blender but 5.2.5, and any add-on but 4.10.5 (read from its `blender_manifest.toml`);
  2. puts the add-on folder on `sys.path` and enables it with `addon_enable(module="io_scene_vrm")`, then `read_homefile(use_empty=True)`, as the add-on's own tests do. `--factory-startup` keeps any installed copy out;
  3. builds him, keeping every exported mesh visible (the exporter skips hidden ones);
  4. requires `vrm.model_validate` and then `export_scene.vrm` to return `{'FINISHED'}`, and the file to start with `glTF`;
  5. the clip scripts do the same with `export_scene.vrma`.
  - **`--check`** rebuilds into scratch and compares with the committed file through the add-on's own `vrm_diff` at its tolerance (0.00055). Reproducible within that tolerance, not byte for byte: Blender's Python ignores `PYTHONHASHSEED`, so nothing may take its order from a set.
- **Output, committed:** `desktop/public/fritz.vrm` (his body) and `desktop/public/anims/*.vrma` (his clips).
- **Licences** (the owner's answer 6):
  - every script starts `# SPDX-License-Identifier: GPL-3.0-or-later` with a copyright line, and `desktop/model/COPYING` holds the GPL text;
  - `desktop/model/design/` is all rights reserved, with a `NOTICE` saying so, and nothing in it carries the SPDX line;
  - `fritz.vrm` and the clips are all rights reserved. `desktop/LICENSES/fritz-model.txt` names the three parts;
  - the file's VRM meta says the same: avatar permission for the author only, no redistribution, no modification, credited as the owner chooses (the owner's answer 1);
  - the glyphs are stroke data in `design/`, never geometry written into a script. The MIT sigils from DivoraVoiceMod can sit beside GPL code with their notice kept, and the add-on (MIT or GPL-3.0) adds no constraint.
  - A test checks the SPDX line on every `desktop/model/**/*.py` and its absence under `design/` (pytest, as the scripts are Python: `tests/test_model_build.py` and `tests/test_model_sheet.py`).
- **How the scripts model him.** Box-modelled from one proportion table, the way low-poly characters are built by hand:
  - **the proportion table** (in `design/`): a head unit of 1.9 m ÷ 8.5, then heights, widths and lengths for every landmark, each with a ±2% tolerance;
  - **the armature** from the same table, in an exact T-pose with the fingers spread a little (and his thumb 30° forward and 20° down, where a T-pose has it level at 45°: clips keyed on this armature are exact, another's would carry his thumb about 25° too far in), mapped through `vrm1.humanoid.human_bones.<bone>.node.bone_name`, with `humanoid.pose` set to `restPositionPose`;
  - **helper bones** at the shoulders and elbows: a copy of the upper or lower arm, turning half as far through a Copy Rotation constraint (`ADD`, local to local, influence 0.5). The add-on exports that as a VRM rotation constraint, and three-vrm 3.5.5 already runs those inside `vrm.update`, after expressions and before springs (both checked in source). It is the standard fix for joints that collapse, at no desk cost. M1 proves the round trip. (As built, M4: at the elbow the helper carries 0.9 of the ring, not 0.5, and nearly all of the sleeve's bend is within about 4.5 cm of it. At his bow's 124° the first way left his elbow 54 mm thick of 76, and the owner saw it.);
  - **a closed cage, then one level of subdivision:** the torso as superellipse rings, with arms, legs and neck extruded from patches of its faces so the joins are all quads; an egg-shaped head with the hollow inset into its front; fingers extruded from the palm. Each ring is rescaled over three passes until the subdivided mesh meets the table;
  - **clothing as geometry steps,** which is what reads as cloth in toon style: the vest's V inset, the coat's front edge standing proud, the cutaway at the waist, lapels shrink-wrapped onto the chest, the tails as solidified strips, buttons placed by ray cast, and sharp edges only at garment borders;
  - **one palette atlas** (256² base and shade), each part's UVs collapsed onto its swatch;
  - **weights written on the cage** from the table (each ring tagged with its two bones and a blend), which the subdivision smooths. Overlays (lapels, buttons) take their weights by Data Transfer; props are wholly on their hand bone. Then clean, limit to 4 influences, normalise. Automatic weights run on a copy only, as a cross-check;
  - **no cloth simulation and no third-party base mesh.** Folds are invisible at his size and cost triangles, and a borrowed mesh breaks this plan's rule.
  - **A seam for an artist.** `build_fritz.py --piece coat=…` takes an imported part in place of a generated one, so an artist could remodel only the coat or the hands while the scripts keep the rig, weights, face, springs and export (risk 1's fallback).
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
  - a file of at most 6 MB. The installer bundles `public/`, so it grows by as much;
  - a height of 1.85–1.95 m; at most 4 influences per vertex, normalised; at least 4 node constraints (the helper bones);
  - at most 32 draw calls (geometry groups, outlines included); no outlined material on the glyph discs, props or spectral hands; no morph targets on the body's meshes;
  - within each expression, each (material, type) pair and each texture-bind material appears once; glyph emissives are grey (r = g = b); each glyph material is used by one mesh part;
  - every mesh is skinned, and with every prop expression at 0 his precise rest box equals his box without props to within 1 mm.
  - **A second test plays each committed `.vrma` on the model,** at 10 Hz plus its first and last frame, and projects his triangles through the page's own camera (340×640, the same framing). Every corner must stay inside the window's sides, less a pad, and below the bubble's headroom. Each clip's reach is recorded in `acts.ts`. Each clip's first and last keys must be within 1° of his rest, and no clip may carry `blink`, `aa`, mood or look-at tracks: the actor drives those itself.
  - CI never runs Blender.
- **Checking his look.** Numbers first, then pictures, then the owner's eye.
  - **`review.py`** (run headless) renders orthographic front, side, back and three-quarter views with head-unit guide lines, in his rest pose and in a bow, reading and a snap (as built: at rest only; `acts.test.ts` measures his clips on him, every frame of them). Silhouettes come from the alpha channel, so they don't depend on the render engine.
  - It writes `metrics.json`, which gates the export: height and head count, the width and depth of every ring his clothes follow against the table, the hem, knee and fingertip heights, the budgets above, no non-manifold edges on closed parts, no self-intersection in the rest pose (a sleeve resting against his side is counted apart, with its own limit: the table draws his arm 2 cm into his side), the shoulder ring at rest keeping at least 0.9 of its T-pose girth, and each silhouette matching the table's outline, tails included (intersection over union at least 0.92).
  - Workbench renders need a GPU context, which a logged-in desktop has. Whether EEVEE renders headless on Windows in 5.x is unverified; Cycles on the CPU always works and is the fallback.
  - **The truth:** him in Settings › Model, to turn round (`desktop/src/figure/figure.ts`, in `desktop/src/control/` until plan 20's T4), in what he wears and with the theme's accent, by the app's own three-vrm and MToon. The owner asked for it in place of the dev-only page first planned here (`desktop/model/viewer.html`). It puts him in the deformation poses, and can play his clips once he has some.
  - **The owner's checkpoints:**
    - **C0,** before Blender is installed: a 2-D model sheet (front, side, back) drawn from the proportion table and shown in the browser pane. Proportions are cheapest to change here;
    - **C1:** the grey mannequin's silhouettes, with the numbers;
    - **C2:** clothed, in flat black only. The brief's own test: does he read as a butler;
    - **C3:** a flat-colour turnaround, and the hands close up in four poses;
    - **C4:** him in Settings › Model, from every side, in the deformation poses;
    - **C5:** the last pass, after the owner's fixes.
  - Every picture stays in the scratch folder and is never committed.

### His animations

- **Clips** are keyed by bpy scripts and exported as VRMA, so they are reproducible and the repo's own. (As built: by a plain Python script, `fritz_clips.py`, from key poses in `design/clips.json`. A clip is only how each bone is turned and when, so it needs no Blender, and CI builds each one again and compares it byte for byte.)
  - Each is short (0.6–3 s), and starts and ends near his rest pose. (As built: one that goes round may last 8 s, and goes round from a moment it names, with how he takes up his work before it. Reading takes 7.4 s, with one page turned in it, and writing 3.8 s.)
  - Any glow a clip changes (the conjuring flare, the spectral hands appearing) eases over at least 330 ms; the clip scripts enforce it.
  - **The limit is his window, not his rest box.** At 340×640 he has 0.398 of his height free on each side. Measured on the placeholder, a 35° bow and a reach 45° down both leave the rest hit shape yet stay inside the window, while an arm straight out leaves the window by 28 px. So each clip is checked in screen space (the `.vrma` test above), with about 5% spare for springs and tails, which CI doesn't simulate. (As built: it does, so 2% of his height is kept spare.)
  - At run time the director skips a clip whose recorded reach is wider than the window allows now, which covers a window narrowed in Arrange.
  - **The hit shape stays the rest shape.** It is not measured again during clips (4.6 ms at 30k triangles, plus the IPC), and poses are not unioned into it, which would catch clicks beside him at rest. A hand reaching outside it lets clicks through, which is harmless.
- **Runtime** (M4):
  - three-vrm and `@pixiv/three-vrm-animation` are both at 3.6.1 by then (M2's first commit).
  - `VrmActor` gets an `AnimationMixer` on `vrm.scene`, in the normal blend mode.
  - **Breath and look become offsets.** Today they set rotations outright, so run after the mixer they would overwrite a clip: the bow, weary's dropped shoulders, the listening lean. The experiments found four traps in the obvious ways to do it:
    - three's mixer writes a bone only when its value changes from the last tick, so resetting bones to rest before `mixer.update` makes a held pose snap to rest (a held 8° lean read 0° from its fourth frame);
    - offsets laid on after the mixer and never taken off compound on a hold;
    - `resetNormalizedPose()` resets to the T-pose, not his arms-down rest;
    - and the mixer keeps each bone's value at `play()` to fade back to. Called between ticks, that value includes the gaze's turn, and the head jumped 12° → 22° on the first faded frame.
  - **So each tick runs, in order** (measured: his idle matches today's to within 3.4e-6° over 60 s, on the VRM 1.0 and 0.x rigs; a held lean stays exactly 8°; 0.014 ms a tick):
    1. each bone that takes an offset (hips, chest, upper chest, shoulders, head) goes back to the base kept last tick, which takes last tick's offsets off. A held clip value survives, since the mixer leaves it alone;
    2. clips the director asked for since the last tick start now, so the mixer keeps their un-offset values to fade back to. The director's `play()` only queues;
    3. `mixer.update(dt)`;
    4. a clip near its end fades out over 0.25 s, and one that has finished is stopped. Nothing writes its bones: three hands back only the bones no other clip still plays;
    5. those bones' bases are kept;
    6. the gaze's free share of the head is 1 minus the weight of any playing clip that claims it. Claims are declared per act in `acts.ts`, not guessed from tracks: the exporter keys every bone that isn't at identity, so every clip keys his lowered arms;
    7. the offsets go on in each bone's own frame: breath on the chest, upper chest, shoulders and the head's nod; sway on the hips (× motion); gaze pitch, yaw and tilt on the head (× the free share). The product equals today's Euler angles exactly;
    8. blink, mouth and face, then `vrm.update(dt)`, then the glyph tint.
  - Rest means his arms-down rotations, kept once right after `restPose()`.
  - Clips crossfade in and out of the procedural rest over 0.25 s. (As built: `clips.ts`, with weights of its own, since three's `fadeOut` starts from the whole of a clip, and one asked to go while still coming in would jump. A clip wants to be over 0.5 s long to show whole. `blink`, `aa` and the moods are his own every tick, so a clip's tracks for those never show.)
  - **No look-at track in a clip.** `createVRMAnimationClip` adds a look-at proxy to `vrm.scene` if one is missing, and a look-at track would fight the cursor gaze. The clip scripts refuse one.
  - On `avatar:reload`, `mixer.stopAllAction()` and `mixer.uncacheRoot(vrm.scene)`, and the effects are disposed with the old model.
  - **Fallback:** additive clips (`makeClipAdditive`) through the same eight steps, if clip rests can't be kept matched to his rest (`HIS_ARMS`, in `VrmActor.ts`).
  - **`bounds()` returns the rest box kept in the constructor,** instead of relying on three caching each skinned mesh's box as it does today.
  - **Relaxed fingers.** VRM keeps a T-pose with straight fingers, and `restPose()` never curls them. It gains a light curl (about 10°, 15° and 10° along each finger, thumbs untouched), skipping bones a model lacks. That reaches every model, the owner's VRoid sample included.
- **Pace** (M4). He draws at 15 fps when nothing moves fast, and 30 otherwise.
  - Frames per second and canvas pixels are the big levers on his GPU cost; triangles and materials are small ones (risk 4).
  - A pure `paceFor()` in `src/avatar/pace.ts`, tested like `state.ts`, returns 30 while any of these hold: a turn in flight, the bubble shown, a clip playing or fading, an effect alive, a blink, the mouth open, a mood easing, the gaze not yet settled, or Arrange. It keeps 30 for 1.5 s after the last of them, so springs settle, and returns 15 otherwise. `PacedLoop.setFps` already exists, and the wallpaper switches rate the same way. (As built: a `Pace` class, which keeps the time since he moved. A bubble counts only as it comes and goes, since the cursor left on him holds it up for good; of his gaze, only his head does; and only what swings his coat or hair, a clip or his head on its way, keeps the 1.5 s. He blinks about every four seconds and that swings nothing, so lingering after it would have had him at 30 for two fifths of the day; ten idle minutes came to 16 frames a second.)
  - At 15 fps his idle moves at most about 0.3 px a frame (breath, sway, the rings), which shouldn't step visibly. The owner checks that in M4.
  - **The springs step at 1/30 s whatever the frame rate.** Their inertia term is applied once per step, not scaled by time (three-vrm-springbone, checked), so at 15 fps `vrm.update` runs twice with half the step. At 30 fps that is exactly today's single step. (As built: the whole of `VrmActor.update` takes the two steps, so at 15 fps he is where he would have been at 30, to the last digit; in single steps his tails were up to 37 mm out.)
- **A director** (`src/avatar/acts.ts`), pure and tested like `state.ts`:
  - one act at a time;
  - what starts and ends each act, and what it plays at each motion level;
  - what interrupts what: a new turn's act replaces an idle fidget. A new turn during a hop has the page send him home (`avatar_visit_home`), since only the page knows about turns.
- **Motion levels:**
  - **Functional:** no clip and no effect. His face still shows speech and moods.
  - **Ambient:** clips play at their own pace. Fades instead of the dissolve, no idle fidgets, no idle wisps, and plain springs.
  - **Rich:** everything.
- **Props and spectral hands live in the VRM**, hidden until called.
  - Each prop is a mesh weighted wholly to a hand bone, collapsed by a morph target until a custom expression (`prop_tome`, `tome_open`, `prop_quill`, `prop_watch`, `hands_trace`) opens it. VRMA clips animate custom expressions, so each clip brings its own prop. (As built: each is hidden at a point inside his palm, not at his hand's surface, so nothing of it can show. A morph carries no normals, so a prop is one colour in light and in shade.)
  - (As built: the line he writes is in the VRM too, as a fourth kind of prop on his hips, real strokes of his face's own marks that open one by one at his quill's nib. Nothing has to be drawn beside him in the scene, and his box and hit shape stay as they were.)
  - The spectral hands are a see-through pair, weighted to his real hands but set beside them, so they work in step with his own. One mechanism, and no extra bones.
  - If that reads poorly in the viewer, M5 can give them nodes of their own, moved by the director. That choice is the owner's to approve (the owner's answer 3).
  - (As built: they are weighted to his hips, not to his hands, so they can circle and hurry off while his own do something else. Still no extra bones: morphs take them out, apart, down and away, and a clip's keys go round a circle with two of them. They hide as a hundredth of their size, since the light round their edges needs normals; and for the same reason there are two pairs, one to trace and one to send away. Their material is see-through, the only one that is, and `VrmActor` lights its own rim in the accent.)
- **Effects** (wisps, the dissolve) are drawn in the same canvas and tick, but **never under `vrm.scene`, not even hidden**: three's `Box3` ignores `visible`, and in the experiment a hidden mesh or a point cloud there raised `bounds()` from 1.73 to 2.6. They live in the three.js scene beside it. One that must follow a bone copies the bone's world matrix after `vrm.update`.
  - **Wisps:** a few scrolling-texture ribbons or a few small sprites, never soft point clouds. Idle wisps drift at most 15 physical px a second (1 px a frame at 15 fps). Sprites cover at most 15% of the canvas at rest, and at most all of it in a burst of 0.6 s or less. (As built: sprites, each standing on where it rose from, with a picture made in code. The cap is on every corner of one: where it goes, its top as it grows, and as it leans, worked out where each one is, nearer the camera or further, in the screen's own pixels. Where he is big on the screen they slow down, and where his window is small beside him they are drawn smaller, each for itself.)
  - **The dissolve** uses separate variant materials, compiled at load while he is hidden and swapped in when he hops. Switching shader defines at hop time would recompile MToon mid-hop, and a discard left on all day costs every frame. (As built, `dissolve.ts`: a twin of every material under his model's scene, outlines and props included, MToon or three's own, through `onBeforeCompile` and a program key of its own. An MToon twin shares its original's uniforms, so his tint, expressions and turning glyphs go on in it. Compiled with `renderer.compile` when he is put on, before the first frame, and worn only while any of him is gone. Two-octave value noise over each point of him in the model's pose (after shape keys, before bones), so the patches stay on him; a lit band 0.08 of the noise wide in the accent. The fade below rich is the same twins, with a fine noise fixed to the screen and no band, so what is behind him stays where it was: no see-through layers of coat. 0.6 s each way, eased. Shown in Settings > Model as *Vanish* until M7 puts it on the desk; the glyphs' collapse and the wisps' burst come with the hop. (As built, after the hop: the glyphs' materials, `Glyph…`, the page's `isGlyph`, aren't cut into patches. Each mesh with one has a twin of its own, since what he works with and his second hands share theirs, and draws in to the middle of what it draws in its own pose (its position attribute's box, shape keys and bones aside), after his shape keys and before his bones: his face's three layers to the middle of his face, a prop to where it is put away. A point by 0.7 of the way (eased), coming out from it as he comes back; a fade fades them as the rest of him. Gone with the last of him, at a cut past 1.) `renderer.compile` makes three's programs, but the graphics driver may still do some work at a twin's first draw: if the first hop stutters, M7 draws one frame with the twins on and all of him cut before he is first seen. VrmActor tints the materials he was put on with, never whatever he wears at the time, so a theme changed mid-dissolve reaches the twins through the shared uniforms. A model with a material the twins can't be made for doesn't vanish.)
- **The dissolve is technique only.** Codrops' article shows the method (a noise threshold with an edge band); no code is copied, so nothing goes in `LIFTED.md`.

| Act | When | What he does |
|---|---|---|
| Read | The act `read`: search_web, scrape_web, scrape_website, search_documents, search_memories, read_file, search_files, list_directory, analyze_image, gw2_account, gw2_wallet, gw2_prices, gw2_find_item, gw2_legendary, Gmail and Drive, and any Google tool with no service word. | The tome appears in his left hand and opens. He reads, turning a page now and then, until the next token after the act, or done. |
| Write | The act `write`: save_memory, write_file, edit_file, schedule_message, cancel_reminder, gw2_goal. | The quill appears, and he writes a line in the air that leaves a short-lived trail of glyphs. (As built, for both: he is at it for at least 2 s, since many a tool is done in a blink, and his eyes go to his page or his line. When several tools are called at once, the last that has a clip is what he does: the brain sends all their notices before it runs the first. On his way out of writing the quill swings out to 0.37 of his height, further than in it, so that is what is recorded.) |
| Watch | The act `watch`: list_my_schedules, the calendar tools and `whats_on_today` (his glance at the day). Also a fired `reminder`. | The watch comes out of his vest pocket. He opens it, looks, and closes it. (As built: one gesture of 5.6 s, seen to its end once begun, back in his pocket included, unless he is to listen or has other work; and once a turn, however long the tool or his words take. The watch is his hand's and its chain his body's, and the chain's end goes up along the way his hand does.) |
| Conjure | The act `conjure`: generate_image. | The glyphs flare, and the spectral hands trace a sigil in the air. (As built: his own hands up and open, and the spectral pair in front of him, each tracing half of the ring with a finger while the marks of his face come out along it, then his bow tie in the middle as his face flares. It goes round about every 6 s for as long as the picture takes. The sigil has dark ground behind it, as his face does: over his purple vest its marks couldn't be read.) |
| Snap | The act `snap`: execute_command. | He snaps his fingers, and the spectral hands hurry out of frame and back. (As built: they dwindle to nothing at his sides instead of crossing the frame's edge, which would cut them off in a straight line, and come back the same way; 3.8 s, once a turn. The desk's brain never offers execute_command, so nothing has him do it there yet: only *Settings › Model* shows it.) |
| Place | The act `place` with `card: "desk"`: desk_note. | The hop (below). |
| Bow | The model's first show after start, and the prompt opening (a new `avatar:greet` from the shell). | A small bow from the waist. |
| Listen | Push-to-talk held (local). | He leans in, with a hand cupped by where an ear would be. |
| Moods | The `mood` frame. | Pleased: a slight bow. Alarmed: a recoil, while `surprised` stretches the ring of glyphs. Weary: his shoulders drop. (As built: pleased, with a hand on his breast; alarmed, with both hands up. Once an answer each, as soon as he has been seen at his work, and while the answer's bubble stands and has no apology. Work that cuts one short has it again after; another turn ends it.) |
| Fidget | Rich motion only, every 40–120 s. Never during a turn or while his bubble shows. | A cuff, the cravat, the glyphs rearranging, or a glance at the watch. (As built: called his habits. The glyphs rearranging are his two rings changing places, by a morph of each. The count begins anew whenever he is wanted, and after each, and never the same comes twice running, unless the window has room for no other. Nor has he any while he is arranged; and one is left off as soon as he is wanted.) |

### What the brain tells the desk (M5)

- **New fields on `Progress`:** an optional `act` (`read`, `write`, `watch`, `conjure`, `snap` or `place`) and, for `place`, an optional `card` (a widget name).
  - They come from a `TOOL_ACTS` table beside `TOOL_NOTICES` in `mister_fritz.py`. For Google tools they go by service, beside `google_mcp.NOTICES`, under the same `per_user` gate as the notices.
  - They are sent with the notice, once per tool per turn, as now. A tool with no act sends none.
  - **They travel by a second callback.** All three callers' `progress_callback` take one argument. So the run's metadata gains an optional `act_callback`, which only the companion supplies. The companion then sends one `Progress` carrying both the notice and the act. (As built: `act_callback(act, card)` is called just before the notice's own callback, on the same thread; `TOOL_CARDS` has the card of each tool that places something.)
- **No new cap.** An older desk refuses a welcome whose caps it doesn't know, so a cap would lock it out. The optional field is enough: an older desk ignores it, and a newer desk with an older brain just doesn't act. (As built: that second half needed work. The desk's generated check refuses a frame that lacks any of its fields, so an older brain's every notice would have been lost whole. `gen_protocol_ts.py` now names the fields added since the first desks, `ADDED`, and lets those alone be missing. And `act` is any string to that check, so a desk that meets a later brain's new act loses the act and not the notice.)
  - `companion_protocol.py` changes, and `protocol.ts` is regenerated.
  - The fixtures gain a progress frame with `act` and one without.
- **The desk handles `reminder` for the first time:** the watch, plus the reminder's text in his bubble as a reply's text would be. Never spoken (the owner's answer 2).
  - It has no `turn_id`, so it comes into the turn reducer as an event of its own, as the *unheard* note does (`state.ts`), not as a turn frame.
  - During a turn in flight it waits for that turn's end; while he is parked it waits, as his bubble does.
  - (As built, in `reminders.ts`: it waits for his voice, and for the reply's bubble to go too, a minute at the most; it stays up for half a minute at the least, since nothing is heard of it; one taken away in its first three seconds is given again; one shown over two minutes after it came says when that was, and one that was up as he was parked is given again to say so; and of one schedule's only the newest waits. They wait in the page, so those still waiting when the desk closes are lost; the brain counts them as given.)
- **Only `desk_note` places anything today.** The table names the card each tool changes, so a later tool that changes another card hops there with no new desk code.
- **The act comes when the tool is called, not when it succeeds.** `desk_note` can still refuse after its act is sent (`agent_tools.py`), so the hop places a note only when the card's new `at` arrives.

### The hop (M7)

When an act says `place` with a card:

1. **May he go?** The page calls a new avatar-only command, `avatar_visit`, naming the card.
   - **Where the card is.** The primary monitor's scene page reports each drawn card's rectangle, as it already reports their sizes (an extension of `widget_sizes_seen`), so the shell never repeats the layout's defaults and clamps in Rust.
     - Rectangles are in physical px from the monitor's corner, rounded outward (CSS px × the page's uncapped `devicePixelRatio`, the `wallpaper:fritz` convention), and they include the card's scale.
     - They are sent when a card moves in the layout as well as when it resizes: a move is not a resize.
     - The shell adds the primary host's screen origin. It refuses unless the scene's reported work-area size and scale match the primary now, and the host still sits at the monitor's corner.
   - **The spot** (a pure `spot_beside`): beside the card on the side facing the middle of the screen, 12 px off at 100%, his feet level with the card's foot. His body's extent comes from his hit boxes. It is clamped into the work area; if he would still overlap the card, it tries the other side, and with no room he does it where he stands.
   - It refuses, with a reason, unless all of these hold:
     - the study scene is on and drew the card, with at least half the card on the primary's work area;
     - his window's DPI is the primary's, his window is on the primary, and the spot lies wholly inside its work area. A move that keeps the size inside one monitor can't send `WM_DPICHANGED`, so his scale can't change;
     - he is Locked, shown and not parked, and the display is on;
     - no fullscreen app covers the primary monitor;
     - **no window covers the card.** A new pure test, `card_covered`, over a thin Win32 walk of the top-level windows from the top down (`GetTopWindow`, then `GetWindow(GW_HWNDNEXT)`, as `next_app_window` already walks, capped at 2048; `EnumWindows` promises no z-order). It stops at `Progman`, below which all is wallpaper.
       - **Skipped:** his own window; windows not visible, or minimised; cloaked ones (other virtual desktops, suspended apps, the closed Start menu: visible in name but cloaked); click-through ones; layered ones with alpha 0; the desktop-icon layer; the taskbar, since the card is first clipped to the work area; zero-area windows.
       - **Counted:** everything else, including other apps' topmost windows, menus, tooltips, toasts, the Start menu while open, and Fritz's own Settings and prompt.
       - *As built, after the live checks:* on Windows 11 the open Start menu (SearchHost's `Windows.UI.Core.CoreWindow`) is in a z-band of its own, reached neither by the walk nor by `EnumWindows`, so he went to a card under it. The window in front is now looked at first by the same rules (`front_covers`): the Start menu is in front while it is open.
       - Each window's frame comes from `DWMWA_EXTENDED_FRAME_BOUNDS`, since `GetWindowRect` adds about 7 px of invisible border. The process is per-monitor aware, so all of it is physical px.
       - Covered if any counted frame meets the card shrunk by 4 px at 100%. A walk that loses its place or hits the cap counts as covered.
       - The log names a blocker by class and pid, never a title, so a window that always blocks shows up in M7.
     - `covered_at` doesn't fit: it tests one point above one hwnd, for the mouse hook.
2. **Out.** He dissolves into wisps and the glyphs collapse: 0.6 s, or a fade at ambient. Then at least 4 paced frames with nothing drawn.
   - The page tells the shell through a new command, `avatar_presence` (vanished or shown).
   - While he is vanished, his hit shape is empty and the mouse hook stays out, so clicks pass through where he stood. A cloak leaves the window visible to `IsWindowVisible`, so the hook's own check wouldn't notice.
   - The circle fades at home and snaps back there: the wallpaper's look gets `shown = open && !parked && no visit`, and keeps his home spot. Reporting the card spot while it fades would slide the fading circle across the screen. The portal ring marks the card.
3. **The move: cloaked, so the page's timing never decides what shows.** The page can't know when a frame is on screen (no `requestAnimationFrame`, and no other present callback), and WebView2's frames cross three processes, so a move too soon could leave a ghost of him at the card.
   - On vanished, the shell cloaks his window (`DWMWA_CLOAK`: still composed, never shown, and still visible to Windows, so z-order, topmost and focus are untouched; Firefox does the same for new windows). It sets a mirror bit so the hook stays out.
   - On a worker thread it checks the grant again, calls `DwmFlush` once, then moves the window with one `SetWindowPos`, size unchanged, never a park (a park stops his loop and rewrites home). It reads the rectangle back; a mismatch sends him home.
   - The page draws 2 more empty frames there (the painted handshake's counter), then reports shown. The shell uncloaks, and only then does he reassemble.
   - Hiding through WebView2's controller is rejected: Chromium throttles a hidden page, which would stall the loop. `BROWSER_ARGS` already turns off occlusion tracking, so a cloak shouldn't throttle it either (unverified live: M7 checks it).
   - **Fallback,** if the cloak fails (logged once): no cloak, at least 6 empty frames and two `DwmFlush` calls before the move.
   - A summoning ring flares on the scene at the destination (a new `wallpaper:portal` event).
4. **In, and place.**
   - He reassembles and turns to the card.
   - When the desk card's new `at` arrives, he lays the note on it with a gesture, the spectral hands helping. If no new `at` comes within 3 s (the tool refused, say), he goes home without the gesture. (As built, after the hop's polish: `lay_left` or `lay_right` by the card's side of the screen, so his right hand for a card on the left; the one is the other as in a mirror, which a clip in `clips.json` may say (`mirrors`) and `fritz_clips.py` makes, each bone of one side the other's. What he placed held up before him, laid down out toward the card and pressed flat, his chest and his eyes turned to it and a nod, his face's glyphs flaring as it lands; 3.4 s, reaching 0.335 of his height out. His own hand lays it, with no spectral hands, which he needs for no note. A card he only shows, as the tour does, has the snap still, and so does doing it where he stands.)
   - His bubble goes with him, since it is in his window.
5. **Home.** Out, `avatar_visit_home` (cloak, move, the empty frames, uncloak), in. If his home's size differs from his size now (a DPI change during the visit), the shell resizes and moves him while cloaked.

**The visit is a pure state in the overlay machine.** `Visit{gen, card, spot, back, stage}`, its stages running Granted → Leaving → AtCard → Returning → none.
- **Inputs:** the ask (only when painted, Locked, not parked and no visit on), presence, going home, a timeout, and the existing park, mode, close and destroyed.
- **Effects:** cloak, uncloak, the move, a timer, the portal, and emits.
- **Timeouts:** 2 s to vanish, 2 s to show, at the card 3 s for the `at` plus about 3 s for the gesture (8 s at most), and 2 s to show at home, after which he is uncloaked regardless.
- **Aborts:**
  - a park (the cover watch, or the owner's Hide): move home, park, then uncloak, so he never flashes at home;
  - Arrange, a scale change or a timeout: move home, uncloak, and tell the page, which snaps him visible;
  - close or destroyed: the visit is dropped, and the cloak dies with the window.
- **Home and live spots part ways** for the visit's length. `standing()` feeds six readers today:
  - **home** (the visit's `back`) feeds the saver, reopening the window, and the circle;
  - **live** (the visit spot) feeds the cursor gaze, the cover watch and the prompt's placement;
  - `park()` and closing read the visit's `back`, never the window's bounds, so a visit spot is never saved as home.

**Wiring.** `avatar_visit`, `avatar_visit_home` and `avatar_presence` go in `wire.fixture.json`'s `commands` and in `capabilities/avatar.json`'s list, and each checks its calling window (`from_the_avatar`). `wallpaper:portal` and `avatar:greet` go in its events, and the count test moves from 24.

**Tests.**
- The overlay machine: a table of every stage × input, with a stale instance or generation ignored. Over random sequences: every visit ends with an uncloak after its last move, a park never comes before the move home, and `back` never changes.
- Pure functions: `spot_beside` (both sides, the clamps, no room), the card on screen at scales 1.25, 1.5, 1.75 and 2.25, and `card_covered`'s skip and count table.
- Source scans in the style of `the_mirror_follows_every_step`: park and closing read the visit's `back`; each `standing()` reader uses home or live as listed; every move during a visit follows a cloak; the hook's `why_off` checks vanished.
- The page, with a fake invoke: dissolve → vanished → 2 frames → shown → reassemble; the visit ending mid-dissolve snaps him visible; a new turn calls `avatar_visit_home`.

**At any doubt, he goes home.**
- The shell sends him home at once on a refusal, a timeout, a park, Arrange, Hide or quitting. The shell, not the page, owns where he is.
- The page sends him home (`avatar_visit_home`) when a new turn starts, since only the page knows about turns.
- **When he can't go,** he does it where he stands: the spectral hands flick a glyph toward the card's side of the screen.
- **At functional motion** there is no hop and no gesture.

## The slices

**M0: answers, no code.** The owner took every default on 14 December 2026. What is left is what only the owner can do or approve:
- downloading Blender 5.2.5's portable zip (387 MiB, from download.blender.org, checked against its sha256);
- downloading the VRM add-on's 4.10.5 release zip (1.6 MB, from its GitHub releases, checked against its sha256);
- the npm downloads in M2: `@pixiv/three-vrm-animation` 3.6.1, and three-vrm moving to 3.6.1;
- reading blender.org/about/license in a browser before M2 (the owner's answer 6);
- moving the VRoid sample out of `%APPDATA%\com.divora.fritz\avatar\`, once the owner wants to see the new body.

**C0 needs none of that:** the 2-D model sheet from the proportion table can be drawn and shown before anything is installed.

- **M1, the pipeline spike (model, M).** A block-out script builds:
  - his proportions, in grey: a mannequin from the proportion table, lofted as rings over the joints (as built: plain geometry, so CI tests it without Blender);
  - the humanoid armature, with one pair of helper bones and weights written from the table;
  - one glyph ring with UV rotation and an `aa` bind;
  - all exported headless, by the command and checks in § How he is built.

  The block-out is loaded in the viewer, and, on the owner's say, in the desk through `avatar.vrmPath`. It proves:
  - headless export works on 5.2.5, and fails loudly: a good build exits 0 and writes the file; a build told to raise exits 1; a build missing `hips` exits 1 with the validator's message; two builds give an empty `vrm_diff`;
  - three-vrm 3.5.5 parses it, the helper bones arrive as node constraints, and they turn;
  - `review.py` renders headless (Workbench, else Cycles on the CPU) and writes `metrics.json`;
  - the ring turns, and the `aa` scale bind stays centred;
  - a mood's greyscale emissive bind survives the accent, by the rules in § The glyph face;
  - **the GPU cost,** by § Risks 4's protocol: today's build with the placeholder first, as a new baseline measured that day, then the block-out at 30 fps.
  - `spike0-gpu.ps1` is fixed first: it divides by the samples taken rather than the seconds asked; it runs 3 times and prints the mean, low and high; it waits 3 s before sampling; it reports each state's busiest second. A dev-only `diagnostics.render` block in settings.json (read at page load, like `diagnostics.foregroundLog`) sets the frame rate, the pixel ratio cap, antialiasing and effects for A/B runs, and can loop an act or a hop. (As built, after M7, as M8's first commit: `-Runs` and `-Label` beside `-Seconds`. The block is kept as written and is no window's to set; a debug build hands it to his page as a global as his window opens (`render.ts` reads it, a value it can't use left as ever), and a release build reads none of it. `fps` (10 to 60: slower, a hop couldn't keep to the shell's limits), `pixelRatio`, `antialias`, `wisps` (the effect worth turning off: the dissolve draws only during a hop); `loop` is `read`, `write`, `conjure`, `speak` (his mouth as if he spoke) or `hop` (the desk's card and back, a turn of its own each time for the hop and the director, 2 s after he is home; no snap at the card, where nothing new shows); `magenta` is M7's live test, painting the frames from the one he says he has vanished on until the move, under the cloak; `cloak: false`, read by the shell and the page, moves him the fallback's way, and `magenta` then paints only the first frame with none of him, since the frames after it are seen and the fallback's promise is that one that old never reaches the card. The page logs its renderer, context attributes, samples, pixel ratio and what the block set once a load, through `avatar_renderer`, as the protocol in § Risks 4 asks. Documented in `desktop/docs/SPIKE0.md`'s GPU step.)
  - `src/avatar/springGolden.test.ts` is committed, still under 3.5.5: the placeholder and its VRM 0.x copy, a hip turn and a sideways step, 120 updates, every spring joint's rotation kept at four frames in a fixture.

  Written up in `desktop/docs/MODEL-SPIKE.md`. **Gate:** if headless export fails, the owner runs the add-on's export from Blender's own window, on a `.blend` the script saves. Otherwise, changing the route is the owner's call.
- **M2, his body (model + desk, L).**
  - **First commit, the update:** `"@pixiv/three-vrm": "3.6.1"` and `"@pixiv/three-vrm-animation": "3.6.1"`, pinned exactly, with exactly one `three-vrm-core@3.6.1` in the lockfile. The spring golden test, `tsc --noEmit` and vitest must pass unchanged. A lockstep test checks both packages' versions and core pin match.
  - **M2a, the clothed silhouette (C2):** the full mesh by § How he is built, the budgets in `fritzModel.test.ts`, the load order and the third `Wearing` value. New files: `desktop/public/fritz.vrm`, `desktop/model/`, `desktop/model/design/`, `desktop/LICENSES/fritz-model.txt`.
    - The shape check found his arms hanging 20° out from his sides on the desk, the app's usual pose for any model, and not as his table and C2's pictures have them. His own body now hangs them by the table (`HIS_ARMS`); any other model keeps the usual pose.
  - **M2b, colour and hands (C3):** the palette atlas, outlines on the outer shells, the hands.
    As built, in two commits: colours and outlines, then the hands. The outline goes round all his clothes but
    his buttons, and no edge of them is sharp, since it would tear there. On his gloves it is half as wide, or
    his fingers run together. Each finger and thumb has the three bones VRM names.
  - **M2c, his springs and deformation (C4):** the tails with leg colliders and limits (a hinge, so they can't swing forward), the viewer's stills at desk scale, and the deformation poses. A limit test pushes gravity forward hard and checks each tail stays within its hinge plus 1°.
    As built, in two commits: his tails' springs, then the viewer and the poses. The limit is VRM's spherical one,
    not a hinge: he is seen from the front, where a tail swinging only forward and back hardly shows, so each may
    also swing a little out to its own side (and hardly at all in toward the other).
    Then, as the owner saw nothing of them from the front, his tails were made longer and flared (§ The look),
    and not let in toward each other at all. Last, in place of a viewer for developers alone, the owner asked for
    a model of him in Settings that they can turn. It has the poses: his arms out and up, a bow, a stride and fists.
  - Revisions continue until the owner is happy, each its own commit.
- **M3, the face (model + desk, M).**
  - The glyph textures, the three layers, every bind above, and lookAt type expression. (Only `aa` of the mouth's five: the desk sets no other.)
  - The desk's gaze origin, the accent rules, the mood's 330 ms ease, and the motion-scaled turning.
  - A theming test: after N updates with `setTint` called mid-run, each bound glyph's emissive is the accent × its blended grey to 1e-6, an unbound glyph stays constant, and other materials are untouched.
- **M4, the clip runtime (desk + model, M).** In three commits: the player and his fingers, the pace, then the first clips with the director.
  - **First, a golden idle trace** from today's code: the bones he moves by himself at 1 Hz for 60 s, under a fixed gaze, phase and motion script (`idleGolden.test.ts`). The new runtime must match it within 1e-4°.
  - The mixer and the eight-step tick, the director, `bounds()` from the kept rest box, and effects kept outside `vrm.scene`. Tests: a held pose doesn't drift; he returns to idle after a clip; overlapping clips; a `play()` between ticks doesn't double the head's turn.
  - The pace tier and the springs' fixed step. Tests: `pace.test.ts` (every busy reason gives 30, the 1.5 s linger, idle gives 15); 3 s of springs at 15 fps against 30 fps within 1 mm on the placeholder (4 mm with a timer's uneven frames), a test that must fail without the fixed step.
  - The relaxed finger curl in `restPose()`.
  - The `.vrma` test.
  - The first clips, which need nothing from the brain: the bow (with `avatar:greet`) and the listening pose. (As built: the listening pose is a still one, held for as long as the key is, so the player's easing is his whole way there and back, and takes 0.5 s instead of 0.25: a clip may now say how long. Each act's reach is measured at every frame, the way there and back included, since an arm swings out further as it goes up than it ends: 0.235 of his height for the bow and 0.25 for the listening, of the 0.398 he has. A bow that can't be made when it's due, over a turn or another bow, isn't made later.)
- **M5, his work (brain + desk + model, M).** In four commits: the brain names the act; the tome and the quill; the watch, with reminders in his bubble; the spectral hands, with conjuring and the snap.
  - `act` and `card`, `act_callback`, `TOOL_ACTS`, and `reminder` on the desk.
  - The props and the spectral hands.
  - Clips for read, write, watch, conjure and snap.
- **M6, the eldritch touches (desk + model, M).** In three commits: his habits and the gestures of his moods; the wisps, with the tails' drift; the dissolve.
  - The wisps, within their area and speed caps (`wisps.test.ts` checks the area at each motion level).
  - The dissolve, as precompiled variant materials, or a plain fade if that proves fragile. (Built as variant materials, with a fade of their own below rich.)
  - The tails' drift, idle fidgets and mood gestures.
- **M7, the hop (shell + desk + scene, L).**
  - `avatar_visit`, `avatar_visit_home` and `avatar_presence`, with their wiring.
  - The visit state in the overlay machine, with its tests: home and live spots, the saver, park, Arrange, Hide and cover.
  - The scene's card rectangles, `card_covered`, `spot_beside`, the cloak, and `wallpaper:portal`.
  - (As built, in five commits: 1 where he would go, 2a the visit as a pure state, 2b the shell carrying it out, 2c the ask and the portal, 3 the pages. Commit 1: `widget_sizes_seen` takes the cards' places beside their sizes (`measure.ts`'s `rectOf`, rounded outward, a float's error under a pixel not making one more; sent on a move as well as a resize), kept with the report in `widget_layout.rs`, checked (a widget's, with a size in the same report, with an area, within 65,536 px), and never told to Settings, which shows sizes. `card_of` finds a card on the screen from the primary page's own report (by its label, so one left by a page since closed is never used), measured on the primary as it is now, refusing a page not at the monitor's corner or a card less than half on the work area. `visit.rs` holds the pure `spot_beside` and `card_covered`; `windows_ext::card_cover` walks the real windows from the top. The walk ends at the desktop, `Progman` or the window holding the icons (on Windows 10 a `WorkerW` above `Progman`, which Show desktop raises over every window); a walk that ends anywhere else counts as covered. The taskbars aren't passed over by name: the clip to the work area leaves a docked one out, and an auto-hide one shown over the card counts. Nothing asks for them until commit 2b. Commit 2a: the visit in `overlay_machine.rs`, a pure state beside the window's phase: `Visit { gen, card, spot, back, stage, moved }`, its stages Granted, Leaving, AtCard and Returning, each with a limit (2, 2, 8 and 2 s). The ask names the window it comes from and which way the card is from him, and is refused unless that window is painted, Locked and not parked with no visit on (two new refusals, Visiting and Arranging). Vanished once granted: Cloak, then Leave (to the spot, his size unchanged), then the stage's timer. The move done (`Moved`), the status says so; the page draws its empty frames and says he is shown: Uncloak. Home the same way, with Return. A move read back elsewhere on the way there turns him home; at home he is shown wherever the window went. A timeout, or the shell's doubt (`VisitAbort`), sends him home at once: Cloak, Return, Uncloak. The window's own inputs end a visit when they end what it needs: Arrange and a page reloading send him home first, a park comes between the move home and the uncloak, and closing sends him home too, the cloak going with the window. Every end of a visit while he is away carries a `Return` with the visit's `back`, which the shell keeps as his home, so park, closing and the saver read `back` through it and never the window's bounds at the card. What the shell must do with them (2b): it steps the visit's own inputs on the main thread; the move to the card waits on `DwmFlush` on a worker, then runs on the main thread only if the visit is still leaving and unmoved, so a trip home stepped in between leaves it nothing to do; a `Return` runs at once on the main thread and moves no window the tray's Hide has parked ahead of it. The status carries the visit (`{gen, card, side, stage, moved}`, or null) for the page. Tested by a table of every stage against every input, and by 50 random walks of 5,000 inputs kept where a visit may start: every move cloaked and to where its visit says, a visit never over while cloaked or away, a park never from the card, a visit's home never changed. Nothing sends the visit's inputs until 2b. Commit 2b: the shell carries the visit out. The page's two commands, `avatar_presence` and `avatar_visit_home`, check their window and step on the main thread, waiting for the status there; the stage timers and the move post their steps to it. `Cloak` and `Uncloak` set `DWMWA_CLOAK`; a failed cloak is logged when it starts and stops failing, and the next move waits on two `DwmFlush` calls, not one (so the page draws 6 empty frames before it says he has vanished, cloak or not: commit 3). `Leave`: a worker flushes, then on the main thread the move runs only while that visit is still leaving and unmoved and the window not parked; home is set to `back` and the window marked away before one `SetWindowPos` (moved and sized, never activated or reordered), then read back for `Moved`. `Return`: at once, home is `to` and the window goes there, sized too, unless it is parked (the unpark takes it there); the mark comes off once he is home or off screen (a park takes it off too, so a move Windows refused leaves readers on `home` until then), and `Moved` is stepped inline. The commands answer with the status once the effects have run, a move home having said it is done; a failed uncloak is tried once more. While the window is marked away, a park and closing keep `home`, never the window's bounds. The app's side of the effects is a small trait, so whole visits, and a park at the card, run from the machine's own lists through the shell over a fake. `standing()` parts in two: home (the saver, reopening, the circle) and `live()` (the cursor gaze, the cover watch, the prompt). The mirror gains `away` (vanished until home again), and the mouse hook stays out while it is set ("he is visiting a card"); the circle counts him unshown during any visit, at home. A scale change during a visit sends him home (`VisitAbort`). Nothing asks for a visit until 2c. Commit 2c: the ask. `avatar_visit` (`instance`, `card`) checks its window, takes only one of the five widgets' names, and runs on the main thread, so what it reads of his window is still so as it is stepped. The machine's own refusals come first (`may_ask`, which `Visit` asks again), then a window not home (still at a card after a move Windows refused, or still off screen with its unpark not yet run), then the pure `visit::plan`, each of its reads made only when those before it didn't refuse, the monitors read once: the display on; his window's middle on the primary, at the primary's DPI; no fullscreen app over the primary; the card, from the primary's page (homed and told it is the primary, its host's corner the origin); his body, the rectangle round his hit boxes, fresh and his window's; room beside the card (`spot_beside`, at the primary's scale, on its work area); and last the walk over the windows. Which way the card is goes by his body's middle, not his window's. The ask's `back` is his window where it stands (the machine refuses a parked one). Granted, a ring flares where his core will be, on the page the card was found on (`wallpaper:portal`, `{x, y, size}` as the circle has them, its sample in the fixture), under its own guard, so the page hears of the grant whatever befalls the ring; the page draws it in commit 3. Grants and refusals are logged with the card, a cover by class and pid. Nothing calls `avatar_visit` until commit 3. Commit 3: the pages. A `progress` with the act `place` and a card keeps the card on the turn (`state.ts`'s `place`, the newest, until the next turn; not shown). `hop.ts`, pure, runs the page's side from the shell's statuses and each frame drawn: it asks once a turn while the turn is on; granted, he dissolves (a fade below rich motion) and says he has vanished only after 6 frames drawn with nothing of him, his wisps hidden with the last of him; moved, 2 more such frames, then shown, and only at `atCard` does he come back, his eyes to the card's side and down to it (the gaze, not a turn of his body). Once the card shows what he placed (his desk, its note's new `at`; any other card, any change) and he is whole, he snaps his fingers over it, what it showed before being taken as the tool's notice is applied, since the card's new frame follows within milliseconds, long before he asks: the M5 `snap` clip, his second hands off and back, in place of a gesture of its own; nothing new within 3 s of his arrival, he goes home without it. Home the same way, through `avatar_visit_home`. While none of him is drawn his hit shape is empty, so a click where he stood is the desktop's. A new turn sends him home (at once before he is at the card, else gone first), and a gesture of the old turn's is let go, so the director never counts it as the new one's. A visit the shell ends while he is away (a timeout, a park, Arrange, a new scale) leaves him whole at once; one it ends before he has gone, or after his shown at home, has him come back as he was going. A visit not his own is sent home, once. Refused, or where his model can't dissolve, he snaps where he stands; with no motion, nothing at all. The page makes his dissolve for each model before he is first drawn, tinted, and already gone if his hop has him gone, and lets the old one go before the old model. The pace stays at 30 while a hop is on. The study scene draws the ring (`portal.ts`) where his core will be, in the accent, opening a little and fading over 2.2 s by the page's clock (so one cut short by a cover never comes back), only while its loop runs and never in a kept frame. Left for later: the wisps' burst and the glyphs' collapse as he goes, and a gesture of his own for placing.)
  - The page's sequence, and the fallback where he stands.
  - **Live, on the owner's say:**
    - a debug variable paints the frame before the move solid magenta, and the owner's 60 fps screen recording, stepped frame by frame, shows no magenta at the card in 20 hops; again with the cloak off, to measure the fallback;
    - the log shows the cloak's result, frames ticked while cloaked (more than 0), and the page still visible;
    - the cover test: Notepad over the card refuses and is named; the Start menu open refuses, closed allows; a window there on another desktop, or minimised, allows; an auto-hidden taskbar with the card at the bottom edge allows; Settings over the card refuses.
- **M8, the gate (docs, S).**
  - The README's *His body*: what he is, where his scripts are, how to rebuild him, and the override.
  - The GPU measured again by § Risks 4's protocol: idle at rich and ambient, speaking, a looped read, a looped conjure, and a looped hop.
  - The owner's checks.
  - (As built, in three commits. caf8b30: the measuring tools, `diagnostics.render` read by a dev build alone and the `his renderer:` line, in `desktop/docs/SPIKE0.md`. The runs, on 18 December 2026, 3 × 60 s each on the Intel GPU with the study scene on: idle ambient 1.40, idle rich 6.25 (its parked figure low), a looped read 2.60, conjure 3.11, speaking 3.93, and the looped hop 12.09, which 2489f29 brought to 4.38 by having the study scene draw only the ring's patch between its own 10 fps frames and keep 10 fps for the circle's fades. The placeholder's re-baseline was never run: he no longer wears it. Then *His body* in `desktop/README.md`, the hop written up beside his other acts, and `desktop/model/README.md` brought up to date.)
- **M9, a spike: a better thinking model than gpt-oss? (brain, S to M).** Not part of his body. It comes last because the owner asked for it at the end of this plan (15 December 2026).
  - **Why.** The owner chose gpt-oss (`gpt-oss:20b`, `modelfiles/gpt-oss-20b-modelfile.txt`, num_ctx 32768) a while back, and newer open models may do the same job better. On 14 December it showed three faults, each now guarded:
    - it ended a turn without a word after four tool calls (778ae05);
    - it passed tool arguments outside the schema four times (20ecf5e);
    - it then wrote a tool call that wasn't JSON, which Ollama refused with a 500 (b7046da).

    A model that calls tools cleanly would hit those guards less often. The guards stay, whatever the spike finds.
  - **The budget: about the same usage.**
    - **Memory:** gpt-oss holds about 12 GB of the RTX 5080 Laptop's 16 GB while pinned (OLLAMA_KEEP_ALIVE=-1), at 32k context. A candidate must fit there at num_ctx 32768, all on the GPU, with the same headroom.
    - **Roles:** the owner's `.env` uses gpt-oss for both THINKING_OLLAMA_MODEL and FAST_OLLAMA_MODEL, because two models at 32k don't fit together. So the candidate is judged in both roles, or as a pair that fits together.
    - **Speed:** it must be no slower than gpt-oss, by the numbers below.
  - **What it must have:**
    - Ollama's native tool calling (the library's `tools` capability), including while streaming.
    - It must run under `langchain_ollama`'s ChatOllama and `create_agent` as today. Changing the model must need nothing but the model name and a modelfile.
    - If it reasons, its thinking must be kept apart from the reply (Ollama's `think`), with a way to set how much.
    - A licence that allows this use, named in the write-up.
  - **Not in scope:**
    - the embedder (`mxbai-embed-large`: changing it means re-embedding Chroma, and `refuse_stored_embedders` guards that);
    - the vision model (llava);
    - cloud models.
  - **Step 1, desk research (read-only, no downloads).**
    - Read ollama.com/library, filtered by `tools`. For each candidate, from its own page, note: its sizes per quantisation, context length, capabilities and licence.
    - Read published reports of tool-call reliability, kept apart from benchmark marketing.
    - Families to look at first, all to be checked, since the library will have moved since mid-2026:
      - Qwen3: the 14B dense model, and the 30B-A3B mixture of experts, which at Q4 may not fit 16 GB, so it is measured part-offloaded;
      - Mistral Small 3.2 (24B) and Magistral Small;
      - Granite 4;
      - Phi-4-reasoning (14B);
      - Gemma 3 (12B), if it has tool support in Ollama;
      - whatever is newer than these.
    - **Output:** a table of every candidate. A shortlist of at most three, each with its download size.
  - **Step 2, the shortlist, on the owner's say.** Each download is named with its source and size, and approved before it is pulled. Every run on a real model needs the owner's say, as always. The brain is stopped while the GPU is measured, and the owner's game is not running.
  - **Step 3, the bench.**
    - A script runs a fixed set of prompts through the real agent, with each tool faked at its network edge: GW2 answered by fixtures, no real key, no web.
    - The cases:
      - this week's three: gathering tools on every character (one call with `slots`), every character's bags, and "this legendary" after a `/gw2` command;
      - the Wages of Stars question, where gpt-oss once wrongly brought in PvP;
      - a reminder, a desk note, a web search, and a plain chat turn.
    - Each case runs 5 times on each model, gpt-oss included as the baseline. For each model it measures:
      - **tools:** the right tool; arguments that pass the schema first time (validation errors counted); calls Ollama couldn't read; replies with no words; turns that hit the step bound;
      - **voice:** stays in Fritz's persona, with the mood tag first (`mood_tags`);
      - **speed:** load time from cold; time to the first token and tokens per second, at about 2k and 24k tokens of context;
      - **memory:** peak GPU memory (nvidia-smi), whether it all sat on the GPU, and whether the runner crash that `ollama_recovery` handles appears.
  - **Step 4, the write-up.** The table, the bench's numbers and a recommendation go under a *Findings* heading added here. The bench script is committed under `scripts/` only if the owner wants to keep it for later comparisons.
  - **Gate.** Switching is the owner's call, after a live trial on the owner's say. A switch is its own commit:
    - a modelfile in `modelfiles/` at num_ctx 32768;
    - its line in `run.bat`;
    - the default in `fritz_utils.py`;
    - the README;
    - and a note for the owner to change their `.env`, which is not edited unasked.

    If nothing beats gpt-oss within the budget, the write-up says so, and nothing changes.
  - **Findings (18 December 2026).**
    - **Step 1, the library.** Read on ollama.com, filtered by `tools`. Most new models are too big for 16 GB all on the GPU at 32k: Qwen 4 35B-A3B (37 GB), Qwen 3.8 and 3.6 27B (18–23 GB), Inkling-2-mini 26B-A5B, Muse Glimmer 30B, Nemotron 3.5 Lightning 30B, Gemma 4 26B and 31B, Mistral Small 3.2 and Magistral (24B). gpt-oss has no newer 20B. Phi-4-reasoning has no `tools` in Ollama. Ministral 3 14B and Granite 4.1 8B have tools but no thinking.
    - **What fits, with tools and thinking:**

      | Model | Download | Licence |
      |---|---|---|
      | `qwen3.5:9b` | 6.6 GB (Q4_K_M) | Apache 2.0 |
      | `gemma4:12b` | 8.0 GB (Q4_K_M) | Apache 2.0 |
      | `bonsai-2:27b` | 8.3 GB (ternary, Q2_0) | Apache 2.0 |
      | `mimo-v2.6:9b` | 6.6–8.7 GB | MIT; an agent fine-tune of Qwen 3.5 9B, kept in reserve |
      | `ornith-1.5:9b` | 6.6 GB | none named, so left out |

      Published tool-call reports were thin and anecdotal. The bench is what decided.
    - **Steps 2 and 3, the bench.** The first three above, on the owner's say ("Pull all three", then "Stop it and run"), against the brain's own `gpt-oss:latest`. The brain was stopped and no game was running.
      - How it ran: the eight cases above, five runs each, through `ask_stuff` and the real agent. ArenaNet, the web search, the scheduler and the desk were faked, and the GW2 recipes were the real `gw2_data/forge.json`.
      - Seven cases were desk turns, where the mood tag is asked for. The reminder was a Discord DM, since the desk offers no reminder tools.
      - Every model got num_ctx 32768 and nothing else, as a modelfile would give it, with thinking at its own default, as the brain passes no `think`.

      | Per model, 40 turns | gpt-oss:20b | gemma4:12b | bonsai-2:27b | qwen3.5:9b |
      |---|---|---|---|---|
      | Right tool, and the task done | 37 | **40** | **40** | 32 |
      | Arguments refused by the schema | 0 | 0 | 0 | 1 |
      | Calls Ollama couldn't read | 0 | 0 | 0 | 0 |
      | Replies with no words (asked again) | 1 | **0** | 1 | 22 |
      | Turns at the step bound | 0 | 0 | 0 | 0 |
      | Mood tag first (35 desk turns) | 31 | **35** | **35** | 31 |
      | Median turn | **4.5 s** | 7.8 s | 5.8 s | 4.4 s |
      | Median time to his first words | 3.6 s | 7.0 s | 3.8 s | 3.3 s |
      | Slowest turn | 12.1 s | 14.6 s | 23.5 s | 12.3 s |
      | First token, about 2k tokens in | **0.5 s** | 1.2 s | 1.7 s | 0.7 s |
      | First token, 23–27k tokens in | **3.9–4.1 s** | 10.2–10.5 s | 19.3–19.9 s | 6.4–6.7 s |
      | Reading the prompt at 24k | **6,500 tokens/s** | 2,700 | 1,400 | 4,300 |
      | Writing, at 2k and at 24k | **152 and 127 tokens/s** | 118–130 and 122–127 | 69 and 60 | 103 and 87 |
      | Peak GPU memory, the model alone at 32k | 13,194 MiB | 9,676 MiB | 10,408 MiB | 7,508 MiB |
      | All on the GPU; runner crashes | yes; 0 | yes; 0 | yes; 0 | yes; 0 |
      | The fast role (ProfileSignals, 5 runs) | 5, in 2.0–4.6 s | 5, in 1.9–3.2 s | 5, in 2.6–4.2 s | 5, in 19–33 s |

    - **What each got wrong:**
      - **gpt-oss.**
        - Three times it asked which weight class a weapon was, instead of calling `gw2_legendary`: twice for Wages of Stars, once for "this legendary" (Twilight).
        - Once its whole reply was `{}`, after leaving the desk note.
        - It gave one reply with no words, which the guard asked again, and four desk replies without a mood tag.
        - It writes narrow no-break spaces inside names and numbers ("Mystic Coin", "× 300"). The bench's text check missed one good bags answer for that, counted as done above.
      - **qwen3.5:9b.**
        - Six times it said it had set the reminder or left the note without calling the tool. That is the worst fault here: a false claim.
        - It wrote `[tool:desk_note]` as its whole reply once, and showed the person mood tags in the wrong shapes three times (`[face:weary]`, `[moody: dry]`, `mood:dry`).
        - The guard had to ask again after 22 replies with no words. One reply stayed empty even then.
        - Not recommended.
      - **bonsai-2:27b.**
        - Clean but slow: a legendary plan took 15–18 s a turn, at half gpt-oss's writing speed, and its first token at 24k took about 20 s.
        - Once, unasked, it replaced the person's desk note with a jotting of its own (the eclipse date).
        - Not recommended.
      - **gemma4:12b.**
        - No fault in 40 turns.
        - It is slower: about 3 s more a turn, its replies about twice as long, and about 10 s to the first token at 24k against gpt-oss's 4.
        - It uses about 3.5 GB less of the GPU, which leaves room beside it for the embedder, or a second model.
      - No model brought PvP into Wages of Stars.
    - **Limits.**
      - Five runs a case is a small sample, and the GW2 answers were fixtures.
      - Load times (5–18 s) varied with Windows' file cache. With OLLAMA_KEEP_ALIVE=-1 that is paid once, at the brain's start.
      - Ollama's `/api/ps` gives Gemma 4 as 1.5 GB, so the memory figures are nvidia-smi's.
      - The bench script stays in scratch, not under `scripts/`, unless the owner wants it kept.
    - **Recommendation.** Gemma 4 12B is the one candidate that beat gpt-oss at what this spike was for:
      - clean tool calls, with no pointless questions, no empty replies, and his mood tag every time;
      - in less memory.

      It fails the plan's speed rule, though: turns take about 3 s longer, and a long conversation starts about 2.5 times slower. So, by the gate above, nothing changes yet. The next step, on the owner's say, is a live trial of `gemma4:12b` in both roles, to judge whether the extra seconds matter in use. If they do, gpt-oss stays, and the guards keep covering its faults.
    - **The live trial, and a second round (18 December).**
      - The owner tried Gemma 4 live (`gemma4-fritz`: `gemma4:12b` at num_ctx 32768, set in the brain tab's command, the `.env` untouched) and found it "a little too slow".
      - Where its time goes: replies twice as long, writing 20% slower, and its thinking. The system prompt's fixed part comes first, so Ollama's prefix cache already spares it the long prompt. (It didn't: his memories, new for each message, stood before the tools, and Gemma read the whole prompt again each time. Plan 26 found it on 22 December, and its E2 put them last.)
      - Gemma 4's thinking is only on or off. No modelfile setting turns it off; the request must (`think: false`, ChatOllama's `reasoning=False`).
      - The plan allows a model that doesn't reason ("If it reasons…"). So round 2, on the owner's say ("Pull and run"), benched three configurations:
        - Gemma 4 with its thinking off;
        - `ministral-3:14b` (9.1 GB, tools, no thinking, Apache 2.0);
        - `granite4.1:8b` (5.4 GB, tools, no thinking, Apache 2.0).

      | Per model, 40 turns | Gemma 4, thinking off | ministral-3:14b | granite4.1:8b |
      |---|---|---|---|
      | Right tool | **40** | **40** | 34 |
      | Task done | 32 | 36 | 34 |
      | Replies with no words; arguments refused | 0; 0 | 0; 0 | 0; 0 |
      | Mood tag first (35 desk turns) | **35** | **35** | 25 |
      | Median turn (gpt-oss 4.5 s, Gemma thinking 7.8 s) | 2.4 s | 2.1 s | **1.3 s** |
      | First token at 23–27k tokens | 10.1–10.3 s | 12.8–13.9 s | 7.6–8.4 s |
      | Writing, at 2k and at 24k | 114 and 104–116 tokens/s | 66 and 43 | 101 and 59 |
      | Peak GPU memory at 32k | **9,680 MiB** | 14,046 MiB | 10,496 MiB |
      | The fast role (5 runs) | 5, in 0.5–0.8 s | 5, in 0.7–1.0 s | 5, in 0.5–0.6 s |

      - **What each got wrong:**
        - **Gemma 4, thinking off.**
          - "This legendary" failed all five times: it called `gw2_legendary` with no name, was told "Which legendary?", and asked the person, though the prompt said they had just run `/gw2 legendary` for Twilight.
          - For the gathering tools, three times in five it passed `kind="gathering"` (a collection, for unlocks) instead of `slots`. It was told "Which character?" and asked each character in turn. The answer was right, from four calls instead of one.
        - **Ministral 3.**
          - Four times in five it called `gw2_legendary` without the name the person gave ("Wages of Stars"). It then made things up ("three Wages of Stars", "a legendary armor set"), against the game rule.
          - It uses more memory than gpt-oss, and writes slowly.
          - Not recommended.
        - **Granite 4.1.**
          - For the bags, four times in five it called `gw2_find_item` with no name and asked which item.
          - Twice it wrote the desk note as text instead of leaving it. Ten desk replies had no mood tag, and six of those showed the person one in the wrong shape (`mood:weary`).
          - Not recommended.
    - **Recommendation, second pass.** Gemma 4 12B with its thinking off: turns faster than gpt-oss's, with Gemma's clean tool calls and his mood tag every time, in 3.5 GB less of the GPU. Its two slips are the brain's to fix, and the fixes help any model:
      - `gw2_legendary` given no name, just after the person ran `/gw2 legendary` for one, answers for that one. "Which legendary?" also tells the model to call again with a name, if the person said one.
      - `gw2_account` for equipment, with no character, reads a slot group given as `kind` ("gathering") as the slots it means.

      Then a setting for the brain to turn a model's thinking off, a re-run of the bench on Gemma, and a live trial, each on the owner's say. A switch, after that, is its own commit as above.
    - **A third round, after the fixes (18 December).** Both fixes (`ac41e19`) and the setting (`44a92d2`) were pushed first. The bench was then run again on Gemma 4 with its thinking off, ten times each, the brain stopped (22:12 to 22:16) and no game running. The judge now counts a turn by what the tool answered: Twilight's plan, or every character's gathering tools in one answer, whatever the model passed.

      | 80 turns | Gemma 4, thinking off, with the fixes |
      |---|---|
      | Right tool, task done | 80, 80 |
      | Guards needed, invalid calls, wordless replies | none |
      | Mood tag first (70 desk turns) | 70 |
      | Median turn | 2.3 s (13.7 s the first, loading) |
      | Fast role | 0.4 to 0.8 s, 10 of 10 |
      | Peak GPU memory | 9,252 MiB |

      - "This legendary": all ten called `gw2_legendary` with no name, as before, and were answered for Twilight.
      - The gathering tools: all ten passed `kind="gathering"` (five with `slots` too), and were answered in one call.
      - What is left is his face. Gemma tagged 70 replies of 70 `weary`, and in the second round 35 of 35, where gpt-oss mixed `dry` (18) and `weary` (13). The brain lists the four tags without saying when each fits, `weary` last (`mood_tags.ASK`), and Gemma seems to take the last. A line for each tag, saying when it fits, would let any model choose by meaning.

      So Gemma 4 with its thinking off now does everything the bench asks, in half the time gpt-oss takes. The next steps, each on the owner's say: a live trial with `OLLAMA_THINK=false`; the mood tags' meanings; then a switch, as its own commit.
    - **The mood tags' meanings, tried (18 December, `c4bc233`).** Each tag now says when it fits, with his rest face (`dry`) last, for anything else. Five runs of each case, on the owner's say, the brain stopped (22:44 to 22:52), with three new cases each wanting one mood:

      | 50 desk turns | Gemma 4, thinking off | gpt-oss |
      |---|---|---|
      | Mood tag first | 50 | 49 (one turn lost to a runner crash) |
      | Good news: pleased | 5 of 5 | 5 of 5 |
      | A leak: alarmed | 5 of 5 | 2 of 5 (3 weary) |
      | Four hundred receipts: weary | 5 of 5 | 5 of 5 |
      | All its tags | dry 26, weary 14, pleased 5, alarmed 5 | dry 28, weary 12, pleased 7, alarmed 2 |

      - Gemma, which had tagged 70 of 70 `weary`, now rests at `dry` on the GW2 answers, the web search and the greeting. It still looks weary at "this legendary" (4 of 5) and the desk note (5 of 5), chores of a kind.
      - gpt-oss still begins with a tag, as with the old wording.
      - gpt-oss's own faults stood, as in round 1. Seven times in ten it asked the weight class of Twilight or Wages of Stars, both weapons, without calling a tool. It wrote one desk note as text, and once asked for its characters' names. Its one "bags" miss was the judge's: it writes "Mystic Coin" with narrow spaces.
      - Gemma called a tool on 5 of the 10 good-news and leak turns (`gw2_legendary` with no name, `save_memory`, the time), which the bench counts as the wrong tool; each still answered, with the mood wanted.
    - **A deeper comparison, Gemma 4 with its thinking off and gpt-oss (19 December, on `045a498`).** The owner asked how good the replies are, how well each uses its tools, and how fast. 23 cases, five runs each, the brain stopped (23:44 to 23:59). The 12 new cases:
      - the Incinerator, asked as the owner asked it on Discord, and on the desk with "the full list";
      - the wallet, a price, and where an item is;
      - a reminder and a price in one ask, and the reminders set;
      - a sum, Tokyo's time, a fact and advice;
      - achievements, which nothing can answer yet.

      The bench's judge was put right after the run, from the saved replies: gpt-oss's narrow spaces, numbers in words ("three hundred"), the plan's new first line. The replies were then graded blind by one Claude grader, two runs of each case, the models' names hidden and their order shuffled.

      | 115 turns each | Gemma 4, thinking off | gpt-oss |
      |---|---|---|
      | Right tool | 108 | 102 |
      | Task done | 106 | 101 |
      | Turn time: median, p90, slowest | 1.4 s, 4.9 s, 6.9 s | 2.3 s, 9.2 s, 24.9 s |
      | GW2 answers, median | 1.7 s | 4.6 s |
      | First words, median | 0.7 s | 2.1 s |
      | Graded better, of 46 pairs | 31 | 6 (9 ties) |
      | Correct, complete, voice (1 to 5) | 4.26, 4.24, 3.91 | 4.17, 4.17, 2.39 |
      | Peak GPU memory | 9,680 MiB | 13,198 MiB |
      | At 24k tokens: reading, writing | about 2,800 and 115 tokens a second | about 6,500 and 128 |

      - gpt-oss reads and writes faster, but its thinking makes every turn slower.
      - **Gemma** gave the whole plan when asked for "the full list", 5 of 5. Asked "how far away I am" on Discord, it still cut the plan 4 times in 5, keeping 9% to 52% of its lines. It said *Pride and Prejudice* was first published in 1817 (it was 1813), five times in five, searches or none. On good news it called a tool five times in five, harmlessly.
      - **gpt-oss** asked a weapon's weight class without calling a tool 7 times in 15 (the Incinerator twice over, and Wages of Stars). Its reply to Tokyo's time was once a desk note's raw JSON, and it once said Ana had two bags she hasn't.
      - In "remind me in 15 minutes to check the trading post, and tell me what a Glob of Ectoplasm sells for", gpt-oss asked the price first. The brain then refused the reminder five times in five, since GW2 was in the turn, and once gpt-oss said it was set. Gemma booked it first, five times in five.
      - gpt-oss's voice was the grader's chief complaint: plain markdown lists, curt answers. It worked the sum out itself, rightly; Gemma called the calculator.
      - Next, on the owner's say: the switch, or not. Whatever the model, the plan could be shown beneath his reply, as /gw2 legendary shows it, so that no model can cut it. And a reminder asked for in the same breath as a GW2 question might be allowed.
    - **Coding, Gemma 4 and gpt-oss (19 December, on `026883d`).** The owner asked how the two compare on complex asks like coding. A bench of its own (`bench3.py`, in scratch like the others), through the brain's real agent on Discord, three runs of each ask, the brain stopped (17:06 to 17:26). Every answer was checked by running it, never by its looks:
      - nine asks answered in chat: merging intervals, parsing durations, an LRU cache, Roman numerals, a binary search that never returns, word counts, tasks in dependency order, a calculator without `eval`, and a GW2 recipe's base materials. The Python in the reply was run against hidden tests (5 to 14 each);
      - four jobs in a small project, with his own file tools and `execute_command` (allowed as for his owner, `python` and a few readers only): two bugs to fix without touching the tests, a class to change, a report script to write and run, a rename across three files. The project was then checked with tests of the bench's own, the report with a second CSV.

      Gemma 4 with its thinking on was tried too, though the brain can't yet turn it on (`OLLAMA_THINK` takes only false). The first scoring took every `python` block in a reply, `>>>` examples and all; five of gpt-oss's answers failed to load for that alone, and were rescored, for all three, on their definitions only.

      | 39 turns each | Gemma 4, thinking off | Gemma 4, thinking on | gpt-oss |
      |---|---|---|---|
      | Chat asks, every test passed (of 27) | 24 | 26 | 23 |
      | Chat turn: median, p90 | 3.9 s, 8.2 s | 14.7 s, 39.1 s | 4.2 s, 8.0 s |
      | Project jobs, every check passed (of 12) | 9 | 12 | 8 |
      | Project turn: median, slowest | 6.0 s, 8.7 s | 13.4 s, 39.3 s | 10.7 s, 14.0 s |
      | Ran it again after its last edit | 9 of 12 | 12 of 12 | 9 of 12 |
      | Tool errors; step bound; wordless | 2; 0; 0 | 5 (3 a refused `rm`); 0; 0 | 12; 2; 2 |
      | Peak GPU memory | 9,454 MiB | 9,454 MiB | 14,013 MiB |
      | Graded: explanation, code, voice (1 to 5) | 2.89, 3.67, 2.89 | 3.22, 4.22, 3.00 | 3.33, 3.89, 1.00 |
      | Graded best, of 9 | 3 | 5 | 1 |

      The grades are one Claude grader's, blind, over one run of each chat ask, the three replies' names hidden and shuffled; it was told the tests were run apart, so graded what a reader meets.

      - **Gemma, thinking off**, fails on plain inputs when it fails: two duration parsers of three refused even `45s`, and one calculator refused all division. In the project it fixed one of the two bugs, three times in three, then said "the tests should now pass" without running them; once it argued the median of 1 to 4 was 3.5.
      - **Gemma, thinking on**, passed everything but one calculator, which gave 0 for an empty string. It ran the tests after every edit. It is three or four times slower: 43 s median on the duration parser.
      - **gpt-oss** slips at the edges: `0s` refused twice, and one calculator made `-3 + 5` into -8, a wrong answer with no error. Once it listed the GW2 recipe's ingots beside their ore. In the project, two of its four misses began with the brain's `search_files` (below); a third rename garbled a path (`app??`) and ran out of steps; the fourth, a report script, guessed the CSV's columns (`Name`, `Quantity`) without reading it, matched nothing, and, unable to run it, gave made-up sample output. It saved two memories in the middle of the jobs.
      - The grader: gpt-oss wrote plain technical markdown every time, with no Fritz at all, though it often explained most. Gemma kept his voice, but too often turned from dry to belittling ("Do try not to break it") and seldom explained its solution. Once Gemma with its thinking off left its working in the code (a loop that does nothing, under "This logic is slightly flawed... Let's refine"), and once a worked example in a comment was wrong.
      - Two of the brain's own faults, found on the way:
        - `search_files` matches its glob against the file's bare name (`file_tools.py`), so a glob with a `/` (`**/*.py`, `**/*`), the form gpt-oss writes, finds nothing anywhere. gpt-oss was told "No matches found for 'area_rect' in 0 files" seven times, in two renames of three, and lost its way in both: one hit the step bound, one ended without a word.
        - `execute_command` on Windows: `python3` is the Microsoft Store's stand-in, which says Python was not found. Gemma tries it first in 18 of its 24 project turns, as on Linux, and goes on to `python`; gpt-oss tried it first in 2, and once took Python for missing. The workspace's `python` is whatever is first on the PATH (here 3.12, without pytest), which the tool's prompt doesn't say.
      - So for coding as for the rest, Gemma 4 with its thinking off is as good as gpt-oss and quicker, but it is the hasty one: its slips break plain inputs, and it doesn't check its work. With its thinking on it is the best of the three, by the tests and by the grader, at three or four times the wait. gpt-oss explains well, drops his voice, and stumbles more with the file tools. Next, on the owner's say: `search_files` matching a path glob; `execute_command` saying it is Windows and `python` (or taking `python3` as `python`); and perhaps Gemma thinking on the turns where his workspace tools are in play.

Each slice gets the owner's checks in `plans/owner-checks.md`, as before.

**Order:**
- C0, then M1, M2 and M3, in that order.
- M4 can go any time after M2.
- M5 and M6 need M4.
- M7 needs M5 (the `place` act) and M6 (the dissolve).
- M9 is last, as the owner asked. It touches none of the body's files, so the owner may move it earlier.

## What not to build

- **Nothing third-party in the repo:** no Mixamo motion, BOOTH items, VRoid presets or AI-generated meshes.
- **No post-processing** (bloom, composer passes) on the transparent window until it has been tested there. The glow is emissive.
- **No `requestAnimationFrame`, CSS animation, or second always-visible window.** Effects live in his own canvas and tick.
- **No per-theme outfits** (plan 14's Q10 stands). The theme reaches him through outline, rim and the glyphs' glow.
- **No change to the owner's `fritz.vrm`, and no move.**
- **No hop he can't make safely,** no hop across monitors, and no hop at functional motion.
- **No guessing tools from notice text.** The brain names the act.
- **No new speech.** A reminder in the bubble is shown, never spoken.

## Risks, ranked, and how each is handled

Researched 14 December 2026. Each risk says how it is handled, what checks it, and what to fall back to. Three are now settled by experiment (3, 7 and 8, in node against the installed libraries); the rest have a design and a check in their slice.

1. **Scripted modelling looks crude.** Still the largest risk: Claude's eye on stills is not reliable, and cloth, shoulders and hands are hard in code.
   - **Handled by:** what reads at his size (silhouette, flat colour, layers, pose: § The look); box modelling from one proportion table, with clothing as geometry steps, weights on the cage and helper bones at the shoulders and elbows (§ How he is built); numbers before eyes (`metrics.json` gates every export); and the owner's checkpoints C0–C5, starting with a 2-D model sheet before Blender is even installed.
   - **Fallback inside the route:** if the joins at the crotch or armpits pinch, those pieces are built with the Skin modifier and the rest lofted.
   - **Quality ceiling:** a clean toon figure with a tailored silhouette, on a par with a competent indie low-poly character. Not VRoid's drawn folds, sculpted lapels or expressive hands, but it should read well at 420–850 px.
   - **Commission when:** C2 (the black silhouette) fails twice; the hands or shoulders are still wrong after three rounds at C3 or C4; or the owner wants him shown over 1,000 px tall. The `--piece` seam lets an artist remodel only the coat or hands, for less than the £500–£3,000 a whole model costs (1–4 weeks; ask for the source file and the right to modify it).
2. **The add-on's headless export fails, or its API changes.** The add-on's own CI exports headless on Windows with Blender 5.2, so this is now small.
   - **Handled by:** Blender 5.2.5 LTS and add-on 4.10.5 pinned by hash and refused otherwise; `--python-exit-code 1` before `--python` (the old command had it after, so a failed build would have exited 0); `{'FINISHED'}` required of validation and export, since a refused export doesn't raise; `--check` against the committed file within the add-on's tolerance.
   - **Why the pin matters:** 27 add-on releases from May to November 2026, and 4.0.0 renamed scripting properties. The add-on supports Blender 4.2 to below 5.4, and CI tests up to 5.2.0.
   - **Checks:** M1's four (good exits 0, raise exits 1, missing `hips` exits 1, two builds diff empty).
   - **Fallback:** Blender 5.2.0 exactly (the build the add-on's CI runs), or 4.5 LTS. Last, the owner exports from Blender's window, on a `.blend` the script saves.
3. **The accent fights the emissive binds. Settled.** Measured: an accent written before `vrm.update` is erased; multiplied on after it, by the rules in § The glyph face, it is exact over 1,000 frames, two moods at once, and theme changes mid-run.
   - **What remains:** a material shared by two mesh parts gets its binds twice. `fritzModel.test.ts` checks every glyph material is used once and every bind is unique.
   - **Checks:** M3's theming test.
   - **Fallback:** no emissive binds on the glyphs; the code sets `emissiveIntensity` from the mood weights, the colour stays the accent, and the binds keep only scale and offset.
4. **GPU cost on a transparent window.** The owner's bound stands: animating minus parked at most half as much again as the baseline.
   - **What costs here:** mostly a fixed cost per frame (the MSAA resolve, Chromium's composite, the present, DWM's blend of 870k pixels at 200%), not triangles. So the real model at 30 fps should cost about what the placeholder does, and **frames per second and canvas pixels are the levers.** Inferred from the cost structure: an estimate, which M1 replaces with a measurement.
   - **Handled by:** the 15 fps pace when nothing moves fast, with the springs on a fixed step (§ His animations); the authoring rules (§ The look); the wisps' area and speed caps and the precompiled dissolve (§ Effects). Antialiasing, the pixel ratio of 2 and `powerPreference: "low-power"` stay as they are.
   - **Which GPU:** Chromium on Windows renders every WebGL context on its GPU process's adapter, the low-power one by default, so `powerPreference` does nothing today. A Rust test beside the `BROWSER_ARGS` test refuses `--force_high_performance_gpu`, which would move him to the RTX 5080 and keep it awake.
   - **Protocol (M1 and M8):** `spike0-gpu.ps1` (fixed in M1), 3 runs × 60 s per scenario, on AC power, in the hybrid GPU mode, at 3840×2400 and 200%, with no video playing, the study scene on, and the mouse untouched. Fritz's adapter must be the Intel with the RTX's difference about 0. The page logs its renderer, context attributes and MSAA samples once at load.
   - **The baseline is measured again in M1.** Spike 0's 5.6% was a 5-second sample, taken before the study scene existed. If today's figure differs by more than the runs' spread, the 1.5× applies to the new figure, and the owner is told.
   - **The gate applies to the busy state** (30 fps, rich motion, a clip looping, wisps). Proposed budget (estimates until M1): body 6.0, glyph face 0.2, idle wisps 0.8, props and spectral hands 0.4, springs and mixer 0 (they run on the CPU). Busy at most 7.4, under 8.4. Idle at 15 fps is recorded, aiming at 4.5 or less, below today's 5.6. The hop is recorded as its busiest second, softly limited to 15, each leg at most 2 s.
   - **Fallback, in order:** cut the wisps' area; pixel ratio 1.5 (about a third less of WebView2's share; softer outlines); antialiasing off at 200%; the tails' drift off; one glyph layer fewer. Drawing only the bottom 72% of the window comes last, since it changes the framing, hit shape and bubble maths.
5. **The hop flickers, or lands in the wrong place.**
   - **Handled by:** cloaked while away: the shell cloaks his window before the move and uncloaks only after the page has drawn there, so the page's timing never decides what shows; every abort uncloaks last. A card rectangle in physical px with the scale checked; a DPI precondition a same-size move can't break; `card_covered` with its skip and count lists; a pure visit state with timeouts and aborts (§ The hop).
   - **Unverified until M7:** cloaking a layered, topmost tool window (the documented cases are ordinary and child windows); that a cloak never throttles his page; whether elevated windows report being cloaked.
   - **Checks:** the machine's table and invariants, the pure functions, the source scans, and M7's live magenta test and cover checks.
   - **Fallback:** if the cloak fails, at least 6 empty frames and two `DwmFlush` calls before an uncloaked move. A window that always blocks hops shows up in the log by class and pid; a skip list for it is the owner's call.
6. **Gestures leave his frame or his hit shape.** The limit is the window, 0.398 of his height each side at 340×640, so clips are checked in screen space and the director skips one too wide for the window now (§ His animations). A hand outside the hit boxes is harmless. `bounds()` is kept at rest explicitly, and effects never go under `vrm.scene`.
   - **Fallback:** measure the hit shape once per clip, lazily at its first play (about 140 ms, once).
7. **The three-vrm 3.6 update changes his springs. Settled.** From 3.5.5 to 3.6.1 only the spring bones changed, and without a limit their maths differs only by float rounding. The animation package pins core exactly, so both move to 3.6.1 together.
   - **Handled by:** the spring golden test committed under 3.5.5 in M1; the update as M2's first commit, pinned exactly, with the lockstep test. Limits only act on files that carry them (the add-on writes them), which is the intended change.
   - **Fallback:** both pinned at exactly 3.5.5 (three-vrm-animation 3.5.5 is on npm, with the same source), and leg colliders instead of limits.
8. **Breath and look turned into offsets change his idle. Settled.** The eight-step tick (§ His animations) matched today's idle to within 3.4e-6° over 60 s on both rigs, kept a held lean exact, and returned to idle after every clip. The obvious designs failed in four measured ways, which the steps avoid.
   - **Checks:** M4's golden idle trace, recorded from today's code first, and the drift, return, overlap and between-ticks tests.
   - **Fallback:** additive clips through the same steps.
9. **The owner's sample overrides him.** The README and M0 say so. The app never moves that file.
10. **The scripts' licence.** Blender's stated position since 2017 is that published scripts must be GPL-compatible, and running a bpy script inside Blender falls on that side. Output is the maker's.
    - **Handled by:** the scripts are GPL-3.0-or-later and generic; what makes him Fritz (proportions, profiles, palette, glyph strokes, key poses) lives in `desktop/model/design/`, all rights reserved; the model and clips are all rights reserved. Quake's code went GPL while its data files kept their terms, which is the precedent for the split.
    - **What remains:** anyone may run GPL scripts, so the design data must hold what is his, and review keeps it there. US copyright protects AI-assisted work only where a human made the expressive choices, which weakens "all rights reserved" over anything Claude writes, under any option. Not legal advice.
    - **Fallback:** the scripts in a separate private repo, with only the model public.

## The owner's answers (14 December 2026)

The owner took every default. This plan is written to them; the risk research refined how two of them are carried out (4 and 6).

1. **Credit in the file's meta:** the name on the repo's commits, with the VRM licence fields set to all rights reserved (the author only, no redistribution, no modification).
2. **A reminder on the desk:** the watch gesture, and the reminder's text in his bubble, never spoken.
3. **Spectral hands:** weighted to his own hands and set beside them. Nodes of their own only if the viewer shows that reads poorly.
4. **The GPU bound:** animating minus parked at most half as much again as the baseline on the iGPU. Carried out as § Risks 4 says: the baseline is measured again in M1 (Spike 0's 5.6% until then), and the bound applies to the busy state.
5. **How often he fidgets:** once every 40–120 s, at rich motion only.
6. **The scripts' licence:** the owner reads blender.org/about/license and confirms before M2. Until then, as § Risks 10 says: the scripts carry a GPL-3.0-or-later notice, his design data and the model and clips are all rights reserved. The other choice stays open: the scripts in a separate private repo.

## Later, not in this plan

- He dangles by the collar while dragged in Arrange.
- His glyphs dim to embers after a long quiet, and a candle appears at night.
- A wisp of acknowledgement when the cursor rests on him.
- Seasonal touches, such as a scarf in winter.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 48)

- **49.** Fritz's own body is built by committed Blender scripts with the VRM add-on, pinned (Blender 5.2.5, add-on 4.10.5) and refused otherwise. The scripts are generic and GPL-3.0-or-later; his design lives as data in `desktop/model/design/`, all rights reserved, and so do the built model and clips, committed as his default body (pending the owner's read of Blender's licence page: answer 6). A `fritz.vrm` in app data still overrides it, and the CC0 placeholder stays as the tests' fixture and the last resort.
- **50.** His face is glyphs: MToon 1.0 materials turning by their own UV animation, driven by expression binds under the names the code already uses (`blink`, `aa`, `happy`, `surprised`, `sad`, `look*`). Blink and speech move the glyphs; only the moods change their glow, easing over at least 330 ms. The glow is greyscale in the file, multiplied by the theme's accent.
- **51.** His gestures are VRMA clips keyed by script, played through three-vrm-animation inside the paced loop. Breath and look are offsets laid over the clips and taken off each tick. Functional motion plays none, and nothing third-party goes in the repo. He draws at 15 fps when nothing moves fast, with his springs on a fixed 1/30 s step.
- **52.** The brain names what a tool is doing (`act` on `progress`, as an optional field and with no new cap, so older desks still connect). The desk never reads notice text to guess.
- **53.** He visits a widget card only when he can see it and reach it on one monitor. The shell owns the visit, keeps his window cloaked while he is away, never lets a visit change his home, and sends him home at any doubt.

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
- **Blender's licence page** (blender.org/about/license): not read. It sits behind a bot check, so the owner reads it (answer 6).
- **Local:**
  - three-vrm 3.5.5 and three 0.187.0 in `node_modules`;
  - the owner's `fritz.vrm`: its own JSON, read and not changed;
  - a search for Blender and VRoid Studio on this PC (neither installed).

**Second pass (14 December 2026).** blender.org, docs.blender.org, projects.blender.org and developer.blender.org refused automated reads throughout, so Blender facts come from its source on GitHub or from secondary sources, as marked.
- **The VRM add-on:** its `.github/workflows/test.yml` and the Windows run at the v4.10.5 commit; `tests/` (`util.py`, `test_vrm_import_export.py`, `test_vrm_animation_rendering.py`); `exporter/export_scene.py`, `exporter/vrm1_exporter.py`, `editor/validation.py`, `editor/search.py`, `editor/t_pose.py`, `editor/make_armature.py`, `importer/vrm_diff.py`; `CHANGELOG.md`; `blender_manifest.toml`; its v4.10.5 release asset; vrm-addon-for-blender.info's scripting API.
- **Blender's source** (github.com/blender/blender): `source/creator/creator_args.cc` (argument order, `--python-exit-code`, checked again on 14 December); `appdir.cc` (portable mode); `bl_extension_cli.py`; `rna_mesh_api.cc`, `rna_modifier.cc`, `object_data_transfer.cc`; commits 2d5935a9c0 (scripts and the GPL, 2017) and 8bd14cb3aa; `release/license/license.md`. download.blender.org's 5.2.5 listing and `.sha256` (read with curl). Blender 5.2's release (phoronix.com).
- **three-vrm:** v3.5.5…v3.6.1 compared on GitHub, and `lib/three-vrm.module.js` 3.6.1 from jsDelivr diffed against the installed 3.5.5; `createVRMAnimationClip.ts` and `VRMExpressionLoaderPlugin.ts` on its dev branch; the npm registry (`three-vrm-animation` 3.6.1's dependencies, checked again on 14 December).
- **three 0.187, installed:** `PropertyMixer.js`, `AnimationMixer.js`, `AnimationAction.js`, `Box3.js`, `SkinnedMesh.js`, `WebGLRenderer.js`, `WebGLRenderLists.js`, `morphtarget_vertex.glsl.js`. three-vrm 3.5.5, installed: the expression manager and colour bind, `VRM.update`'s order, `_generateOutline`, the spring joint's update.
- **Chromium:** `drawing_buffer.cc` (the explicit MSAA resolve), `ui/gl/gl_switches.cc` (dual-GPU rendering off on Windows), `ui/gfx/win/hwnd_util.cc`. WebView2Feedback issue 5072 (`--force_high_performance_gpu`). Mozilla bugs 1824053 and 1906358 (cloaking until painted).
- **Microsoft Learn:** `SetWindowPos`, `DWMWINDOWATTRIBUTE` (`DWMWA_CLOAK`, `DWMWA_CLOAKED`, `DWMWA_EXTENDED_FRAME_BOUNDS`), `DwmFlush`, `EnumWindows`, `GetWindowRect`, `GetLayeredWindowAttributes`, `WM_DPICHANGED`, `ICoreWebView2Controller`, and the high-DPI desktop guide.
- **Crates, installed:** tao 0.35.3 (`set_outer_position`), wry 0.55.1 (the WebView2 container), tauri-runtime-wry 2.11.3.
- **Licences:** the GPL-3.0 text (sections 2 and 5) and the FSF's GPL FAQ; Superhive's support article 247, quoting blender.org's licence page; Debian's copy of Blender's manual (`extensions/licenses.rst`); GitHub's "Licensing a repository"; the US Copyright Office's report Part 2 (29 January 2025); id Software's Quake README. Not legal advice.
- **Modelling:** MakeHuman's 2020 licence FAQ and licence page (assets CC0); MB-Lab's licence page (AGPL, avoided); Quaternius' Universal Base Characters; CG Channel on Blender Studio's Human Base Meshes (CC0 by its snippet, not read first-hand); the VRMC_node_constraint-1.0 specification. No base mesh is used.
- **Experiments,** in scratch and not committed: 190 vitest tests against the installed libraries (the accent rules, the eight-step tick, clip reach and bounds), plus the six model test files run unchanged against the patched actor.

## Appendix: index entry for `plans/README.md`

> [18. Fritz's own body](18-fritz-model.md) — the eldritch butler.
> - **The look:** a tall, gaunt figure in a black double-breasted tailcoat with silver buttons, a Divora-violet vest and cravat, and white gloves, with a void for a head and sigil-style glyphs turning where his face would be.
> - **How he is made:** built by committed Blender scripts with the VRM add-on, and committed as his default body, all rights reserved.
> - **The face:** VRM 1.0 MToon UV animation and expression binds, so blink, speech, moods and gaze show on the glyphs with no new shader.
> - **What he does:** gestures are VRMA clips keyed by script, played by a director in the paced loop (read, write, watch, conjure, snap, bow, listen, moods, fidgets). The brain names each tool's act on `progress`, and he hops to a widget card through a shell-owned visit, falling back to a gesture where he stands.
>
> Slices M1–M8, after plan 17's PRs 21 and 22, then M9: a spike on whether a newer Ollama model beats gpt-oss at about the same usage. Decisions 49–53 proposed. Second pass (14 December): the owner took every default, and each risk now has a researched answer, three of them settled by experiment.
