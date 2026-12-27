# Fritz's body: the build scripts

Plan 18 (`plans/18-fritz-model.md`) builds Fritz's VRM from scripts, run
headless in Blender. This folder holds those scripts, and `design/` holds
what makes him Fritz, as data the scripts read.

Where things stand: **built** (plan 18, M1 to M7); the desk's README has
all of him, under [*His body*](../README.md#his-body). He wears his tailcoat, vest, cravat,
trousers, shoes and gloves, each in its own flat colour and outlined; his head
is an egg with a hollow cut into its front, and his glyphs are in it: a ring
of twelve, a dotted ring inside it that turns the other way, and his bow tie
at the middle. His voice, his moods, his blink and where he looks all show on
them: the ring hangs under his bow tie in a smile or a frown, or stretches
to an oval. The VRM humanoid armature has helper bones at his shoulders and elbows,
three bones to each finger and thumb, and a chain of three down each of his
coat's tails, which swing on VRM spring bones. He has fifteen clips
(*His clips*, below), and what he works with: a tome, a quill, a watch, a
sigil and a second pair of hands.

## What's here

- `build_fritz.py`: runs inside Blender. Checks the pinned versions, builds
  him, validates, and exports the VRM. Any failure raises, so Blender exits 1.
- `fritz_body.py`: his clothed body, box-modelled from the table and
  `design/garments.json`. His coat, cuffs and gloves are one cage of quads
  and his trousers another, mirrored and smoothed once; the rest are parts
  of their own, and his lapels, vest and buttons are laid on the cloth
  beneath. There is no body under the clothes. No Blender, so CI tests it
  (`tests/test_model_body.py`).
- `fritz_mesh.py`: the mesh kit it uses: loops joined by quads, mirroring,
  one level of Catmull-Clark with creases, and sheets laid on cloth.
- `fritz_rig.py`: the rig, his landmarks and his head's egg, as plain
  geometry in glTF's axes (`tests/test_model_build.py`). Which bones sit on
  which landmarks, and how each ring's weight is shared, is his design: it
  reads them from `design/rig.json`. His fingers' bones and his tails' are
  with the shape of his hand and of his tails, in `design/garments.json`,
  which `fritz_body.py` reads.
- `fritz_springs.py`: what of him swings, from `design/springs.json`: the
  capsules his legs are to it, and each chain of bones with its springs'
  settings and how far each may turn. The app's own three-vrm does the
  swinging, so its tests check that (`desktop/src/avatar/fritzModel.test.ts`).
  A tail meets his legs only along its bones, so its front edge goes into a
  leg that moves too far: a clip keeps it within 35° back, or 30° back and
  5° out together, or 10° out alone, or 25° back and 15° across behind him.
  No Blender either.
- `fritz_palette.py`: his colours, as small pictures of swatches: one lit,
  one in shade, and one of how much of its width each garment's outline has.
  Each face samples the middle of its garment's swatch, so all of them take
  two materials: `Cloth`, with an outline, and `Trim` (his buttons and his
  face's hollow), without. An outline is his clothes again, pushed out along
  their normals, so no edge of `Cloth` is sharp: a sharp one has two
  normals, and the line would tear there. No Blender either.
- `fritz_glyphs.py`: his face's layers, each drawn from stroke data as a
  picture of its own, and what each of his expressions does to it. A layer
  has a disc of its own, the nearer ones with a hole for those behind, so his
  face has depth as he turns. They glow in grey: the desk multiplies that by
  the theme's accent (`desktop/src/avatar/VrmActor.ts`), so a layer's material
  must be named `Glyph…` and belong to one mesh. What moves fast (a blink, his
  voice) moves them and never changes their glow. Where a mood lays the ring
  out anew (`hang`, `stretch`), that is its disc's shape (`fritz_rig.py`),
  and a morph target; and so it is where his two rings change places. No Blender either.
- `fritz_props.py`: what he works with, from `design/props.json` and his
  marks in `design/face.json`: a tome, a quill, the line of glyphs he
  writes, a watch on its chain, the sigil he conjures with, and his second
  hands. Each is a mesh of its own on one bone, and all of it is at one
  point inside him until a custom expression moves it into place, by a morph
  of the same name (`prop_tome`, then `tome_open`). A morph goes straight, so
  what goes round something (his watch's lid, its chain's end in his hand) has
  a second one that takes it out to where it is half way. Plain Python too.
  His second hands are his own gloves again (`fritz_body.py`), with their
  fingers as the data says, in a see-through material of their own,
  `GlyphGhost`. They hide as a hundredth of their size and not as a point: a
  morph carries no normals, and the light round their edges goes by those.
  So there are two pairs, each made in the shape it comes out in: one traces
  (`hands_trace`), and one is sent away (`hands_go`). Their faces are in the
  order they are drawn in, the nearest first from the front, so no finger
  shows through another. Two morphs take the first pair round a circle
  (`hands_apart`, `hands_down`), as a clip's keys say.
- `fritz_clips.py`: his clips, from `design/clips.json` (*His clips*, below).
  No Blender, so CI builds them again and compares
  (`tests/test_model_clips.py`).
- `review.py`: runs inside Blender too. Builds him, poses him, renders
  him and writes `metrics.json` (below).
- `fritz_review.py`: what the review works out from what it reads, as
  plain Python, so CI tests it. It reads the model sheet's own drawing
  (`desktop/scripts/model_sheet.py`) for the table's outline.
- `run.py`: runs a build script in the pinned Blender, headless, with
  Blender's arguments in the safe order. Standard library only.
- `design/`: his proportions, garments, rig, face, palette, springs, props,
  clips and the VRM file's meta. All rights reserved (`design/NOTICE`).

## His clips

What he does (a bow, a hand to his ear, a book read) is a VRM Animation file each, in
`desktop/public/anims`, which the desk lays over his idle
(`desktop/src/avatar/acts.ts` says when). `design/clips.json` has each as a
few poses and when he is in them, as angles; the script eases from one to the
next, 30 times a second, and writes the files. A clip that `shows` something
brings out what he works with too: `prop_tome` from nothing to whole, then
`tome_open`. It eases from key to key there too, or goes on through one marked
`"on"` without stopping, as his second hands do round their sigil. One that
says only `"mirrors"` is another as in a mirror: laying a note on a card to
his left (`lay_right`) is laying one on a card to his right (`lay_left`),
each bone of one side the other's, a turn about x the same and about y or z
the other way. Nothing
comes or goes in under a third of a second, since much of
it is lit; and one that is cut short fades in its own time or the next one's,
whichever is longer (`desktop/src/avatar/clips.ts`). After any change to it, to his bones, or to his props' names:

```powershell
python desktop\model\fritz_clips.py
```

`--check` writes nothing, and exits 1 if a file isn't what the design says.
Any Python will do, with nothing installed.

`desktop/src/avatar/acts.test.ts` plays each file on his own body, the way
there and the way out of it at any moment included: all of him must stay in his window and below
his bubble, and `acts.ts` records how far out he gets. A clip that goes once
begins and ends as he stands, and is at most 4.5 s long, or 3 s for a bow and
6 s for a look at his watch. One that loops ends as it
was at the moment `acts.ts` has it go round from, what comes before that being
how he takes up his work: it may last 8 s, so that he doesn't turn a page every
other second. None moves his eyes, his mouth or his face: those are the
desk's. One may have his face flare, or its two rings change places, by an
expression of its own (`flares` in `design/face.json`). The first is a glow on
top of his mood's. The second lays his outer ring out, as a mood does, so it
is only for when he shows none: both at once would throw it off his face.
The same tests put his right hand round his tome at every frame, never through
it, his quill's nib at each glyph as it comes, his watch's ring at the end
of its chain, all the way up and down, and his second hands' fingertips on
their ring as it opens, with the rest of them clear of him. After a change to how he takes his watch
up, `ring` in `design/props.json` is where that has to be.

They play on a model of yours too, which mimes his work: it has no tome to
bring out. It hangs its arms a little further out than
he does, so they come in by about 15° for the bow. One whose bones have no
names can't be turned by a clip, and only idles.

## The tools, pinned

Both live outside OneDrive, under `%LOCALAPPDATA%\Programs`, and the build
refuses any other version.

| Tool | File | Size | sha256 |
|---|---|---|---|
| Blender 5.2.5 LTS | `blender-5.2.5-windows-x64.zip` from https://download.blender.org/release/Blender5.2/ | 387 MiB | `1fad54a676c3bb08fdcb5a2ae1eaaf02f8c492af02bd5ca292bcdbb28b6bb29a` |
| VRM Add-on for Blender 4.10.5 | `VRM_Addon_for_Blender-Extension-4_10_5.zip` from https://github.com/saturday06/VRM-Addon-for-Blender/releases/tag/v4.10.5 | 1.6 MB | `5f0dd6a277f33961cc453ca401d36ae99272f6bcd06994e8c375d2b922b44bf1` |

Check each download before unpacking it:

```powershell
Get-FileHash -Algorithm SHA256 .\blender-5.2.5-windows-x64.zip
```

Unpack them like this:

- **Blender:** the zip's `blender-5.2.5-windows-x64` folder becomes
  `%LOCALAPPDATA%\Programs\blender-5.2.5\`. Make an empty `portable` folder
  beside `blender.exe`, so Blender keeps its settings there and nowhere else.
- **The add-on:** the zip's files go in
  `%LOCALAPPDATA%\Programs\vrm-addon-4.10.5\io_scene_vrm\`, so that
  `blender_manifest.toml` sits directly inside `io_scene_vrm`. It's never
  installed into Blender: the build puts it on Python's path for each run.

## Building him

From the repo's root, with any Python 3.11 or later:

```powershell
python desktop\model\run.py --out $env:TEMP\fritz.vrm
```

`run.py` runs:

```
blender.exe --background --factory-startup -noaudio --offline-mode --disable-autoexec
  --python-exit-code 1 --python desktop\model\build_fritz.py
  -- --addon-dir %LOCALAPPDATA%\Programs\vrm-addon-4.10.5 --out …
```

Blender runs its arguments in order, so `--python-exit-code 1` comes before
`--python`: placed after it, a failed build would exit 0.

What the build does, raising on any failure:

1. refuses any Blender but 5.2.5, and any add-on but 4.10.5 (read from its
   `blender_manifest.toml`);
2. puts the add-on on Python's path, enables it, and starts from an empty
   scene, as the add-on's own tests do;
3. builds him from `design/`, every mesh visible and skinned;
4. requires `vrm.model_validate`, then `export_scene.vrm`, to return
   `{'FINISHED'}`, and the file to start with `glTF`. A refusal quotes the
   validator's own findings.

Every build also prints the add-on's search for a humanoid in the bones
("Structure search", "Generated mappings"), at warning level. That's the
add-on's own chatter, not a finding: the build assigns every humanoid bone
itself, and the file keeps that mapping.

### Putting him in the app

The app wears the build committed as `desktop/public/fritz.vrm`. After any
change to the scripts or to `design/` that shows on him, build it again and
commit it with the change:

```powershell
python desktop\model\run.py --out desktop\public\fritz.vrm
```

`tests/test_model_body.py` fails when the committed body's shape, weights or
colours, or his glyphs, aren't what the scripts build,
`tests/test_model_props.py` when what he works with isn't,
`desktop/src/avatar/fritzModel.test.ts` when an expression doesn't do what his
design says or the file outgrows plan 18's budgets. Neither sees everything in
it: `--check`, below, does.

### Its other options

- `--check FILE`: build into a temporary file and compare it with `FILE`
  through the add-on's `vrm_diff`, at its tolerance (0.00055), and its
  images byte for byte, which `vrm_diff` doesn't read. Exits 1 and lists
  the differences when they differ. Two builds match within that
  tolerance, not byte for byte.
- `--save-blend FILE`: also save the `.blend`.
- `--fail`: stop before exporting. It proves a failed build exits 1.
- `--omit-bone NAME`: leave a humanoid bone unassigned. It proves the
  validator refuses, in its own words. A name that isn't one of his
  humanoid bones is refused before building.
- `run.py`'s own: `--blender EXE`, `--addon-dir DIR`, and `--script NAME`
  for another script. Its `SCRIPTS` lists them: `build_fritz.py` and
  `review.py`. The rest of this folder's Python is library code.

`run.py` exits with Blender's exit code: 0 for a good build, 1 when the build
raised. It exits 2 when Blender or the add-on isn't where it looks.

## Reviewing him

Numbers first, then pictures, then the owner's eye (plan 18, Checking his
look). From the repo's root:

```powershell
python desktop\model\run.py --script review.py --out-dir $env:TEMP\fritz-review
```

`review.py` builds him as `build_fritz.py` does, then:

1. measures what the build holds: triangles, materials, texture size,
   draw calls, influences, shape keys, skinning, open edges (every part is
   closed), the hem of each tail, and the width and depth of the fourteen
   rings his clothes follow (his shoulders' with the padding his coat adds;
   the table's other rings lie inside his shoes, gloves and collar, which
   have sizes of their own);
2. renders his front in the T-pose to measure his chest and waist, which
   his arms hide at rest (the frame cuts off his outstretched arms, so
   this one isn't kept as a picture);
3. stands him in his rest pose, his arms turned from the T-pose to where
   the table puts them (and his fingers straight, as the file has them: the
   desk bends them a little), and checks his parts for faces that cross, his
   shoulders for the girth they keep, and his knee ring's height. The table
   draws his arm 2 cm into his side, and his sleeve and coat are one part,
   so a sleeve resting against his side, or folding at its own armpit, is
   counted apart (`sleeveAgainstCoat`), with a limit of its own;
4. renders him orthographic from the front, his right side, behind and
   three-quarters (`front.png`, `side.png`, `back.png`,
   `three-quarter.png`), 800 × 1600 pixels over 2 m, with a guide at every
   head unit and each garment in a grey of its own, and all four in flat
   black side by side (`silhouettes.png`), which checkpoint C2 judges;
5. reads his silhouettes from the renders' alpha, so they don't depend on
   the engine, and compares them with the table's outline: the model
   sheet's drawing and his coat's tails (intersection over union);
6. writes `metrics.json` with every gate, prints them, and exits 1 when
   one fails.

The gates: a height of 1.85–1.95 m and the table's within its tolerance;
heads tall, shoulders, chest, waist, hips, crotch, fingertips, knee and
tails' hem within the table's tolerance of the sheet's numbers; each of the
fourteen rings' width and depth within the same tolerance; each outlined
view's IoU at least 0.92; at most 30,000 triangles, 12 materials, 1024²
textures and 32 draw calls; no vertex with more than 4 influences or weights
not summing to 1, no shape keys but his rings of glyphs' (his moods lay the outer
one out anew, and a clip has the two change places), nothing unskinned, no open edges, no crossing faces (faces
meeting at a corner cross when they share a line over 1 mm) and at most 90
pairs where his sleeves rest against his coat; each shoulder keeping at
least 0.9 of its T-pose girth at rest.

`--engine` picks the renderer: `auto` (the default) tries Workbench, which
needs the logged-in desktop's GPU, and falls back to Cycles on the CPU,
lit by an even white world, when Workbench fails or renders nothing. A
render with nothing in it is an error, never a reading.
`--out-dir` must be outside the repo: the review's pictures stay out of it.
`fritz_review.py` holds everything the review works out from what it
reads, so CI tests it (`tests/test_model_review.py`).

The review has him at rest only: the desk's tests see his bow and his work
(*His clips*, above), at every frame. Every gate passes. Lowering his arms leaves each shoulder ring 0.92 of its T-pose
girth, by the helper bones there; on the M1 block-out, without them, it was
0.88.

At his elbow the helper bone turns nearly the whole ring of his sleeve, and
nearly all of the sleeve's bend is within about 4.5 cm of it: `fold`
(`design/garments.json`) places the cage's rings either side, which
subdividing then spreads a little. So his arm turns a corner, and at the
corner keeps over nine tenths of its thickness however far it bends, and
over three quarters just beside it. Blended over the arm's whole length, it
curved like a hose, and in his bow he lost over a quarter of his elbow.

### If headless export ever fails

Plan 18's gate: build with `--save-blend`, open the `.blend` in Blender's own
window, and export from the VRM add-on's menu. Any other change of route is
the owner's call.

## Licences

- Every script here is GPL-3.0-or-later (`COPYING`), and says so on its
  first line.
- `design/` is all rights reserved (`design/NOTICE`), and nothing in it
  carries a licence line.
- The VRM file he's built into is all rights reserved too. Its own meta says
  only his author may use him, nobody may pass him on or change him, and his
  author is credited.

CI never runs Blender. `tests/test_model_build.py` checks everything the
scripts decide before Blender sees it, `tests/test_model_body.py` the shape
of him, `tests/test_model_props.py` that of what he works with, and `desktop/src/avatar/fritzModel.test.ts` the committed file. The
pictures stay out of the repo.
