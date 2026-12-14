# Fritz's body: the build scripts

Plan 18 (`plans/18-fritz-model.md`) builds Fritz's VRM from scripts, run
headless in Blender. This folder holds those scripts, and `design/` holds
what makes him Fritz, as data the scripts read.

Where things stand: **M1, the block-out.** A grey mannequin lofted from the
proportion table, the VRM humanoid armature with a pair of helper bones at
the elbows, and one glyph ring that turns, with an `aa` and a `happy` bind.
His clothes, hands and face come in M2 and M3.

## What's here

- `build_fritz.py`: runs inside Blender. Checks the pinned versions, builds
  him, validates, and exports the VRM. Any failure raises, so Blender exits 1.
- `fritz_rig.py`: the rig and the lofted shape, as plain geometry in glTF's
  axes. No Blender, so CI tests it (`tests/test_model_build.py`). Which
  bones sit on which landmarks, and how each ring's weight is shared, is
  his design: it reads them from `design/rig.json`.
- `fritz_glyphs.py`: the glyph ring's texture, drawn from stroke data. No
  Blender either.
- `run.py`: runs a build script in the pinned Blender, headless, with
  Blender's arguments in the safe order. Standard library only.
- `design/`: his proportions, rig, face, palette and the VRM file's meta.
  All rights reserved (`design/NOTICE`).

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
  for another build script. Its `SCRIPTS` lists them; later slices add
  theirs. The rest of this folder's Python is library code.

`run.py` exits with Blender's exit code: 0 for a good build, 1 when the build
raised. It exits 2 when Blender or the add-on isn't where it looks.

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
scripts decide before Blender sees it, and the pictures stay out of the repo.
