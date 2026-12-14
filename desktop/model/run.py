# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nick Sanft
"""Run one of this folder's build scripts in the pinned Blender, headless,
with Blender's arguments in the safe order (plan 18, The command).

    python desktop/model/run.py --out %TEMP%\\fritz.vrm
    python desktop/model/run.py --check %TEMP%\\fritz.vrm

Its own options come first; everything else goes to the script:
  --blender EXE     default %LOCALAPPDATA%\\Programs\\blender-5.2.5\\blender.exe
  --addon-dir DIR   default %LOCALAPPDATA%\\Programs\\vrm-addon-4.10.5
  --script NAME     one of SCRIPTS below; default build_fritz.py

Exits with Blender's own exit code (1 when the script raised), or 2 when
the tools aren't where it looks. Standard library only; Blender runs the
script, this file never imports bpy.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The build scripts, by their path in this folder. The rest of its Python
# is library code, which Blender would run to no effect and exit 0.
SCRIPTS = ("build_fritz.py", "review.py")


def programs():
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs"


def command(blender, script, addon_dir, args):
    """Blender runs its arguments in the order given, and --python reads
    the exit-code setting when it runs: so --python-exit-code comes first,
    or a failed build would exit 0."""
    return [str(blender), "--background", "--factory-startup", "-noaudio", "--offline-mode",
            "--disable-autoexec", "--python-exit-code", "1", "--python", str(script),
            "--", "--addon-dir", str(addon_dir), *args]


def main(argv=None):
    p = argparse.ArgumentParser(prog="run.py", allow_abbrev=False,
                                description="Run a build script in the pinned Blender, headless.")
    p.add_argument("--blender", type=Path, default=None)
    p.add_argument("--addon-dir", type=Path, default=None)
    p.add_argument("--script", default=SCRIPTS[0])
    ours, rest = p.parse_known_args(argv)
    blender = ours.blender or programs() / "blender-5.2.5" / "blender.exe"
    addon = ours.addon_dir or programs() / "vrm-addon-4.10.5"
    script = HERE / ours.script
    if ours.script not in SCRIPTS or not script.is_file():
        print(f"No build script {ours.script!r} in {HERE}: they are {', '.join(SCRIPTS)}.", file=sys.stderr)
        return 2
    if not blender.is_file():
        print(f"No Blender at {blender}: desktop/model/README.md says how to get 5.2.5.", file=sys.stderr)
        return 2
    if not (addon / "io_scene_vrm" / "blender_manifest.toml").is_file():
        print(f"No VRM add-on in {addon}: desktop/model/README.md says how to get 4.10.5.", file=sys.stderr)
        return 2
    return subprocess.run(command(blender, script, addon, rest), check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
