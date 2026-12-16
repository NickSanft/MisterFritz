"""desktop/hearing-assets.json: what the installed brain hears with, held to
the brain it is for (plan 19, I7). The shell fetches it (hearing.rs)."""
import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_brain_pack as pack  # noqa: E402

PINS = json.loads((REPO / "desktop" / "hearing-assets.json").read_text(encoding="utf-8"))
# What each asks for, as its METADATA has it; setuptools, which ctranslate2
# names too, only its converters use.
NEEDS = {
    "faster-whisper": {"av", "ctranslate2", "huggingface-hub", "onnxruntime", "tokenizers", "tqdm"},
    "ctranslate2": {"numpy", "pyyaml"},
    "av": set(),
}


def _pinned(text: str) -> dict[str, str]:
    """Each package and its version, of a file of name==version lines."""
    found = re.findall(r"^([A-Za-z0-9._-]+)==([^\s\\;#]+)", text, re.M)
    return {re.sub(r"[-_.]+", "-", name).lower(): version for name, version in found}


class TestHearingAssets(unittest.TestCase):
    def setUp(self):
        self.packages = {}
        for package in PINS["packages"]:
            name, version, python, abi, platform = package["name"].removesuffix(".whl").split("-")
            self.packages[name.replace("_", "-")] = (version, python, abi, platform)

    def test_they_are_the_versions_the_brain_is_tried_with(self):
        wanted = _pinned((REPO / "requirements.txt").read_text(encoding="utf-8"))
        self.assertEqual({name: at[0] for name, at in self.packages.items()}, {name: wanted[name] for name in NEEDS})

    def test_they_are_for_the_packs_python(self):
        major, minor = map(int, re.match(r"cpython-(\d+)\.(\d+)\.", pack.PYTHON.name).groups())
        for name, (_, python, abi, platform) in self.packages.items():
            with self.subTest(name):
                self.assertIn(platform, ("any", "win_amd64"))
                if abi == "abi3":
                    self.assertLessEqual(int(python.removeprefix(f"cp{major}")), minor)
                elif abi != "none":
                    self.assertEqual((python, abi), (f"cp{major}{minor}",) * 2)

    def test_the_pack_has_whatever_else_they_need(self):
        """Nothing else is fetched, so a package the pack stops carrying would
        leave him deaf with no word why."""
        carried = _pinned(pack.LOCK.read_text(encoding="utf-8"))
        wanted = _pinned((REPO / "requirements.txt").read_text(encoding="utf-8"))
        for name in set().union(*NEEDS.values()) - set(NEEDS):
            with self.subTest(name):
                self.assertEqual(carried.get(name), wanted[name])

    def test_what_is_said_of_its_size_is_so(self):
        size = sum(f["size"] for f in [*PINS["packages"], *PINS["model"]["files"]])
        said = f"about {size / 1e6:.0f} MB"
        for file in ("README.md", "desktop/README.md"):
            with self.subTest(file):
                self.assertIn(said, (REPO / file).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
